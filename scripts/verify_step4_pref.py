#!/usr/bin/env python3
"""Unit tests for Step 4 preference sequences, DPO/SimPO losses, gradients, and batched sampling."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_step4_pref_data import file_sha256, verify_prerequisites  # noqa: E402
from reply_transformer.benchmark import ModernDecoderRunner  # noqa: E402
from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig  # noqa: E402
from reply_transformer.tokenization import BOS, EOS  # noqa: E402
from train_step4_pref import (  # noqa: E402
    compute_preference_loss,
    make_pref_sequence,
    sequence_avg_logp,
)


def test_make_pref_sequence() -> None:
    p = [10, 11, 12]
    r = [20, 21]
    xw, yw = make_pref_sequence(p, r, stopped_on_eos=True)
    assert xw == [BOS, 10, 11, 12, 20, 21]
    assert yw == [-100, -100, -100, 20, 21, EOS]
    assert len(xw) == len(yw)

    x_cap, y_cap = make_pref_sequence(p, r, stopped_on_eos=False)
    assert x_cap == [BOS, 10, 11, 12, 20]
    assert y_cap == [-100, -100, -100, 20, 21]
    assert EOS not in y_cap
    assert len(x_cap) == len(y_cap)


def test_padded_sequence_avg_logp_matches_unpadded() -> None:
    torch.manual_seed(0)
    cfg = ModernDecoderConfig(vocab_size=64, context=64, width=32, heads=4, layers=2, ff_width=64)
    model = ModernDecoder(cfg).eval()
    seqs = [
        ([BOS, 5, 6, 7], [-100, 5, 6, 7]),
        ([BOS, 8, 9, 10, 11, 12, 13], [-100, -100, 9, 10, 11, 12, EOS]),
    ]
    unpadded = []
    with torch.inference_mode():
        for x, y in seqs:
            logits = model(torch.tensor([x], dtype=torch.long))
            unpadded.append(float(sequence_avg_logp(logits, torch.tensor([y], dtype=torch.long))[0]))

        pad_len = 16
        bx = torch.tensor([x + [BOS] * (pad_len - len(x)) for x, _ in seqs], dtype=torch.long)
        by = torch.tensor([y + [-100] * (pad_len - len(y)) for _, y in seqs], dtype=torch.long)
        padded_vals = sequence_avg_logp(model(bx), by).tolist()

    for u, pv in zip(unpadded, padded_vals):
        assert abs(u - pv) < 1e-5, f"Mismatch {u} vs {pv}"


def test_dpo_and_simpo_gradients_and_sorting_invariance() -> None:
    for obj in ("dpo_nll", "simpo_nll"):
        w = torch.tensor([-2.0, -3.5], requires_grad=True)
        l = torch.tensor([-1.8, -4.0], requires_grad=True)
        rw = torch.tensor([-2.1, -3.4])
        rl = torch.tensor([-2.0, -3.9])
        tot, marg, pref = compute_preference_loss(obj, w, l, rw, rl, beta=2.0, gamma=0.5, alpha_nll=0.5)
        assert torch.all(torch.isfinite(tot)) and torch.all(torch.isfinite(marg)) and torch.all(torch.isfinite(pref))
        tot.sum().backward()
        assert torch.all(w.grad < 0), f"{obj} should increase chosen logp"
        assert torch.all(l.grad > 0), f"{obj} should decrease rejected logp"

    # End-to-end ModernDecoder unsorted vs length-sorted micro-batch equivalence
    cfg = ModernDecoderConfig(vocab_size=64, context=64, width=32, heads=4, layers=2, ff_width=64)
    torch.manual_seed(11)
    m_unsorted = ModernDecoder(cfg).train()
    m_sorted = ModernDecoder(cfg).train()
    m_sorted.load_state_dict(m_unsorted.state_dict())

    pairs = [
        ([BOS, 4, 5, 6, 7], [-100, 5, 6, 7, EOS], [BOS, 4, 5, 6, 7, 8, 9, 10], [-100, 5, 6, 7, 8, 9, 10, EOS], -2.0, -2.5),
        ([BOS, 3, 4], [-100, 4, EOS], [BOS, 3, 4, 5], [-100, 4, 5, EOS], -1.7, -2.2),
        ([BOS, 9, 10, 11, 12, 13, 14], [-100, -100, 11, 12, 13, 14, EOS], [BOS, 9, 10], [-100, 10, EOS], -2.4, -2.1),
        ([BOS, 7, 8, 9], [-100, 8, 9, EOS], [BOS, 7, 8, 9, 10], [-100, 8, 9, 10, EOS], -1.9, -2.3),
    ]

    def run_accum(model: ModernDecoder, ordered_pairs: list[tuple], mb: int) -> None:
        model.zero_grad(set_to_none=True)
        for st in range(0, len(ordered_pairs), mb):
            chunk = ordered_pairs[st : st + mb]
            seqs = [p[0] for p in chunk] + [p[2] for p in chunk]
            tgts = [p[1] for p in chunk] + [p[3] for p in chunk]
            ml = max(len(s) for s in seqs)
            pad = max(8, 1 << (ml - 1).bit_length())
            bx = torch.tensor([s + [BOS] * (pad - len(s)) for s in seqs], dtype=torch.long)
            by = torch.tensor([t + [-100] * (pad - len(t)) for t in tgts], dtype=torch.long)
            rw = torch.tensor([p[4] for p in chunk], dtype=torch.float32)
            rl = torch.tensor([p[5] for p in chunk], dtype=torch.float32)
            logits = model(bx)
            avg = sequence_avg_logp(logits, by)
            k = len(chunk)
            tot, _, _ = compute_preference_loss("dpo_nll", avg[:k], avg[k:], rw, rl, 2.0, 0.5, 0.5)
            (tot.sum() / len(ordered_pairs)).backward()

    run_accum(m_unsorted, pairs, mb=4)
    sorted_pairs = sorted(pairs, key=lambda p: max(len(p[0]), len(p[2])))
    run_accum(m_sorted, sorted_pairs, mb=2)

    max_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_unsorted.parameters(), m_sorted.parameters())
    )
    assert math.isfinite(max_diff) and max_diff < 1e-5, f"Grad diff too high: {max_diff}"


def test_batched_sampling_smoke() -> None:
    class _DummyTok:
        def encode(self, txt: str) -> list[int]:
            return [min(63, max(2, ord(c) % 60 + 2)) for c in txt[:8]]

        def decode(self, ids: list[int]) -> str:
            return " ".join(f"w{i}" for i in ids)

    cfg = ModernDecoderConfig(vocab_size=64, context=64, width=32, heads=4, layers=2, ff_width=64)
    torch.manual_seed(7)
    runner = object.__new__(ModernDecoderRunner)
    runner.arch = cfg
    runner.device = torch.device("cpu")
    runner.tok = _DummyTok()
    runner.model = ModernDecoder(cfg).eval()

    prompt = "<CONTEXT>\n<WRITER>\nhola\n<REPLY>\n"
    seeds = (101, 102, 103, 104)
    out = runner.sample_replies_batch(prompt, seeds=seeds, temperature=0.7, top_p=0.9, max_new_tokens=6)
    assert len(out) == 4
    for seed, rec in zip(seeds, out):
        assert set(rec.keys()) == {"reply", "tokens", "stopped_on_eos", "bubbles"}
        assert isinstance(rec["stopped_on_eos"], bool)
        assert rec["tokens"] <= 6
        ref = runner.sample_reply(prompt, seed=seed, temperature=0.7, top_p=0.9, max_new_tokens=6)
        assert rec == ref, f"KV-cached batch mismatch vs sample_reply (stochastic): {rec} != {ref}"

    greedy_batch = runner.sample_replies_batch(prompt, seeds=(1, 2), temperature=0.0, max_new_tokens=6)
    greedy_ref = runner.sample_reply(prompt, seed=1, temperature=0.0, max_new_tokens=6)
    assert greedy_batch[0] == greedy_batch[1] == greedy_ref, f"KV-cached greedy mismatch: {greedy_batch} != {greedy_ref}"

    # Force sliding-window fallback when prompt + max_new_tokens > context (64)
    fallback_batch = runner.sample_replies_batch(prompt, seeds=(101, 102), temperature=0.7, top_p=0.9, max_new_tokens=60)
    for seed, rec in zip((101, 102), fallback_batch):
        ref = runner.sample_reply(prompt, seed=seed, temperature=0.7, top_p=0.9, max_new_tokens=60)
        assert rec == ref, f"Sliding-window fallback mismatch: {rec} != {ref}"


def test_verify_prerequisites_sha_override() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        ckpt = d / "custom_sft.pt"
        ckpt.write_bytes(b"custom-midtrain-sft")
        expected = file_sha256(ckpt)
        assert verify_prerequisites(init_ckpt=ckpt, expected_init_sha=expected) == expected

        try:
            verify_prerequisites(init_ckpt=ckpt, expected_init_sha="0" * 64)
            raise AssertionError("Expected AssertionError on mismatched init SHA")
        except AssertionError:
            pass

        try:
            verify_prerequisites(init_ckpt=d / "missing.pt", expected_init_sha=None)
            raise AssertionError("Expected FileNotFoundError on missing init checkpoint")
        except FileNotFoundError:
            pass


def main() -> None:
    test_make_pref_sequence()
    test_padded_sequence_avg_logp_matches_unpadded()
    test_dpo_and_simpo_gradients_and_sorting_invariance()
    test_batched_sampling_smoke()
    test_verify_prerequisites_sha_override()
    print("All Step 4 preference verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
