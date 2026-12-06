#!/usr/bin/env python3
"""Unit tests for Qwen2.5-1.5B MLX LoRA masking, BPB math, manifest isolation, and adapter reload."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_qwen_lora_mlx import (  # noqa: E402
    collate_batch,
    encode_reply_example,
    masked_reply_loss_and_counts,
    save_lora_checkpoint,
    score_slice_mlx,
    verify_manifest,
)


class _TinyBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return x + nn.silu(self.proj(x))


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, width: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.layers = [_TinyBlock(width) for _ in range(n_layers)]
        self.head = nn.Linear(width, vocab, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def test_masked_loss_matches_unpadded_and_ignores_prompt_and_pad() -> None:
    mx.random.seed(7)
    model = _TinyLM()
    eos_id = 1
    examples = [
        {"tokens": [4, 5, 6, 7, 8, eos_id], "prompt_len": 3, "reply_len": 2, "utf8_bytes": 5, "is_synth": False},
        {"tokens": [9, 10, 11, 12, 13, 14, 15, 16, eos_id], "prompt_len": 5, "reply_len": 3, "utf8_bytes": 9, "is_synth": True},
    ]

    manual_reply = 0.0
    manual_eos = 0.0
    for ex in examples:
        toks = mx.array([ex["tokens"]], dtype=mx.int32)
        logits = model(toks[:, :-1])
        targets = toks[:, 1:]
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")[0]
        mx.eval(ce)
        p, r = ex["prompt_len"], ex["reply_len"]
        # Reply tokens occupy indices [p-1 : p+r-1] in targets; single EOS is at index p+r-1
        manual_reply += float(ce[p - 1 : p + r - 1].sum().item())
        manual_eos += float(ce[p + r - 1].item())

    bx, pl, rl = collate_batch(examples, pad_id=eos_id, max_seq_len=64)
    assert bx.shape[1] == 32  # padded heavily on the right with eos_id
    tot, rep, eos = masked_reply_loss_and_counts(model, bx, pl, rl)
    mx.eval(tot, rep, eos)

    assert abs(float(rep.item()) - manual_reply) < 1e-5, f"Reply NLL mismatch: {rep.item()} != {manual_reply}"
    assert abs(float(eos.item()) - manual_eos) < 1e-5, f"EOS NLL mismatch: {eos.item()} != {manual_eos}"
    assert abs(float(tot.item()) - (manual_reply + manual_eos)) < 1e-5

    total_bytes = sum(ex["utf8_bytes"] for ex in examples)
    slice_metrics = score_slice_mlx(model, examples, eos_id=eos_id, batch_size=2, max_seq_len=64)
    expected_bpb = manual_reply / (math.log(2.0) * total_bytes)
    assert abs(slice_metrics["reply_text_bpb"] - expected_bpb) < 1e-5, (
        f"BPB mismatch: {slice_metrics['reply_text_bpb']} != {expected_bpb}"
    )


def test_encode_reply_example_separates_boundary_and_truncates_front() -> None:
    class _DummyTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [ord(c) % 30 + 2 for c in txt]

    tok = _DummyTok()
    row = {"example_id": "ex1", "prompt_1024": "abcdef", "reply": "xy", "utf8_reply_bytes": 2, "status": "clean"}
    item, trunc = encode_reply_example(tok, row, eos_id=1, max_seq_len=6)
    assert trunc is True
    assert item["prompt_len"] == 3 and item["reply_len"] == 2
    assert len(item["tokens"]) == 6 and item["tokens"][-1] == 1


def test_verify_manifest_rejects_bad_holdout() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        f = d / "data.jsonl"
        f.write_text('{"x":1}\n', encoding="utf-8")
        bad = d / "manifest.json"
        bad.write_text(json.dumps({"holdout_groups_seen": 1, "output_sha256": {"data.jsonl": "0" * 64}}))
        try:
            verify_manifest(bad, [f])
            raise AssertionError("Expected ValueError for non-zero holdout_groups_seen")
        except ValueError:
            pass


def test_lora_save_and_reload_equivalence() -> None:
    mx.random.seed(11)
    base_m = _TinyLM()
    mx.eval(base_m.parameters())
    base_weights = dict(tree_flatten(base_m.parameters()))

    m_train = _TinyLM()
    m_train.load_weights(list(base_weights.items()))
    lora_cfg = {"rank": 4, "scale": 8.0, "dropout": 0.0}
    m_train.freeze()
    linear_to_lora_layers(m_train, num_layers=2, config=lora_cfg)

    # Perturb LoRA B matrices cleanly so adapter output differs from base
    for layer in m_train.layers:
        layer.proj.lora_b = mx.ones_like(layer.proj.lora_b) * 0.25
    mx.eval(m_train.parameters())

    x = mx.array([[2, 5, 7, 9, 11]], dtype=mx.int32)
    m_train.eval()
    logits_train = m_train(x)
    mx.eval(logits_train)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        save_lora_checkpoint(
            out_dir=out_dir,
            name="best_wa",
            model_id="tiny-test",
            model=m_train,
            effective_num_layers=2,
            lora_parameters=lora_cfg,
            state={"update_step": 1},
        )
        m_reload = _TinyLM()
        m_reload.load_weights(list(base_weights.items()))
        load_adapters(m_reload, str(out_dir / "best_wa"))
        m_reload.eval()
        logits_reload = m_reload(x)
        mx.eval(logits_reload)
        max_diff = float(mx.max(mx.abs(logits_train - logits_reload)).item())
        assert max_diff < 1e-5, f"LoRA reload logit diff too high: {max_diff}"


def main() -> None:
    test_masked_loss_matches_unpadded_and_ignores_prompt_and_pad()
    test_encode_reply_example_separates_boundary_and_truncates_front()
    test_verify_manifest_rejects_bad_holdout()
    test_lora_save_and_reload_equivalence()
    print("All Qwen2.5-1.5B MLX LoRA verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
