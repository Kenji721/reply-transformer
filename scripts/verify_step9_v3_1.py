#!/usr/bin/env python3
"""Deterministic verification suite for Step 9 v3.1 preprocessing, mixes, and trainer."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_step9_pilot_v3_1 import OUT as V3_1_DIR, tests as v3_1_tests  # noqa: E402
from preprocess_step9_pilot_v2 import JP, MEDIA  # noqa: E402
from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig  # noqa: E402
from smoke_step9_supervised import sha  # noqa: E402
from train_step9_v3_1 import BASE, BASE_SHA, resolve_init_checkpoint, sort_window_by_length, verify_manifest  # noqa: E402


def test_preprocessing_outputs() -> None:
    n_clean_tests = v3_1_tests()
    assert n_clean_tests == 6

    prep = json.loads((V3_1_DIR / "preprocess_report.json").read_text(encoding="utf-8"))
    assert prep["holdout_groups_seen"] == 0
    assert prep["holdout_example_id_overlap"] == 0
    assert prep["remaining_redacted_anywhere"] == 0
    assert prep["remaining_partial_media"] == 0

    train_p = V3_1_DIR / "train_1024.jsonl"
    assert stat.S_IMODE(train_p.stat().st_mode) == 0o600
    dev_eids = {
        json.loads(l)["example_id"]
        for l in (ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl").open(encoding="utf-8")
    }
    dev_gids = {
        json.loads(l)["group_id"]
        for l in (ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl").open(encoding="utf-8")
    }
    for line in train_p.open(encoding="utf-8"):
        obj = json.loads(line)
        assert obj["example_id"] not in dev_eids
        assert obj["group_id"] not in dev_gids
        assert "[REDACTED_" not in obj["prompt_1024"]
        assert "[REDACTED_" not in obj["reply"]
        assert not JP.search(line)
        for ln in obj["reply"].splitlines():
            assert not MEDIA.search(ln.strip())
        for t in obj["context_turns_1024"]:
            for ln in t["text"].splitlines():
                assert not MEDIA.search(ln.strip())


def test_mix_manifest_and_verify() -> None:
    mix_manifest = V3_1_DIR / "mix_manifest.json"
    mm = json.loads(mix_manifest.read_text(encoding="utf-8"))
    assert mm["holdout_groups_seen"] == 0
    assert mm["clean_synth_unique"]["examples"] == 384
    assert len(mm["excluded_synth_ids"]) == 12
    for fname in ("train_1024.jsonl", "mixed_v3_1_2x_train_1024.jsonl", "mixed_v3_1_3x_train_1024.jsonl"):
        verify_manifest(mix_manifest, [V3_1_DIR / fname])

    # Negative check: verify_manifest rejects missing holdout_groups_seen or moved file
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        f = d / "fake.jsonl"
        f.write_text('{"x":1}\n', encoding="utf-8")
        bad_m = d / "bad.json"
        bad_m.write_text(json.dumps({"output_sha256": {"fake.jsonl": "0" * 64}}), encoding="utf-8")
        try:
            verify_manifest(bad_m, [f])
            raise AssertionError("Expected ValueError on missing holdout_groups_seen")
        except ValueError:
            pass


def test_decay_groups_and_sorted_gradient_equivalence() -> None:
    cfg = ModernDecoderConfig(vocab_size=256, context=64, width=64, heads=4, layers=2, ff_width=128)
    m1 = ModernDecoder(cfg).eval()
    groups = m1.param_groups(0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05 and all(p.dim() >= 2 for p in groups[0]["params"])
    assert groups[1]["weight_decay"] == 0.0 and all(p.dim() < 2 for p in groups[1]["params"])

    torch.manual_seed(7)
    data = []
    for L in (18, 55, 12, 47, 29, 60, 15, 38):
        x = torch.randint(2, 250, (L,)).tolist()
        y = [-100] * (L - 6) + x[-5:] + [1]
        data.append((x, y, 5, False))

    window = list(range(len(data)))
    sorted_win = sort_window_by_length(window, data)
    tokens = sum(d[2] + 1 for d in data)

    def run_window(win: list[int]) -> list[torch.Tensor]:
        m = ModernDecoder(cfg)
        m.load_state_dict(m1.state_dict())
        m.zero_grad(set_to_none=True)
        for mb_s in range(0, len(win), 4):
            idxs = win[mb_s : mb_s + 4]
            seqs = [data[i][0] for i in idxs]
            tgts = [data[i][1] for i in idxs]
            pad = max(len(s) for s in seqs)
            bx = torch.tensor([s + [0] * (pad - len(s)) for s in seqs], dtype=torch.long)
            by = torch.tensor([t + [-100] * (pad - len(t)) for t in tgts], dtype=torch.long)
            logits = m(bx)
            loss = F.cross_entropy(logits.reshape(-1, 256), by.reshape(-1), ignore_index=-100, reduction="sum")
            (loss / tokens).backward()
        return [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]

    g_unsorted = run_window(window)
    g_sorted = run_window(sorted_win)
    for gu, gs in zip(g_unsorted, g_sorted):
        assert torch.allclose(gu, gs, atol=1e-6, rtol=1e-5), f"max diff={(gu - gs).abs().max().item()}"


def test_resolve_init_checkpoint() -> None:
    default_path, default_sha = resolve_init_checkpoint(None)
    assert default_path == BASE.resolve()
    assert default_sha == BASE_SHA

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        ckpt = d / "custom_init.pt"
        ckpt.write_bytes(b"midtrain-test-payload")
        resolved, got_sha = resolve_init_checkpoint(ckpt)
        assert resolved == ckpt.resolve()
        assert got_sha == sha(ckpt)

        missing = d / "does_not_exist.pt"
        try:
            resolve_init_checkpoint(missing)
            raise AssertionError("Expected FileNotFoundError on missing init checkpoint")
        except FileNotFoundError:
            pass


def main() -> None:
    test_preprocessing_outputs()
    test_mix_manifest_and_verify()
    test_decay_groups_and_sorted_gradient_equivalence()
    test_resolve_init_checkpoint()
    print("All Step 9 v3.1 verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
