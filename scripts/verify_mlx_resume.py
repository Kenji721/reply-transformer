#!/usr/bin/env python3
"""Verify that stopping and resuming the upgraded MLX trainer matches an uninterrupted run."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.mlx_training import load_checkpoint, train_lm  # noqa: E402
from reply_transformer.models import Decoder  # noqa: E402
from train_mlx_lm import load_corpus_and_windows  # noqa: E402


def main() -> None:
    cfg = json.loads((ROOT / "configs/mlx_upgraded_3_7m.json").read_text(encoding="utf-8"))
    cfg["eval_every"] = 20
    cfg["checkpoint_every"] = 20
    cfg["sample_tokens"] = 16
    cfg["prompts"] = cfg["prompts"][:2]

    tokenizer, train_w, train_counts, dev_w, dev_counts, dev_doc_meta, *_ = load_corpus_and_windows(cfg)
    # Use a fixed 256-window dev slice so the resume verification runs in seconds
    dev_slice = dev_w[:256]
    dev_slice_counts = dict(
        documents=dev_counts["documents"],
        bytes=int(dev_counts["bytes"] * (len(dev_slice) / len(dev_w))),
        text_tokens=int((dev_slice[:, 1:] >= 2).sum()),
        eos=int((dev_slice[:, 1:] == 1).sum()),
        windows=len(dev_slice),
    )

    with tempfile.TemporaryDirectory(prefix="verify-resume-") as tmp:
        tmp_path = Path(tmp)

        # 1. Uninterrupted 40-step run
        rep_full: dict = {}
        torch.manual_seed(int(cfg["seed"]))
        net_full = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
        dir_full = tmp_path / "full"
        dir_full.mkdir()
        train_lm(
            net=net_full,
            cfg=cfg,
            train_windows=train_w,
            dev_windows=dev_slice,
            train_counts=train_counts,
            dev_counts=dev_slice_counts,
            dev_doc_meta=dev_doc_meta,
            tokenizer=tokenizer,
            model_dir=dir_full,
            report=rep_full,
            save_report=lambda: None,
            max_steps=40,
        )

        # 2. Interrupted 20-step run, then resumed 20 -> 40
        rep_part: dict = {}
        torch.manual_seed(int(cfg["seed"]))
        net_part = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
        dir_res = tmp_path / "resumed"
        dir_res.mkdir()
        train_lm(
            net=net_part,
            cfg=cfg,
            train_windows=train_w,
            dev_windows=dev_slice,
            train_counts=train_counts,
            dev_counts=dev_slice_counts,
            dev_doc_meta=dev_doc_meta,
            tokenizer=tokenizer,
            model_dir=dir_res,
            report=rep_part,
            save_report=lambda: None,
            max_steps=20,
        )

        rep_res: dict = {}
        net_res = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
        train_lm(
            net=net_res,
            cfg=cfg,
            train_windows=train_w,
            dev_windows=dev_slice,
            train_counts=train_counts,
            dev_counts=dev_slice_counts,
            dev_doc_meta=dev_doc_meta,
            tokenizer=tokenizer,
            model_dir=dir_res,
            report=rep_res,
            save_report=lambda: None,
            resume_from=dir_res / "checkpoints" / "latest",
            max_steps=40,
        )

        w_full, opt_full, st_full, ord_full = load_checkpoint(dir_full / "checkpoints" / "latest")
        w_res, opt_res, st_res, ord_res = load_checkpoint(dir_res / "checkpoints" / "latest")

        max_w_diff = max(float(np.max(np.abs(np.array(w_full[k]) - np.array(w_res[k])))) for k in w_full)
        max_m_diff = max(
            float(np.max(np.abs(np.array(opt_full[k]["m"]) - np.array(opt_res[k]["m"]))))
            for k in w_full
        )
        max_v_diff = max(
            float(np.max(np.abs(np.array(opt_full[k]["v"]) - np.array(opt_res[k]["v"]))))
            for k in w_full
        )
        bpb_full = rep_full["run"]["curve"][-1]["dev_bits_per_utf8_byte"]
        bpb_res = rep_res["run"]["curve"][-1]["dev_bits_per_utf8_byte"]
        bpb_diff = abs(bpb_full - bpb_res)
        order_exact = bool(np.array_equal(ord_full, ord_res))
        rng_exact = st_full["np_rng_state"] == st_res["np_rng_state"]
        opt_step_exact = int(np.array(opt_full["step"])) == int(np.array(opt_res["step"])) == 40

        print("\n=== RESUME VERIFICATION SUMMARY ===")
        print(f"Step:           full={st_full['step']}  resumed={st_res['step']}")
        print(f"Opt step exact: {opt_step_exact}")
        print(f"Targets:        full={st_full['targets']}  resumed={st_res['targets']}")
        print(f"Batch idx:      full={st_full['batch_index']}  resumed={st_res['batch_index']}")
        print(f"Epoch order eq: {order_exact}")
        print(f"RNG state eq:   {rng_exact}")
        print(f"Dev BPB:        full={bpb_full:.8f}  resumed={bpb_res:.8f}  |diff|={bpb_diff:.2e}")
        print(f"Max |ΔW|:       {max_w_diff:.2e}")
        print(f"Max |Δm|:       {max_m_diff:.2e}")
        print(f"Max |Δv|:       {max_v_diff:.2e}")
        print(f"Greedy match:   {rep_full['run']['curve'][-1]['greedy'] == rep_res['run']['curve'][-1]['greedy']}")

        assert st_full["step"] == st_res["step"] == 40
        assert opt_step_exact
        assert st_full["targets"] == st_res["targets"]
        assert st_full["batch_index"] == st_res["batch_index"]
        assert order_exact, "Epoch permutation order mismatch"
        assert rng_exact, "NumPy RNG state mismatch"
        # Metal bfloat16 backward reductions have ~1e-3 run-to-run floating-point variance
        assert bpb_diff < 1e-3, f"Dev BPB mismatch: {bpb_diff}"
        assert max_w_diff < 5e-3, f"Weight mismatch: {max_w_diff}"
        assert max_m_diff < 5e-3, f"Optimizer moment mismatch: {max_m_diff}"
        assert rep_full["run"]["curve"][-1]["greedy"] == rep_res["run"]["curve"][-1]["greedy"]
        print("PASS: Resumed run matches uninterrupted run (exact state/cursor/RNG/order; dev BPB within Metal bf16 tolerance).")


if __name__ == "__main__":
    main()
