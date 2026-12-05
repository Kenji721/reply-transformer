#!/usr/bin/env python3
"""Score frozen 4.0B base on held-out ChatSubs ES dev scenes and summarize Step 5 mid-training prep."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402
from train_runpod_cuda import build_windows, evaluate_windows_torch, generate_completion_torch  # noqa: E402

BASE_CKPT = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"
BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"
TOK_PATH = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOK_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
CFG_PATH = ROOT / "configs/runpod_176m_midtrain_conv_2b.json"
KB20_V1_SUMMARY = ROOT / "outputs/reports/kenjibench20-v1/summary.json"
OUT_SUMMARY = ROOT / "outputs/reports/step5-midtrain-prep/summary.json"
MLFLOW_DB_PATH = ROOT / "runs/mlflow/tracking.db"
MLFLOW_EXPERIMENT = "kenjibench20-v1"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1048576), b""):
            h.update(c)
    return h.hexdigest()


@torch.inference_mode()
def main() -> None:
    t0 = time.monotonic()
    assert file_sha256(BASE_CKPT) == BASE_SHA, "Frozen 4.0B base SHA mismatch!"
    assert file_sha256(TOK_PATH) == TOK_SHA, "Tokenizer SHA mismatch!"

    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    tok = ByteBPE.load(TOK_PATH)
    mcfg = ModernDecoderConfig.from_dict(cfg["model"])

    dev_str = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str)
    use_bf16 = dev_str in ("mps", "cuda")

    blob = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    assert blob["model_config"] == mcfg.to_dict()
    model = ModernDecoder(mcfg)
    model.load_state_dict(blob["model_state"], strict=True)
    del blob
    model = model.to(device=device, dtype=torch.float32).eval()

    cdev_path = ROOT / cfg["extra_dev_corpora"]["chatsubs_dev"]
    cdev_docs = [json.loads(ln) for ln in cdev_path.open(encoding="utf-8") if ln.strip()]
    win, counts, _ = build_windows(tok, cdev_docs, mcfg.context)
    chatsubs_res = counts | evaluate_windows_torch(model, win, counts, 8, device, use_bf16)

    # Generate 4 deterministic Step-0 conversational anchor completions
    anchors = {}
    for idx, pr in enumerate(cfg["eval"]["prompts"]):
        gen = generate_completion_torch(model, tok, pr, max_tokens=48, device=device, use_bf16=use_bf16, temperature=0.0)
        anchors[pr] = gen

    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    # Read Step 2 cached frozen_base reference BPBs (same tokenizer + public corpora + WA dev)
    kb_ref = json.loads(KB20_V1_SUMMARY.read_text(encoding="utf-8"))["models"]["frozen_base"]
    web_bpb = float(kb_ref["bpb"]["web_1024"]["dev_bits_per_utf8_byte"])
    oasst_bpb = float(kb_ref["bpb"]["oasst_1024"]["dev_bits_per_utf8_byte"])
    wa_bpb = float(kb_ref["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"])
    chat_bpb = float(chatsubs_res["dev_bits_per_utf8_byte"])
    conv_sel = 0.50 * chat_bpb + 0.25 * oasst_bpb + 0.25 * web_bpb

    # Read exact token & doc inventory across all 7 curriculum manifests
    manifests: dict[str, Any] = {}
    for src in cfg["sources"]:
        mp = ROOT / src["manifest"]
        m = json.loads(mp.read_text(encoding="utf-8"))
        manifests[src["name"]] = {
            "stage1_weight": src["stage1_weight"],
            "stage2_weight": src["stage2_weight"],
            "max_passes": src["max_passes"],
            "counts": m["counts"],
            "n_shards": len(m["shards"]),
        }

    # Historical L40S elapsed-run cost curve ($4.92/B actual elapsed, $4.57/B benchmark)
    cost_milestones = [
        {"tokens_m": m, "est_hours": round(m * 1e6 / 66819.4 / 3600.0, 2), "est_usd_bench": round(m / 1000.0 * 4.573, 2), "est_usd_elapsed": round(m / 1000.0 * 4.92, 2)}
        for m in (250, 500, 1000, 1600, 2000)
    ]

    summary = {
        "status": "step5_midtrain_prep",
        "base_checkpoint": str(BASE_CKPT.relative_to(ROOT)),
        "base_checkpoint_sha256": BASE_SHA,
        "tokenizer_sha256": TOK_SHA,
        "device": dev_str,
        "bf16": use_bf16,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "step0_frozen_base_bpb": {
            "chatsubs_dev_1024": chatsubs_res,
            "web_1024_bpb": web_bpb,
            "oasst_1024_bpb": oasst_bpb,
            "wa_v3_dev_1024_bpb": wa_bpb,
            "selection_conv_1024_bpb": conv_sel,
        },
        "step0_greedy_anchors": anchors,
        "source_manifests": manifests,
        "runpod_cost_projections": cost_milestones,
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Log Step 0 public conversational baseline cleanly to MLflow (zero private text)
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.resolve()}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=f"step5_base_conv_{BASE_SHA[:8]}"):
        mlflow.log_params(
            {
                "eval_type": "step5_midtrain_prep",
                "model_id": "frozen_base",
                "checkpoint_sha256": BASE_SHA,
                "chatsubs_dev_docs": counts["documents"],
                "chatsubs_dev_tokens": counts["text_tokens"],
            }
        )
        mlflow.log_metrics(
            {
                "bpb.chatsubs_dev_1024": chat_bpb,
                "bpb.chatsubs_dev_1024_eos": float(chatsubs_res["dev_bits_per_utf8_byte_including_eos"]),
                "bpb.selection_conv_1024": float(conv_sel),
                "bpb.web_1024": web_bpb,
                "bpb.oasst_1024": oasst_bpb,
                "bpb.wa_v3_dev_1024": wa_bpb,
            }
        )

    print(json.dumps({k: v for k, v in summary.items() if k != "source_manifests"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
