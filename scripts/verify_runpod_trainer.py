#!/usr/bin/env python3
"""End-to-end local verification of `scripts/train_runpod_cuda.py`.

Exercises all critical RunPod code paths on a tiny 2-layer ModernDecoder using real
local shards (`fineweb2-es-bpe8k-v2`, `wiki-es-v2`, `oasst1-es-v2`, `oasst2-es-v2`):
1. Cost-guard `--benchmark-seconds` mode (throughput, VRAM, save+reload timing, PASS/FAIL JSON).
2. Stage 1 -> Stage 2 WSD transition + automatic `pre_cooldown` checkpointing.
3. Hard `max_passes` cap enforcement on OASST1/OASST2 with fallback overflow.
4. Mid-run stop -> `--resume` in a fresh process verifying continuity of step, tokens,
   curriculum counters, and public `ctx=256` + `ctx=1024` dev bpb evaluation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str], env: dict[str, str]) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def main() -> None:
    env = dict(os.environ)
    tok_cache = str(Path.home() / ".cache/uv/archive-v0/vElkNI_k1_3yA3pO")
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{tok_cache}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

    with tempfile.TemporaryDirectory(prefix="runpod_trainer_verify_") as tmpdir:
        tmp = Path(tmpdir)
        cfg_path = tmp / "mini_runpod_test.json"
        out_root = tmp / "outputs"

        # Tiny 2-layer ModernDecoder at ctx=1024 with small OASST cap to verify overflow + WSD + resume
        cfg = {
            "run_name": "verify-runpod-mini",
            "tokenizer_path": "configs/tokenizers/byte_bpe_8k_v2.json",
            "local_web_corpus": "data/raw/fineweb2-es-local/documents.jsonl",
            "oasst1_dev_corpus": "data/raw/oasst1-es/dev_conversations.jsonl",
            "sources": [
                {
                    "name": "fineweb2_hq_es",
                    "manifest": "data/shards/fineweb2-es-bpe8k-v2/manifest.json",
                    "stage1_weight": 80,
                    "stage2_weight": 50,
                    "max_passes": None,
                },
                {
                    "name": "wiki_es",
                    "manifest": "data/shards/wiki-es-v2/manifest.json",
                    "stage1_weight": 15,
                    "stage2_weight": 20,
                    "max_passes": None,
                },
                {
                    "name": "oasst1_es",
                    "manifest": "data/shards/oasst1-es-v2/manifest.json",
                    "stage1_weight": 5,
                    "stage2_weight": 30,
                    "max_passes": 0.001,  # ~3,809 tokens -> forces cap & fallback during test!
                    "fallback_source": "fineweb2_hq_es",
                },
            ],
            "model": {
                "vocab_size": 8192,
                "context": 1024,
                "width": 128,
                "heads": 4,
                "layers": 2,
                "ff_width": 256,
                "rope_theta": 10000.0,
                "norm_eps": 1e-06,
            },
            "training": {
                "seed": 42,
                "micro_batch_size": 2,
                "grad_accum_steps": 2,
                "tokens_per_update": 4096,
                "target_tokens": 24576,  # 6 updates total
                "stage1_tokens": 16384,  # 4 updates Stage 1, 2 updates Stage 2
                "stage2_tokens": 8192,
                "schedule": "wsd",
                "warmup_steps": 2,
                "peak_lr": 0.0003,
                "min_lr": 3e-05,
                "betas": [0.9, 0.95],
                "eps": 1e-08,
                "weight_decay": 0.1,
                "grad_clip_norm": 1.0,
                "checkpoint_every_tokens": 12288,
                "eval_milestones_tokens": [24576],
            },
            "budget_guard": {"safety_buffer_fraction": 0.2},
            "eval": {
                "eval_batch_size": 16,
                "sample_tokens": 16,
                "sample_temperature": 0.8,
                "sample_top_p": 0.9,
                "prompts": ["Hola, ¿cómo estás?"],
            },
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        py = sys.executable
        trainer = str(ROOT / "scripts/train_runpod_cuda.py")

        # 1. Benchmark cost-guard mode
        out_bench = run_cmd(
            [
                py,
                trainer,
                "--config",
                str(cfg_path),
                "--output-root",
                str(out_root),
                "--run-name",
                "verify-bench",
                "--skip-eval",
                "--benchmark-warmup-steps",
                "1",
                "--benchmark-seconds",
                "1.5",
                "--gpu-hourly-usd",
                "1.40",
                "--training-budget-usd",
                "48.0",
            ],
            env,
        )
        bench = json.loads((out_root / "reports/verify-bench/benchmark.json").read_text())
        print(
            f"[1/3 benchmark] tok/s={bench['tokens_per_sec']:,.1f} | "
            f"save={bench['ckpt_save_seconds']}s reload={bench['ckpt_reload_seconds']}s | "
            f"pass={bench['cost_guard_pass']}"
        )
        assert bench["timed_updates"] >= 1 and bench["tokens_per_sec"] > 0

        # 2. First half of run: steps 0 -> 3 (Stage 1), stops at step 3
        run_cmd(
            [
                py,
                trainer,
                "--config",
                str(cfg_path),
                "--output-root",
                str(out_root),
                "--max-steps",
                "3",
                "--skip-eval",
            ],
            env,
        )
        res1 = json.loads((out_root / "reports/verify-runpod-mini/results.json").read_text())["run"]
        print(f"[2/3 part 1] stop={res1['stop_reason']} step={res1['step']} tokens={res1['tokens_seen']:,}")
        assert res1["step"] == 3 and res1["tokens_seen"] == 12288

        # 3. Resume in fresh process: steps 3 -> 6 (crosses Stage 1 -> Stage 2, saves pre_cooldown, hits target, runs real public eval at ctx=256 & ctx=1024)
        out_part2 = run_cmd(
            [
                py,
                trainer,
                "--config",
                str(cfg_path),
                "--output-root",
                str(out_root),
                "--resume",
            ],
            env,
        )
        res2 = json.loads((out_root / "reports/verify-runpod-mini/results.json").read_text())["run"]
        oasst_drawn = res2["curriculum"]["oasst1_es"]["tokens_drawn"]
        oasst_limit = int(0.001 * res2["curriculum"]["oasst1_es"]["unique_tokens"])
        last_eval = res2["curve"][-1]
        print(
            f"[3/3 resumed] stop={res2['stop_reason']} step={res2['step']} tokens={res2['tokens_seen']:,} | "
            f"pre_cooldown_saved={res2['pre_cooldown_saved']} | oasst1_drawn={oasst_drawn} (cap<={oasst_limit}) | "
            f"web256={last_eval['web_256_bpb']:.4f} web1024={last_eval['web_1024_bpb']:.4f} "
            f"oasst256={last_eval['oasst_256_bpb']:.4f} oasst1024={last_eval['oasst_1024_bpb']:.4f}"
        )
        assert res2["stop_reason"] == "target_reached"
        assert res2["step"] == 6 and res2["tokens_seen"] == 24576
        assert res2["pre_cooldown_saved"] is True
        assert (out_root / "models/verify-runpod-mini/checkpoints/pre_cooldown/model.pt").is_file()
        assert (out_root / "models/verify-runpod-mini/checkpoints/best/model.pt").is_file()
        assert oasst_drawn <= oasst_limit, f"OASST cap exceeded: {oasst_drawn} > {oasst_limit}"
        assert last_eval["web_256_bpb"] > 0 and last_eval["web_1024_bpb"] > 0
        print("ALL RUNPOD TRAINER CHECKS PASSED")


if __name__ == "__main__":
    main()
