#!/usr/bin/env python3
"""Run Step 4 Mac scaling sweep: 3.7M (25M, 100M, 250M) + 11.5M (25M).

Idempotent and crash-safe: skips runs already marked complete in `results.json`,
and resumes automatically from `checkpoints/latest` if a run was interrupted.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SHARDS = "data/shards/fineweb2-es-250m-v1/manifest.json"

RUNS = [
    {
        "name": "sweep-3_7m-25m",
        "config": "configs/mlx_upgraded_3_7m.json",
        "target_tokens": 25_000_000,
        "eval_every": 1526,        # ~6.25M tokens
        "checkpoint_every": 1526,
    },
    {
        "name": "sweep-11_5m-25m",
        "config": "configs/mlx_11_5m.json",
        "target_tokens": 25_000_000,
        "eval_every": 1526,        # ~6.25M tokens
        "checkpoint_every": 1526,
    },
    {
        "name": "sweep-3_7m-100m",
        "config": "configs/mlx_upgraded_3_7m.json",
        "target_tokens": 100_000_000,
        "eval_every": 6104,        # ~25M tokens
        "checkpoint_every": 6104,
    },
    {
        "name": "sweep-3_7m-250m",
        "config": "configs/mlx_upgraded_3_7m.json",
        "target_tokens": 250_000_000,
        "eval_every": 6104,        # ~25M tokens
        "checkpoint_every": 6104,
    },
]


def is_complete(run_name: str) -> bool:
    res_path = ROOT / "outputs/reports" / run_name / "results.json"
    if not res_path.is_file():
        return False
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        return bool(data.get("run", {}).get("complete"))
    except Exception:
        return False


def main() -> None:
    python_exe = sys.executable
    for spec in RUNS:
        name = spec["name"]
        if is_complete(name):
            print(f"=== SKIP (already complete): {name} ===", flush=True)
            continue

        cmd = [
            python_exe,
            str(ROOT / "scripts/train_mlx_lm.py"),
            "--config", str(ROOT / spec["config"]),
            "--shards-manifest", str(ROOT / SHARDS),
            "--target-tokens", str(spec["target_tokens"]),
            "--eval-every", str(spec["eval_every"]),
            "--checkpoint-every", str(spec["checkpoint_every"]),
            "--run-name", name,
        ]
        latest_ckpt = ROOT / "outputs/models" / name / "checkpoints/latest"
        if (latest_ckpt / "trainer_state.json").is_file():
            cmd.extend(["--resume", str(latest_ckpt)])
            print(f"=== RESUME: {name} from {latest_ckpt} ===", flush=True)
        else:
            print(f"=== START: {name} ({spec['target_tokens']:,} tokens) ===", flush=True)

        subprocess.run(cmd, check=True, cwd=str(ROOT))

    print("\n=== ALL SCALING SWEEP RUNS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
