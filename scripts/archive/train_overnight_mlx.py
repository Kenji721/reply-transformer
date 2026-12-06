#!/usr/bin/env python3
"""Train a resumable Spanish decoder on the four-source BPE corpus."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import shutil
import tempfile
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.mlx_training import load_checkpoint, save_checkpoint, train_lm  # noqa: E402
from reply_transformer.models import Decoder  # noqa: E402
from reply_transformer.streaming import ShardStreamer  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402
from step6_domain_mix import evaluate_windows, load_whatsapp_dev_docs  # noqa: E402
from build_fineweb2_shards import load_fixed_local_split
from train_mlx_lm import build_windows  # noqa: E402


class MultiSourceShardStreamer:
    """Mixes N independent ShardStreamers inside every batch with deterministic row counts."""

    def __init__(self, sources: list[dict], context: int, seed: int = 42) -> None:
        self.names: list[str] = []
        self.streamers: list[ShardStreamer] = []
        self.rows: list[int] = []
        for idx, src in enumerate(sources):
            self.names.append(src["name"])
            self.rows.append(int(src["rows_per_batch"]))
            self.streamers.append(
                ShardStreamer(ROOT / src["manifest"], context, int(src["rows_per_batch"]), seed=seed + idx * 1000)
            )
        self.total_tokens = sum(s.total_tokens for s in self.streamers)
        if len(set(self.names)) != len(self.names):
            raise ValueError("Each training source needs a unique name for checkpoint restoration")
        self.epoch = 1
        total_rows = sum(self.rows)
        self.manifest = {
            "counts": {
                "total_unique_tokens": self.total_tokens,
                "sources": {
                    name: {
                        "tokens": s.total_tokens,
                        "rows_per_batch": r,
                        "batch_fraction": round(r / total_rows, 4),
                    }
                    for name, s, r in zip(self.names, self.streamers, self.rows)
                },
            }
        }

    def next_batch(self) -> np.ndarray:
        parts = [s.next_batch() for s in self.streamers]
        self.epoch = self.streamers[0].epoch
        return np.concatenate(parts, axis=0)

    @property
    def block_order(self) -> np.ndarray:
        return np.concatenate([stream.block_order for stream in self.streamers])

    def state_dict(self) -> dict:
        return {
            name: dict(stream.state_dict(), order_length=len(stream.block_order))
            for name, stream in zip(self.names, self.streamers)
        }

    def load_state_dict(self, state: dict, block_order: np.ndarray) -> None:
        if list(state) != self.names or any("order_length" not in value for value in state.values()):
            raise ValueError("Checkpoint lacks a permutation for each configured source")
        lengths = [state[name]["order_length"] for name in self.names]
        if sum(lengths) != len(block_order):
            raise ValueError("Source permutation lengths disagree with checkpoint")
        for name, stream, order in zip(self.names, self.streamers, np.split(block_order, np.cumsum(lengths)[:-1])):
            stream.load_state_dict(state[name], order)
        self.epoch = self.streamers[0].epoch


def publish_checkpoint(path, weights, optimizer, state, order):
    """Switch the visible checkpoint only after the entire generation is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = path.resolve() if path.is_symlink() else None
    generation = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    pointer = generation.with_name(generation.name + ".link")
    try:
        save_checkpoint(generation, weights, optimizer, state, order)
        pointer.symlink_to(generation.name, target_is_directory=True)
        pointer.replace(path)
    except BaseException:
        pointer.unlink(missing_ok=True)
        if path.resolve() != generation.resolve():
            shutil.rmtree(generation)
        raise
    if previous and previous.parent == path.parent.resolve() and previous.name.startswith(f".{path.name}-"):
        shutil.rmtree(previous)


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mlx_overnight_10l_21m.json")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/latest if present")
    parser.add_argument("--target-tokens", type=int, default=None, help="Override target_tokens from config")
    parser.add_argument("--run-name", help="Isolate outputs for a benchmark or test")
    parser.add_argument("--max-steps", type=int, help="Stop at this absolute step while preserving the full LR schedule")
    parser.add_argument("--max-seconds", type=float, default=8 * 3600, help="Wall budget per invocation, checked between updates")
    parser.add_argument("--cache-limit-mib", type=int, help="Cap unused MLX allocation cache for this invocation")
    args = parser.parse_args()
    if args.cache_limit_mib is not None:
        if args.cache_limit_mib < 0:
            parser.error("cache-limit-mib must be nonnegative")
        mx.set_cache_limit(args.cache_limit_mib * 1024**2)
    if args.max_seconds <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("Time and step limits must be positive")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.target_tokens is not None:
        cfg["target_tokens"] = args.target_tokens

    run_name = args.run_name or cfg["run_name"]
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        parser.error("run-name must be a directory name")
    if sum(source["rows_per_batch"] for source in cfg["sources"]) != cfg["batch_size"]:
        parser.error("Source rows must sum to batch_size")
    if cfg["target_tokens"] <= 0 or any(s["rows_per_batch"] <= 0 for s in cfg["sources"]):
        parser.error("Token target and all source row counts must be positive")
    model_dir = ROOT / "outputs/models" / run_name
    report_dir = ROOT / "outputs/reports" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Hold the lock through final evaluation so concurrent invocations cannot overwrite reports.
    lock = (model_dir / ".runner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"Another process is using run {run_name}")
    resume_path = model_dir / "checkpoints/latest"
    report_path = report_dir / "results.json"
    if args.resume and not (resume_path / "trainer_state.json").is_file():
        parser.error("Resume requested but latest checkpoint is missing")
    if not args.resume and (report_path.exists() or (model_dir / "checkpoints").exists()):
        parser.error("Existing run: use --resume or choose a fresh --run-name")
    fingerprint = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for source_file in [cfg["tokenizer_path"], *(s["manifest"] for s in cfg["sources"])]:
        fingerprint.update((ROOT / source_file).read_bytes())
    signature = fingerprint.hexdigest()
    if args.resume:
        state = json.loads((resume_path / "trainer_state.json").read_text())
        if state.get("config_sha256") != signature:
            parser.error("Resume configuration, tokenizer or source manifests differ")

    tokenizer = ByteBPE.load(ROOT / cfg["tokenizer_path"])
    if tokenizer.tokenizer.get_vocab_size() + 2 != cfg["vocab_size"]:
        parser.error("Tokenizer vocabulary plus BOS/EOS must match model vocabulary")

    # Fixed 800-doc FineWeb2 Web dev set
    _, web_dev_docs = load_fixed_local_split(ROOT / cfg["local_web_corpus"])
    web_dev_windows, web_dev_counts, web_dev_meta = build_windows(tokenizer, web_dev_docs, int(cfg["context"]))

    # Fixed OASST1 Spanish chat dev set
    oasst_dev_docs = [
        json.loads(line)
        for line in (ROOT / cfg["oasst1_dev_corpus"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    oasst_dev_windows, oasst_dev_counts, _ = build_windows(tokenizer, oasst_dev_docs, int(cfg["context"]))

    streamer = MultiSourceShardStreamer(cfg["sources"], int(cfg["context"]), seed=int(cfg["seed"]))

    torch.manual_seed(int(cfg["seed"]))
    net = Decoder(
        vocab_size=int(cfg["vocab_size"]),
        context=int(cfg["context"]),
        width=int(cfg["width"]),
        heads=int(cfg["heads"]),
        layers=int(cfg["layers"]),
        ff_width=int(cfg["ff_width"]),
    )

    report = json.loads(report_path.read_text()) if args.resume and report_path.exists() else {
        "run_name": run_name,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "mix": streamer.manifest["counts"],
    }
    report["cache_limit_mib"] = args.cache_limit_mib
    report.pop("final_public_eval", None)

    def save_report() -> None:
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(report_path)

    def write_checkpoint(path, weights, optimizer, state, order):
        publish_checkpoint(path, weights, optimizer, dict(state, config_sha256=signature), order)

    print(
        f"Starting {run_name}: {sum(p.numel() for p in net.parameters()):,} params | "
        f"{cfg['layers']}L·d{cfg['width']}·{cfg['heads']}H·ctx{cfg['context']} | "
        f"target={cfg['target_tokens']:,} tokens | unique_pool={streamer.total_tokens:,} tokens | "
        f"resume={args.resume}",
        flush=True,
    )

    result = train_lm(
        net=net,
        cfg=cfg,
        train_windows=None,
        dev_windows=web_dev_windows,
        train_counts={"unique_tokens": streamer.total_tokens, "sources": streamer.manifest["counts"]["sources"]},
        dev_counts=web_dev_counts,
        dev_doc_meta=web_dev_meta,
        tokenizer=tokenizer,
        model_dir=model_dir,
        report=report,
        save_report=save_report,
        resume_from=resume_path if args.resume else None,
        max_steps=args.max_steps,
        deadline=started + args.max_seconds,
        checkpoint_writer=write_checkpoint,
        chat_dev=(oasst_dev_windows, oasst_dev_counts),
        train_streamer=streamer,
    )

    if result["deadline_reached"]:
        report["invocation_seconds"] = time.monotonic() - started
        save_report()
        print(f"Wall budget reached. Saved latest at step {result['step']}.", flush=True)
        return

    # Post-run multi-domain evaluation on best checkpoint (or latest)
    eval_ckpt = model_dir / "checkpoints/best"
    if not (eval_ckpt / "weights.npz").exists():
        eval_ckpt = model_dir / "checkpoints/latest"
    best_weights, optimizer_state, selected_state, _ = load_checkpoint(eval_ckpt)
    del optimizer_state

    web_eval = evaluate_windows(best_weights, web_dev_windows, web_dev_counts, int(cfg["layers"]), int(cfg["heads"]))
    oasst_eval = evaluate_windows(best_weights, oasst_dev_windows, oasst_dev_counts, int(cfg["layers"]), int(cfg["heads"]))
    report["final_public_eval"] = {"step": selected_state["step"], "checkpoint": str(eval_ckpt.relative_to(ROOT)),
                                   "web_dev": web_eval, "oasst1_dev": oasst_eval}
    save_report()

    print(
        f"\n[PUBLIC EVAL] Web dev = {web_eval['dev_bits_per_utf8_byte']:.4f} bpb | "
        f"OASST1 chat dev = {oasst_eval['dev_bits_per_utf8_byte']:.4f} bpb",
        flush=True,
    )

    # Private WhatsApp dev bpb (counts/bpb only, saved strictly under private/reports/)
    wa_dir = ROOT / "private/whatsapp"
    if wa_dir.exists():
        wa_docs = load_whatsapp_dev_docs(wa_dir)
        wa_windows, wa_counts, _ = build_windows(tokenizer, wa_docs, int(cfg["context"]))
        wa_eval = evaluate_windows(best_weights, wa_windows, wa_counts, int(cfg["layers"]), int(cfg["heads"]))
        priv_out = ROOT / f"private/reports/{run_name}_whatsapp_dev_bpb.json"
        priv_out.parent.mkdir(parents=True, exist_ok=True)
        priv_out.write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "evaluated_at": datetime.now().isoformat(timespec="seconds"),
                    "checkpoint": str(eval_ckpt.relative_to(ROOT)),
                    "step": selected_state["step"],
                    "whatsapp_dev": wa_eval,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[PRIVATE EVAL] Aggregate results saved to {priv_out.relative_to(ROOT)}", flush=True)

    report["invocation_seconds"] = time.monotonic() - started
    save_report()


if __name__ == "__main__":
    main()
