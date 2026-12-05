#!/usr/bin/env python3
"""Resumable PyTorch CUDA (and MPS/CPU) trainer for the ModernDecoder WSD pretraining run.

Features:
- BF16 autocast + FP32 master weights + fused AdamW (`betas=(0.9, 0.95)`, `wd=0.1` on 2D weights).
- Optional `torch.compile` on CUDA and per-block activation checkpointing (`--grad-checkpoint`).
- Two-stage WSD (Warmup–Stable–Decay) schedule with automatic `pre_cooldown` checkpointing
  so Stage 1 can be extended cleanly before triggering cooldown.
- Exact resumable `StageCurriculumStreamer` supporting per-stage source ratios and strict
  `max_passes` caps (e.g., <= 2.0 passes on OASST1/OASST2, overflowing to FineWeb2-HQ).
- Mandatory 10-minute `--benchmark-seconds` cost-guard mode measuring sustained tokens/s,
  peak VRAM, checkpoint reload time, and pass/fail against `--training-budget-usd`.
- Apples-to-apples held-out public evaluation in bits per UTF-8 byte at both historical
  `ctx=256` and native `ctx=1024`, plus greedy & nucleus-sampled Spanish completions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_fineweb2_shards import load_fixed_local_split  # noqa: E402
from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig  # noqa: E402
from reply_transformer.streaming import ShardStreamer  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402


def build_windows(tokenizer: ByteBPE, docs: list[dict], context: int) -> tuple[np.ndarray, dict, list[dict]]:
    """Pack documents into `(context + 1)` evaluation windows with exact byte/token counts."""
    rows, counts, per_doc = [], Counter(), []
    for doc in docs:
        text = doc["text"]
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, f"Round-trip failed: {doc['id']}"
        n_bytes = len(text.encode("utf-8"))
        counts.update(documents=1, bytes=n_bytes, text_tokens=len(ids), eos=1)
        per_doc.append(dict(id=doc["id"], bytes=n_bytes, text_tokens=len(ids), first_window=len(rows)))
        seq = [BOS] + ids + [EOS]
        for i in range(0, len(seq) - 1, context):
            row = seq[i : i + context + 1]
            rows.append(row + [-1] * (context + 1 - len(row)))
    data = np.asarray(rows, dtype=np.int32)
    counts["windows"] = len(data)
    assert int((data[:, 1:] >= 0).sum()) == counts["text_tokens"] + counts["eos"]
    assert int((data[:, 1:] == EOS).sum()) == counts["eos"]
    return data, dict(counts), per_doc


class VectorizedShardStreamer(ShardStreamer):
    """Exact drop-in ShardStreamer using vectorized NumPy gather for high CUDA throughput."""

    def __init__(self, manifest_path: Path, context: int, seed: int = 42) -> None:
        super().__init__(manifest_path, context=context, batch_size=1, seed=seed)
        self._offsets = np.arange(self.context + 1, dtype=np.int64)[None, :]

    def take_rows(self, count: int) -> np.ndarray:
        """Return an `int32` array of shape `(count, context + 1)`."""
        rows = np.empty((count, self.context + 1), dtype=np.int32)
        filled = 0
        while filled < count:
            if self.block_pos >= len(self.block_order):
                self.shard_pos += 1
                if self.shard_pos >= len(self.shard_order):
                    self._start_epoch(self.epoch + 1)
                else:
                    self._prepare_shard()

            shard_idx = self.shard_order[self.shard_pos]
            arr = self._open_shard(shard_idx)
            take = min(count - filled, len(self.block_order) - self.block_pos)
            starts = self.block_order[self.block_pos : self.block_pos + take] * self.context
            rows[filled : filled + take] = arr[starts[:, None] + self._offsets]
            self.block_pos += take
            filled += take
        return rows


class StageCurriculumStreamer:
    """Two-stage deterministic source mixer with per-source pass caps and exact checkpointing."""

    def __init__(self, sources: list[dict[str, Any]], context: int, seed: int = 42, data_root: Path = ROOT) -> None:
        self.context = int(context)
        self.names: list[str] = []
        self.streamers: dict[str, VectorizedShardStreamer] = {}
        self.stage1_weights: dict[str, float] = {}
        self.stage2_weights: dict[str, float] = {}
        self.max_passes: dict[str, float | None] = {}
        self.fallback: dict[str, str | None] = {}
        self.tokens_drawn: dict[str, int] = {}

        for idx, src in enumerate(sources):
            name = str(src["name"])
            if name in self.streamers:
                raise ValueError(f"Duplicate source name: {name}")
            manifest_path = Path(src["manifest"])
            if not manifest_path.is_absolute():
                manifest_path = data_root / manifest_path
            self.names.append(name)
            self.streamers[name] = VectorizedShardStreamer(manifest_path, context=self.context, seed=seed + idx * 1000)
            self.stage1_weights[name] = float(src["stage1_weight"])
            self.stage2_weights[name] = float(src["stage2_weight"])
            self.max_passes[name] = float(src["max_passes"]) if src.get("max_passes") is not None else None
            self.fallback[name] = src.get("fallback_source")
            self.tokens_drawn[name] = 0

        for name, fb in self.fallback.items():
            if fb is not None and fb not in self.streamers:
                raise ValueError(f"Source {name} fallback {fb} is not a configured source")

        self.mix_rng = np.random.default_rng(seed + 99991)
        self.total_unique_tokens = sum(s.total_tokens for s in self.streamers.values())

    def _effective_probs(self, stage: int) -> np.ndarray:
        raw = self.stage1_weights if stage == 1 else self.stage2_weights
        weights = dict(raw)
        for name in self.names:
            cap = self.max_passes[name]
            if cap is not None:
                limit_tokens = cap * self.streamers[name].total_tokens
                if self.tokens_drawn[name] >= limit_tokens:
                    excess = weights[name]
                    weights[name] = 0.0
                    fb = self.fallback[name]
                    if fb is not None:
                        weights[fb] += excess
        vec = np.array([max(0.0, weights[n]) for n in self.names], dtype=np.float64)
        total = vec.sum()
        if total <= 0:
            raise RuntimeError("All curriculum source weights dropped to zero")
        return vec / total

    def next_batch(self, batch_size: int, stage: int) -> np.ndarray:
        probs = self._effective_probs(stage)
        chosen = self.mix_rng.choice(len(self.names), size=batch_size, p=probs)
        counts = np.bincount(chosen, minlength=len(self.names))
        parts: list[np.ndarray] = []
        for idx, name in enumerate(self.names):
            k = int(counts[idx])
            if k <= 0:
                continue
            cap = self.max_passes[name]
            if cap is not None:
                limit_tokens = int(cap * self.streamers[name].total_tokens)
                remaining_rows = max(0, (limit_tokens - self.tokens_drawn[name]) // self.context)
                if k > remaining_rows:
                    overflow = k - remaining_rows
                    k = remaining_rows
                    fb = self.fallback[name]
                    if fb is not None and overflow > 0:
                        fb_rows = self.streamers[fb].take_rows(overflow)
                        self.tokens_drawn[fb] += overflow * self.context
                        parts.append(fb_rows)
            if k > 0:
                rows = self.streamers[name].take_rows(k)
                self.tokens_drawn[name] += k * self.context
                parts.append(rows)
        batch = np.concatenate(parts, axis=0)
        self.mix_rng.shuffle(batch, axis=0)
        return batch

    def summary(self) -> dict[str, Any]:
        return {
            name: {
                "unique_tokens": self.streamers[name].total_tokens,
                "tokens_drawn": self.tokens_drawn[name],
                "passes": round(self.tokens_drawn[name] / max(1, self.streamers[name].total_tokens), 4),
                "max_passes": self.max_passes[name],
            }
            for name in self.names
        }

    def state_dict(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta = {
            "names": list(self.names),
            "tokens_drawn": dict(self.tokens_drawn),
            "mix_rng_state": self.mix_rng.bit_generator.state,
            "sources": {name: self.streamers[name].state_dict() for name in self.names},
        }
        orders = {name: self.streamers[name].block_order for name in self.names}
        return meta, orders

    def load_state_dict(self, meta: dict[str, Any], orders: dict[str, np.ndarray]) -> None:
        if list(meta["names"]) != self.names:
            raise ValueError("Checkpoint curriculum sources do not match config")
        self.tokens_drawn = {k: int(v) for k, v in meta["tokens_drawn"].items()}
        self.mix_rng.bit_generator.state = meta["mix_rng_state"]
        for name in self.names:
            self.streamers[name].load_state_dict(meta["sources"][name], orders[name])


def wsd_lr(
    step: int,
    tokens_seen: int,
    warmup_steps: int,
    stage1_tokens: int,
    target_tokens: int,
    peak_lr: float,
    min_lr: float,
) -> tuple[float, int]:
    """Warmup–Stable–Decay schedule returning `(lr, stage)` where stage is 1 or 2."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps), 1
    if tokens_seen < stage1_tokens or target_tokens <= stage1_tokens:
        return peak_lr, 1
    decay_span = max(1, target_tokens - stage1_tokens)
    progress = min(1.0, max(0.0, float(tokens_seen - stage1_tokens) / float(decay_span)))
    lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return lr, 2


def unwrap_model(model: torch.nn.Module) -> ModernDecoder:
    return getattr(model, "_orig_mod", model)


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def publish_checkpoint(
    ckpt_link: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    trainer_state: dict[str, Any],
    block_orders: dict[str, np.ndarray],
    keep_previous: bool = False,
) -> float:
    """Atomically write a full checkpoint generation and flip the directory symlink."""
    t0 = time.perf_counter()
    ckpt_link.parent.mkdir(parents=True, exist_ok=True)
    previous = ckpt_link.resolve() if ckpt_link.is_symlink() else None
    generation = Path(tempfile.mkdtemp(prefix=f".{ckpt_link.name}-", dir=ckpt_link.parent))
    pointer = generation.with_name(generation.name + ".link")
    raw_model = unwrap_model(model)
    try:
        model_cpu = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
        torch.save(
            {"model_config": raw_model.cfg.to_dict(), "model_state": model_cpu},
            generation / "model.pt",
        )
        torch.save(optimizer.state_dict(), generation / "optimizer.pt")
        np.savez(generation / "block_orders.npz", **block_orders)
        save_json_atomic(generation / "trainer_state.json", trainer_state)
        pointer.symlink_to(generation.name, target_is_directory=True)
        os.replace(pointer, ckpt_link)
    except BaseException:
        pointer.unlink(missing_ok=True)
        if not ckpt_link.exists() or ckpt_link.resolve() != generation.resolve():
            shutil.rmtree(generation, ignore_errors=True)
        raise

    if (
        not keep_previous
        and previous is not None
        and previous.parent == ckpt_link.parent.resolve()
        and previous.name.startswith(f".{ckpt_link.name}-")
        and previous != generation.resolve()
    ):
        shutil.rmtree(previous, ignore_errors=True)
    return time.perf_counter() - t0


def load_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    resolved = ckpt_dir.resolve(strict=True)
    model_blob = torch.load(resolved / "model.pt", map_location="cpu", weights_only=True)
    unwrap_model(model).load_state_dict(model_blob["model_state"])
    if optimizer is not None:
        opt_state = torch.load(resolved / "optimizer.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(opt_state)
    trainer_state = json.loads((resolved / "trainer_state.json").read_text(encoding="utf-8"))
    with np.load(resolved / "block_orders.npz") as npz:
        orders = {k: npz[k] for k in npz.files}
    return trainer_state, orders


@torch.no_grad()
def evaluate_windows_torch(
    model: torch.nn.Module,
    windows: np.ndarray,
    counts: dict[str, int],
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    raw_model = unwrap_model(model)
    was_training = raw_model.training
    raw_model.eval()
    text_nll = 0.0
    eos_nll = 0.0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        x = torch.from_numpy(np.maximum(chunk[:, :-1], 0)).to(device=device, dtype=torch.long)
        t_raw = torch.from_numpy(chunk[:, 1:]).to(device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = raw_model(x)
        ce = F.cross_entropy(
            logits.float().reshape(-1, raw_model.cfg.vocab_size),
            torch.clamp(t_raw, min=0).reshape(-1),
            reduction="none",
        ).reshape_as(t_raw)
        text_nll += float((ce * (t_raw >= 2)).sum().item())
        eos_nll += float((ce * (t_raw == EOS)).sum().item())
    if was_training:
        raw_model.train()
    denom = counts["bytes"] * math.log(2.0)
    return {
        "dev_text_nll_nats": text_nll,
        "dev_eos_nll_nats": eos_nll,
        "dev_bits_per_utf8_byte": text_nll / denom,
        "dev_bits_per_utf8_byte_including_eos": (text_nll + eos_nll) / denom,
        "dev_nats_per_text_token": text_nll / max(1, counts["text_tokens"]),
    }


@torch.no_grad()
def generate_completion_torch(
    model: torch.nn.Module,
    tokenizer: ByteBPE,
    prompt: str,
    max_tokens: int,
    device: torch.device,
    use_bf16: bool,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    raw_model = unwrap_model(model)
    was_training = raw_model.training
    raw_model.eval()
    ids = [BOS] + tokenizer.encode(prompt)
    gen: list[int] = []
    stop = "token_limit"
    for _ in range(max_tokens):
        x = torch.tensor([ids[-raw_model.cfg.context :]], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            scores = raw_model(x)[0, -1].float().cpu().numpy().astype(np.float64)
        cand = scores[1:]  # exclude BOS (0)
        if temperature <= 0.0:
            tok = 1 + int(np.argmax(cand))
        else:
            scaled = cand / float(temperature)
            scaled -= np.max(scaled)
            probs = np.exp(scaled)
            probs /= probs.sum()
            if 0.0 < top_p < 1.0:
                order = np.argsort(probs)[::-1]
                cum = np.cumsum(probs[order])
                cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
                keep = order[: max(1, cutoff)]
                keep_probs = probs[keep]
                keep_probs /= keep_probs.sum()
                draw_rng = rng if rng is not None else np.random.default_rng()
                tok = 1 + int(draw_rng.choice(keep, p=keep_probs))
            else:
                draw_rng = rng if rng is not None else np.random.default_rng()
                tok = 1 + int(draw_rng.choice(len(probs), p=probs))
        if tok == EOS:
            stop = "EOS"
            break
        gen.append(tok)
        ids.append(tok)
    if was_training:
        raw_model.train()
    return {"continuation": tokenizer.decode(gen), "tokens": len(gen), "stop": stop}


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def device_memory_mib(device: torch.device) -> tuple[float, float]:
    if device.type == "cuda":
        return (
            torch.cuda.max_memory_allocated(device) / (1024**2),
            torch.cuda.max_memory_reserved(device) / (1024**2),
        )
    if device.type == "mps":
        return (
            torch.mps.current_allocated_memory() / (1024**2),
            torch.mps.driver_allocated_memory() / (1024**2),
        )
    return 0.0, 0.0


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/runpod_176m_4b.json")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Base directory for relative shard manifests (e.g., pod-local scratch disk)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs", help="Directory for models/ and reports/ (e.g., persistent network volume)")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--init-from", type=Path, default=None, help="Initialize model weights from a saved checkpoint (mutually exclusive with --resume)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-milestones", action="store_true", help="Also save checkpoints/milestone_<M>m at each eval milestone")
    parser.add_argument("--target-tokens", type=int, default=None, help="Override target_tokens (supports WSD plateau extension on --resume)")
    parser.add_argument("--stage1-tokens", type=int, default=None, help="Override stage1_tokens (for extending WSD stable plateau)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=172800.0, help="Hard wall-time limit checked between updates")
    parser.add_argument("--device", type=str, choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable per-block activation checkpointing")
    parser.add_argument("--skip-eval", action="store_true", help="Skip public dev eval (useful for pure throughput checks)")
    parser.add_argument("--benchmark-seconds", type=float, default=None, help="Run mandatory cost-guard benchmark for N seconds after warmup, then exit")
    parser.add_argument("--benchmark-warmup-steps", type=int, default=10)
    parser.add_argument("--gpu-hourly-usd", type=float, default=1.40, help="Live pod quote ($/hr) used for cost-guard calculation")
    parser.add_argument("--training-budget-usd", type=float, default=48.0, help="Hard training USD ceiling for cost-guard check")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    ecfg = cfg["eval"]
    bcfg = cfg.get("budget_guard", {})

    if args.target_tokens is not None:
        tcfg["target_tokens"] = int(args.target_tokens)
    if args.stage1_tokens is not None:
        tcfg["stage1_tokens"] = int(args.stage1_tokens)

    run_name = args.run_name or cfg["run_name"]
    model_dir = args.output_root / "models" / run_name
    report_dir = args.output_root / "reports" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    lock = (model_dir / ".runner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"Another process holds lock for run {run_name}")

    if args.init_from is not None and args.resume:
        parser.error("--init-from and --resume are mutually exclusive")

    resume_path = model_dir / "checkpoints/latest"
    report_path = report_dir / "results.json"
    if args.resume and not (resume_path / "trainer_state.json").is_file():
        parser.error(f"Resume requested but {resume_path}/trainer_state.json is missing")
    if not args.resume and args.benchmark_seconds is None and (report_path.exists() or (model_dir / "checkpoints").exists()):
        parser.error("Existing run found: pass --resume or pick a fresh --run-name")

    # Select device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_bf16 = device.type in ("cuda", "mps")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = device.type

    # Config fingerprint (excludes target_tokens/stage1_tokens so WSD plateau extension can --resume!)
    fp_hash = hashlib.sha256()
    fp_hash.update(json.dumps({"model": cfg["model"], "tokenizer_path": cfg["tokenizer_path"]}, sort_keys=True).encode())
    fp_hash.update((ROOT / cfg["tokenizer_path"]).read_bytes())
    for src in cfg["sources"]:
        mp = Path(src["manifest"])
        if not mp.is_absolute():
            mp = args.data_root / mp
        fp_hash.update(mp.read_bytes())
    config_sha = fp_hash.hexdigest()

    tokenizer = ByteBPE.load(ROOT / cfg["tokenizer_path"])
    mcfg = ModernDecoderConfig.from_dict(cfg["model"])
    if tokenizer.tokenizer.get_vocab_size() + 2 != mcfg.vocab_size:
        parser.error("Tokenizer vocab + 2 (BOS/EOS) must equal model.vocab_size")

    seed = int(tcfg["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    init_from_path_str: str | None = None
    init_from_sha256: str | None = None
    raw_model = ModernDecoder(mcfg).to(device)
    if args.init_from is not None and not args.resume:
        init_path = args.init_from.resolve(strict=True)
        init_sha = hashlib.sha256(init_path.read_bytes()).hexdigest()
        init_blob = torch.load(init_path, map_location="cpu", weights_only=True)
        if init_blob.get("model_config") != mcfg.to_dict():
            parser.error(f"Checkpoint model_config mismatch in {init_path}")
        raw_model.load_state_dict(init_blob["model_state"])
        del init_blob
        raw_model = raw_model.to(device)
        init_from_path_str = str(init_path)
        init_from_sha256 = init_sha
        print(f"[init] Loaded weights from {init_path} ({init_sha[:12]})", flush=True)
    raw_model.gradient_checkpointing = bool(args.grad_checkpoint)
    model: torch.nn.Module = raw_model
    compiled = False
    if device.type == "cuda" and not args.no_compile:
        model = torch.compile(raw_model)
        compiled = True

    optimizer = torch.optim.AdamW(
        raw_model.param_groups(weight_decay=float(tcfg["weight_decay"])),
        lr=float(tcfg["peak_lr"]),
        betas=tuple(float(x) for x in tcfg["betas"]),
        eps=float(tcfg["eps"]),
        fused=(device.type == "cuda"),
    )

    streamer = StageCurriculumStreamer(cfg["sources"], context=mcfg.context, seed=seed, data_root=args.data_root)

    # Load public dev sets (ctx=256 historical + ctx=1024 native) unless --skip-eval
    dev_sets: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    if not args.skip_eval:
        web_path = ROOT / cfg["local_web_corpus"]
        oasst_path = ROOT / cfg["oasst1_dev_corpus"]
        if web_path.is_file() and oasst_path.is_file():
            _, web_dev_docs = load_fixed_local_split(web_path)
            oasst_dev_docs = [
                json.loads(line) for line in oasst_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            w256, c256, _ = build_windows(tokenizer, web_dev_docs, 256)
            o256, oc256, _ = build_windows(tokenizer, oasst_dev_docs, 256)
            dev_sets["web_256"] = (w256, c256)
            dev_sets["oasst_256"] = (o256, oc256)
            if mcfg.context != 256:
                wnat, cnat, _ = build_windows(tokenizer, web_dev_docs, mcfg.context)
                onat, ocnat, _ = build_windows(tokenizer, oasst_dev_docs, mcfg.context)
                dev_sets[f"web_{mcfg.context}"] = (wnat, cnat)
                dev_sets[f"oasst_{mcfg.context}"] = (onat, ocnat)
        for extra_name, rel_path in cfg.get("extra_dev_corpora", {}).items():
            extra_p = ROOT / rel_path
            if extra_p.is_file():
                edocs = [json.loads(line) for line in extra_p.read_text(encoding="utf-8").splitlines() if line.strip()]
                ewin, ecnt, _ = build_windows(tokenizer, edocs, mcfg.context)
                dev_sets[f"{extra_name}_{mcfg.context}"] = (ewin, ecnt)

    micro_bs = int(tcfg["micro_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    tokens_per_update = micro_bs * mcfg.context * grad_accum
    target_tokens = int(tcfg["target_tokens"])
    stage1_tokens = int(tcfg["stage1_tokens"])
    warmup_steps = int(tcfg["warmup_steps"])
    peak_lr = float(tcfg["peak_lr"])
    min_lr = float(tcfg["min_lr"])
    grad_clip = float(tcfg["grad_clip_norm"])
    ckpt_every_tokens = int(tcfg["checkpoint_every_tokens"])
    eval_milestones = sorted(int(x) for x in tcfg.get("eval_milestones_tokens", []))

    step = 0
    tokens_seen = 0
    train_seconds = 0.0
    best_sel_bpb: float | None = None
    pre_cooldown_saved = False
    completed_milestones: list[int] = []
    next_ckpt_tokens = ckpt_every_tokens
    curve: list[dict[str, Any]] = []

    if args.resume:
        tstate, orders = load_checkpoint(resume_path, model, optimizer, device)
        if tstate.get("config_sha256") != config_sha:
            parser.error("Resume checkpoint model/tokenizer/source fingerprint differs from current config")
        streamer.load_state_dict(tstate["curriculum_state"], orders)
        step = int(tstate["step"])
        tokens_seen = int(tstate["tokens_seen"])
        train_seconds = float(tstate["train_seconds"])
        best_sel_bpb = tstate.get("best_sel_bpb")
        init_from_path_str = tstate.get("init_from")
        init_from_sha256 = tstate.get("init_from_sha256")
        pre_cooldown_saved = bool(tstate.get("pre_cooldown_saved", False))
        completed_milestones = list(tstate.get("completed_milestones", []))
        next_ckpt_tokens = int(tstate.get("next_ckpt_tokens", ((tokens_seen // ckpt_every_tokens) + 1) * ckpt_every_tokens))
        curve = list(tstate.get("curve", []))
        torch.manual_seed(seed + step)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + step)
        print(f"[resume] Loaded step={step:,} tokens={tokens_seen:,}/{target_tokens:,}", flush=True)

    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if args.resume and report_path.is_file()
        else {
            "run_name": run_name,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "device": str(device),
            "gpu_name": gpu_name,
            "compiled": compiled,
            "bf16": use_bf16,
            "parameters": raw_model.num_parameters(),
            "init_from": init_from_path_str,
            "init_from_sha256": init_from_sha256,
            "config": cfg,
        }
    )

    def build_trainer_state() -> dict[str, Any]:
        cmeta, _ = streamer.state_dict()
        return {
            "config_sha256": config_sha,
            "init_from": init_from_path_str,
            "init_from_sha256": init_from_sha256,
            "step": step,
            "tokens_seen": tokens_seen,
            "train_seconds": train_seconds,
            "best_sel_bpb": best_sel_bpb,
            "pre_cooldown_saved": pre_cooldown_saved,
            "completed_milestones": completed_milestones,
            "next_ckpt_tokens": next_ckpt_tokens,
            "curriculum_state": cmeta,
            "curriculum_summary": streamer.summary(),
            "curve": curve,
        }

    def save_ckpt(name: str, keep_previous: bool = False) -> float:
        cmeta, orders = streamer.state_dict()
        state = build_trainer_state()
        state["curriculum_state"] = cmeta
        return publish_checkpoint(model_dir / "checkpoints" / name, model, optimizer, state, orders, keep_previous=keep_previous)

    def run_public_eval(cur_lr: float, last_loss: float | None, last_gnorm: float | None) -> dict[str, Any] | None:
        nonlocal best_sel_bpb
        if not dev_sets:
            return None
        t_eval = time.perf_counter()
        eb = int(ecfg.get("eval_batch_size", 16))
        metrics: dict[str, Any] = {}
        for key, (win, cnt) in dev_sets.items():
            metrics[key] = evaluate_windows_torch(model, win, cnt, eb, device, use_bf16)

        web_bpb = metrics["web_256"]["dev_bits_per_utf8_byte"]
        chat_bpb = metrics["oasst_256"]["dev_bits_per_utf8_byte"]
        sel_bpb = 0.5 * (web_bpb + chat_bpb)

        greedy_samples = {}
        sampled_samples = {}
        for p_idx, prompt in enumerate(ecfg["prompts"]):
            greedy_samples[prompt] = generate_completion_torch(
                model, tokenizer, prompt, int(ecfg["sample_tokens"]), device, use_bf16, temperature=0.0
            )
            srng = np.random.default_rng(seed * 10000 + step * 100 + p_idx)
            sampled_samples[prompt] = generate_completion_torch(
                model,
                tokenizer,
                prompt,
                int(ecfg["sample_tokens"]),
                device,
                use_bf16,
                temperature=float(ecfg["sample_temperature"]),
                top_p=float(ecfg["sample_top_p"]),
                rng=srng,
            )

        entry: dict[str, Any] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "lr": cur_lr,
            "last_train_loss": last_loss,
            "last_grad_norm": last_gnorm,
            "web_256_bpb": web_bpb,
            "oasst_256_bpb": chat_bpb,
            "selection_256_bpb": sel_bpb,
            "metrics": metrics,
            "train_seconds": train_seconds,
            "evaluation_seconds": time.perf_counter() - t_eval,
            "curriculum": streamer.summary(),
            "greedy": greedy_samples,
            "sampled": sampled_samples,
        }
        if f"web_{mcfg.context}" in metrics:
            entry[f"web_{mcfg.context}_bpb"] = metrics[f"web_{mcfg.context}"]["dev_bits_per_utf8_byte"]
            entry[f"oasst_{mcfg.context}_bpb"] = metrics[f"oasst_{mcfg.context}"]["dev_bits_per_utf8_byte"]
        for dname in cfg.get("extra_dev_corpora", {}):
            ek = f"{dname}_{mcfg.context}"
            if ek in metrics:
                entry[f"{ek}_bpb"] = metrics[ek]["dev_bits_per_utf8_byte"]

        conv_key = f"chatsubs_dev_{mcfg.context}"
        if conv_key in metrics and f"web_{mcfg.context}" in metrics and f"oasst_{mcfg.context}" in metrics:
            conv_sel = (
                0.50 * metrics[conv_key]["dev_bits_per_utf8_byte"]
                + 0.25 * metrics[f"oasst_{mcfg.context}"]["dev_bits_per_utf8_byte"]
                + 0.25 * metrics[f"web_{mcfg.context}"]["dev_bits_per_utf8_byte"]
            )
            entry["selection_conv_1024_bpb"] = conv_sel
            sel_for_best = conv_sel
        else:
            sel_for_best = sel_bpb

        curve.append(entry)
        if best_sel_bpb is None or sel_for_best < best_sel_bpb:
            best_sel_bpb = sel_for_best
            save_ckpt("best")
        report["run"] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "train_seconds": train_seconds,
            "best_sel_256_bpb": best_sel_bpb,
            "curriculum": streamer.summary(),
            "curve": curve,
        }
        save_json_atomic(report_path, report)
        extra_msg = f" conv_sel={entry['selection_conv_1024_bpb']:.4f} chatsubs={entry[f'{conv_key}_bpb']:.4f}" if "selection_conv_1024_bpb" in entry else ""
        print(
            f"[eval step={step:,} tok={tokens_seen/1e6:.2f}M] web256={web_bpb:.4f} oasst256={chat_bpb:.4f} "
            f"sel256={sel_bpb:.4f}{extra_msg} eval_s={entry['evaluation_seconds']:.1f}",
            flush=True,
        )
        return entry

    def one_update(lr: float, stage: int) -> tuple[float, float, int]:
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train()
        loss_accum = 0.0
        update_tokens = 0
        remaining_budget = target_tokens - tokens_seen

        for _ in range(grad_accum):
            batch_np = streamer.next_batch(micro_bs, stage)
            x_np = batch_np[:, :-1]
            y_np = batch_np[:, 1:].copy()

            # Mask excess targets on the very final update if hitting exact target_tokens
            mb_tokens = y_np.size
            if remaining_budget < mb_tokens:
                flat = y_np.reshape(-1)
                if remaining_budget <= 0:
                    flat[:] = -100
                else:
                    flat[remaining_budget:] = -100
                valid_mb = max(0, remaining_budget)
            else:
                valid_mb = mb_tokens
            remaining_budget -= valid_mb
            update_tokens += valid_mb

            if valid_mb == 0:
                continue

            x = torch.from_numpy(x_np)
            y = torch.from_numpy(y_np)
            if device.type == "cuda":
                x = x.pin_memory().to(device=device, dtype=torch.long, non_blocking=True)
                y = y.pin_memory().to(device=device, dtype=torch.long, non_blocking=True)
            else:
                x = x.to(device=device, dtype=torch.long)
                y = y.to(device=device, dtype=torch.long)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y)
            scaled = loss / float(grad_accum)
            scaled.backward()
            loss_accum += float(loss.detach().item()) / float(grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip).item())
        optimizer.step()
        sync_device(device)
        return loss_accum, gnorm, update_tokens

    print(
        f"RunPod trainer ready: {run_name} | {raw_model.num_parameters():,} params | "
        f"{mcfg.layers}L·d{mcfg.width}·{mcfg.heads}H·ff{mcfg.ff_width}·ctx{mcfg.context} | "
        f"device={device} ({gpu_name}) compiled={compiled} bf16={use_bf16} | "
        f"micro={micro_bs}x{grad_accum} ({tokens_per_update:,} tok/update) | target={target_tokens:,}",
        flush=True,
    )

    # Mandatory cost-guard benchmark mode
    if args.benchmark_seconds is not None:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        print(f"[benchmark] Warmup {args.benchmark_warmup_steps} updates ...", flush=True)
        for _ in range(args.benchmark_warmup_steps):
            lr, stg = wsd_lr(step, tokens_seen, warmup_steps, stage1_tokens, target_tokens, peak_lr, min_lr)
            loss_v, gnorm_v, utok = one_update(lr, stg)
            step += 1
            tokens_seen += utok
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        bench_start = time.perf_counter()
        bench_tokens = 0
        bench_updates = 0
        while time.perf_counter() - bench_start < args.benchmark_seconds:
            lr, stg = wsd_lr(step, tokens_seen, warmup_steps, stage1_tokens, target_tokens, peak_lr, min_lr)
            loss_v, gnorm_v, utok = one_update(lr, stg)
            step += 1
            tokens_seen += utok
            bench_tokens += utok
            bench_updates += 1
        bench_elapsed = max(1e-6, time.perf_counter() - bench_start)
        tok_s = bench_tokens / bench_elapsed
        alloc_mib, res_mib = device_memory_mib(device)

        # Time 1 checkpoint save + reload round trip
        ckpt_save_s = save_ckpt("bench_tmp")
        t_reload = time.perf_counter()
        load_checkpoint(model_dir / "checkpoints/bench_tmp", model, optimizer, device)
        ckpt_reload_s = time.perf_counter() - t_reload
        shutil.rmtree(model_dir / "checkpoints", ignore_errors=True)

        buf_frac = float(bcfg.get("safety_buffer_fraction", 0.2))
        est_hours = (target_tokens / max(1.0, tok_s)) / 3600.0
        est_hours_buffered = est_hours * (1.0 + buf_frac)
        est_usd = est_hours * args.gpu_hourly_usd
        est_usd_buffered = est_hours_buffered * args.gpu_hourly_usd
        usd_per_b = (1e9 / max(1.0, tok_s)) / 3600.0 * args.gpu_hourly_usd
        min_tok_s = target_tokens * (1.0 + buf_frac) / (args.training_budget_usd / args.gpu_hourly_usd * 3600.0)
        passed = est_usd_buffered <= args.training_budget_usd

        bench_report = {
            "run_name": run_name,
            "gpu_name": gpu_name,
            "device": str(device),
            "compiled": compiled,
            "warmup_steps": args.benchmark_warmup_steps,
            "timed_updates": bench_updates,
            "timed_tokens": bench_tokens,
            "timed_seconds": round(bench_elapsed, 3),
            "tokens_per_sec": round(tok_s, 1),
            "peak_mem_allocated_mib": round(alloc_mib, 1),
            "peak_mem_reserved_mib": round(res_mib, 1),
            "ckpt_save_seconds": round(ckpt_save_s, 2),
            "ckpt_reload_seconds": round(ckpt_reload_s, 2),
            "gpu_hourly_usd": args.gpu_hourly_usd,
            "training_budget_usd": args.training_budget_usd,
            "safety_buffer_fraction": buf_frac,
            "usd_per_billion_tokens": round(usd_per_b, 3),
            "projected_hours": round(est_hours, 2),
            "projected_hours_buffered": round(est_hours_buffered, 2),
            "projected_usd": round(est_usd, 2),
            "projected_usd_buffered": round(est_usd_buffered, 2),
            "min_required_tokens_per_sec": round(min_tok_s, 1),
            "cost_guard_pass": passed,
        }
        save_json_atomic(report_dir / "benchmark.json", bench_report)
        print(
            f"[BENCHMARK {'PASS' if passed else 'FAIL'}] {tok_s:,.1f} tok/s (need >= {min_tok_s:,.1f}) | "
            f"${usd_per_b:.2f}/B | est {est_hours:.2f}h (${est_usd:.2f}) / buffered {est_hours_buffered:.2f}h "
            f"(${est_usd_buffered:.2f} vs ${args.training_budget_usd:.2f}) | "
            f"VRAM alloc={alloc_mib:.0f} MiB res={res_mib:.0f} MiB | ckpt save={ckpt_save_s:.2f}s reload={ckpt_reload_s:.2f}s",
            flush=True,
        )
        return

    # Step-0 baseline anchor when continuing from an existing checkpoint
    if args.init_from is not None and not args.resume and not args.skip_eval and dev_sets:
        run_public_eval(0.0, None, None)

    # Full training loop
    deadline = started + args.max_seconds
    last_loss: float | None = None
    last_gnorm: float | None = None
    log_t = time.monotonic()
    log_tok = tokens_seen
    log_step = step

    while tokens_seen < target_tokens and time.monotonic() < deadline:
        if args.max_steps is not None and step >= args.max_steps:
            break

        lr, stage = wsd_lr(step, tokens_seen, warmup_steps, stage1_tokens, target_tokens, peak_lr, min_lr)

        # Save dedicated pre-cooldown snapshot right before Stage 2 begins
        if stage == 2 and not pre_cooldown_saved and step > 0:
            s_sec = save_ckpt("pre_cooldown", keep_previous=True)
            pre_cooldown_saved = True
            print(f"[pre_cooldown] Saved at step={step:,} tok={tokens_seen:,} ({s_sec:.2f}s)", flush=True)

        t0 = time.perf_counter()
        last_loss, last_gnorm, utok = one_update(lr, stage)
        train_seconds += time.perf_counter() - t0
        step += 1
        tokens_seen += utok

        now = time.monotonic()
        if step == 1 or now - log_t >= 30.0 or tokens_seen >= target_tokens or (args.max_steps and step >= args.max_steps):
            dt = max(1e-6, now - log_t)
            tps = (tokens_seen - log_tok) / dt
            alloc_mib, res_mib = device_memory_mib(device)
            print(
                f"  step={step:,} stage={stage} tok={tokens_seen/1e6:.2f}M/{target_tokens/1e6:.1f}M "
                f"lr={lr:.6f} loss={last_loss:.4f} gnorm={last_gnorm:.3f} "
                f"tok/s={tps:,.1f} mem={alloc_mib:.0f}/{res_mib:.0f}MiB",
                flush=True,
            )
            log_t, log_tok, log_step = now, tokens_seen, step

        # Milestone evaluations (e.g., 1B, 2B, 3.6B, 4B)
        for ms in eval_milestones:
            if tokens_seen >= ms and ms not in completed_milestones:
                completed_milestones.append(ms)
                run_public_eval(lr, last_loss, last_gnorm)
                if args.save_milestones:
                    mtag = f"milestone_{ms // 1_000_000}m"
                    ms_sec = save_ckpt(mtag, keep_previous=True)
                    print(f"  [ckpt {mtag}] step={step:,} tok={tokens_seen:,} ({ms_sec:.2f}s)", flush=True)

        # Periodic resumable checkpointing (every 100M tokens)
        if ckpt_every_tokens > 0 and tokens_seen >= next_ckpt_tokens and tokens_seen < target_tokens:
            s_sec = save_ckpt("latest")
            next_ckpt_tokens = ((tokens_seen // ckpt_every_tokens) + 1) * ckpt_every_tokens
            print(f"  [ckpt latest] step={step:,} tok={tokens_seen:,} ({s_sec:.2f}s)", flush=True)

    # Final checkpoint & evaluation
    final_lr, _ = wsd_lr(max(0, step - 1), tokens_seen, warmup_steps, stage1_tokens, target_tokens, peak_lr, min_lr)
    if not curve or curve[-1]["step"] != step:
        run_public_eval(final_lr, last_loss, last_gnorm)
    s_sec = save_ckpt("latest")
    stop_reason = (
        "target_reached"
        if tokens_seen >= target_tokens
        else "wall_budget"
        if time.monotonic() >= deadline
        else "step_limit"
    )
    report["run"] = {
        "step": step,
        "tokens_seen": tokens_seen,
        "train_seconds": train_seconds,
        "elapsed_seconds": time.monotonic() - started,
        "stop_reason": stop_reason,
        "best_sel_256_bpb": best_sel_bpb,
        "pre_cooldown_saved": pre_cooldown_saved,
        "curriculum": streamer.summary(),
        "curve": curve,
    }
    save_json_atomic(report_path, report)
    print(
        f"FINISHED ({stop_reason}): step={step:,} tokens={tokens_seen:,} train_s={train_seconds:.1f}s "
        f"final_ckpt={s_sec:.2f}s | curriculum={streamer.summary()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
