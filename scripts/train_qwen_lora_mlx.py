#!/usr/bin/env python3
"""Matched-budget MLX BF16 LoRA SFT trainer for Qwen2.5-1.5B on Step 9 v3.1 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import mlx_lm
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import get_total_parameters, linear_to_lora_layers
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write JSON atomically with owner-only permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    path.chmod(0o600)


def verify_manifest(manifest_file: Path, target_paths: list[Path]) -> dict[str, Any]:
    """Strictly verify holdout isolation and exact SHA-256 of every opened data file."""
    prep = json.loads(manifest_file.read_text(encoding="utf-8"))
    if "holdout_groups_seen" not in prep or prep["holdout_groups_seen"] != 0:
        raise ValueError(f"Missing or non-zero holdout_groups_seen in {manifest_file}")
    if prep.get("holdout_example_id_overlap") not in (0, None):
        raise ValueError(f"Non-zero holdout_example_id_overlap in {manifest_file}")
    hashes = prep.get("output_sha256", {})
    for path in target_paths:
        resolved = path.resolve()
        expected = hashes.get(resolved.name)
        if not expected or not resolved.is_file():
            raise ValueError(f"Missing manifest entry or file for {resolved}")
        if resolved.parent != manifest_file.resolve().parent:
            raise ValueError(
                f"Opened file {resolved} is outside manifest directory {manifest_file.resolve().parent}"
            )
        actual = sha256_file(resolved)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {resolved}: {actual} != {expected}")
    return prep


def is_synth_row(row: dict[str, Any]) -> bool:
    status = str(row.get("status", ""))
    gid = str(row.get("group_id", ""))
    return "synth" in status or gid.startswith("synth-")


def encode_reply_example(
    tok: Any,
    row: dict[str, Any],
    eos_id: int,
    max_seq_len: int = 1024,
) -> tuple[dict[str, Any], bool]:
    """Encode prompt and reply separately so BPE never merges across `<REPLY>\\n`."""
    prompt_ids = list(tok.encode(row["prompt_1024"], add_special_tokens=False))
    reply_ids = list(tok.encode(row["reply"], add_special_tokens=False))
    if len(prompt_ids) < 1 or len(reply_ids) < 1:
        raise ValueError(f"Empty prompt or reply tokens for {row.get('example_id')}")
    utf8_bytes = len(row["reply"].encode("utf-8"))
    if "utf8_reply_bytes" in row:
        assert utf8_bytes == int(row["utf8_reply_bytes"]), "UTF-8 byte mismatch"

    truncated = False
    total_len = len(prompt_ids) + len(reply_ids) + 1
    if total_len > max_seq_len:
        keep_prompt = max_seq_len - len(reply_ids) - 1
        if keep_prompt < 1:
            raise ValueError(
                f"Reply alone exceeds max_seq_len={max_seq_len} for {row.get('example_id')}"
            )
        prompt_ids = prompt_ids[-keep_prompt:]
        truncated = True

    tokens = prompt_ids + reply_ids + [int(eos_id)]
    return {
        "tokens": tokens,
        "prompt_len": len(prompt_ids),
        "reply_len": len(reply_ids),
        "utf8_bytes": utf8_bytes,
        "is_synth": is_synth_row(row),
    }, truncated


def load_encoded_split(
    path: Path,
    tok: Any,
    eos_id: int,
    max_seq_len: int = 1024,
) -> tuple[list[dict[str, Any]], int]:
    """Load and encode a JSONL split, counting any front-truncated prompts."""
    items: list[dict[str, Any]] = []
    truncated_count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item, was_trunc = encode_reply_example(tok, row, eos_id=eos_id, max_seq_len=max_seq_len)
            items.append(item)
            if was_trunc:
                truncated_count += 1
    return items, truncated_count


def collate_batch(
    items: list[dict[str, Any]],
    pad_id: int,
    max_seq_len: int = 1024,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pad batch to a multiple of 32 (capped at max_seq_len) with explicit length vectors."""
    max_len = max(len(x["tokens"]) for x in items)
    padded = min(max_seq_len, max(32, ((max_len + 31) // 32) * 32))
    if padded < max_len:
        padded = max_len
    bsz = len(items)
    arr = np.full((bsz, padded), int(pad_id), dtype=np.int32)
    p_lens = np.zeros(bsz, dtype=np.int32)
    r_lens = np.zeros(bsz, dtype=np.int32)
    for i, item in enumerate(items):
        toks = item["tokens"]
        arr[i, : len(toks)] = toks
        p_lens[i] = item["prompt_len"]
        r_lens[i] = item["reply_len"]
    return mx.array(arr), mx.array(p_lens), mx.array(r_lens)


def masked_reply_loss_and_counts(
    model: nn.Module,
    batch: mx.array,
    prompt_lens: mx.array,
    reply_lens: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute exact FP32 reply-token NLL and single-EOS NLL with zero prompt/pad leakage."""
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")

    pos = mx.arange(1, batch.shape[1])[None, :]
    start = prompt_lens[:, None]
    end = (prompt_lens + reply_lens)[:, None]
    reply_mask = (pos >= start) & (pos < end)
    eos_mask = pos == end

    reply_nll = (ce * reply_mask).sum()
    eos_nll = (ce * eos_mask).sum()
    return reply_nll + eos_nll, reply_nll, eos_nll


def score_slice_mlx(
    model: nn.Module,
    items: list[dict[str, Any]],
    eos_id: int,
    batch_size: int = 4,
    max_seq_len: int = 1024,
) -> dict[str, Any]:
    """Compute tokenizer-agnostic UTF-8 BPB and EOS NLL over an encoded dev slice."""
    model.eval()
    ordered = sorted(items, key=lambda x: len(x["tokens"]))
    total_reply_nll = 0.0
    total_eos_nll = 0.0
    total_reply_tokens = 0
    total_utf8_bytes = 0

    for st in range(0, len(ordered), batch_size):
        chunk = ordered[st : st + batch_size]
        bx, pl, rl = collate_batch(chunk, pad_id=eos_id, max_seq_len=max_seq_len)
        _, rep_nll, eos_nll = masked_reply_loss_and_counts(model, bx, pl, rl)
        mx.eval(rep_nll, eos_nll)
        total_reply_nll += float(rep_nll.item())
        total_eos_nll += float(eos_nll.item())
        total_reply_tokens += sum(x["reply_len"] for x in chunk)
        total_utf8_bytes += sum(x["utf8_bytes"] for x in chunk)
        del bx, pl, rl, rep_nll, eos_nll
        if (st // batch_size + 1) % 32 == 0:
            mx.clear_cache()

    n_ex = len(ordered)
    denom = math.log(2.0) * total_utf8_bytes if total_utf8_bytes > 0 else 0.0
    return {
        "examples": n_ex,
        "reply_tokens": total_reply_tokens,
        "utf8_reply_bytes": total_utf8_bytes,
        "eos_count": n_ex,
        "reply_text_nll_nats": total_reply_nll,
        "reply_eos_nll_nats": total_eos_nll,
        "reply_text_bpb": total_reply_nll / denom if denom else None,
        "reply_bpb_incl_eos": (total_reply_nll + total_eos_nll) / denom if denom else None,
        "mean_eos_nll_nats": total_eos_nll / n_ex if n_ex else None,
        "nats_per_reply_token": total_reply_nll / total_reply_tokens if total_reply_tokens else None,
    }


def save_lora_checkpoint(
    out_dir: Path,
    name: str,
    model_id: str,
    model: nn.Module,
    effective_num_layers: int,
    lora_parameters: dict[str, float | int],
    state: dict[str, Any],
) -> Path:
    """Save native mlx-lm LoRA weights (`adapters.safetensors` + `adapter_config.json`) + state."""
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o700)

    cfg = {
        "model": model_id,
        "fine_tune_type": "lora",
        "num_layers": int(effective_num_layers),
        "lora_parameters": lora_parameters,
    }
    write_json(d / "adapter_config.json", cfg)

    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    adapter_file = d / "adapters.safetensors"
    mx.save_safetensors(str(adapter_file), adapter_weights)
    adapter_file.chmod(0o600)

    write_json(d / "trainer_state.json", state)
    return adapter_file


def make_lr_schedule(base_lr: float, target_step: int) -> Any:
    """Linear 5% warmup followed by cosine decay to 0.1 * base_lr."""
    warm = max(1, math.ceil(target_step * 0.05))

    def lr_at(step: int) -> float:
        if step < warm:
            return base_lr * ((step + 1) / warm)
        frac = min(1.0, (step - warm) / max(1, target_step - warm - 1))
        return base_lr * (0.1 + 0.9 * (1.0 + math.cos(math.pi * frac)) / 2.0)

    return lr_at


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--manifest-file", type=Path, default=None)
    p.add_argument("--wa-dev-dir", type=Path, required=True)
    p.add_argument("--synth-dev-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument(
        "--lora-scale",
        type=float,
        default=2.0,
        help="Direct MLX LoRA multiplier (PEFT alpha/rank; e.g. 2.0 for alpha=32, rank=16)",
    )
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--num-layers", type=int, default=16, help="Number of top transformer blocks to convert (-1 for all)")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-updates", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--max-minutes", type=float, default=90.0)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    os.umask(0o077)
    assert a.micro_batch >= 1 and a.grad_accum >= 1
    eff_batch = a.micro_batch * a.grad_accum

    train_path = a.train_file.resolve()
    if a.manifest_file is not None:
        manifest_file = a.manifest_file.resolve()
    else:
        manifest_file = train_path.parent / (
            "mix_manifest.json" if (train_path.parent / "mix_manifest.json").is_file() else "preprocess_report.json"
        )
    verify_manifest(manifest_file, [train_path])

    wa_dev_dir = a.wa_dev_dir.resolve()
    wa_dev = wa_dev_dir / "dev_common_256_1024.jsonl"
    verify_manifest(wa_dev_dir / "preprocess_report.json", [wa_dev])

    synth_dev_dir = a.synth_dev_dir.resolve()
    synth_dev = synth_dev_dir / "dev_common_256_1024.jsonl"
    verify_manifest(synth_dev_dir / "preprocess_report.json", [synth_dev])

    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)

    random.seed(a.seed)
    np.random.seed(a.seed)
    mx.random.seed(a.seed)

    model, tok = mlx_lm.load(a.model)
    eos_id = int(tok.eos_token_id)
    n_model_layers = len(model.layers)
    effective_num_layers = n_model_layers if a.num_layers < 0 else min(a.num_layers, n_model_layers)

    lora_parameters = {
        "rank": int(a.lora_rank),
        "scale": float(a.lora_scale),
        "dropout": float(a.lora_dropout),
    }
    model.freeze()
    linear_to_lora_layers(model, num_layers=effective_num_layers, config=lora_parameters)
    layer_cls = type(model.layers[0])
    orig_layer_call = layer_cls.__call__
    if a.grad_checkpoint:
        grad_checkpoint(model.layers[0])

    total_params = int(get_total_parameters(model))
    trainable_params = int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))
    print(
        f"Loaded {a.model} | layers={effective_num_layers}/{n_model_layers} | "
        f"trainable={trainable_params:,}/{total_params:,} ({100.0 * trainable_params / total_params:.3f}%)",
        flush=True,
    )

    train_data, trunc_train = load_encoded_split(train_path, tok, eos_id=eos_id, max_seq_len=a.max_seq_len)
    wa_dev_data, trunc_wa = load_encoded_split(wa_dev, tok, eos_id=eos_id, max_seq_len=a.max_seq_len)
    synth_dev_data, trunc_sy = load_encoded_split(synth_dev, tok, eos_id=eos_id, max_seq_len=a.max_seq_len)
    print(
        f"Encoded train={len(train_data)} (trunc={trunc_train}), "
        f"wa_dev={len(wa_dev_data)} (trunc={trunc_wa}), synth_dev={len(synth_dev_data)} (trunc={trunc_sy})",
        flush=True,
    )

    updates_per_epoch = math.ceil(len(train_data) / eff_batch)
    total_updates = updates_per_epoch * a.epochs
    target_step = min(total_updates, a.max_updates) if a.max_updates else total_updates
    lr_fn = make_lr_schedule(a.lr, target_step)
    opt = optim.AdamW(learning_rate=lr_fn(0), betas=[0.9, 0.95], weight_decay=a.weight_decay)

    def mb_loss_fn(m: nn.Module, bx: mx.array, pl: mx.array, rl: mx.array, denom: float):
        tot, rep, eos = masked_reply_loss_and_counts(m, bx, pl, rl)
        return tot / denom, (tot, rep, eos)

    loss_and_grad = nn.value_and_grad(model, mb_loss_fn)

    order = list(range(len(train_data)))
    random.shuffle(order)
    s: dict[str, Any] = dict(
        status="step9_v3_1_qwen_lora_mlx",
        model=a.model,
        eos_token_id=eos_id,
        total_parameters=total_params,
        trainable_parameters=trainable_params,
        trainable_pct=round(100.0 * trainable_params / total_params, 4),
        lora_num_layers=effective_num_layers,
        lora_parameters=lora_parameters,
        grad_checkpointing=a.grad_checkpoint,
        train_file=str(train_path.relative_to(ROOT)) if train_path.is_relative_to(ROOT) else str(train_path),
        train_sha256=sha256_file(train_path),
        manifest_sha256=sha256_file(manifest_file),
        truncated_examples={"train": trunc_train, "wa_dev": trunc_wa, "synth_dev": trunc_sy},
        update_step=0,
        epoch=0,
        sample_cursor=0,
        shuffled_indices=order,
        train_examples_seen=0,
        real_examples_seen=0,
        synth_examples_seen=0,
        supervised_reply_tokens=0,
        real_tokens_seen=0,
        synth_tokens_seen=0,
        supervised_eos_tokens=0,
        dev_eval_curve=[],
        best_wa_step=None,
        best_wa_bpb=None,
        best_wa_synth_bpb=None,
        best_synth_step=None,
        best_synth_bpb=None,
        best_combined_step=None,
        best_combined_bpb=None,
        epochs=a.epochs,
        max_updates=target_step,
        eval_every=a.eval_every,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        eff_batch=eff_batch,
        lr=a.lr,
        weight_decay=a.weight_decay,
        peak_metal_mib=0.0,
        peak_rss_mib=0.0,
        grad_norm_max=0.0,
        grad_norm_gt_100=0,
        wall_clock_seconds=0.0,
    )

    start = time.monotonic()

    def sample_memory() -> None:
        s["peak_metal_mib"] = max(s["peak_metal_mib"], mx.get_peak_memory() / 2**20)
        s["peak_rss_mib"] = max(s["peak_rss_mib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

    def checkpoint(name: str) -> None:
        s["wall_clock_seconds"] = time.monotonic() - start
        save_lora_checkpoint(out, name, a.model, model, effective_num_layers, lora_parameters, s)

    def evaluate() -> None:
        if a.grad_checkpoint:
            layer_cls.__call__ = orig_layer_call
        mx.clear_cache()
        try:
            m_wa = score_slice_mlx(model, wa_dev_data, eos_id=eos_id, batch_size=a.eval_batch_size, max_seq_len=a.max_seq_len)
            m_sy = score_slice_mlx(model, synth_dev_data, eos_id=eos_id, batch_size=a.eval_batch_size, max_seq_len=a.max_seq_len)
        finally:
            if a.grad_checkpoint:
                grad_checkpoint(model.layers[0])
            mx.clear_cache()
        wa_bpb = float(m_wa["reply_text_bpb"])
        sy_bpb = float(m_sy["reply_text_bpb"])
        combined = 0.5 * wa_bpb + 0.5 * sy_bpb
        entry = {
            "update_step": s["update_step"],
            "epoch": s["epoch"],
            "real_examples_seen": s["real_examples_seen"],
            "synth_examples_seen": s["synth_examples_seen"],
            "real_tokens_seen": s["real_tokens_seen"],
            "synth_tokens_seen": s["synth_tokens_seen"],
            "combined_bpb": combined,
            "whatsapp_v3_bpb": wa_bpb,
            "whatsapp_v3_eos_nats": float(m_wa["mean_eos_nll_nats"]),
            "synth_v2_bpb": sy_bpb,
            "synth_v2_eos_nats": float(m_sy["mean_eos_nll_nats"]),
        }
        s["dev_eval_curve"].append(entry)
        print("dev", json.dumps(entry), flush=True)
        if s["update_step"] > 0:
            if s["best_wa_bpb"] is None or wa_bpb < s["best_wa_bpb"]:
                s.update(best_wa_bpb=wa_bpb, best_wa_step=s["update_step"], best_wa_synth_bpb=sy_bpb)
                checkpoint("best_wa")
            if s["best_synth_bpb"] is None or sy_bpb < s["best_synth_bpb"]:
                s.update(best_synth_bpb=sy_bpb, best_synth_step=s["update_step"])
                checkpoint("best_synth")
            if s["best_combined_bpb"] is None or combined < s["best_combined_bpb"]:
                s.update(best_combined_bpb=combined, best_combined_step=s["update_step"])
                checkpoint("best_combined")
            checkpoint("latest")

    evaluate()

    while s["update_step"] < target_step and s["epoch"] < a.epochs:
        if s["update_step"] > 0 and time.monotonic() - start >= a.max_minutes * 60.0:
            print("Reached max_minutes wall-clock cap; stopping cleanly.", flush=True)
            break

        end_cursor = min(len(train_data), s["sample_cursor"] + eff_batch)
        raw_window = s["shuffled_indices"][s["sample_cursor"] : end_cursor]
        window = sorted(raw_window, key=lambda idx: len(train_data[idx]["tokens"]))
        tokens = sum(train_data[i]["reply_len"] + 1 for i in window)

        model.train()
        micro = a.micro_batch
        while True:
            try:
                nll = 0.0
                acc_grads = None
                for mb_start in range(0, len(window), micro):
                    chunk = [train_data[i] for i in window[mb_start : mb_start + micro]]
                    bx, pl, rl = collate_batch(chunk, pad_id=eos_id, max_seq_len=a.max_seq_len)
                    (_, (tot_nll, _, _)), grads = loss_and_grad(model, bx, pl, rl, float(tokens))
                    if acc_grads is None:
                        acc_grads = grads
                    else:
                        acc_grads = tree_map(lambda x, y: x + y, acc_grads, grads)
                    mx.eval(tot_nll, acc_grads)
                    val = float(tot_nll.item())
                    if not math.isfinite(val):
                        raise FloatingPointError("nonfinite loss")
                    nll += val
                    sample_memory()
                    del grads, bx, pl, rl

                clipped_grads, grad_norm_arr = optim.clip_grad_norm(acc_grads, 1.0)
                step_lr = lr_fn(s["update_step"])
                opt.learning_rate = step_lr
                opt.update(model, clipped_grads)
                mx.eval(model.parameters(), opt.state, grad_norm_arr)
                grad_norm = float(grad_norm_arr.item())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("nonfinite gradient")
                sample_memory()
                del acc_grads, clipped_grads, grad_norm_arr
                break
            except Exception as exc:
                msg = str(exc).lower()
                if ("memory" in msg or "metal" in msg or "oom" in msg) and micro > 1:
                    micro = max(1, micro // 2)
                    print(f"Memory retry with micro_batch={micro}", flush=True)
                    mx.clear_cache()
                else:
                    raise

        s["grad_norm_max"] = max(s["grad_norm_max"], grad_norm)
        if grad_norm > 100.0:
            s["grad_norm_gt_100"] += 1
        s["update_step"] += 1
        s["sample_cursor"] = end_cursor
        s["train_examples_seen"] += len(window)
        s["supervised_reply_tokens"] += tokens - len(window)
        s["supervised_eos_tokens"] += len(window)
        for idx in window:
            it = train_data[idx]
            if it["is_synth"]:
                s["synth_examples_seen"] += 1
                s["synth_tokens_seen"] += it["reply_len"]
            else:
                s["real_examples_seen"] += 1
                s["real_tokens_seen"] += it["reply_len"]

        if s["sample_cursor"] >= len(train_data):
            s["epoch"] += 1
            s["sample_cursor"] = 0
            random.shuffle(s["shuffled_indices"])

        print(
            f"update={s['update_step']}/{target_step} epoch={s['epoch']} "
            f"tokens={tokens} loss={nll/tokens:.4f} grad={grad_norm:.3f} "
            f"lr={step_lr:.2e} peak_metal_mib={s['peak_metal_mib']:.1f} "
            f"sec={time.monotonic()-start:.1f}",
            flush=True,
        )
        if s["update_step"] % 16 == 0:
            mx.clear_cache()
        if s["update_step"] % a.eval_every == 0:
            evaluate()
        elif s["update_step"] % 32 == 0:
            checkpoint("latest")

    if not s["dev_eval_curve"] or s["dev_eval_curve"][-1]["update_step"] != s["update_step"]:
        evaluate()

    # Release training model/optimizer before adapter reload check on 16 GB unified memory
    best_wa_dir = out / "best_wa"
    recorded_best_synth = s["best_wa_synth_bpb"]
    del model, opt, loss_and_grad
    layer_cls.__call__ = orig_layer_call
    mx.clear_cache()

    reloaded_model, _ = mlx_lm.load(a.model, adapter_path=str(best_wa_dir))
    reloaded_synth = score_slice_mlx(
        reloaded_model, synth_dev_data, eos_id=eos_id, batch_size=a.eval_batch_size, max_seq_len=a.max_seq_len
    )
    reload_diff = abs(float(reloaded_synth["reply_text_bpb"]) - float(recorded_best_synth))
    reload_verified = reload_diff < 1e-3
    assert reload_verified, f"Adapter reload mismatch: {reloaded_synth['reply_text_bpb']} != {recorded_best_synth}"
    del reloaded_model
    mx.clear_cache()

    best_wa_sha = sha256_file(best_wa_dir / "adapters.safetensors")
    report = {
        k: s[k]
        for k in (
            "model",
            "eos_token_id",
            "total_parameters",
            "trainable_parameters",
            "trainable_pct",
            "lora_num_layers",
            "lora_parameters",
            "grad_checkpointing",
            "train_file",
            "train_sha256",
            "manifest_sha256",
            "truncated_examples",
            "train_examples_seen",
            "real_examples_seen",
            "synth_examples_seen",
            "supervised_reply_tokens",
            "real_tokens_seen",
            "synth_tokens_seen",
            "supervised_eos_tokens",
            "lr",
            "weight_decay",
            "micro_batch",
            "grad_accum",
            "eff_batch",
            "epochs",
            "max_updates",
            "eval_every",
            "peak_metal_mib",
            "peak_rss_mib",
            "grad_norm_max",
            "grad_norm_gt_100",
            "dev_eval_curve",
            "best_wa_step",
            "best_wa_bpb",
            "best_wa_synth_bpb",
            "best_synth_step",
            "best_synth_bpb",
            "best_combined_step",
            "best_combined_bpb",
        )
    }
    report.update(
        status="step9_v3_1_qwen_lora_mlx",
        dtype="bfloat16",
        updates=s["update_step"],
        epochs_completed=s["epoch"],
        wall_clock_seconds=time.monotonic() - start,
        reload_verified=reload_verified,
        reload_synth_bpb=float(reloaded_synth["reply_text_bpb"]),
        reload_synth_bpb_abs_diff=reload_diff,
        best_wa_adapter_sha256=best_wa_sha,
    )
    write_json(out / "train_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
