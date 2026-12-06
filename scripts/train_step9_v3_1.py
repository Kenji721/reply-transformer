#!/usr/bin/env python3
"""Step 9 v3.1 local MPS BF16 SFT trainer with decay groups, separate bests, and window sorting."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_step9_baseline import BASE, score_slice, supervised_sequence  # noqa: E402
from smoke_step9_supervised import CONFIG, TOKENIZER, TOKENIZER_SHA, sha  # noqa: E402
from train_runpod_cuda import (  # noqa: E402
    BOS,
    ByteBPE,
    F,
    ModernDecoder,
    ModernDecoderConfig,
    build_windows,
    evaluate_windows_torch,
    load_fixed_local_split,
    torch,
)

BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.chmod(0o600)


def load_model(path: Path, device_str: str = "mps") -> ModernDecoder:
    arch = ModernDecoderConfig(**json.loads(CONFIG.read_text(encoding="utf-8"))["model"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["model_config"] == arch.to_dict()
    model = ModernDecoder(arch)
    model.load_state_dict(blob["model_state"])
    return model.to(device_str, dtype=torch.float32)


def rng_state(device_str: str) -> dict:
    state = dict(python=repr(random.getstate()), cpu=torch.get_rng_state().tolist())
    if device_str == "mps":
        state["mps"] = torch.mps.get_rng_state().tolist()
    return state


def restore_rng(value: dict, device_str: str) -> None:
    random.setstate(ast.literal_eval(value["python"]))
    torch.set_rng_state(torch.tensor(value["cpu"], dtype=torch.uint8))
    if device_str == "mps" and "mps" in value:
        torch.mps.set_rng_state(torch.tensor(value["mps"], dtype=torch.uint8))


def verify_manifest(manifest_file: Path, target_paths: list[Path]) -> dict:
    """Strictly verify holdout_groups_seen == 0 and exact SHA-256 of every opened data file."""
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
            raise ValueError(f"Opened file {resolved} is outside manifest directory {manifest_file.resolve().parent}")
        actual = sha(resolved)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {resolved}: {actual} != {expected}")
    return prep


def sort_window_by_length(window: list[int], data: list[tuple]) -> list[int]:
    """Sort indices inside one optimizer window by sequence length (gradient-invariant)."""
    return sorted(window, key=lambda idx: len(data[idx][0]))


def is_synth_row(row: dict) -> bool:
    status = str(row.get("status", ""))
    gid = str(row.get("group_id", ""))
    return "synth" in status or gid.startswith("synth-")


def resolve_init_checkpoint(init_from: Path | None) -> tuple[Path, str]:
    """Resolve the initialization checkpoint path (defaulting to frozen BASE) and compute its SHA-256."""
    path = init_from.resolve() if init_from is not None else BASE.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Initialization checkpoint not found: {path}")
    return path, sha(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-from", type=Path, default=None, help="Initialization checkpoint (defaults to frozen 4.0B BASE)")
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--manifest-file", type=Path, default=None)
    p.add_argument("--train-manifest-dir", type=Path, default=None)
    p.add_argument("--wa-dev-dir", type=Path, required=True)
    p.add_argument("--synth-dev-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-minutes", type=float, default=90.0)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--max-updates", type=int, default=256)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-public", action="store_true")
    p.add_argument("--resume-from", type=Path, default=None)
    a = p.parse_args()

    os.umask(0o077)
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    assert a.micro_batch >= 1 and a.grad_accum >= 1
    eff_batch = a.micro_batch * a.grad_accum
    init_ckpt, init_sha_before = resolve_init_checkpoint(a.init_from)
    init_ckpt_label = str(init_ckpt.relative_to(ROOT)) if init_ckpt.is_relative_to(ROOT) else str(init_ckpt)

    train_path = a.train_file.resolve()
    if a.manifest_file is not None:
        manifest_file = a.manifest_file.resolve()
    elif a.train_manifest_dir is not None:
        d = a.train_manifest_dir.resolve()
        manifest_file = d / ("mix_manifest.json" if (d / "mix_manifest.json").is_file() else "preprocess_report.json")
    else:
        manifest_file = train_path.parent / (
            "mix_manifest.json" if (train_path.parent / "mix_manifest.json").is_file() else "preprocess_report.json"
        )

    verify_manifest(manifest_file, [train_path])
    wa_dev_dir = a.wa_dev_dir.resolve()
    verify_manifest(wa_dev_dir / "preprocess_report.json", [wa_dev_dir / "dev_common_256_1024.jsonl"])
    synth_dev_dir = a.synth_dev_dir.resolve()
    verify_manifest(synth_dev_dir / "preprocess_report.json", [synth_dev_dir / "dev_common_256_1024.jsonl"])

    wa_dev = wa_dev_dir / "dev_common_256_1024.jsonl"
    synth_dev = synth_dev_dir / "dev_common_256_1024.jsonl"

    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)

    random.seed(42)
    torch.manual_seed(42)
    if a.device == "mps":
        torch.mps.manual_seed(42)

    tok = ByteBPE.load(TOKENIZER)
    data = []
    with train_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            x, y = supervised_sequence(tok.encode(row["prompt_1024"]), tok.encode(row["reply"]))
            assert len(x) <= 1024 and sum(t != -100 for t in y) == row["reply_tokens"] + 1
            data.append((x, y, row["reply_tokens"], is_synth_row(row)))

    model = load_model(a.resume_from / "model.pt" if a.resume_from else init_ckpt, device_str=a.device)
    opt = torch.optim.AdamW(model.param_groups(a.weight_decay), lr=a.lr, betas=(0.9, 0.95))

    updates_per_epoch = math.ceil(len(data) / eff_batch)
    total_updates = updates_per_epoch * a.epochs
    target_step = min(total_updates, a.max_updates) if a.max_updates else total_updates
    warm = max(1, math.ceil(target_step * 0.05))

    def schedule(i: int) -> float:
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.9 * (
            1.0 + math.cos(math.pi * min(1.0, (i - warm) / max(1, target_step - warm - 1)))
        ) / 2.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    order = list(range(len(data)))
    random.shuffle(order)
    s = dict(
        status="step9_v3_1_ablation",
        init_checkpoint=init_ckpt_label,
        init_checkpoint_sha256=init_sha_before,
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
        best_synth_step=None,
        best_synth_bpb=None,
        best_combined_step=None,
        best_combined_bpb=None,
        bf16=(a.device == "mps"),
        grad_checkpointing=a.grad_checkpoint,
        train_file=str(train_path.relative_to(ROOT)) if train_path.is_relative_to(ROOT) else str(train_path),
        train_sha256=sha(train_path),
        manifest_sha256=sha(manifest_file),
        epochs=a.epochs,
        max_updates=target_step,
        eval_every=a.eval_every,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        eff_batch=eff_batch,
        lr=a.lr,
        weight_decay=a.weight_decay,
        peak_mps_allocated_mib=0.0,
        peak_rss_mib=0.0,
        wall_clock_seconds=0.0,
    )

    if a.resume_from:
        s = json.loads((a.resume_from / "trainer_state.json").read_text(encoding="utf-8"))
        assert s["train_sha256"] == sha(train_path)
        assert s.get("init_checkpoint_sha256", BASE_SHA) == init_sha_before
        s.setdefault("init_checkpoint", init_ckpt_label)
        s.setdefault("init_checkpoint_sha256", init_sha_before)
        opt.load_state_dict(torch.load(a.resume_from / "optimizer.pt", map_location="cpu", weights_only=True))
        sched.load_state_dict(s["scheduler"])
        if a.device == "mps":
            torch.mps.empty_cache()
        restore_rng(s["rng"], a.device)

    dev_obj = torch.device(a.device)
    start = time.monotonic()
    prev_wall = s["wall_clock_seconds"]
    start_step = s["update_step"]

    def sample_memory() -> None:
        if a.device == "mps":
            s["peak_mps_allocated_mib"] = max(
                s["peak_mps_allocated_mib"], torch.mps.current_allocated_memory() / 2**20
            )
        s["peak_rss_mib"] = max(s["peak_rss_mib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

    def checkpoint(name: str, save_opt: bool) -> None:
        d = out / name
        d.mkdir(exist_ok=True, mode=0o700)
        s.update(
            rng=rng_state(a.device),
            scheduler=sched.state_dict(),
            wall_clock_seconds=prev_wall + time.monotonic() - start,
        )
        torch.save(
            dict(
                status="step9_v3_1_ablation",
                model_config=model.cfg.to_dict(),
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ),
            d / "model.pt",
        )
        (d / "model.pt").chmod(0o600)
        if save_opt:
            torch.save(opt.state_dict(), d / "optimizer.pt")
            (d / "optimizer.pt").chmod(0o600)
        write_json(d / "trainer_state.json", s)

    def evaluate() -> None:
        model.eval()
        if a.device == "mps":
            torch.mps.empty_cache()
        with torch.inference_mode():
            m_wa = score_slice(model, tok, dev_obj, wa_dev, 1024, True, 8, s["bf16"])
            m_sy = score_slice(model, tok, dev_obj, synth_dev, 1024, True, 8, s["bf16"])
        wa_bpb = m_wa["reply_text_bpb"]
        sy_bpb = m_sy["reply_text_bpb"]
        combined = 0.5 * wa_bpb + 0.5 * sy_bpb
        entry = dict(
            update_step=s["update_step"],
            epoch=s["epoch"],
            real_examples_seen=s["real_examples_seen"],
            synth_examples_seen=s["synth_examples_seen"],
            real_tokens_seen=s["real_tokens_seen"],
            synth_tokens_seen=s["synth_tokens_seen"],
            combined_bpb=combined,
            whatsapp_v3_bpb=wa_bpb,
            whatsapp_v3_eos_nats=m_wa["mean_eos_nll_nats"],
            synth_v2_bpb=sy_bpb,
            synth_v2_eos_nats=m_sy["mean_eos_nll_nats"],
        )
        s["dev_eval_curve"].append(entry)
        print("dev", json.dumps(entry), flush=True)
        if s["update_step"] > 0:
            if s["best_wa_bpb"] is None or wa_bpb < s["best_wa_bpb"]:
                s.update(best_wa_bpb=wa_bpb, best_wa_step=s["update_step"])
                checkpoint("best_wa", False)
            if s["best_synth_bpb"] is None or sy_bpb < s["best_synth_bpb"]:
                s.update(best_synth_bpb=sy_bpb, best_synth_step=s["update_step"])
                checkpoint("best_synth", False)
            if s["best_combined_bpb"] is None or combined < s["best_combined_bpb"]:
                s.update(best_combined_bpb=combined, best_combined_step=s["update_step"])
                checkpoint("best_combined", False)
            checkpoint("latest", True)

    if s["update_step"] == 0 and not s["dev_eval_curve"]:
        evaluate()

    while s["update_step"] < target_step and s["epoch"] < a.epochs:
        if s["update_step"] > start_step and time.monotonic() - start >= a.max_minutes * 60.0:
            print("Reached max_minutes wall-clock cap; stopping cleanly.", flush=True)
            break

        end_cursor = min(len(data), s["sample_cursor"] + eff_batch)
        raw_window = s["shuffled_indices"][s["sample_cursor"] : end_cursor]
        window = sort_window_by_length(raw_window, data)
        tokens = sum(data[i][2] + 1 for i in window)
        model.train()
        micro = a.micro_batch

        while True:
            opt.zero_grad(set_to_none=True)
            model.gradient_checkpointing = s["grad_checkpointing"]
            try:
                nll = 0.0
                for mb_start in range(0, len(window), micro):
                    mb_indices = window[mb_start : mb_start + micro]
                    seqs = [data[i][0] for i in mb_indices]
                    tgts = [data[i][1] for i in mb_indices]
                    max_len = max(len(x) for x in seqs)
                    padded = min(1024, max(64, 1 << (max_len - 1).bit_length()))
                    bx = torch.tensor([x + [BOS] * (padded - len(x)) for x in seqs], device=dev_obj, dtype=torch.long)
                    by = torch.tensor([y + [-100] * (padded - len(y)) for y in tgts], device=dev_obj, dtype=torch.long)
                    with torch.autocast(a.device, dtype=torch.bfloat16, enabled=s["bf16"]):
                        logits = model(bx)
                    loss = F.cross_entropy(
                        logits.reshape(-1, model.cfg.vocab_size).float(),
                        by.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    val = loss.item()
                    if not math.isfinite(val):
                        raise FloatingPointError("nonfinite loss")
                    nll += val
                    sample_memory()
                    (loss / tokens).backward()
                    sample_memory()
                    del logits, loss, bx, by
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                if not math.isfinite(norm):
                    raise FloatingPointError("nonfinite gradient")
                break
            except (RuntimeError, FloatingPointError) as exc:
                if "out of memory" in str(exc).lower() and micro > 1:
                    micro = max(1, micro // 2)
                    print(f"OOM retry with micro_batch={micro}", flush=True)
                elif "out of memory" in str(exc).lower() and not s["grad_checkpointing"]:
                    s["grad_checkpointing"] = True
                    print("OOM retry with grad_checkpointing=True", flush=True)
                elif s["bf16"] and "out of memory" not in str(exc).lower():
                    s["bf16"] = False
                    print("Retry with FP32:", type(exc).__name__, str(exc), flush=True)
                else:
                    raise
                opt.zero_grad(set_to_none=True)
                if a.device == "mps":
                    torch.mps.empty_cache()

        step_lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        sample_memory()
        opt.zero_grad(set_to_none=True)

        s["update_step"] += 1
        s["sample_cursor"] = end_cursor
        s["train_examples_seen"] += len(window)
        s["supervised_reply_tokens"] += tokens - len(window)
        s["supervised_eos_tokens"] += len(window)
        for idx in window:
            _, _, rtoks, syn = data[idx]
            if syn:
                s["synth_examples_seen"] += 1
                s["synth_tokens_seen"] += rtoks
            else:
                s["real_examples_seen"] += 1
                s["real_tokens_seen"] += rtoks

        if s["sample_cursor"] >= len(data):
            s["epoch"] += 1
            s["sample_cursor"] = 0
            random.shuffle(s["shuffled_indices"])

        print(
            f"update={s['update_step']}/{target_step} epoch={s['epoch']} "
            f"tokens={tokens} loss={nll/tokens:.4f} grad={norm:.3f} "
            f"lr={step_lr:.2e} peak_mps_mib={s['peak_mps_allocated_mib']:.1f} "
            f"sec={time.monotonic()-start:.1f}",
            flush=True,
        )
        if s["update_step"] % a.eval_every == 0:
            evaluate()
        elif s["update_step"] % 32 == 0:
            checkpoint("latest", True)

    if not s["dev_eval_curve"] or s["dev_eval_curve"][-1]["update_step"] != s["update_step"]:
        evaluate()

    public_retention = {}
    if not a.skip_public and (out / "best_wa/model.pt").is_file():
        del model, opt
        if a.device == "mps":
            torch.mps.empty_cache()
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        best_model = load_model(out / "best_wa/model.pt", device_str=a.device)
        best_model.eval()
        if a.device == "mps":
            torch.mps.empty_cache()
        _, web = load_fixed_local_split(ROOT / cfg["local_web_corpus"])
        oasst = [json.loads(line) for line in (ROOT / cfg["oasst1_dev_corpus"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        dev_corpora = [("web", web), ("oasst", oasst)]
        chatsubs_path = ROOT / "data/raw/chatsubs-es-v1/dev_dialogues.jsonl"
        if chatsubs_path.is_file():
            chatsubs = [json.loads(line) for line in chatsubs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            dev_corpora.append(("chatsubs_dev", chatsubs))
        with torch.inference_mode():
            for name, docs in dev_corpora:
                windows, counts, _ = build_windows(tok, docs, 1024)
                res = evaluate_windows_torch(best_model, windows, counts, 8, dev_obj, s["bf16"])
                public_retention[f"{name}_1024"] = counts | res

    after = sha(BASE)
    init_sha_after = sha(init_ckpt)
    assert after == BASE_SHA
    assert init_sha_after == init_sha_before
    report = {
        k: s[k]
        for k in (
            "init_checkpoint",
            "train_file",
            "train_sha256",
            "manifest_sha256",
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
            "peak_mps_allocated_mib",
            "peak_rss_mib",
            "dev_eval_curve",
            "best_wa_step",
            "best_wa_bpb",
            "best_synth_step",
            "best_synth_bpb",
            "best_combined_step",
            "best_combined_bpb",
            "grad_checkpointing",
        )
    }
    report.update(
        status="step9_v3_1_ablation",
        skip_public=a.skip_public,
        base_checkpoint_sha256_before=BASE_SHA,
        base_checkpoint_sha256_after=after,
        init_checkpoint_sha256_before=init_sha_before,
        init_checkpoint_sha256_after=init_sha_after,
        dtype="torch.float32",
        autocast_dtype="torch.bfloat16" if s["bf16"] else None,
        updates=s["update_step"],
        epochs_completed=s["epoch"],
        wall_clock_seconds=prev_wall + time.monotonic() - start,
        public_retention=public_retention,
    )
    write_json(out / "train_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
