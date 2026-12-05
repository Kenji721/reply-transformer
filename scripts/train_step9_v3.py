#!/usr/bin/env python3
"""Step 9 v3 local MPS BF16 SFT trainer with micro-batching and dual WhatsApp+Synth dev selection."""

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

from eval_step9_baseline import (  # noqa: E402
    BASE,
    score_slice,
    supervised_sequence,
)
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


def load_model(path: Path) -> ModernDecoder:
    arch = ModernDecoderConfig(**json.loads(CONFIG.read_text(encoding="utf-8"))["model"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["model_config"] == arch.to_dict()
    model = ModernDecoder(arch)
    model.load_state_dict(blob["model_state"])
    return model.to("mps", dtype=torch.float32)


def rng_state() -> dict:
    return dict(
        python=repr(random.getstate()),
        cpu=torch.get_rng_state().tolist(),
        mps=torch.mps.get_rng_state().tolist(),
    )


def restore_rng(value: dict) -> None:
    random.setstate(ast.literal_eval(value["python"]))
    torch.set_rng_state(torch.tensor(value["cpu"], dtype=torch.uint8))
    torch.mps.set_rng_state(torch.tensor(value["mps"], dtype=torch.uint8))


def verify_manifest(directory: Path, filenames: tuple[str, ...]) -> None:
    prep = json.loads((directory / "preprocess_report.json").read_text(encoding="utf-8"))
    assert prep.get("holdout_groups_seen", 0) == 0, f"Holdout leakage in {directory}"
    for fname in filenames:
        path = directory / fname
        expected = prep.get("output_sha256", {}).get(fname)
        if not expected or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Missing or SHA-256 mismatch for {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--train-manifest-dir", type=Path, required=True)
    p.add_argument("--wa-dev-dir", type=Path, required=True)
    p.add_argument("--synth-dev-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-minutes", type=float, default=90.0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--max-updates", type=int, default=None)
    p.add_argument("--grad-checkpoint", action="store_true", default=True)
    p.add_argument("--resume-from", type=Path, default=None)
    a = p.parse_args()

    os.umask(0o077)
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    assert a.micro_batch >= 1 and a.grad_accum >= 1
    eff_batch = a.micro_batch * a.grad_accum

    train_path = a.train_file.resolve()
    verify_manifest(a.train_manifest_dir.resolve(), (train_path.name,))
    wa_dev_dir = a.wa_dev_dir.resolve()
    verify_manifest(wa_dev_dir, ("dev_common_256_1024.jsonl",))
    synth_dev_dir = a.synth_dev_dir.resolve()
    verify_manifest(synth_dev_dir, ("dev_common_256_1024.jsonl",))

    wa_dev = wa_dev_dir / "dev_common_256_1024.jsonl"
    synth_dev = synth_dev_dir / "dev_common_256_1024.jsonl"

    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)

    random.seed(42)
    torch.manual_seed(42)
    torch.mps.manual_seed(42)

    tok = ByteBPE.load(TOKENIZER)
    data = []
    with train_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            x, y = supervised_sequence(tok.encode(row["prompt_1024"]), tok.encode(row["reply"]))
            assert len(x) <= 1024 and sum(t != -100 for t in y) == row["reply_tokens"] + 1
            data.append((x, y, row["reply_tokens"]))

    model = load_model(a.resume_from / "model.pt" if a.resume_from else BASE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))

    updates_per_epoch = math.ceil(len(data) / eff_batch)
    total_updates = updates_per_epoch * a.epochs
    warm = max(1, math.ceil(total_updates * 0.05))

    def schedule(i: int) -> float:
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.9 * (1.0 + math.cos(math.pi * min(1.0, (i - warm) / max(1, total_updates - warm - 1)))) / 2.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    order = list(range(len(data)))
    random.shuffle(order)
    s = dict(
        status="step9_v3_pilot",
        update_step=0,
        epoch=0,
        sample_cursor=0,
        shuffled_indices=order,
        train_examples_seen=0,
        supervised_reply_tokens=0,
        supervised_eos_tokens=0,
        dev_eval_curve=[],
        best_update_step=None,
        best_combined_bpb=None,
        bf16=True,
        grad_checkpointing=a.grad_checkpoint,
        train_sha256=sha(train_path),
        epochs=a.epochs,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        lr=a.lr,
        weight_decay=a.weight_decay,
        peak_mps_allocated_mib=0.0,
        peak_rss_mib=0.0,
        wall_clock_seconds=0.0,
    )

    if a.resume_from:
        s = json.loads((a.resume_from / "trainer_state.json").read_text(encoding="utf-8"))
        assert s["train_sha256"] == sha(train_path)
        opt.load_state_dict(torch.load(a.resume_from / "optimizer.pt", map_location="cpu", weights_only=True))
        sched.load_state_dict(s["scheduler"])
        torch.mps.empty_cache()
        restore_rng(s["rng"])

    start = time.monotonic()
    prev_wall = s["wall_clock_seconds"]
    start_step = s["update_step"]
    target_step = min(total_updates, a.max_updates) if a.max_updates else total_updates

    def sample_memory() -> None:
        s["peak_mps_allocated_mib"] = max(s["peak_mps_allocated_mib"], torch.mps.current_allocated_memory() / 2**20)
        s["peak_rss_mib"] = max(s["peak_rss_mib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

    def checkpoint(name: str, save_opt: bool) -> None:
        d = out / name
        d.mkdir(exist_ok=True, mode=0o700)
        s.update(rng=rng_state(), scheduler=sched.state_dict(), wall_clock_seconds=prev_wall + time.monotonic() - start)
        torch.save(
            dict(
                status="step9_v3_pilot",
                model_config=model.cfg.to_dict(),
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ),
            d / "model.pt",
        )
        if save_opt:
            torch.save(opt.state_dict(), d / "optimizer.pt")
        write_json(d / "trainer_state.json", s)

    def evaluate() -> None:
        model.eval()
        torch.mps.empty_cache()
        with torch.inference_mode():
            m_wa = score_slice(model, tok, torch.device("mps"), wa_dev, 1024, True, 8, s["bf16"])
            m_sy = score_slice(model, tok, torch.device("mps"), synth_dev, 1024, True, 8, s["bf16"])
        combined = 0.5 * m_wa["reply_text_bpb"] + 0.5 * m_sy["reply_text_bpb"]
        entry = dict(
            update_step=s["update_step"],
            epoch=s["epoch"],
            combined_bpb=combined,
            whatsapp_v3_bpb=m_wa["reply_text_bpb"],
            whatsapp_v3_eos_nats=m_wa["mean_eos_nll_nats"],
            synth_v2_bpb=m_sy["reply_text_bpb"],
            synth_v2_eos_nats=m_sy["mean_eos_nll_nats"],
        )
        s["dev_eval_curve"].append(entry)
        print("dev", json.dumps(entry), flush=True)
        if s["best_combined_bpb"] is None or combined < s["best_combined_bpb"]:
            s.update(best_combined_bpb=combined, best_update_step=s["update_step"])
            checkpoint("best", False)
        checkpoint("latest", True)

    while s["update_step"] < target_step and s["epoch"] < a.epochs:
        if s["update_step"] > start_step and time.monotonic() - start >= a.max_minutes * 60.0:
            print("Reached max_minutes wall-clock cap; stopping cleanly.", flush=True)
            break

        # Gather up to eff_batch samples from current epoch without crossing epoch boundary cleanly
        end_cursor = min(len(data), s["sample_cursor"] + eff_batch)
        window = s["shuffled_indices"][s["sample_cursor"] : end_cursor]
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
                    bx = torch.tensor([x + [BOS] * (padded - len(x)) for x in seqs], device="mps", dtype=torch.long)
                    by = torch.tensor([y + [-100] * (padded - len(y)) for y in tgts], device="mps", dtype=torch.long)
                    with torch.autocast("mps", dtype=torch.bfloat16, enabled=s["bf16"]):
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
                torch.mps.empty_cache()

        opt.step()
        sched.step()
        sample_memory()
        opt.zero_grad(set_to_none=True)

        s["update_step"] += 1
        s["sample_cursor"] = end_cursor
        s["train_examples_seen"] += len(window)
        s["supervised_reply_tokens"] += tokens - len(window)
        s["supervised_eos_tokens"] += len(window)

        if s["sample_cursor"] >= len(data):
            s["epoch"] += 1
            s["sample_cursor"] = 0
            random.shuffle(s["shuffled_indices"])

        print(
            f"update={s['update_step']}/{target_step} epoch={s['epoch']} "
            f"tokens={tokens} loss={nll/tokens:.4f} grad={norm:.3f} "
            f"lr={sched.get_last_lr()[0]:.2e} peak_mps_mib={s['peak_mps_allocated_mib']:.1f} "
            f"sec={time.monotonic()-start:.1f}",
            flush=True,
        )
        if not a.max_updates and s["update_step"] % a.eval_every == 0:
            evaluate()
        elif not a.max_updates and s["update_step"] % 25 == 0:
            checkpoint("latest", True)

    if not a.max_updates and (not s["dev_eval_curve"] or s["dev_eval_curve"][-1]["update_step"] != s["update_step"]):
        evaluate()

    # Public retention check on best checkpoint if available
    public_retention = {}
    if not a.max_updates and (out / "best/model.pt").is_file():
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        best_model = load_model(out / "best/model.pt")
        best_model.eval()
        torch.mps.empty_cache()
        _, web = load_fixed_local_split(ROOT / cfg["local_web_corpus"])
        oasst = [json.loads(line) for line in (ROOT / cfg["oasst1_dev_corpus"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        with torch.inference_mode():
            for name, docs in (("web", web), ("oasst", oasst)):
                windows, counts, _ = build_windows(tok, docs, 1024)
                res = evaluate_windows_torch(best_model, windows, counts, 8, torch.device("mps"), True)
                public_retention[f"{name}_1024"] = counts | res

    after = sha(BASE)
    assert after == BASE_SHA
    report = {
        k: s[k]
        for k in (
            "train_examples_seen",
            "supervised_reply_tokens",
            "supervised_eos_tokens",
            "peak_mps_allocated_mib",
            "peak_rss_mib",
            "dev_eval_curve",
            "best_update_step",
            "best_combined_bpb",
            "grad_checkpointing",
        )
    }
    report.update(
        status="step9_v3_pilot",
        base_checkpoint_sha256_before=BASE_SHA,
        base_checkpoint_sha256_after=after,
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
