#!/usr/bin/env python3
"""Step 4 local MPS BF16 contrastive preference trainer (DPO+NLL vs SimPO+NLL)."""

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
from typing import Any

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
    torch,
)

BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path.chmod(0o600)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def make_pref_sequence(
    prompt_ids: list[int],
    reply_ids: list[int],
    stopped_on_eos: bool,
) -> tuple[list[int], list[int]]:
    """Build causal input/target sequence, omitting EOS supervision if generation hit token cap."""
    if len(reply_ids) < 1:
        raise ValueError("Preference reply must contain at least 1 token")
    if stopped_on_eos:
        return supervised_sequence(prompt_ids, reply_ids)
    inputs = [BOS] + prompt_ids + reply_ids[:-1]
    labels = [-100] * len(prompt_ids) + reply_ids
    return inputs, labels


def sequence_avg_logp(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 length-normalized log-probability per sequence over targets != -100."""
    valid = targets != -100
    tok_nll = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)
    counts = valid.sum(dim=1).clamp(min=1).float()
    return -(tok_nll.sum(dim=1) / counts)


def compute_preference_loss(
    objective: str,
    avg_logp_w: torch.Tensor,
    avg_logp_l: torch.Tensor,
    ref_avg_logp_w: torch.Tensor,
    ref_avg_logp_l: torch.Tensor,
    beta: float,
    gamma: float,
    alpha_nll: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-pair preference loss (DPO+NLL or SimPO+NLL), margin, and NLL anchor."""
    if objective == "dpo_nll":
        margin = (avg_logp_w - ref_avg_logp_w) - (avg_logp_l - ref_avg_logp_l)
        pref_loss = -F.logsigmoid(beta * margin)
    elif objective == "simpo_nll":
        margin = avg_logp_w - avg_logp_l
        pref_loss = -F.logsigmoid(beta * margin - gamma)
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    nll_w = -avg_logp_w
    total = pref_loss + alpha_nll * nll_w
    return total, margin, pref_loss


def load_model(path: Path, device_str: str = "mps") -> ModernDecoder:
    arch = ModernDecoderConfig(**json.loads(CONFIG.read_text(encoding="utf-8"))["model"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["model_config"] == arch.to_dict()
    model = ModernDecoder(arch)
    model.load_state_dict(blob["model_state"])
    del blob
    return model.to(device_str, dtype=torch.float32)


def rng_state(device_str: str) -> dict[str, Any]:
    state: dict[str, Any] = dict(python=repr(random.getstate()), cpu=torch.get_rng_state().tolist())
    if device_str == "mps":
        state["mps"] = torch.mps.get_rng_state().tolist()
    return state


def restore_rng(value: dict[str, Any], device_str: str) -> None:
    random.setstate(ast.literal_eval(value["python"]))
    torch.set_rng_state(torch.tensor(value["cpu"], dtype=torch.uint8))
    if device_str == "mps" and "mps" in value:
        torch.mps.set_rng_state(torch.tensor(value["mps"], dtype=torch.uint8))


def verify_pref_manifest(
    pref_dir: Path,
    train_path: Path,
    dev_path: Path,
    init_ckpt: Path,
) -> dict[str, Any]:
    """Verify holdout isolation, init checkpoint match, and exact SHAs of preference splits."""
    manifest_path = pref_dir / "pref_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("holdout_groups_seen") != 0:
        raise ValueError(f"Expected holdout_groups_seen == 0 in {manifest_path}")
    if manifest.get("holdout_example_id_overlap", 0) != 0:
        raise ValueError(f"Expected holdout_example_id_overlap == 0 in {manifest_path}")
    init_sha = sha(init_ckpt)
    if manifest.get("ref_checkpoint_sha256") != init_sha:
        raise ValueError(
            f"Init checkpoint SHA {init_sha} != pref_manifest ref_checkpoint_sha256 "
            f"{manifest.get('ref_checkpoint_sha256')}"
        )
    hashes = manifest.get("output_sha256", {})
    for path in (train_path, dev_path):
        expected = hashes.get(path.name)
        if not expected or sha(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return manifest


def encode_pref_pairs(rows: list[dict[str, Any]], tok: ByteBPE) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in rows:
        p_ids = tok.encode(row["prompt_1024"])
        w_ids = tok.encode(row["chosen"])
        l_ids = tok.encode(row["rejected"])
        xw, yw = make_pref_sequence(p_ids, w_ids, bool(row.get("chosen_stopped_on_eos", True)))
        xl, yl = make_pref_sequence(p_ids, l_ids, bool(row.get("rejected_stopped_on_eos", True)))
        assert len(xw) <= 1024 and len(xl) <= 1024
        encoded.append(
            {
                "xw": xw,
                "yw": yw,
                "xl": xl,
                "yl": yl,
                "ref_avg_logp_w": float(row["ref_avg_logp_w"]),
                "ref_avg_logp_l": float(row["ref_avg_logp_l"]),
                "source": row["source"],
                "pair_type": row["pair_type"],
            }
        )
    return encoded


def batch_pair_tensors(
    pairs: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack `m` preference pairs as `[w_0..w_{m-1}, l_0..l_{m-1}]` padded cleanly to a power of 2."""
    seqs = [p["xw"] for p in pairs] + [p["xl"] for p in pairs]
    tgts = [p["yw"] for p in pairs] + [p["yl"] for p in pairs]
    max_len = max(len(s) for s in seqs)
    padded = min(1024, max(64, 1 << (max_len - 1).bit_length()))
    bx = torch.tensor([s + [BOS] * (padded - len(s)) for s in seqs], device=device, dtype=torch.long)
    by = torch.tensor([t + [-100] * (padded - len(t)) for t in tgts], device=device, dtype=torch.long)
    ref_w = torch.tensor([p["ref_avg_logp_w"] for p in pairs], device=device, dtype=torch.float32)
    ref_l = torch.tensor([p["ref_avg_logp_l"] for p in pairs], device=device, dtype=torch.float32)
    return bx, by, ref_w, ref_l, len(pairs)


@torch.inference_mode()
def evaluate_pref_dev(
    model: ModernDecoder,
    dev_pairs: list[dict[str, Any]],
    objective: str,
    beta: float,
    gamma: float,
    alpha_nll: float,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate preference accuracy, margin, loss, and chosen/rejected NLL on pref_dev."""
    model.eval()
    sorted_pairs = sorted(dev_pairs, key=lambda p: max(len(p["xw"]), len(p["xl"])))
    losses, pref_losses, margins, accs, chosen_nlls, rejected_nlls = [], [], [], [], [], []
    accs_by_src: dict[str, list[float]] = {"synth": [], "wa": []}

    for start in range(0, len(sorted_pairs), batch_size):
        chunk = sorted_pairs[start : start + batch_size]
        bx, by, ref_w, ref_l, m = batch_pair_tensors(chunk, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(bx)
        avg_logp = sequence_avg_logp(logits, by)
        avg_w, avg_l = avg_logp[:m], avg_logp[m:]
        tot, marg, pref = compute_preference_loss(
            objective, avg_w, avg_l, ref_w, ref_l, beta, gamma, alpha_nll
        )
        losses.extend(tot.cpu().tolist())
        pref_losses.extend(pref.cpu().tolist())
        marg_list = marg.cpu().tolist()
        margins.extend(marg_list)
        w_list = (-avg_w).cpu().tolist()
        l_list = (-avg_l).cpu().tolist()
        chosen_nlls.extend(w_list)
        rejected_nlls.extend(l_list)
        for p, mg in zip(chunk, marg_list):
            hit = 1.0 if mg > 0.0 else 0.0
            accs.append(hit)
            accs_by_src.setdefault(p["source"], []).append(hit)
        del logits, bx, by

    return {
        "pref_dev_loss": sum(losses) / len(losses),
        "pref_dev_pref_loss": sum(pref_losses) / len(pref_losses),
        "pref_dev_acc": sum(accs) / len(accs),
        "pref_dev_margin": sum(margins) / len(margins),
        "pref_dev_acc_synth": (
            sum(accs_by_src["synth"]) / len(accs_by_src["synth"]) if accs_by_src["synth"] else None
        ),
        "pref_dev_acc_wa": (
            sum(accs_by_src["wa"]) / len(accs_by_src["wa"]) if accs_by_src["wa"] else None
        ),
        "chosen_nll": sum(chosen_nlls) / len(chosen_nlls),
        "rejected_nll": sum(rejected_nlls) / len(rejected_nlls),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--objective", choices=("dpo_nll", "simpo_nll"), required=True)
    p.add_argument("--pref-dir", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, required=True)
    p.add_argument("--wa-dev-dir", type=Path, required=True)
    p.add_argument("--synth-dev-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--alpha-nll", type=float, default=0.5)
    p.add_argument("--max-updates", type=int, default=160)
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--wa-bpb-guard", type=float, default=1.77)
    p.add_argument("--synth-bpb-guard", type=float, default=1.12)
    p.add_argument("--max-minutes", type=float, default=60.0)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    os.umask(0o077)
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    assert a.micro_batch >= 1 and a.grad_accum >= 1
    eff_batch = a.micro_batch * a.grad_accum

    pref_dir = a.pref_dir.resolve()
    train_path = pref_dir / "pref_train.jsonl"
    dev_path = pref_dir / "pref_dev.jsonl"
    init_ckpt = a.init_checkpoint.resolve()
    pref_manifest = verify_pref_manifest(pref_dir, train_path, dev_path, init_ckpt)

    wa_dev_dir = a.wa_dev_dir.resolve()
    wa_rep = json.loads((wa_dev_dir / "preprocess_report.json").read_text(encoding="utf-8"))
    assert wa_rep["holdout_groups_seen"] == 0
    wa_dev = wa_dev_dir / "dev_common_256_1024.jsonl"
    assert sha(wa_dev) == wa_rep["output_sha256"][wa_dev.name]

    synth_dev_dir = a.synth_dev_dir.resolve()
    sy_rep = json.loads((synth_dev_dir / "preprocess_report.json").read_text(encoding="utf-8"))
    assert sy_rep["holdout_groups_seen"] == 0
    synth_dev = synth_dev_dir / "dev_common_256_1024.jsonl"
    assert sha(synth_dev) == sy_rep["output_sha256"][synth_dev.name]

    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)

    random.seed(42)
    torch.manual_seed(42)
    if a.device == "mps":
        torch.mps.manual_seed(42)

    tok = ByteBPE.load(TOKENIZER)
    train_pairs = encode_pref_pairs(load_jsonl(train_path), tok)
    dev_pairs = encode_pref_pairs(load_jsonl(dev_path), tok)

    model = load_model(init_ckpt, device_str=a.device)
    opt = torch.optim.AdamW(model.param_groups(a.weight_decay), lr=a.lr, betas=(0.9, 0.95))

    target_step = int(a.max_updates)
    warm = max(1, math.ceil(target_step * 0.10))

    def schedule(i: int) -> float:
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.9 * (
            1.0 + math.cos(math.pi * min(1.0, (i - warm) / max(1, target_step - warm - 1)))
        ) / 2.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    order = list(range(len(train_pairs)))
    random.shuffle(order)
    s: dict[str, Any] = dict(
        status="step4_pref",
        objective=a.objective,
        init_checkpoint=str(init_ckpt.relative_to(ROOT)) if init_ckpt.is_relative_to(ROOT) else str(init_ckpt),
        init_checkpoint_sha256=sha(init_ckpt),
        pref_manifest_sha256=sha(pref_dir / "pref_manifest.json"),
        train_pairs_total=len(train_pairs),
        dev_pairs_total=len(dev_pairs),
        update_step=0,
        epoch=0,
        sample_cursor=0,
        shuffled_indices=order,
        pairs_seen=0,
        eval_curve=[],
        best_guarded_step=None,
        best_guarded_acc=None,
        best_guarded_loss=None,
        best_guarded_wa_bpb=None,
        best_guarded_synth_bpb=None,
        best_pref_step=None,
        best_pref_loss=None,
        bf16=(a.device == "mps"),
        grad_checkpointing=a.grad_checkpoint,
        lr=a.lr,
        weight_decay=a.weight_decay,
        beta=a.beta,
        gamma=a.gamma,
        alpha_nll=a.alpha_nll,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        eff_batch=eff_batch,
        max_updates=target_step,
        eval_every=a.eval_every,
        wa_bpb_guard=a.wa_bpb_guard,
        synth_bpb_guard=a.synth_bpb_guard,
        peak_mps_allocated_mib=0.0,
        peak_rss_mib=0.0,
        wall_clock_seconds=0.0,
    )

    dev_obj = torch.device(a.device)
    start = time.monotonic()

    def sample_memory() -> None:
        if a.device == "mps":
            s["peak_mps_allocated_mib"] = max(
                s["peak_mps_allocated_mib"], torch.mps.current_allocated_memory() / 2**20
            )
        s["peak_rss_mib"] = max(s["peak_rss_mib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

    def checkpoint(name: str, save_opt: bool) -> None:
        d = out / name
        d.mkdir(exist_ok=True, mode=0o700)
        d.chmod(0o700)
        s.update(
            rng=rng_state(a.device),
            scheduler=sched.state_dict(),
            wall_clock_seconds=time.monotonic() - start,
        )
        torch.save(
            dict(
                status=f"step4_{a.objective}",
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
        if a.device == "mps":
            torch.mps.empty_cache()
        pref_metrics = evaluate_pref_dev(
            model, dev_pairs, a.objective, a.beta, a.gamma, a.alpha_nll, dev_obj, s["bf16"], batch_size=4
        )
        with torch.inference_mode():
            m_wa = score_slice(model, tok, dev_obj, wa_dev, 1024, True, 8, s["bf16"])
            m_sy = score_slice(model, tok, dev_obj, synth_dev, 1024, True, 8, s["bf16"])
        if a.device == "mps":
            torch.mps.empty_cache()
        wa_bpb = m_wa["reply_text_bpb"]
        sy_bpb = m_sy["reply_text_bpb"]
        entry = {
            "update_step": s["update_step"],
            "epoch": s["epoch"],
            "pairs_seen": s["pairs_seen"],
            **pref_metrics,
            "whatsapp_v3_bpb": wa_bpb,
            "whatsapp_v3_eos_nats": m_wa["mean_eos_nll_nats"],
            "synth_v2_bpb": sy_bpb,
            "synth_v2_eos_nats": m_sy["mean_eos_nll_nats"],
        }
        s["eval_curve"].append(entry)
        print("eval", json.dumps(entry), flush=True)

        if s["update_step"] > 0:
            if s["best_pref_loss"] is None or pref_metrics["pref_dev_loss"] < s["best_pref_loss"]:
                s.update(best_pref_step=s["update_step"], best_pref_loss=pref_metrics["pref_dev_loss"])
                checkpoint("best_pref", False)
            if wa_bpb <= a.wa_bpb_guard and sy_bpb <= a.synth_bpb_guard:
                acc = pref_metrics["pref_dev_acc"]
                loss_v = pref_metrics["pref_dev_loss"]
                better = (
                    s["best_guarded_step"] is None
                    or acc > s["best_guarded_acc"]
                    or (abs(acc - s["best_guarded_acc"]) <= 1e-12 and loss_v < s["best_guarded_loss"])
                )
                if better:
                    s.update(
                        best_guarded_step=s["update_step"],
                        best_guarded_acc=acc,
                        best_guarded_loss=loss_v,
                        best_guarded_wa_bpb=wa_bpb,
                        best_guarded_synth_bpb=sy_bpb,
                    )
                    checkpoint("best_guarded", False)
            checkpoint("latest", True)

    # Baseline step-0 eval before any preference update
    evaluate()

    while s["update_step"] < target_step:
        if s["update_step"] > 0 and time.monotonic() - start >= a.max_minutes * 60.0:
            print("Reached max_minutes wall-clock cap; stopping cleanly.", flush=True)
            break

        end_cursor = min(len(train_pairs), s["sample_cursor"] + eff_batch)
        raw_window = s["shuffled_indices"][s["sample_cursor"] : end_cursor]
        window = sorted(raw_window, key=lambda idx: max(len(train_pairs[idx]["xw"]), len(train_pairs[idx]["xl"])))
        w_n = len(window)
        model.train()
        micro = a.micro_batch

        while True:
            opt.zero_grad(set_to_none=True)
            model.gradient_checkpointing = s["grad_checkpointing"]
            try:
                tot_loss_sum = 0.0
                pref_loss_sum = 0.0
                margin_sum = 0.0
                hits = 0
                for mb_start in range(0, w_n, micro):
                    mb_pairs = [train_pairs[idx] for idx in window[mb_start : mb_start + micro]]
                    bx, by, ref_w, ref_l, m = batch_pair_tensors(mb_pairs, dev_obj)
                    with torch.autocast(a.device, dtype=torch.bfloat16, enabled=s["bf16"]):
                        logits = model(bx)
                    avg_logp = sequence_avg_logp(logits, by)
                    avg_w, avg_l = avg_logp[:m], avg_logp[m:]
                    tot, marg, pref = compute_preference_loss(
                        a.objective, avg_w, avg_l, ref_w, ref_l, a.beta, a.gamma, a.alpha_nll
                    )
                    loss_val = float(tot.sum().item())
                    if not math.isfinite(loss_val):
                        raise FloatingPointError("nonfinite preference loss")
                    tot_loss_sum += loss_val
                    pref_loss_sum += float(pref.sum().item())
                    margin_sum += float(marg.sum().item())
                    hits += int((marg > 0.0).sum().item())
                    sample_memory()
                    (tot.sum() / w_n).backward()
                    sample_memory()
                    del logits, bx, by, avg_logp, tot, marg, pref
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
        s["pairs_seen"] += w_n
        if s["sample_cursor"] >= len(train_pairs):
            s["epoch"] += 1
            s["sample_cursor"] = 0
            random.shuffle(s["shuffled_indices"])

        print(
            f"update={s['update_step']}/{target_step} epoch={s['epoch']} "
            f"loss={tot_loss_sum/w_n:.4f} pref={pref_loss_sum/w_n:.4f} "
            f"margin={margin_sum/w_n:+.4f} acc={hits/w_n:.2f} grad={norm:.3f} "
            f"lr={step_lr:.2e} peak_mps_mib={s['peak_mps_allocated_mib']:.1f} "
            f"sec={time.monotonic()-start:.1f}",
            flush=True,
        )
        if s["update_step"] % a.eval_every == 0:
            evaluate()

    if s["eval_curve"][-1]["update_step"] != s["update_step"]:
        evaluate()

    after = sha(BASE)
    assert after == BASE_SHA
    report = {
        k: s[k]
        for k in (
            "objective",
            "init_checkpoint",
            "init_checkpoint_sha256",
            "pref_manifest_sha256",
            "train_pairs_total",
            "dev_pairs_total",
            "pairs_seen",
            "lr",
            "weight_decay",
            "beta",
            "gamma",
            "alpha_nll",
            "micro_batch",
            "grad_accum",
            "eff_batch",
            "max_updates",
            "eval_every",
            "wa_bpb_guard",
            "synth_bpb_guard",
            "peak_mps_allocated_mib",
            "peak_rss_mib",
            "eval_curve",
            "best_guarded_step",
            "best_guarded_acc",
            "best_guarded_loss",
            "best_guarded_wa_bpb",
            "best_guarded_synth_bpb",
            "best_pref_step",
            "best_pref_loss",
            "grad_checkpointing",
        )
    }
    report.update(
        status="step4_pref",
        holdout_groups_seen=pref_manifest["holdout_groups_seen"],
        base_checkpoint_sha256_before=BASE_SHA,
        base_checkpoint_sha256_after=after,
        dtype="torch.float32",
        autocast_dtype="torch.bfloat16" if s["bf16"] else None,
        updates=s["update_step"],
        epochs_completed=s["epoch"],
        wall_clock_seconds=time.monotonic() - start,
    )
    write_json(out / "train_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
