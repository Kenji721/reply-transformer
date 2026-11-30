"""Single-GPU MLX execution of the PyTorch decoder, using its state_dict layout."""
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch

from reply_transformer.tokenization import BOS, EOS


def forward(weights, ids, blocks, heads):
    hidden = weights["token.weight"][ids] + weights["position.weight"][:ids.shape[1]]
    for i in range(blocks):
        prefix = f"blocks.{i}."

        def norm(x, name):
            return mx.fast.layer_norm(x, weights[prefix + name + ".weight"],
                                      weights[prefix + name + ".bias"], 1e-5)

        def linear(x, name):
            return x @ weights[prefix + name + ".weight"].T + weights[prefix + name + ".bias"]

        x = norm(hidden, "norm1")
        qkv = x @ weights[prefix + "self_attn.in_proj_weight"].T + weights[prefix + "self_attn.in_proj_bias"]
        batch, length, width = x.shape
        q, k, v = (part.reshape(batch, length, heads, width // heads).transpose(0, 2, 1, 3)
                   for part in mx.split(qkv, 3, axis=-1))
        attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask="causal")
        hidden = hidden + linear(attended.transpose(0, 2, 1, 3).reshape(x.shape), "self_attn.out_proj")
        hidden = hidden + linear(nn.gelu(linear(norm(hidden, "norm2"), "linear1")), "linear2")

    hidden = mx.fast.layer_norm(hidden, weights["norm.weight"], weights["norm.bias"], 1e-5)
    return hidden @ weights["token.weight"].T


def train(model, rows, steps, learning_rate, log_metric):
    mx.set_default_device(mx.gpu)
    weights = {name: mx.array(value.numpy()) for name, value in model.state_dict().items()}
    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=0.01)

    def objective(params, ids, targets):
        logits = forward(params, ids, len(model.blocks), model.blocks[0].self_attn.num_heads)
        valid = targets != -100
        losses = nn.losses.cross_entropy(logits[0], mx.where(valid, targets, 0))
        return (losses * valid).sum() / valid.sum()

    loss_and_grad = mx.value_and_grad(objective)
    for step in range(steps):
        inputs, targets = rows[step % len(rows)]
        loss, grads = loss_and_grad(weights, mx.array([inputs]), mx.array(targets))
        weights = optimizer.apply_gradients(grads, weights)
        mx.eval(weights, optimizer.state, loss)
        if log_metric:
            log_metric("train_loss_rank0", loss.item(), step=step + 1)

    model.load_state_dict({name: torch.from_numpy(np.array(value)) for name, value in weights.items()})
    return loss.item()


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay for 0-indexed optimizer step."""
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def generate_completion(
    logits_fn,
    weights,
    tokenizer,
    prompt: str,
    context: int,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Generate a greedy (temperature<=0) or nucleus-sampled completion."""
    ids = [BOS] + tokenizer.encode(prompt)
    gen: list[int] = []
    terminated = None

    for _ in range(max_tokens):
        scores = logits_fn(weights, mx.array([ids[-context:]]))[0, -1]
        mx.eval(scores)
        candidate_logits = np.array(scores[1:], dtype=np.float64)  # exclude BOS (id 0)
        if temperature <= 0.0:
            token = 1 + int(np.argmax(candidate_logits))
        else:
            scaled = candidate_logits / float(temperature)
            scaled -= np.max(scaled)
            probs = np.exp(scaled)
            probs /= probs.sum()
            if 0.0 < top_p < 1.0:
                order = np.argsort(probs)[::-1]
                sorted_probs = probs[order]
                cum = np.cumsum(sorted_probs)
                cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
                keep = order[: max(1, cutoff)]
                keep_probs = probs[keep]
                keep_probs = keep_probs / keep_probs.sum()
                draw_rng = rng if rng is not None else np.random.default_rng()
                token = 1 + int(draw_rng.choice(keep, p=keep_probs))
            else:
                draw_rng = rng if rng is not None else np.random.default_rng()
                token = 1 + int(draw_rng.choice(len(probs), p=probs))
        if token == EOS:
            terminated = "EOS"
            break
        gen.append(token)
        ids.append(token)

    return dict(
        continuation=tokenizer.decode(gen),
        tokens=len(gen),
        stop=terminated or "token_limit",
    )


def save_checkpoint(
    ckpt_dir: Path,
    weights: dict,
    opt_state: dict,
    trainer_state: dict,
    epoch_order: np.ndarray | None = None,
) -> None:
    """Atomically save weights, AdamW state, RNG state, and data cursor."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.eval(weights, opt_state)

    # Save weights
    w_tmp = ckpt_dir / "weights.tmp.npz"
    np.savez(w_tmp, **{k: np.array(v, dtype=np.float32) for k, v in weights.items()})
    w_tmp.replace(ckpt_dir / "weights.npz")

    # Save optimizer state unambiguously even when parameter names contain dots
    opt_arrays = {
        "__step__": np.array(opt_state["step"]),
        "__learning_rate__": np.array(opt_state["learning_rate"]),
    }
    for k, v in opt_state.items():
        if isinstance(v, dict):
            opt_arrays[f"m::{k}"] = np.array(v["m"], dtype=np.float32)
            opt_arrays[f"v::{k}"] = np.array(v["v"], dtype=np.float32)
    o_tmp = ckpt_dir / "optimizer.tmp.npz"
    np.savez(o_tmp, **opt_arrays)
    o_tmp.replace(ckpt_dir / "optimizer.npz")

    # Save current epoch permutation order so mid-epoch resume is bit-identical
    if epoch_order is not None:
        e_tmp = ckpt_dir / "epoch_order.tmp.npy"
        np.save(e_tmp, np.asarray(epoch_order, dtype=np.int64))
        e_tmp.replace(ckpt_dir / "epoch_order.npy")

    s_tmp = ckpt_dir / "trainer_state.json.tmp"
    s_tmp.write_text(json.dumps(trainer_state, ensure_ascii=False, indent=2), encoding="utf-8")
    s_tmp.replace(ckpt_dir / "trainer_state.json")


def load_checkpoint(ckpt_dir: Path) -> tuple[dict, dict, dict, np.ndarray | None]:
    """Restore weights, AdamW state, trainer_state, and optional epoch_order."""
    while True:
        generation = ckpt_dir.resolve(strict=True)
        try:
            state = _load_generation(generation)
        except FileNotFoundError:
            if ckpt_dir.resolve() == generation:
                raise
            continue
        if ckpt_dir.resolve() == generation:
            return state


def _load_generation(ckpt_dir: Path) -> tuple[dict, dict, dict, np.ndarray | None]:
    with np.load(ckpt_dir / "weights.npz") as w_npz:
        weights = {k: mx.array(w_npz[k]) for k in w_npz.files}

    opt_state: dict = {}
    with np.load(ckpt_dir / "optimizer.npz") as o_npz:
        opt_state["step"] = mx.array(o_npz["__step__"])
        opt_state["learning_rate"] = mx.array(o_npz["__learning_rate__"])
        for key in o_npz.files:
            if key.startswith("m::"):
                pname = key[3:]
                opt_state.setdefault(pname, {})["m"] = mx.array(o_npz[key])
            elif key.startswith("v::"):
                pname = key[3:]
                opt_state.setdefault(pname, {})["v"] = mx.array(o_npz[key])

    trainer_state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    order_path = ckpt_dir / "epoch_order.npy"
    epoch_order = np.load(order_path) if order_path.exists() else None
    mx.eval(weights, opt_state)
    return weights, opt_state, trainer_state, epoch_order


def train_lm(
    net,
    cfg: dict,
    train_windows: np.ndarray | None,
    dev_windows: np.ndarray,
    train_counts: dict,
    dev_counts: dict,
    dev_doc_meta: list[dict],
    tokenizer,
    model_dir: Path,
    report: dict,
    save_report,
    resume_from: Path | None = None,
    max_steps: int | None = None,
    train_streamer=None,
    checkpoint_writer=save_checkpoint,
    deadline=None,
    chat_dev=None,
) -> dict:
    """Upgraded MLX LM trainer with warmup+cosine LR, grad clipping, periodic eval,
    resumable checkpoints, greedy + nucleus-sampled generations, and optional
    on-disk `ShardStreamer` support."""
    started = time.perf_counter()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    batch_size = int(cfg["batch_size"])
    context = int(cfg["context"])
    epochs = int(cfg.get("epochs", 1))
    if train_streamer is not None:
        if "total_steps" in cfg:
            total_steps = int(cfg["total_steps"])
        elif "target_tokens" in cfg:
            total_steps = math.ceil(int(cfg["target_tokens"]) / (batch_size * context))
        else:
            total_steps = math.ceil((train_streamer.total_tokens * epochs) / (batch_size * context))
    else:
        assert train_windows is not None
        steps_per_epoch = math.ceil(len(train_windows) / batch_size)
        total_steps = int(cfg.get("total_steps", epochs * steps_per_epoch))
    peak_lr = float(cfg["learning_rate"])
    min_lr = float(cfg.get("min_learning_rate", peak_lr * 0.1))
    warmup_steps = int(cfg.get("warmup_steps", max(1, int(total_steps * float(cfg.get("warmup_fraction", 0.05))))))
    grad_clip_norm = float(cfg.get("grad_clip_norm", 1.0))
    eval_every = int(cfg.get("eval_every", 1000))
    checkpoint_every = int(cfg.get("checkpoint_every", eval_every))
    sample_temp = float(cfg.get("sample_temperature", 0.8))
    sample_top_p = float(cfg.get("sample_top_p", 0.9))

    optimizer = optim.AdamW(learning_rate=peak_lr, weight_decay=float(cfg["weight_decay"]))
    rng = np.random.default_rng(int(cfg["seed"]))

    if resume_from is not None:
        weights, state, tstate, epoch_order = load_checkpoint(resume_from)
        optimizer.state = state
        step = int(tstate["step"])
        if max_steps is not None and max_steps < step:
            raise ValueError("Requested stop step precedes saved checkpoint")
        epoch = int(tstate["epoch"])
        batch_index = int(tstate["batch_index"])
        targets = int(tstate["targets"])
        train_seconds = float(tstate["train_seconds"])
        best_dev_bpb = tstate.get("best_dev_bpb")
        curve = list(tstate.get("curve", []))
        rng.bit_generator.state = tstate["np_rng_state"]
        mx.random.seed(int(cfg["seed"]) + step)
        if train_streamer is not None:
            if "streamer_state" not in tstate or epoch_order is None:
                raise ValueError("Checkpoint is missing the training data cursor")
            train_streamer.load_state_dict(tstate["streamer_state"], epoch_order)
    else:
        torch.manual_seed(int(cfg["seed"]))
        mx.random.seed(int(cfg["seed"]))
        weights = {k: mx.array(v.numpy()) for k, v in net.state_dict().items()}
        optimizer.init(weights)
        state = optimizer.state
        step = 0
        epoch = 1
        batch_index = 0
        targets = 0
        train_seconds = 0.0
        best_dev_bpb = None
        curve = []
        epoch_order = train_streamer.block_order if train_streamer is not None else rng.permutation(len(train_windows))

    def logits(params, ids):
        low = {k: v.astype(mx.bfloat16) for k, v in params.items()}
        return forward(low, ids, int(cfg["layers"]), int(cfg["heads"])).astype(mx.float32)

    def losses(params, batch):
        t = batch[:, 1:]
        return nn.losses.cross_entropy(logits(params, mx.maximum(batch[:, :-1], 0)), mx.maximum(t, 0))

    def objective(params, batch):
        valid = batch[:, 1:] >= 0
        return (losses(params, batch) * valid).sum() / valid.sum()

    grad_fn = mx.value_and_grad(objective)

    @mx.compile
    def update(params, opt_state, batch, lr_arr):
        optimizer.state = opt_state
        optimizer.learning_rate = lr_arr
        loss, grads = grad_fn(params, batch)
        grads, grad_norm = optim.clip_grad_norm(grads, max_norm=grad_clip_norm)
        params = optimizer.apply_gradients(grads, params)
        return params, optimizer.state, loss, grad_norm

    @mx.compile
    def eval_batch(params, batch):
        t = batch[:, 1:]
        ce = losses(params, batch)
        return (ce * (t >= 2)).sum(axis=1), (ce * (t == EOS)).sum(axis=1)

    result = dict(
        train=train_counts,
        development=dev_counts,
        parameters=sum(p.numel() for p in net.parameters()),
        schedule=dict(
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
            grad_clip_norm=grad_clip_norm,
            eval_every=eval_every,
            checkpoint_every=checkpoint_every,
            sample_temperature=sample_temp,
            sample_top_p=sample_top_p,
        ),
        curve=curve,
    )
    if curve:
        previous_best = min(curve, key=lambda point: point.get("selection_bpb", point["dev_bits_per_utf8_byte"]))
        result.update(best_step=previous_best["step"], best_dev_bits_per_utf8_byte=previous_best["dev_bits_per_utf8_byte"])
    profile = dict(batch_seconds=0.0, update_seconds=0.0, scalar_read_seconds=0.0,
                   checkpoint_seconds=0.0, evaluation_seconds=0.0, updates=0)
    result["invocation_profile"] = profile
    report["run"] = result

    def persist(path, weights, state, trainer_state, order):
        tick = time.perf_counter()
        checkpoint_writer(path, weights, state, trainer_state, order)
        profile["checkpoint_seconds"] += time.perf_counter() - tick

    def build_trainer_state() -> dict:
        st = dict(
            step=step,
            epoch=train_streamer.epoch if train_streamer is not None else epoch,
            batch_index=batch_index,
            targets=targets,
            train_seconds=train_seconds,
            best_dev_bpb=best_dev_bpb,
            np_rng_state=rng.bit_generator.state,
            curve=curve,
        )
        if train_streamer is not None:
            st["streamer_state"] = train_streamer.state_dict()
        return st

    def current_order() -> np.ndarray:
        return train_streamer.block_order if train_streamer is not None else epoch_order

    def evaluate(cur_step: int, cur_lr: float, last_train_loss: float | None = None, last_grad_norm: float | None = None):
        nonlocal best_dev_bpb
        tick = time.perf_counter()
        text_rows, eos_rows = [], []
        for i in range(0, len(dev_windows), batch_size):
            text_ce, eos_ce = eval_batch(weights, mx.array(dev_windows[i : i + batch_size]))
            text_rows.extend(np.array(text_ce).tolist())
            eos_rows.extend(np.array(eos_ce).tolist())
        nll, eos_nll = math.fsum(text_rows), math.fsum(eos_rows)
        denominator = dev_counts["bytes"] * math.log(2)
        dev_bpb = nll / denominator

        greedy_samples = {}
        sampled_samples = {}
        for p_idx, prompt in enumerate(cfg["prompts"]):
            greedy_samples[prompt] = generate_completion(
                logits, weights, tokenizer, prompt, int(cfg["context"]), int(cfg["sample_tokens"]),
                temperature=0.0,
            )
            sample_rng = np.random.default_rng(int(cfg["seed"]) * 10000 + cur_step * 100 + p_idx)
            sampled_samples[prompt] = generate_completion(
                logits, weights, tokenizer, prompt, int(cfg["context"]), int(cfg["sample_tokens"]),
                temperature=sample_temp, top_p=sample_top_p, rng=sample_rng,
            )

        entry = dict(
            step=cur_step,
            epoch=epoch if train_streamer is not None or batch_index > 0 or cur_step == 0 else epoch - 1,
            targets=targets,
            lr=cur_lr,
            last_train_loss=last_train_loss,
            last_grad_norm=last_grad_norm,
            dev_text_nll_nats=nll,
            dev_eos_nll_nats=eos_nll,
            dev_bits_per_utf8_byte=dev_bpb,
            dev_bits_per_utf8_byte_including_eos=(nll + eos_nll) / denominator,
            dev_nats_per_text_token=nll / dev_counts["text_tokens"],
            dev_nats_per_eos=eos_nll / dev_counts["eos"],
            train_seconds=train_seconds,
            evaluation_seconds=time.perf_counter() - tick,
            greedy=greedy_samples,
            sampled=sampled_samples,
        )
        score = dev_bpb
        if chat_dev is not None:
            chat_windows, chat_counts = chat_dev
            chat_nll = 0.0
            for i in range(0, len(chat_windows), batch_size):
                text_ce, _ = eval_batch(weights, mx.array(chat_windows[i : i + batch_size]))
                chat_nll += math.fsum(np.array(text_ce).tolist())
            chat_bpb = chat_nll / (chat_counts["bytes"] * math.log(2))
            score = (dev_bpb + chat_bpb) / 2
            entry.update(chat_dev_bpb=chat_bpb, selection_bpb=score)
        entry["evaluation_seconds"] = time.perf_counter() - tick
        profile["evaluation_seconds"] += entry["evaluation_seconds"]
        curve.append(entry)
        result.update(
            train_seconds=train_seconds,
            elapsed_seconds=time.perf_counter() - started,
            mx_peak_memory_bytes=mx.get_peak_memory(),
        )
        if best_dev_bpb is None or score < best_dev_bpb:
            best_dev_bpb = score
            result["best_dev_bits_per_utf8_byte"] = dev_bpb
            result["best_step"] = cur_step
            persist(model_dir / "checkpoints" / "best", weights, state, build_trainer_state(), current_order())
        save_report()
        print(
            f"[step {cur_step}/{total_steps}] lr={cur_lr:.6f} dev_bpb={dev_bpb:.4f} "
            f"dev_bpb_eos={(nll + eos_nll) / denominator:.4f} train_s={train_seconds:.2f}",
            flush=True,
        )
        return entry

    if step == 0 and not curve and (deadline is None or time.monotonic() < deadline):
        evaluate(0, cosine_lr(0, total_steps, peak_lr, min_lr, warmup_steps))

    stop_step = min(total_steps, max_steps) if max_steps is not None else total_steps
    last_loss_val: float | None = None
    last_gnorm_val: float | None = None

    sample_time = time.monotonic()
    sample_targets = targets
    sample_step = step
    while step < stop_step and (deadline is None or time.monotonic() < deadline):
        batch_start = time.perf_counter()
        if train_streamer is not None:
            batch = train_streamer.next_batch()
            epoch = train_streamer.epoch
        else:
            if batch_index >= len(train_windows):
                epoch += 1
                batch_index = 0
                epoch_order = rng.permutation(len(train_windows))
            batch = train_windows[epoch_order[batch_index : batch_index + batch_size]]
            batch_index += batch_size

        profile["batch_seconds"] += time.perf_counter() - batch_start
        lr_val = cosine_lr(step, total_steps, peak_lr, min_lr, warmup_steps)
        lr_arr = mx.array(lr_val, dtype=mx.float32)

        tick = time.perf_counter()
        weights, state, loss, gnorm = update(weights, state, mx.array(batch), lr_arr)
        mx.eval(weights, state, loss, gnorm)
        elapsed_update = time.perf_counter() - tick
        train_seconds += elapsed_update
        profile["update_seconds"] += elapsed_update
        scalar_start = time.perf_counter()

        last_loss_val = float(loss.item())
        last_gnorm_val = float(gnorm.item())
        profile["scalar_read_seconds"] += time.perf_counter() - scalar_start
        profile["updates"] += 1
        targets += int((batch[:, 1:] >= 0).sum())
        step += 1

        now = time.monotonic()
        if profile["updates"] == 1 or now - sample_time >= 25 or step == stop_step:
            duration = now - sample_time
            print(f"  mlx step={step} targets={targets} active={mx.get_active_memory()} "
                  f"cache={mx.get_cache_memory()} peak={mx.get_peak_memory()} "
                  f"tokens_s={(targets - sample_targets) / duration:.1f} "
                  f"ms_update={1000 * duration / (step - sample_step):.1f} ts={int(time.time())}",
                  flush=True)
            sample_time, sample_targets, sample_step = now, targets, step

        if profile["updates"] == 1 or step % 500 == 0:
            print(
                f"  progress step={step}/{total_steps} lr={lr_val:.6f} loss={last_loss_val:.4f} "
                f"grad_norm={last_gnorm_val:.3f} targets={targets:,} train_s={train_seconds:.2f}",
                flush=True,
            )

        if eval_every > 0 and step % eval_every == 0 and step < stop_step:
            evaluate(step, lr_val, last_loss_val, last_gnorm_val)

        if checkpoint_every > 0 and step % checkpoint_every == 0 and step < stop_step:
            persist(model_dir / "checkpoints" / "latest", weights, state, build_trainer_state(), current_order())

    # Final eval + latest checkpoint
    final_lr = cosine_lr(max(0, step - 1), total_steps, peak_lr, min_lr, warmup_steps)
    time_expired = deadline is not None and time.monotonic() >= deadline
    if not time_expired and (not curve or curve[-1]["step"] != step):
        evaluate(step, final_lr, last_loss_val, last_gnorm_val)
    result.update(step=step, targets=targets, train_seconds=train_seconds,
                  deadline_reached=time_expired, mx_peak_memory_bytes=mx.get_peak_memory())
    persist(model_dir / "checkpoints" / "latest", weights, state, build_trainer_state(), current_order())

    if step >= total_steps:
        net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})
        torch.save(net.state_dict(), model_dir / "final.pt")
        result["complete"] = True
    result["elapsed_seconds"] = time.perf_counter() - started
    result["deadline_reached"] = deadline is not None and time.monotonic() >= deadline
    result["stop_reason"] = ("target_reached" if step >= total_steps else
                             "wall_budget" if result["deadline_reached"] else "step_limit")
    save_report()

    mx.clear_cache()
    return result
