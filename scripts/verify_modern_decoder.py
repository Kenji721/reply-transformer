#!/usr/bin/env python3
"""Verify the 176.2M ModernDecoder locally on Apple Silicon (or CPU/CUDA).

Checks:
1. Exact parameter count (176,198,400) and weight tying (`lm_head.weight is token.weight`).
2. Strict causal masking (perturbing a future token changes earlier logits by 0.0).
3. Masked-reply BF16 forward/backward/AdamW step at full 1,024 context with activation
   checkpointing (verifying local 16 GB M4 Step 9 SFT feasibility).
4. Atomic checkpoint save -> fresh-model reload round trip (bit-exact weights and logits).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig  # noqa: E402


def main() -> None:
    cfg_data = json.loads((ROOT / "configs/runpod_176m_4b.json").read_text(encoding="utf-8"))
    mcfg = ModernDecoderConfig.from_dict(cfg_data["model"])

    torch.manual_seed(42)
    model = ModernDecoder(mcfg)
    total_params = model.num_parameters()
    groups = model.param_groups(weight_decay=0.1)
    decay_params = sum(p.numel() for p in groups[0]["params"])
    no_decay_params = sum(p.numel() for p in groups[1]["params"])

    print(f"config: {mcfg.layers}L d={mcfg.width} h={mcfg.heads} ff={mcfg.ff_width} V={mcfg.vocab_size} ctx={mcfg.context}")
    print(f"parameters: total={total_params:,} | decay(2D)={decay_params:,} | no_decay(1D)={no_decay_params:,}")
    assert total_params == 176_198_400, f"Expected 176,198,400 params, got {total_params}"
    assert decay_params + no_decay_params == total_params
    assert model.lm_head.weight is model.token.weight, "Embeddings must be tied"

    # 1. Strict causality test on a 2-layer mini model (fast exact FP32 check on CPU)
    mini_cfg = ModernDecoderConfig(vocab_size=256, context=64, width=128, heads=4, layers=2, ff_width=256)
    mini = ModernDecoder(mini_cfg).eval()
    x1 = torch.randint(2, 256, (1, 32))
    x2 = x1.clone()
    x2[0, 16:] = (x2[0, 16:] + 7) % 254 + 2
    with torch.no_grad():
        y1 = mini(x1)
        y2 = mini(x2)
    prefix_diff = (y1[:, :16] - y2[:, :16]).abs().max().item()
    suffix_diff = (y1[:, 16:] - y2[:, 16:]).abs().max().item()
    print(f"causality check: max_prefix_diff={prefix_diff:.3e} | max_suffix_diff={suffix_diff:.3e}")
    assert prefix_diff == 0.0, f"Future token leaked into prefix: {prefix_diff}"
    assert suffix_diff > 0.0, "Perturbed suffix produced identical logits"

    # 2. Local device masked-reply step at full 1,024 context (simulating Step 9 SFT on Mac)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"selected device: {device}")

    model = model.to(device)
    model.gradient_checkpointing = True
    model.train()

    optimizer = torch.optim.AdamW(
        model.param_groups(weight_decay=0.1),
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    # Synthetic 1x1024 reply example: 960 context+intent prompt tokens masked (-100), 64 reply targets
    ids = torch.randint(2, mcfg.vocab_size, (1, mcfg.context), device=device)
    targets = torch.full((1, mcfg.context), -100, dtype=torch.long, device=device)
    targets[:, -64:] = torch.randint(1, mcfg.vocab_size, (1, 64), device=device)

    use_bf16 = device.type in ("cuda", "mps")
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits, loss_before = model(ids, targets)
    loss_before.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
        alloc_mib = torch.mps.current_allocated_memory() / (1024**2)
        driver_mib = torch.mps.driver_allocated_memory() / (1024**2)
    elif device.type == "cuda":
        torch.cuda.synchronize()
        alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
        driver_mib = torch.cuda.max_memory_reserved() / (1024**2)
    else:
        alloc_mib = driver_mib = 0.0
    step_s = time.perf_counter() - t0

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss_after = model(ids, targets)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    print(
        f"1x1024 masked-reply step ({'bf16' if use_bf16 else 'fp32'} + grad_ckpt): "
        f"loss_before={loss_before.item():.4f} -> loss_after={loss_after.item():.4f} | "
        f"grad_norm={grad_norm:.4f} | step_time={step_s:.2f}s | "
        f"mem_alloc={alloc_mib:.1f} MiB | mem_driver={driver_mib:.1f} MiB"
    )
    assert torch.isfinite(loss_before) and torch.isfinite(loss_after)
    assert loss_after.item() < loss_before.item(), "Single update on fixed batch did not reduce loss"

    # 3. Checkpoint save -> fresh reload round-trip verification
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "modern_176m_smoke.pt"
        payload = {
            "model_config": mcfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
        }
        t_save = time.perf_counter()
        torch.save(payload, ckpt_path)
        save_s = time.perf_counter() - t_save
        ckpt_mib = ckpt_path.stat().st_size / (1024**2)

        t_load = time.perf_counter()
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        reloaded = ModernDecoder(ModernDecoderConfig.from_dict(loaded["model_config"])).eval()
        reloaded.load_state_dict(loaded["model_state"])
        load_s = time.perf_counter() - t_load

        max_w_diff = max(
            (p1.detach().cpu() - p2.detach().cpu()).abs().max().item()
            for p1, p2 in zip(model.parameters(), reloaded.parameters())
        )
        # Check CPU logits match between original (moved to CPU) and reloaded
        test_ids = ids[:, :32].detach().cpu()
        model_cpu = model.eval().to("cpu")
        with torch.no_grad():
            max_logit_diff = (model_cpu(test_ids) - reloaded(test_ids)).abs().max().item()

    print(
        f"checkpoint round-trip: size={ckpt_mib:.1f} MiB | save={save_s:.2f}s | load={load_s:.2f}s | "
        f"max_weight_diff={max_w_diff:.3e} | max_logit_diff={max_logit_diff:.3e}"
    )
    assert max_w_diff == 0.0 and max_logit_diff == 0.0
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
