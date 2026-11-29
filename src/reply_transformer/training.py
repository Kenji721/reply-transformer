"""Small in-memory smoke trainer. Each input line is an independent example."""
import argparse
import os
import platform
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .config import SEED, WINDOW
from .data import examples
from .models import Decoder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--post-train-from", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--backend", choices=("mlx", "pytorch"))
    args = parser.parse_args(argv)
    return train(args, parser)


def train(args, parser):
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    backend = args.backend or ("mlx" if apple_silicon and world == 1 else "pytorch")
    if backend == "mlx":
        if not apple_silicon or world != 1:
            parser.error("MLX requires single-process training on an Apple silicon Mac")
        import mlx.core as mx
        from . import mlx_training

    rows = examples(args.input, args.post_train_from is not None)
    if len(rows) < world or args.steps < 1:
        parser.error("Need at least one example per process and one training step")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        torch.manual_seed(SEED)
        model = Decoder().to(device)
        if args.post_train_from:
            model.load_state_dict(torch.load(args.post_train_from, map_location=device, weights_only=True))
        trainer = model
        if world > 1:
            trainer = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
        learning_rate = 0.0003
        tracking = rank == 0 and bool(os.getenv("MLFLOW_TRACKING_URI"))
        with ExitStack() as stack:
            if tracking:
                import mlflow

                mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "reply-transformer"))
                stack.enter_context(mlflow.start_run())
                mlflow.log_params({
                    "stage": "post-training" if args.post_train_from else "pretraining",
                    "steps": args.steps, "processes": world, "seed": SEED,
                    "learning_rate": learning_rate, "window": WINDOW,
                    "backend": backend, "device": "metal" if backend == "mlx" else device.type, "torch_version": str(torch.__version__),
                    "hardware": mx.device_info()["device_name"] if backend == "mlx" else (
                        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"),
                })
                if backend == "mlx":
                    mlflow.log_params({"mlx_version": mx.__version__})
            if backend == "mlx":
                final_loss = mlx_training.train(model, rows, args.steps, learning_rate,
                                                mlflow.log_metric if tracking else None)
            else:
                optimizer = torch.optim.AdamW(trainer.parameters(), lr=learning_rate)
                for step in range(args.steps):
                    inputs, targets = rows[(step * world + rank) % len(rows)]
                    logits = trainer(torch.tensor([inputs], device=device))
                    loss = F.cross_entropy(logits[0], torch.tensor(targets, device=device))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if tracking:
                        mlflow.log_metric("train_loss_rank0", loss.item(), step=step + 1)
                final_loss = loss.item()
            if rank == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), args.output)
                print(f"backend={backend} steps={args.steps} processes={world} final_rank0_loss={final_loss:.3f} checkpoint={args.output}")
        return final_loss
    finally:
        if world > 1:
            dist.destroy_process_group()
