"""Small in-memory smoke trainer. Each input line is an independent example."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

EOS = 256
WINDOW = 256


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(EOS + 1, 64)
        self.position = nn.Embedding(WINDOW, 64)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(64, 4, 256, dropout=0, batch_first=True,
                                       activation="gelu", norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(64)

    def forward(self, ids):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)
        hidden = self.token(ids) + self.position(positions)
        mask = torch.ones(length, length, device=ids.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask, is_causal=True)
        return F.linear(self.norm(hidden), self.token.weight)


def examples(path, post_training):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if post_training:
            item = json.loads(line)
            prefix = f"Context: {item['context']}\nIntent: {item['intent']}\nReply: ".encode()
            reply = item["reply"].encode()
            if not reply or len(prefix) + len(reply) > WINDOW:
                raise ValueError("Smoke replies must be nonempty and fit the context window")
            ids = [*prefix, *reply, EOS]
            rows.append((ids[:-1], [-100] * (len(prefix) - 1) + [*reply, EOS]))
        else:
            ids = [*line.encode(), EOS]
            for start in range(0, len(ids) - 1, WINDOW):
                chunk = ids[start:start + WINDOW + 1]
                rows.append((chunk[:-1], chunk[1:]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--post-train-from", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    rows = examples(args.input, args.post_train_from is not None)
    if len(rows) < world or args.steps < 1:
        parser.error("Need at least one example per process and one training step")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        torch.manual_seed(42)
        model = Decoder().to(device)
        if args.post_train_from:
            model.load_state_dict(torch.load(args.post_train_from, map_location=device, weights_only=True))
        trainer = model
        if world > 1:
            trainer = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
        optimizer = torch.optim.AdamW(trainer.parameters(), lr=0.0003)
        for step in range(args.steps):
            inputs, targets = rows[(step * world + rank) % len(rows)]
            logits = trainer(torch.tensor([inputs], device=device))
            loss = F.cross_entropy(logits[0], torch.tensor(targets, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"steps={args.steps} processes={world} final_rank0_loss={loss.item():.3f} checkpoint={args.output}")
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
