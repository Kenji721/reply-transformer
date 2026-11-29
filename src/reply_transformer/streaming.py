"""Memory-mapped on-disk token shard streamer for resumable MLX/PyTorch training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ShardStreamer:
    """Streams `(context + 1)` token windows from memory-mapped `uint16` shards.

    Zero full-corpus RAM loading: only one shard's memmap view is touched at a time.
    Supports exact state save/restore (`state_dict` / `load_state_dict`) for
    resumable training checkpoints.
    """

    def __init__(
        self,
        manifest_path: Path,
        context: int,
        batch_size: int,
        seed: int = 42,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.shard_dir = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.context = int(context)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        self.shard_entries = self.manifest["shards"]
        if not self.shard_entries:
            raise ValueError(f"No shards listed in {self.manifest_path}")

        self.shard_paths = [self.shard_dir / entry["file"] for entry in self.shard_entries]
        self.total_tokens = int(self.manifest["counts"]["train_total_tokens"])
        self.rng = np.random.default_rng(self.seed)

        self.epoch = 1
        self.shard_order: list[int] = []
        self.shard_pos = 0
        self.block_order: np.ndarray = np.empty(0, dtype=np.int64)
        self.block_pos = 0
        self._current_mmap: np.memmap | None = None
        self._current_shard_idx: int = -1

        self._start_epoch(1)

    def _open_shard(self, shard_idx: int) -> np.memmap:
        if self._current_shard_idx != shard_idx or self._current_mmap is None:
            self._current_mmap = np.memmap(self.shard_paths[shard_idx], dtype=np.uint16, mode="r")
            self._current_shard_idx = shard_idx
        return self._current_mmap

    def _start_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.shard_order = self.rng.permutation(len(self.shard_paths)).tolist()
        self.shard_pos = 0
        self._prepare_shard()

    def _prepare_shard(self) -> None:
        shard_idx = self.shard_order[self.shard_pos]
        arr = self._open_shard(shard_idx)
        n_blocks = (len(arr) - 1) // self.context
        if n_blocks <= 0:
            raise ValueError(f"Shard {self.shard_paths[shard_idx]} too short for context={self.context}")
        self.block_order = self.rng.permutation(n_blocks).astype(np.int64)
        self.block_pos = 0

    def next_batch(self) -> np.ndarray:
        """Return an `int32` array of shape `(batch_size, context + 1)`."""
        rows = np.empty((self.batch_size, self.context + 1), dtype=np.int32)
        filled = 0
        while filled < self.batch_size:
            if self.block_pos >= len(self.block_order):
                self.shard_pos += 1
                if self.shard_pos >= len(self.shard_order):
                    self._start_epoch(self.epoch + 1)
                else:
                    self._prepare_shard()

            shard_idx = self.shard_order[self.shard_pos]
            arr = self._open_shard(shard_idx)
            take = min(self.batch_size - filled, len(self.block_order) - self.block_pos)
            starts = self.block_order[self.block_pos : self.block_pos + take] * self.context
            for i, s in enumerate(starts):
                rows[filled + i] = arr[int(s) : int(s) + self.context + 1]
            self.block_pos += take
            filled += take
        return rows

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "shard_order": list(self.shard_order),
            "shard_pos": self.shard_pos,
            "block_pos": self.block_pos,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict, block_order: np.ndarray) -> None:
        self.epoch = int(state["epoch"])
        self.shard_order = [int(x) for x in state["shard_order"]]
        self.shard_pos = int(state["shard_pos"])
        self.block_pos = int(state["block_pos"])
        self.rng.bit_generator.state = state["rng_state"]
        self.block_order = np.asarray(block_order, dtype=np.int64)
        self._current_shard_idx = -1
        self._current_mmap = None
