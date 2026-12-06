"""Check four-source rollover, checkpoint publication and two MLX checkpoint generations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import train_overnight_mlx as runner


def check_rollovers(cfg):
    original = runner.MultiSourceShardStreamer(cfg["sources"], cfg["context"], cfg["seed"])
    # Cross an epoch in every source before saving and cross a shard after restoring.
    for stream in original.streamers:
        stream.shard_pos = len(stream.shard_order) - 1
        stream._prepare_shard()
        stream.block_pos = len(stream.block_order)
    original.next_batch()
    for stream in original.streamers:
        stream.block_pos = len(stream.block_order) - 1
    restored = runner.MultiSourceShardStreamer(cfg["sources"], cfg["context"], cfg["seed"])
    restored.load_state_dict(original.state_dict(), original.block_order.copy())
    for _ in range(32):
        np.testing.assert_array_equal(original.next_batch(), restored.next_batch())
    assert original.state_dict() == restored.state_dict()
    np.testing.assert_array_equal(original.block_order, restored.block_order)


def check_interrupted_publication():
    with tempfile.TemporaryDirectory() as temp:
        latest = Path(temp) / "latest"

        def write_marker(generation, *args):
            (generation / "marker").write_text("committed")

        def fail_mid_save(generation, *args):
            (generation / "marker").write_text("incomplete")
            raise OSError("simulated checkpoint write failure")

        with patch.object(runner, "save_checkpoint", side_effect=write_marker):
            runner.publish_checkpoint(latest, None, None, {}, None)
        committed = latest.resolve()
        with patch.object(runner, "save_checkpoint", side_effect=fail_mid_save):
            try:
                runner.publish_checkpoint(latest, None, None, {}, None)
            except OSError as error:
                assert str(error) == "simulated checkpoint write failure"
            else:
                raise AssertionError("Expected checkpoint failure")
        assert latest.resolve() == committed
        assert (latest / "marker").read_text() == "committed"


def check_roundtrip(checkpoint):
    """Compare tensors and cursors before saving and immediately after loading."""
    weights, optimizer, state, order = runner.load_checkpoint(checkpoint)
    with tempfile.TemporaryDirectory() as directory:
        latest = Path(directory) / "latest"
        runner.publish_checkpoint(latest, weights, optimizer, state, order)
        loaded, moments, metadata, permutation = runner.load_checkpoint(latest)
        assert metadata == state
        np.testing.assert_array_equal(permutation, order)
        assert set(weights) == set(loaded) and set(optimizer) == set(moments)
        for name in weights:
            np.testing.assert_array_equal(np.asarray(weights[name]), np.asarray(loaded[name]))
            for moment in ("m", "v"):
                np.testing.assert_array_equal(np.asarray(optimizer[name][moment]), np.asarray(moments[name][moment]))
        for name in ("learning_rate", "step"):
            np.testing.assert_array_equal(np.asarray(optimizer[name]), np.asarray(moments[name]))
    print(f"PASS: exact serialization of {len(weights)} parameter tensors, AdamW state and all cursors at step {state['step']}.")


def compare_checkpoints(reference, resumed):
    states = [json.loads((path / "trainer_state.json").read_text()) for path in (reference, resumed)]
    original, restored = states
    for field in ("config_sha256", "step", "batch_index", "epoch", "targets", "np_rng_state", "streamer_state"):
        assert original[field] == restored[field], field
    np.testing.assert_array_equal(np.load(reference / "epoch_order.npy"), np.load(resumed / "epoch_order.npy"))
    differences = {"weights": 0.0, "m": 0.0, "v": 0.0}
    max_key_bias = max_other_weight = 0.0
    for file in ("weights.npz", "optimizer.npz"):
        with np.load(reference / file) as left, np.load(resumed / file) as right:
            assert set(left.files) == set(right.files)
            for key in left.files:
                a, b = left[key], right[key]
                assert a.shape == b.shape and a.dtype == b.dtype
                if key.startswith("__"):
                    np.testing.assert_array_equal(a, b)
                    if key == "__step__":
                        assert int(a.item()) == original["step"]
                    continue
                group = key.split("::")[0] if file == "optimizer.npz" else "weights"
                delta = float(np.max(np.abs(a - b)))
                assert np.isfinite(delta), key
                if file == "weights.npz":
                    if key.endswith(".self_attn.in_proj_bias"):
                        query, key_bias, value = np.split(a - b, 3)
                        max_key_bias = max(max_key_bias, float(np.abs(key_bias).max()))
                        max_other_weight = max(max_other_weight, float(np.abs(query).max()), float(np.abs(value).max()))
                    else:
                        max_other_weight = max(max_other_weight, delta)
                differences[group] = max(differences[group], delta)
    a, b = original["curve"][-1], restored["curve"][-1]
    assert a["step"] == b["step"] == original["step"]
    metric_deltas = {name: abs(a[name] - b[name]) for name in ("dev_bits_per_utf8_byte", "chat_dev_bpb", "selection_bpb")}
    summary = dict(step=original["step"], targets=original["targets"], source_count=len(original["streamer_state"]),
                   exact_cursors_orders_rng=True, max_abs_difference=differences, max_key_bias=max_key_bias,
                   max_other_weight=max_other_weight, dev_bpb_differences=metric_deltas)
    print(json.dumps(summary, indent=2), flush=True)
    # Use the existing MLX verifier's bf16 tolerance for weights and optimizer moments.
    assert max(differences.values()) < 5e-3, f"Strict parameter or AdamW tolerance exceeded: {differences}"
    assert max(metric_deltas.values()) < 1e-3, f"Validation metrics exceed tolerance: {metric_deltas}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=runner.ROOT / "configs/mlx_overnight_10l_21m.json")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("UNINTERRUPTED", "RESUMED"))
    parser.add_argument("--roundtrip", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    check_rollovers(json.loads(args.config.read_text()))
    check_interrupted_publication()
    print("PASS: 32 successive batches match across four source rollovers; interrupted save retained prior generation.")
    if args.roundtrip:
        check_roundtrip(args.roundtrip)
    if args.compare:
        compare_checkpoints(*args.compare)
        print("PASS: uninterrupted and resumed checkpoints agree.")
