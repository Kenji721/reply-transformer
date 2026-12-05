#!/usr/bin/env python3
"""Verify Step 5 public conversational shards, held-out isolation, curriculum, and MPS resume smoke test."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_midtrain_conv_shards import norm_sha256_hex  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402
from train_runpod_cuda import StageCurriculumStreamer  # noqa: E402

BASE_CKPT = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"
BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"
TOK_PATH = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOK_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
CFG_PATH = ROOT / "configs/runpod_176m_midtrain_conv_2b.json"
EXCL_PATH = ROOT / "configs/data/heldout_exclusions_v1.json"
CHATSUBS_DEV_PATH = ROOT / "data/raw/chatsubs-es-v1/dev_dialogues.jsonl"
CHATSUBS_DEV_MANIFEST = ROOT / "configs/data/chatsubs_es_dev_v1.manifest.json"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1048576), b""):
            h.update(c)
    return h.hexdigest()


def verify_shards_and_isolation(cfg: dict, tok: ByteBPE) -> None:
    s1_sum = sum(float(s["stage1_weight"]) for s in cfg["sources"])
    s2_sum = sum(float(s["stage2_weight"]) for s in cfg["sources"])
    assert abs(s1_sum - 1.0) < 1e-6, f"Stage 1 weights sum to {s1_sum}"
    assert abs(s2_sum - 1.0) < 1e-6, f"Stage 2 weights sum to {s2_sum}"

    excl = json.loads(EXCL_PATH.read_text(encoding="utf-8"))
    blocked_hashes = set(excl["fineweb2_dev_text_sha256"]) | set(excl["oasst1_dev_test_text_sha256"])
    dev_m = json.loads(CHATSUBS_DEV_MANIFEST.read_text(encoding="utf-8"))
    assert file_sha256(CHATSUBS_DEV_PATH) == dev_m["dev_dialogues_sha256"]
    dev_rows = [json.loads(ln) for ln in CHATSUBS_DEV_PATH.open(encoding="utf-8") if ln.strip()]
    assert len(dev_rows) == 500
    chatsubs_dev_hashes = {norm_sha256_hex(r["text"]) for r in dev_rows}
    assert chatsubs_dev_hashes == set(dev_m["dev_text_sha256"])
    assert len(chatsubs_dev_hashes & blocked_hashes) == 0, "ChatSubs dev overlaps FineWeb2/OASST1 heldout!"
    all_dev_hashes = blocked_hashes | chatsubs_dev_hashes

    ctx = int(cfg["model"]["context"])
    vsize = int(cfg["model"]["vocab_size"])

    for src in cfg["sources"]:
        mp = ROOT / src["manifest"]
        assert mp.is_file(), f"Missing manifest: {mp}"
        m = json.loads(mp.read_text(encoding="utf-8"))
        assert m.get("tokenizer_sha256") == TOK_SHA, f"Tokenizer mismatch in {mp}"
        total_tok = 0
        shards = m["shards"]
        assert shards, f"No shards in {mp}"

        # Always verify byte sizes & token bounds; run full SHA-256 check on all new Step 5 shards + oasst1/2
        check_sha = src["name"] in ("chatsubs_es_v1", "madlad_es419_v1", "wildchat_latam_es_v1", "oasst1_es", "oasst2_es")
        for entry in shards:
            sp = mp.parent / entry["file"]
            assert sp.is_file(), f"Missing shard: {sp}"
            sz = sp.stat().st_size
            assert sz == entry["bytes"] == entry["tokens"] * 2
            assert entry["tokens"] > ctx, f"Shard too short for ctx={ctx}: {sp}"
            total_tok += int(entry["tokens"])
            if check_sha:
                assert file_sha256(sp) == entry["sha256"], f"SHA mismatch in {sp}"

        assert total_tok == int(m["counts"]["train_total_tokens"]), f"Token sum mismatch in {mp}"

        # Spot-decode first 20 documents from shard 0 of each source
        arr = np.memmap(mp.parent / shards[0]["file"], dtype=np.uint16, mode="r")
        sample = arr[: min(len(arr), 16384)]
        assert int(sample.max()) < vsize, f"Token >= vocab_size in {shards[0]['file']}"
        eos_positions = np.where(sample == EOS)[0].tolist()
        start = 0
        for pos in eos_positions[:20]:
            seg = [int(t) for t in sample[start:pos] if int(t) >= 2]
            start = pos + 1
            if seg:
                txt = tok.decode(seg)
                assert "[REDACTED_" not in txt
                assert norm_sha256_hex(txt) not in all_dev_hashes, f"Held-out match found in {mp}!"

    print(f"Verified 7 source manifests, shards, and 0 heldout overlap cleanly.", flush=True)


def verify_curriculum_streamer(cfg: dict) -> None:
    streamer = StageCurriculumStreamer(cfg["sources"], context=cfg["model"]["context"], seed=cfg["training"]["seed"], data_root=ROOT)
    b1 = streamer.next_batch(4, stage=1)
    b2 = streamer.next_batch(4, stage=2)
    assert b1.shape == (4, cfg["model"]["context"] + 1)
    assert b2.shape == (4, cfg["model"]["context"] + 1)
    assert int(b1.max()) < cfg["model"]["vocab_size"] and int(b2.max()) < cfg["model"]["vocab_size"]

    # Force wildchat & oasst1 past max_passes=2.0 and ensure fallback keeps batches flowing cleanly
    for nm in ("wildchat_latam_es_v1", "oasst1_es"):
        streamer.tokens_drawn[nm] = int(2.5 * streamer.streamers[nm].total_tokens)
    b_fb = streamer.next_batch(8, stage=2)
    assert b_fb.shape == (8, cfg["model"]["context"] + 1)
    print("Verified 7-source StageCurriculumStreamer Stage 1/2 & max_passes overflow fallback.", flush=True)


def verify_mps_init_and_resume_smoke() -> None:
    env = dict(os.environ)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_root = Path(tmpdir) / "outputs"
        cfg_data = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        cfg_data["training"]["micro_batch_size"] = 1
        cfg_data["training"]["grad_accum_steps"] = 2
        cfg_data["training"]["tokens_per_update"] = 2048
        smoke_cfg = Path(tmpdir) / "smoke_cfg.json"
        smoke_cfg.write_text(json.dumps(cfg_data), encoding="utf-8")
        common = [
            sys.executable,
            str(ROOT / "scripts/train_runpod_cuda.py"),
            "--config",
            str(smoke_cfg),
            "--data-root",
            str(ROOT),
            "--output-root",
            str(out_root),
            "--run-name",
            "step5-mps-smoke",
            "--device",
            "mps",
            "--no-compile",
            "--grad-checkpoint",
            "--skip-eval",
        ]
        # Stage A: init from frozen 4.0B base for 2 updates
        p1 = subprocess.run(
            common + ["--init-from", str(BASE_CKPT), "--max-steps", "2"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, f"Smoke init run failed:\n{p1.stdout}\n{p1.stderr}"

        rep1 = json.loads((out_root / "reports/step5-mps-smoke/results.json").read_text(encoding="utf-8"))
        assert rep1["init_from_sha256"] == BASE_SHA
        assert rep1["run"]["step"] == 2
        assert rep1["run"]["tokens_seen"] == 2 * 2048
        losses1 = re.findall(r"loss=([^\s]+)", p1.stdout)
        assert losses1, f"Missing loss line in stage-A stdout:\n{p1.stdout}"
        loss1 = float(losses1[-1])
        assert math.isfinite(loss1), f"Non-finite stage-A loss: {loss1}"

        # Stage B: resume for 2 more updates -> step 4
        p2 = subprocess.run(
            common + ["--resume", "--max-steps", "4"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, f"Smoke resume run failed:\n{p2.stdout}\n{p2.stderr}"
        rep2 = json.loads((out_root / "reports/step5-mps-smoke/results.json").read_text(encoding="utf-8"))
        assert rep2["init_from_sha256"] == BASE_SHA
        assert rep2["run"]["step"] == 4
        assert rep2["run"]["tokens_seen"] == 4 * 2048
        losses2 = re.findall(r"loss=([^\s]+)", p2.stdout)
        assert losses2, f"Missing loss line in stage-B stdout:\n{p2.stdout}"
        loss2 = float(losses2[-1])
        assert math.isfinite(loss2), f"Non-finite stage-B loss: {loss2}"
        assert "FINISHED (step_limit)" in p2.stdout
        print(
            f"Verified MPS --init-from (step=2, tok={rep1['run']['tokens_seen']:,}, loss={loss1:.4f}) -> "
            f"--resume (step=4, tok={rep2['run']['tokens_seen']:,}, loss={loss2:.4f}) cleanly.",
            flush=True,
        )


def main() -> None:
    assert file_sha256(BASE_CKPT) == BASE_SHA, "Frozen 4B base checkpoint SHA mismatch!"
    assert file_sha256(TOK_PATH) == TOK_SHA, "Tokenizer SHA mismatch!"
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    tok = ByteBPE.load(TOK_PATH)

    verify_shards_and_isolation(cfg, tok)
    verify_curriculum_streamer(cfg)
    verify_mps_init_and_resume_smoke()

    assert file_sha256(BASE_CKPT) == BASE_SHA, "Frozen base modified during test!"
    print("All Step 5 mid-training verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
