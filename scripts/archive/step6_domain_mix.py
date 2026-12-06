#!/usr/bin/env python3
"""Step 6: Test 10% OASST1 Spanish + 90% FineWeb2 domain mix vs. 100% FineWeb2.

Uses frozen `byte_bpe_8k_v2.json` (vocab 8,192), 4L·d256·8H·ctx128 decoder (5.29M params),
seed 42, 6,104 updates (25,001,984 tokens). Evaluates BOTH pure FineWeb2 (`step5-bpe-8k-25m`)
and the 90/10 mix (`step6-mix-10pct-oasst-25m`) on:
  1. Web dev: 800 fixed FineWeb2 Spanish dev docs
  2. Public chat-like dev: 10% held-out OASST1 Spanish conversation trees
  3. Private WhatsApp dev (counts/bpb only, saved in `private/reports/`, zero text leaked)
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
import json
import math
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.mlx_training import forward, load_checkpoint, train_lm  # noqa: E402
from reply_transformer.models import Decoder  # noqa: E402
from reply_transformer.streaming import ShardStreamer  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402
from train_mlx_lm import build_windows, split_docs  # noqa: E402
from whatsapp_inventory import load_chats  # noqa: E402


class MixedShardStreamer:
    """Mixes two ShardStreamers inside every batch (e.g., 29 web + 3 chat = 9.375% chat)."""

    def __init__(self, primary_manifest: Path, secondary_manifest: Path, context: int, batch_size: int, secondary_rows: int, seed: int = 42) -> None:
        self.primary_rows = batch_size - secondary_rows
        self.secondary_rows = secondary_rows
        self.primary = ShardStreamer(primary_manifest, context, self.primary_rows, seed=seed)
        self.secondary = ShardStreamer(secondary_manifest, context, self.secondary_rows, seed=seed + 1000)
        self.total_tokens = self.primary.total_tokens + self.secondary.total_tokens
        self.epoch = 1
        self.block_order = self.primary.block_order
        self.manifest = {
            "counts": {
                "primary_tokens": self.primary.total_tokens,
                "secondary_tokens": self.secondary.total_tokens,
                "secondary_fraction": round(secondary_rows / batch_size, 4),
            }
        }

    def next_batch(self) -> np.ndarray:
        b1 = self.primary.next_batch()
        b2 = self.secondary.next_batch()
        self.epoch = self.primary.epoch
        self.block_order = self.primary.block_order
        return np.concatenate([b1, b2], axis=0)

    def state_dict(self) -> dict:
        return {"primary": self.primary.state_dict(), "secondary": self.secondary.state_dict()}

    def load_state_dict(self, state: dict, block_order: np.ndarray) -> None:
        self.primary.load_state_dict(state["primary"], block_order)


def evaluate_windows(weights: dict, dev_windows: np.ndarray, dev_counts: dict, layers: int, heads: int, batch_size: int = 32) -> dict:
    mx.set_default_device(mx.gpu)

    @mx.compile
    def eval_batch(params, batch):
        low = {k: v.astype(mx.bfloat16) for k, v in params.items()}
        logits = forward(low, mx.maximum(batch[:, :-1], 0), layers, heads).astype(mx.float32)
        t = batch[:, 1:]
        ce = nn.losses.cross_entropy(logits, mx.maximum(t, 0))
        return (ce * (t >= 2)).sum(axis=1), (ce * (t == EOS)).sum(axis=1)

    text_rows, eos_rows = [], []
    for i in range(0, len(dev_windows), batch_size):
        t_ce, e_ce = eval_batch(weights, mx.array(dev_windows[i : i + batch_size]))
        text_rows.extend(np.array(t_ce).tolist())
        eos_rows.extend(np.array(e_ce).tolist())
    nll, eos_nll = math.fsum(text_rows), math.fsum(eos_rows)
    denom = dev_counts["bytes"] * math.log(2)
    return {
        "dev_bits_per_utf8_byte": nll / denom,
        "dev_bits_per_utf8_byte_including_eos": (nll + eos_nll) / denom,
        "dev_nats_per_text_token": nll / dev_counts["text_tokens"],
        "dev_nats_per_eos": eos_nll / dev_counts["eos"],
        "bytes": dev_counts["bytes"],
        "text_tokens": dev_counts["text_tokens"],
        "documents": dev_counts["documents"],
    }


def load_whatsapp_dev_docs(whatsapp_dir: Path, gap_hours: float = 12.0) -> list[dict]:
    """Build chronological 15% WhatsApp dev episodes (in-memory only, never written to disk)."""
    chats, _ = load_chats(whatsapp_dir)
    sender_chats: Counter[str] = Counter()
    for chat in chats:
        for s in {m.sender for m in chat["messages"]}:
            sender_chats[s] += 1
    writer_name = sender_chats.most_common(1)[0][0]

    gap_delta = timedelta(hours=gap_hours)
    usable = []
    for chat in chats:
        if writer_name not in {m.sender for m in chat["messages"]}:
            continue
        text_msgs = [m for m in chat["messages"] if not m.is_placeholder]
        if not text_msgs:
            continue
        cur = [text_msgs[0]]
        raw_eps = []
        for m in text_msgs[1:]:
            if m.ts - cur[-1].ts > gap_delta:
                raw_eps.append(cur)
                cur = [m]
            else:
                cur.append(m)
        raw_eps.append(cur)
        for ep_msgs in raw_eps:
            turns = []
            for m in ep_msgs:
                is_out = m.sender == writer_name
                if turns and turns[-1][0] == is_out:
                    turns[-1][1].append(m.text)
                else:
                    turns.append((is_out, [m.text]))
            seen_in = False
            has_prompted = False
            for is_out, _ in turns:
                if not is_out:
                    seen_in = True
                elif seen_in:
                    has_prompted = True
                    break
            if has_prompted:
                ep_text = "\n\n".join("\n".join(parts) for _, parts in turns)
                usable.append((ep_msgs[0].ts, ep_msgs[-1].ts, chat["chat_id"], ep_text))

    usable.sort(key=lambda e: (e[0], e[1], e[2]))
    n = len(usable)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    c1, c2 = usable[i1][0], usable[i2][0]
    dev_docs = []
    for idx, (s, e, _, txt) in enumerate(usable):
        if s >= c1 and e <= c2:
            dev_docs.append({"id": f"wa_dev_{idx:04d}", "text": txt})
    return dev_docs


def main() -> None:
    started = time.perf_counter()
    base_cfg = json.loads((ROOT / "configs/mlx_upgraded_3_7m.json").read_text(encoding="utf-8"))
    tok = ByteBPE.load(ROOT / "configs/tokenizers/byte_bpe_8k_v2.json")

    # 1. Prepare all three dev sets (web, OASST1 chat-like, private WhatsApp dev)
    local_docs = [json.loads(line) for line in (ROOT / base_cfg["corpus"]).read_bytes().splitlines()]
    _, web_dev_docs = split_docs(local_docs, base_cfg)
    oasst_dev_docs = [json.loads(line) for line in (ROOT / "data/raw/oasst1-es/dev_conversations.jsonl").read_bytes().splitlines()]
    wa_dev_docs = load_whatsapp_dev_docs(ROOT / "private/whatsapp", gap_hours=12.0)

    web_dev_w, web_dev_c, web_dev_meta = build_windows(tok, web_dev_docs, int(base_cfg["context"]))
    oasst_dev_w, oasst_dev_c, _ = build_windows(tok, oasst_dev_docs, int(base_cfg["context"]))
    wa_dev_w, wa_dev_c, _ = build_windows(tok, wa_dev_docs, int(base_cfg["context"]))

    # 2. Train 90.6% FineWeb2 + 9.4% OASST1 Spanish (3 of 32 rows per batch)
    run_name = "step6-mix-10pct-oasst-25m"
    report_dir = ROOT / "outputs/reports" / run_name
    model_dir = ROOT / "outputs/models" / run_name
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    res_path = report_dir / "results.json"

    cfg = dict(base_cfg)
    cfg["vocab_size"] = 8192
    cfg["tokenizer_path"] = "configs/tokenizers/byte_bpe_8k_v2.json"
    cfg["target_tokens"] = 25_000_000
    cfg["eval_every"] = 1526
    cfg["checkpoint_every"] = 1526
    cfg["domain_mix"] = {"fineweb2_rows": 29, "oasst1_es_rows": 3, "oasst1_fraction": 3 / 32}

    if not (res_path.is_file() and json.loads(res_path.read_text()).get("run", {}).get("complete")):
        streamer = MixedShardStreamer(
            ROOT / "data/shards/step5-bpe-8k/manifest.json",
            ROOT / "data/shards/oasst1-es-v2/manifest.json",
            context=int(cfg["context"]),
            batch_size=int(cfg["batch_size"]),
            secondary_rows=3,
            seed=int(cfg["seed"]),
        )
        report = dict(config=cfg, device=mx.device_info()["device_name"])

        def save_report():
            tmp = report_dir / "results.json.tmp"
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(res_path)

        save_report()
        torch.manual_seed(int(cfg["seed"]))
        net = Decoder(8192, cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
        print(f"=== TRAIN {run_name} (90.6% FineWeb2 / 9.4% OASST1 Spanish, 25M tokens) ===", flush=True)
        train_lm(
            net=net,
            cfg=cfg,
            train_windows=None,
            dev_windows=web_dev_w,
            train_counts=streamer.manifest["counts"],
            dev_counts=web_dev_c,
            dev_doc_meta=web_dev_meta,
            tokenizer=tok,
            model_dir=model_dir,
            report=report,
            save_report=save_report,
            train_streamer=streamer,
        )

    # 3. Evaluate BOTH pure FineWeb2 (Step 5) and 90/10 Mix (Step 6) on Web, OASST1, and WhatsApp dev
    w_pure, _, _, _ = load_checkpoint(ROOT / "outputs/models/step5-bpe-8k-25m/checkpoints/latest")
    w_mix, _, _, _ = load_checkpoint(ROOT / "outputs/models" / run_name / "checkpoints/latest")

    public_summary = {}
    private_summary = {}
    for label, weights in [("pure_fineweb2_bpe8k", w_pure), ("mix_91fw_9oasst_bpe8k", w_mix)]:
        web_res = evaluate_windows(weights, web_dev_w, web_dev_c, cfg["layers"], cfg["heads"])
        oasst_res = evaluate_windows(weights, oasst_dev_w, oasst_dev_c, cfg["layers"], cfg["heads"])
        wa_res = evaluate_windows(weights, wa_dev_w, wa_dev_c, cfg["layers"], cfg["heads"])
        public_summary[label] = {"web_dev": web_res, "oasst1_chat_dev": oasst_res}
        private_summary[label] = {"whatsapp_dev_bpb_only": wa_res}

    (report_dir / "domain_mix_comparison.json").write_text(json.dumps(public_summary, indent=2) + "\n", encoding="utf-8")
    (ROOT / "private/reports/step6_whatsapp_dev_bpb_2026-11-28.json").write_text(
        json.dumps(private_summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== STEP 6 DOMAIN MIX COMPARISON (6,104 UPDATES / 25M TOKENS, byte_bpe_8k_v2) ===", flush=True)
    for label in ["pure_fineweb2_bpe8k", "mix_91fw_9oasst_bpe8k"]:
        w_bpb = public_summary[label]["web_dev"]["dev_bits_per_utf8_byte"]
        o_bpb = public_summary[label]["oasst1_chat_dev"]["dev_bits_per_utf8_byte"]
        wa_bpb = private_summary[label]["whatsapp_dev_bpb_only"]["dev_bits_per_utf8_byte"]
        print(f"  {label:24s} | Web dev bpb={w_bpb:.4f} | OASST1 chat dev bpb={o_bpb:.4f} | WhatsApp dev bpb={wa_bpb:.4f}", flush=True)

    # Print final completions of the mix model
    mix_rep = json.loads(res_path.read_text(encoding="utf-8"))
    final = mix_rep["run"]["curve"][-1]
    print("\n--- MIX MODEL COMPLETIONS (STEP 6,104) ---", flush=True)
    for p in cfg["prompts"]:
        print("  PROMPT :", repr(p), flush=True)
        print("    SAMPLED:", repr(final["sampled"][p]["continuation"]), flush=True)
    print(f"\nTotal Step 6 elapsed: {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
