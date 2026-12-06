#!/usr/bin/env python3
"""Step 5: Re-check whole-word+bytes vs byte-level BPE (2k and 8k) at matched compute.

1. Fits byte-level BPE (2,048 and 8,192) on FineWeb2 Spanish training text.
2. Also fits a local-only diagnostic BPE-8k on FineWeb2 + WhatsApp 70% train episodes
   (strictly inside `private/`, counts only, never exported to Git).
3. Measures WhatsApp chat compression and 256-token context fit across all candidates.
4. Pre-tokenizes ~30M-token uint16 shards for BPE-2k and BPE-8k and trains both on
   the M4 GPU for 6,104 updates (25,001,984 tokens) — exact matched updates with
   `sweep-3_7m-25m` (`whole_word_bytes_v1`, 1.8246 bits/byte, 318.9 s).
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.mlx_training import train_lm  # noqa: E402
from reply_transformer.models import Decoder  # noqa: E402
from reply_transformer.streaming import ShardStreamer  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, Hybrid  # noqa: E402
from train_mlx_lm import build_windows, split_docs  # noqa: E402
from whatsapp_inventory import load_chats  # noqa: E402


class ByteBPEAdapter:
    """Reversible byte-level BPE with BOS=0, EOS=1, native IDs shifted by +2."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def fit(cls, texts_iter, vocab_size: int) -> "ByteBPEAdapter":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - 2,
            min_frequency=2,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts_iter, trainer=trainer)
        assert tok.get_vocab_size() == vocab_size - 2, f"Expected {vocab_size - 2}, got {tok.get_vocab_size()}"
        return cls(tok)

    @classmethod
    def load(cls, path: Path) -> "ByteBPEAdapter":
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str) -> list[int]:
        return [i + 2 for i in self.tokenizer.encode(text).ids]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode([i - 2 for i in ids if i >= 2])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))
        path.with_name(path.stem + ".adapter.json").write_text(
            json.dumps(
                dict(
                    bos_id=BOS,
                    eos_id=EOS,
                    pad_id=-1,
                    native_id_offset=2,
                    native_vocab_size=self.tokenizer.get_vocab_size(),
                    vocab_size=self.tokenizer.get_vocab_size() + 2,
                    tokenizer_file=path.name,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def load_whatsapp_episodes_for_eval(whatsapp_dir: Path, gap_hours: float = 12.0) -> tuple[list[str], list[list[tuple[bool, str]]]]:
    """Return (train_episode_texts, all_usable_episode_turns) without exposing any names/text."""
    chats, _ = load_chats(whatsapp_dir)
    sender_chats: Counter[str] = Counter()
    for chat in chats:
        for s in {m.sender for m in chat["messages"]}:
            sender_chats[s] += 1
    writer_name = sender_chats.most_common(1)[0][0]

    gap_delta = timedelta(hours=gap_hours)
    usable_eps = []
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
            turns: list[tuple[bool, list[str]]] = []
            for m in ep_msgs:
                is_out = m.sender == writer_name
                if turns and turns[-1][0] == is_out:
                    turns[-1][1].append(m.text)
                else:
                    turns.append((is_out, [m.text]))
            merged = [(is_out, "\n".join(parts)) for is_out, parts in turns]
            # Check if episode has at least one prompted outgoing reply
            seen_in = False
            has_prompted = False
            for is_out, _ in merged:
                if not is_out:
                    seen_in = True
                elif seen_in:
                    has_prompted = True
                    break
            if has_prompted:
                usable_eps.append((ep_msgs[0].ts, ep_msgs[-1].ts, chat["chat_id"], merged))

    usable_eps.sort(key=lambda e: (e[0], e[1], e[2]))
    n_train = int(len(usable_eps) * 0.70)
    train_texts = ["\n".join(txt for _, txt in ep[3]) for ep in usable_eps[:n_train]]
    all_turns = [ep[3] for ep in usable_eps]
    return train_texts, all_turns


def measure_chat_fit(tok, all_episode_turns: list[list[tuple[bool, str]]]) -> dict:
    """Measure chat reply compression and 256-token context fit (counts only)."""
    prompted = 0
    reply_tokens = 0
    reply_bytes = 0
    fits_raw = 0
    fits_margin = 0
    total_lens = []

    for turns in all_episode_turns:
        seen_in = False
        ctx_tok = 0
        for is_out, text in turns:
            tlen = len(tok.encode(text))
            if not is_out:
                seen_in = True
                ctx_tok += tlen + 2
            else:
                if seen_in:
                    prompted += 1
                    reply_tokens += tlen
                    reply_bytes += len(text.encode("utf-8"))
                    tot = ctx_tok + tlen + 1
                    total_lens.append(tot)
                    if tot <= 256:
                        fits_raw += 1
                    if tot + 24 <= 256:
                        fits_margin += 1
                ctx_tok += tlen + 2

    arr = np.asarray(total_lens, dtype=np.int32)
    return {
        "prompted_replies": prompted,
        "reply_tokens": reply_tokens,
        "reply_bytes": reply_bytes,
        "reply_bytes_per_token": round(reply_bytes / max(1, reply_tokens), 4),
        "fits_256_raw_pct": round(100.0 * fits_raw / max(1, prompted), 2),
        "fits_256_margin_pct": round(100.0 * fits_margin / max(1, prompted), 2),
        "median_example_tokens": int(np.median(arr)),
        "p90_example_tokens": int(np.percentile(arr, 90)),
    }


def build_bpe_shards(tok: ByteBPEAdapter, docs_gz: Path, out_dir: Path, target_tokens: int = 30_000_000, shard_tokens: int = 10_000_000) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        return manifest_path

    buf: list[int] = []
    shards_meta = []
    total_tok = 0
    text_tok = 0
    utf8_bytes = 0
    docs_used = 0

    with gzip.open(docs_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if total_tok >= target_tokens:
                break
            doc = json.loads(line)
            text = doc["text"]
            ids = tok.encode(text)
            seq = [BOS] + ids + [EOS]
            buf.extend(seq)
            docs_used += 1
            text_tok += len(ids)
            total_tok += len(seq)
            utf8_bytes += len(text.encode("utf-8"))
            if len(buf) >= shard_tokens:
                arr = np.asarray(buf, dtype=np.uint16)
                fname = f"train_{len(shards_meta):03d}.bin"
                raw = arr.tobytes()
                (out_dir / fname).write_bytes(raw)
                shards_meta.append(dict(file=fname, tokens=len(arr), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
                buf.clear()

    if buf:
        arr = np.asarray(buf, dtype=np.uint16)
        fname = f"train_{len(shards_meta):03d}.bin"
        raw = arr.tobytes()
        (out_dir / fname).write_bytes(raw)
        shards_meta.append(dict(file=fname, tokens=len(arr), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        buf.clear()

    manifest = {
        "counts": {
            "train_docs": docs_used,
            "train_utf8_bytes": utf8_bytes,
            "train_text_tokens": text_tok,
            "train_total_tokens": total_tok,
        },
        "bytes_per_text_token": round(utf8_bytes / max(1, text_tok), 4),
        "shards": shards_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def run_bpe_training(run_name: str, tok: ByteBPEAdapter, vocab_size: int, shard_manifest: Path, dev_docs: list[dict], base_cfg: dict) -> dict:
    report_dir = ROOT / "outputs/reports" / run_name
    model_dir = ROOT / "outputs/models" / run_name
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    res_path = report_dir / "results.json"
    if res_path.is_file():
        existing = json.loads(res_path.read_text(encoding="utf-8"))
        if existing.get("run", {}).get("complete"):
            print(f"=== SKIP (already complete): {run_name} ===", flush=True)
            return existing

    cfg = dict(base_cfg)
    cfg["vocab_size"] = vocab_size
    cfg["target_tokens"] = 25_000_000
    cfg["eval_every"] = 1526
    cfg["checkpoint_every"] = 1526
    cfg["shards_manifest"] = str(shard_manifest)

    dev_w, dev_counts, dev_doc_meta = build_windows(tok, dev_docs, int(cfg["context"]))
    streamer = ShardStreamer(shard_manifest, int(cfg["context"]), int(cfg["batch_size"]), seed=int(cfg["seed"]))
    tok.save(model_dir / "tokenizer.json")

    report = dict(
        config=cfg,
        device=mx.device_info()["device_name"],
        tokenizer_type=run_name,
        development_ids=[d["id"] for d in dev_docs],
    )

    def save_report():
        tmp = report_dir / "results.json.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(res_path)

    save_report()
    torch.manual_seed(int(cfg["seed"]))
    net = Decoder(vocab_size, cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
    print(f"\n=== TRAIN {run_name} (vocab={vocab_size}, params={sum(p.numel() for p in net.parameters()):,}) ===", flush=True)
    train_lm(
        net=net,
        cfg=cfg,
        train_windows=None,
        dev_windows=dev_w,
        train_counts=streamer.manifest["counts"],
        dev_counts=dev_counts,
        dev_doc_meta=dev_doc_meta,
        tokenizer=tok,
        model_dir=model_dir,
        report=report,
        save_report=save_report,
        train_streamer=streamer,
    )
    return report


def main() -> None:
    started = time.perf_counter()
    base_cfg = json.loads((ROOT / "configs/mlx_upgraded_3_7m.json").read_text(encoding="utf-8"))
    docs_gz = ROOT / "data/shards/fineweb2-es-250m-v1/train_docs.jsonl.gz"

    # Fixed 800 dev docs
    local_docs = [json.loads(line) for line in (ROOT / base_cfg["corpus"]).read_bytes().splitlines()]
    _, dev_docs = split_docs(local_docs, base_cfg)

    # Load first 25,000 deduplicated FineWeb2 train docs (~93 MB) for BPE fitting
    fit_texts = []
    with gzip.open(docs_gz, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 25_000:
                break
            fit_texts.append(json.loads(line)["text"])
    print(f"Loaded {len(fit_texts):,} FineWeb2 Spanish train docs for BPE fitting.", flush=True)

    # Fit public BPE-2k and BPE-8k
    tok_dir = ROOT / "outputs/models/step5-tokenizers"
    tok_dir.mkdir(parents=True, exist_ok=True)
    bpe2k_path = tok_dir / "byte_bpe_2k.json"
    bpe8k_path = tok_dir / "byte_bpe_8k.json"

    if bpe2k_path.is_file():
        bpe2k = ByteBPEAdapter.load(bpe2k_path)
    else:
        t0 = time.perf_counter()
        bpe2k = ByteBPEAdapter.fit(iter(fit_texts), 2048)
        bpe2k.save(bpe2k_path)
        print(f"Fitted byte_bpe_2k in {time.perf_counter() - t0:.1f}s", flush=True)

    if bpe8k_path.is_file():
        bpe8k = ByteBPEAdapter.load(bpe8k_path)
    else:
        t0 = time.perf_counter()
        bpe8k = ByteBPEAdapter.fit(iter(fit_texts), 8192)
        bpe8k.save(bpe8k_path)
        print(f"Fitted byte_bpe_8k in {time.perf_counter() - t0:.1f}s", flush=True)

    hybrid_v1 = Hybrid.load(ROOT / "configs/tokenizers/whole_word_bytes_v1.json")

    # Round-trip sanity checks
    probes = ["mañanita", "jajajaj", "Siiiiiii 😅", "¿Vienes?\n\n  Sí."]
    for name, tok in [("whole_word_v1", hybrid_v1), ("byte_bpe_2k", bpe2k), ("byte_bpe_8k", bpe8k)]:
        for p in probes:
            assert tok.decode(tok.encode(p)) == p, f"Round-trip failed for {name}: {p!r}"
        for d in dev_docs:
            assert tok.decode(tok.encode(d["text"])) == d["text"], f"Dev round-trip failed for {name}"
    print("All round-trip checks passed (800/800 dev docs + informal probes).", flush=True)

    # Measure WhatsApp chat fit (counts only) + local-only private diagnostic BPE-8k+chat
    wa_train_texts, wa_all_turns = load_whatsapp_episodes_for_eval(ROOT / "private/whatsapp", gap_hours=12.0)
    priv_diag_dir = ROOT / "private/reports/step5_tok_diag"
    priv_diag_dir.mkdir(parents=True, exist_ok=True)
    bpe8k_chat = ByteBPEAdapter.fit(iter(fit_texts + wa_train_texts), 8192)
    bpe8k_chat.save(priv_diag_dir / "byte_bpe_8k_plus_chat.json")

    chat_fit = {
        "whole_word_bytes_v1 (2k)": measure_chat_fit(hybrid_v1, wa_all_turns),
        "byte_bpe_2k (public)": measure_chat_fit(bpe2k, wa_all_turns),
        "byte_bpe_8k (public)": measure_chat_fit(bpe8k, wa_all_turns),
        "byte_bpe_8k_plus_chat (private diag)": measure_chat_fit(bpe8k_chat, wa_all_turns),
    }
    (ROOT / "private/reports/step5_chat_tokenizer_fit_2026-11-28.json").write_text(
        json.dumps(chat_fit, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== WHATSAPP CHAT 256-TOKEN CONTEXT FIT (COUNTS ONLY) ===", flush=True)
    for k, v in chat_fit.items():
        print(
            f"  {k:38s} | reply B/tok={v['reply_bytes_per_token']:.3f} | "
            f"fit<=256 raw={v['fits_256_raw_pct']:5.1f}% | +24 intent={v['fits_256_margin_pct']:5.1f}% | "
            f"med={v['median_example_tokens']:3d} | p90={v['p90_example_tokens']:4d}",
            flush=True,
        )

    # Build ~30M-token shards for BPE-2k and BPE-8k and run matched 6,104-update (25M-token) training
    t0 = time.perf_counter()
    sh_2k = build_bpe_shards(bpe2k, docs_gz, ROOT / "data/shards/step5-bpe-2k", target_tokens=30_000_000)
    sh_8k = build_bpe_shards(bpe8k, docs_gz, ROOT / "data/shards/step5-bpe-8k", target_tokens=30_000_000)
    print(f"Built BPE-2k and BPE-8k 30M-token shards in {time.perf_counter() - t0:.1f}s", flush=True)

    rep_2k = run_bpe_training("step5-bpe-2k-25m", bpe2k, 2048, sh_2k, dev_docs, base_cfg)
    rep_8k = run_bpe_training("step5-bpe-8k-25m", bpe8k, 8192, sh_8k, dev_docs, base_cfg)
    rep_ww = json.loads((ROOT / "outputs/reports/sweep-3_7m-25m/results.json").read_text(encoding="utf-8"))

    print("\n=== STEP 5 MATCHED-COMPUTE COMPARISON (6,104 UPDATES / 25M TOKENS) ===", flush=True)
    for label, rep in [
        ("whole_word_bytes_v1 (2k)", rep_ww),
        ("byte_bpe_2k (2k)", rep_2k),
        ("byte_bpe_8k (8k)", rep_8k),
    ]:
        f = rep["run"]["curve"][-1]
        dev_c = rep["run"]["development"]
        dev_bpt = dev_c["bytes"] / max(1, dev_c["text_tokens"])
        print(
            f"  {label:26s} | params={rep['run']['parameters']:>9,} | steps={f['step']:,} | "
            f"dev_bpb={f['dev_bits_per_utf8_byte']:.4f} (+eos={f['dev_bits_per_utf8_byte_including_eos']:.4f}) | "
            f"dev B/tok={dev_bpt:.3f} | train_s={f['train_seconds']:.1f}s",
            flush=True,
        )
    print(f"\nTotal Step 5 elapsed: {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
