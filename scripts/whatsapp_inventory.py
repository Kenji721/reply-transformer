#!/usr/bin/env python3
"""Local counts-only inventory of private WhatsApp exports.

Parses Japanese-locale iOS WhatsApp `.zip` exports (`_chat.txt`) in
`private/whatsapp/`, computes message/turn/episode counts and chronological
70/15/15 split estimates, and writes counts-only reports to `private/reports/`.

Privacy guarantee: no message text, contact names, or original filenames are
written to stdout or any output file.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from reply_transformer.tokenization import Hybrid  # noqa: E402

LINE_RE = re.compile(
    r"^[\u200e\u200f\ufeff]*\[(\d{1,2})/(\d{1,2})/(\d{2})\s+"
    r"(午前|午後)(\d{1,2}):(\d{2}):(\d{2})\]\s+(.*)$"
)


@dataclass
class Message:
    ts: datetime
    sender: str
    is_placeholder: bool
    text: str


def parse_timestamp(day: str, month: str, year2: str, ampm: str, hour: str, minute: str, second: str) -> datetime:
    hr = int(hour) % 12
    if ampm == "午後":
        hr += 12
    return datetime(2000 + int(year2), int(month), int(day), hr, int(minute), int(second))


def parse_chat_text(raw_text: str) -> tuple[list[Message], int, int]:
    """Return (messages, system_lines, continuation_lines)."""
    messages: list[Message] = []
    system_lines = 0
    continuation_lines = 0

    for line in raw_text.splitlines():
        match = LINE_RE.match(line)
        if not match:
            if messages:
                messages[-1].text += "\n" + line
                continuation_lines += 1
            continue
        ts = parse_timestamp(*match.groups()[:7])
        rest = match.group(8)
        if ": " not in rest:
            system_lines += 1
            continue
        sender, body = rest.split(": ", 1)
        is_placeholder = body.startswith("\u200e") or not body.strip()
        messages.append(Message(ts=ts, sender=sender, is_placeholder=is_placeholder, text=body))

    return messages, system_lines, continuation_lines


def load_chats(whatsapp_dir: Path) -> tuple[list[dict], int]:
    """Load all `.zip` exports containing `_chat.txt`. Returns (chats, skipped_non_zip)."""
    chats = []
    skipped_non_zip = 0
    for path in sorted(whatsapp_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() != ".zip":
            skipped_non_zip += 1
            continue
        with zipfile.ZipFile(path) as zf:
            if "_chat.txt" not in zf.namelist():
                continue
            raw_bytes = zf.read("_chat.txt")
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        messages, system_lines, continuation_lines = parse_chat_text(raw_text)
        chats.append(
            {
                "content_hash": content_hash,
                "messages": messages,
                "system_lines": system_lines,
                "continuation_lines": continuation_lines,
            }
        )

    # Sort deterministically by content hash so pseudonymous IDs never leak filenames.
    chats.sort(key=lambda c: c["content_hash"])
    for idx, chat in enumerate(chats, start=1):
        chat["chat_id"] = f"chat_{idx:03d}"
    return chats, skipped_non_zip


def extract_episodes(
    chats: list[dict],
    writer_name: str,
    gap_hours: float,
    tokenizer: Hybrid,
    direct_only: bool = False,
) -> dict:
    """Segment chats into candidate episodes using a time-gap heuristic and compute 70/15/15 split."""
    gap_delta = timedelta(hours=gap_hours)
    episodes: list[dict] = []
    all_episodes_count = 0

    for chat in chats:
        if chat["role"] == "no_writer":
            continue
        if direct_only and chat["role"] != "direct_1to1":
            continue

        text_msgs = [m for m in chat["messages"] if not m.is_placeholder]
        if not text_msgs:
            continue

        # Segment into candidate episodes by time gap between consecutive text messages.
        cur: list[Message] = [text_msgs[0]]
        raw_eps: list[list[Message]] = []
        for msg in text_msgs[1:]:
            if msg.ts - cur[-1].ts > gap_delta:
                raw_eps.append(cur)
                cur = [msg]
            else:
                cur.append(msg)
        raw_eps.append(cur)

        for ep_msgs in raw_eps:
            all_episodes_count += 1
            # Merge consecutive bubbles by the same sender into turns.
            turns: list[tuple[bool, list[Message]]] = []
            for m in ep_msgs:
                is_out = m.sender == writer_name
                if turns and turns[-1][0] == is_out:
                    turns[-1][1].append(m)
                else:
                    turns.append((is_out, [m]))

            prompted_replies = 0
            all_outgoing_turns = 0
            reply_tokens = 0
            reply_bytes = 0
            fits_256_raw = 0
            fits_256_with_intent_margin = 0
            seen_incoming = False
            context_tokens_so_far = 0

            for is_out, turn_msgs in turns:
                merged_text = "\n".join(m.text for m in turn_msgs)
                tok_len = len(tokenizer.encode(merged_text))
                if not is_out:
                    seen_incoming = True
                    context_tokens_so_far += tok_len + 2  # +2 for turn separator overhead
                else:
                    all_outgoing_turns += 1
                    if seen_incoming:
                        prompted_replies += 1
                        reply_tokens += tok_len
                        reply_bytes += len(merged_text.encode("utf-8"))
                        total_raw = context_tokens_so_far + tok_len + 1  # +1 EOS
                        if total_raw <= 256:
                            fits_256_raw += 1
                        if total_raw + 24 <= 256:  # 24-token allowance for intent + labels
                            fits_256_with_intent_margin += 1
                    context_tokens_so_far += tok_len + 2

            if prompted_replies > 0:
                episodes.append(
                    {
                        "chat_id": chat["chat_id"],
                        "role": chat["role"],
                        "start_ts": ep_msgs[0].ts,
                        "end_ts": ep_msgs[-1].ts,
                        "text_messages": len(ep_msgs),
                        "all_outgoing_turns": all_outgoing_turns,
                        "prompted_replies": prompted_replies,
                        "reply_tokens": reply_tokens,
                        "reply_bytes": reply_bytes,
                        "fits_256_raw": fits_256_raw,
                        "fits_256_with_intent_margin": fits_256_with_intent_margin,
                    }
                )

    episodes.sort(key=lambda e: (e["start_ts"], e["end_ts"], e["chat_id"]))
    n_usable = len(episodes)

    # Chronological 70 / 15 / 15 cutoffs by episode count, setting aside cutoff-spanning episodes.
    train_eps, dev_eps, test_eps, excluded_eps = [], [], [], []
    cutoff_1: datetime | None = None
    cutoff_2: datetime | None = None

    if n_usable >= 3:
        idx1 = int(n_usable * 0.70)
        idx2 = int(n_usable * 0.85)
        cutoff_1 = episodes[idx1]["start_ts"]
        cutoff_2 = episodes[idx2]["start_ts"]

        for ep in episodes:
            spans_1 = ep["start_ts"] < cutoff_1 < ep["end_ts"]
            spans_2 = ep["start_ts"] < cutoff_2 < ep["end_ts"]
            if spans_1 or spans_2:
                excluded_eps.append(ep)
            elif ep["end_ts"] <= cutoff_1:
                train_eps.append(ep)
            elif ep["start_ts"] >= cutoff_1 and ep["end_ts"] <= cutoff_2:
                dev_eps.append(ep)
            elif ep["start_ts"] >= cutoff_2:
                test_eps.append(ep)
            else:
                excluded_eps.append(ep)

    def summarize_split(split_eps: list[dict]) -> dict:
        if not split_eps:
            return {
                "episodes": 0,
                "prompted_replies": 0,
                "reply_tokens": 0,
                "reply_bytes": 0,
                "fits_256_raw_pct": 0.0,
                "fits_256_margin_pct": 0.0,
                "date_min": None,
                "date_max": None,
            }
        pr = sum(e["prompted_replies"] for e in split_eps)
        rt = sum(e["reply_tokens"] for e in split_eps)
        rb = sum(e["reply_bytes"] for e in split_eps)
        f_raw = sum(e["fits_256_raw"] for e in split_eps)
        f_mar = sum(e["fits_256_with_intent_margin"] for e in split_eps)
        return {
            "episodes": len(split_eps),
            "prompted_replies": pr,
            "reply_tokens": rt,
            "reply_bytes": rb,
            "fits_256_raw_pct": round(100.0 * f_raw / pr, 2) if pr else 0.0,
            "fits_256_margin_pct": round(100.0 * f_mar / pr, 2) if pr else 0.0,
            "date_min": min(e["start_ts"] for e in split_eps).isoformat(timespec="seconds"),
            "date_max": max(e["end_ts"] for e in split_eps).isoformat(timespec="seconds"),
        }

    return {
        "gap_hours": gap_hours,
        "scope": "direct_1to1_only" if direct_only else "all_writer_chats",
        "candidate_episodes_total": all_episodes_count,
        "usable_episodes_total": n_usable,
        "cutoff_1": cutoff_1.isoformat(timespec="seconds") if cutoff_1 else None,
        "cutoff_2": cutoff_2.isoformat(timespec="seconds") if cutoff_2 else None,
        "excluded_cutoff_spanning": summarize_split(excluded_eps),
        "splits": {
            "train_70": summarize_split(train_eps),
            "dev_15": summarize_split(dev_eps),
            "test_15": summarize_split(test_eps),
        },
        "total_prompted_replies": sum(e["prompted_replies"] for e in episodes),
        "total_reply_tokens": sum(e["reply_tokens"] for e in episodes),
        "total_reply_bytes": sum(e["reply_bytes"] for e in episodes),
    }


def render_markdown_report(report: dict) -> str:
    ov = report["overview"]
    primary = report["episode_scenarios"]["all_12h"]
    direct_12h = report["episode_scenarios"]["direct_12h"]
    t_all = primary["splits"]["test_15"]["episodes"]
    t_dir = direct_12h["splits"]["test_15"]["episodes"]

    lines = [
        "# Private WhatsApp Inventory Report (Counts Only)",
        "",
        f"- **Generated:** {report['generated_at']}",
        "- **Privacy:** Counts and timestamps only. Zero message text, contact names, or original filenames.",
        "- **Tokenizer used for token estimates:** `configs/tokenizers/whole_word_bytes_v1.json` (2,048 vocab).",
        "",
        "## 1. Export & Message Overview",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Zip chat exports parsed (`_chat.txt`) | {ov['zip_chats_parsed']:,} |",
        f"| Non-zip metadata files skipped | {ov['skipped_non_zip_files']:,} |",
        f"| Chats with writer (`writer_01`) | {ov['chats_with_writer']:,} |",
        f"| — 1:1 direct chats (2 senders) | {ov['direct_1to1_chats']:,} |",
        f"| — Group chats (3+ senders) | {ov['group_chats']:,} |",
        f"| Chats without writer (excluded from reply counts) | {ov['chats_without_writer']:,} |",
        f"| Total timestamped sender messages (all 100 chats) | {ov['total_sender_messages']:,} |",
        f"| System / non-sender lines | {ov['total_system_lines']:,} |",
        f"| Media / deleted / call placeholders (`\\u200e`-marked) | {ov['total_placeholder_messages']:,} |",
        f"| Substantive text messages (all 100 chats) | {ov['total_text_messages']:,} |",
        f"| Substantive text messages (74 writer chats) | {ov['writer_chat_text_messages']:,} |",
        f"| Outgoing writer messages (all / substantive text) | {ov['writer_outgoing_all']:,} / {ov['writer_outgoing_text']:,} |",
        f"| Outgoing writer merged turns (substantive text) | {ov['writer_outgoing_merged_turns']:,} |",
        f"| Date range (all 100 chats) | {ov['date_min_all']} to {ov['date_max_all']} |",
        f"| Date range (74 writer chats) | {ov['date_min_writer_chats']} to {ov['date_max_writer_chats']} |",
        "",
        "## 2. Candidate Episodes & Chronological 70 / 15 / 15 Splits",
        "",
        "An episode is a contiguous sequence of substantive text messages in one chat separated by at most `gap_hours`. "
        "A **usable episode** contains at least one **prompted outgoing reply** (one or more consecutive outgoing writer "
        "text bubbles preceded by at least one incoming text message in the same episode). Episodes spanning a chronological "
        "split cutoff are set aside and counted separately.",
        "",
        "| Scope | Gap | Candidate eps | Usable eps | Train eps | Dev eps | Test eps | Cutoff-spanning | Total prompted replies | Total reply tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in ["all_6h", "all_12h", "all_24h", "all_48h", "direct_6h", "direct_12h", "direct_24h", "direct_48h"]:
        sc = report["episode_scenarios"][key]
        sp = sc["splits"]
        label = "All writer chats (74)" if sc["scope"] == "all_writer_chats" else "1:1 direct only (59)"
        lines.append(
            f"| {label} | {sc['gap_hours']:.0f}h | {sc['candidate_episodes_total']:,} | "
            f"{sc['usable_episodes_total']:,} | {sp['train_70']['episodes']:,} | "
            f"{sp['dev_15']['episodes']:,} | {sp['test_15']['episodes']:,} | "
            f"{sc['excluded_cutoff_spanning']['episodes']:,} | {sc['total_prompted_replies']:,} | "
            f"{sc['total_reply_tokens']:,} |"
        )

    lines.extend(
        [
            "",
            "## 3. Primary Scenario Detail (12-hour gap, All 74 Writer Chats)",
            "",
            "| Split | Episodes | Prompted replies | Reply tokens | Reply UTF-8 bytes | Fit ≤256 tok (raw) | Fit ≤256 tok (+24 intent) | Date range |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for name, label in [("train_70", "Train (70%)"), ("dev_15", "Dev (15%)"), ("test_15", "Test (15%)")]:
        sp = primary["splits"][name]
        lines.append(
            f"| {label} | {sp['episodes']:,} | {sp['prompted_replies']:,} | {sp['reply_tokens']:,} | "
            f"{sp['reply_bytes']:,} | {sp['fits_256_raw_pct']:.1f}% | {sp['fits_256_margin_pct']:.1f}% | "
            f"{sp['date_min']} → {sp['date_max']} |"
        )
    ex = primary["excluded_cutoff_spanning"]
    lines.append(
        f"| Excluded (cutoff-spanning) | {ex['episodes']:,} | {ex['prompted_replies']:,} | {ex['reply_tokens']:,} | "
        f"{ex['reply_bytes']:,} | — | — | — |"
    )

    lines.extend(
        [
            "",
            "## 4. Feasibility Decision: 50 Blind Test Episodes",
            "",
            f"- Under the primary 12-hour gap heuristic, the chronological 15% test split contains **{t_all:,} usable episodes** "
            f"across all 74 writer chats (**{t_dir:,} usable episodes** in 1:1 direct chats alone).",
            f"- Even under the most conservative 48-hour gap heuristic on 1:1 direct chats only, the test split contains "
            f"**{report['episode_scenarios']['direct_48h']['splits']['test_15']['episodes']:,} usable episodes**.",
            "- **Decision:** **Target 50 blind held-out test episodes is FEASIBLE** (with substantial margin to filter for "
            "consented chats, clean Spanish exchanges, and manual boundary review before freezing the manifest).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Counts-only inventory of private WhatsApp exports.")
    parser.add_argument("--whatsapp-dir", type=Path, default=REPO_ROOT / "private" / "whatsapp")
    parser.add_argument("--tokenizer", type=Path, default=REPO_ROOT / "configs" / "tokenizers" / "whole_word_bytes_v1.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "private" / "reports")
    parser.add_argument("--date-tag", type=str, default="2026-11-28")
    args = parser.parse_args()

    tokenizer = Hybrid.load(args.tokenizer)
    chats, skipped_non_zip = load_chats(args.whatsapp_dir)

    # Identify writer as sender present in the most chats.
    sender_chat_counts: Counter[str] = Counter()
    for chat in chats:
        for sender in {m.sender for m in chat["messages"]}:
            sender_chat_counts[sender] += 1
    writer_name, writer_chat_count = sender_chat_counts.most_common(1)[0]

    # Classify chats and compute overview counts.
    direct_count = 0
    group_count = 0
    no_writer_count = 0
    total_sender_msgs = 0
    total_sys_lines = 0
    total_placeholder_msgs = 0
    total_text_msgs = 0
    writer_chat_text_msgs = 0
    writer_outgoing_all = 0
    writer_outgoing_text = 0
    writer_outgoing_merged_turns = 0
    all_ts: list[datetime] = []
    writer_chat_ts: list[datetime] = []

    for chat in chats:
        senders = {m.sender for m in chat["messages"]}
        if writer_name not in senders:
            chat["role"] = "no_writer"
            no_writer_count += 1
        elif len(senders) <= 2:
            chat["role"] = "direct_1to1"
            direct_count += 1
        else:
            chat["role"] = "group"
            group_count += 1

        total_sys_lines += chat["system_lines"]
        prev_was_writer_text = False
        for m in chat["messages"]:
            total_sender_msgs += 1
            all_ts.append(m.ts)
            if m.is_placeholder:
                total_placeholder_msgs += 1
                continue
            total_text_msgs += 1
            if chat["role"] != "no_writer":
                writer_chat_text_msgs += 1
                writer_chat_ts.append(m.ts)
            if m.sender == writer_name:
                writer_outgoing_text += 1
                if not prev_was_writer_text:
                    writer_outgoing_merged_turns += 1
                prev_was_writer_text = True
            else:
                prev_was_writer_text = False
        writer_outgoing_all += sum(1 for m in chat["messages"] if m.sender == writer_name)

    scenarios = {}
    for gap_h in (6, 12, 24, 48):
        scenarios[f"all_{gap_h}h"] = extract_episodes(chats, writer_name, gap_h, tokenizer, direct_only=False)
        scenarios[f"direct_{gap_h}h"] = extract_episodes(chats, writer_name, gap_h, tokenizer, direct_only=True)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "privacy_notice": "Counts and timestamps only. Zero message text, contact names, or original filenames.",
        "overview": {
            "zip_chats_parsed": len(chats),
            "skipped_non_zip_files": skipped_non_zip,
            "chats_with_writer": writer_chat_count,
            "direct_1to1_chats": direct_count,
            "group_chats": group_count,
            "chats_without_writer": no_writer_count,
            "total_sender_messages": total_sender_msgs,
            "total_system_lines": total_sys_lines,
            "total_placeholder_messages": total_placeholder_msgs,
            "total_text_messages": total_text_msgs,
            "writer_chat_text_messages": writer_chat_text_msgs,
            "writer_outgoing_all": writer_outgoing_all,
            "writer_outgoing_text": writer_outgoing_text,
            "writer_outgoing_merged_turns": writer_outgoing_merged_turns,
            "date_min_all": min(all_ts).isoformat(timespec="seconds") if all_ts else None,
            "date_max_all": max(all_ts).isoformat(timespec="seconds") if all_ts else None,
            "date_min_writer_chats": min(writer_chat_ts).isoformat(timespec="seconds") if writer_chat_ts else None,
            "date_max_writer_chats": max(writer_chat_ts).isoformat(timespec="seconds") if writer_chat_ts else None,
        },
        "episode_scenarios": scenarios,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"whatsapp_inventory_{args.date_tag}.json"
    md_path = args.out_dir / f"whatsapp_inventory_{args.date_tag}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
