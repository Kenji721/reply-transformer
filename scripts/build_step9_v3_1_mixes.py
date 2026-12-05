#!/usr/bin/env python3
"""Build clean synthetic export and 2x/3x mixed training sets for Step 9 v3.1 ablation."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
V3_1_DIR = ROOT / "private/reply-pilot/step9-v3_1"
SYNTH_DIR = ROOT / "private/luna/persona-synth-v2"
SYNTH_EXPORTS = SYNTH_DIR / "exports"

FLAGGED_SYNTH_IDS = frozenset(
    {
        "synth-v2-013",
        "synth-v2-047",
        "synth-v2-108",
        "synth-v2-118",
        "synth-v2-121",
        "synth-v2-126",
        "synth-v2-278",
        "synth-v2-300",
        "synth-v2-308",
        "synth-v2-348",
        "synth-v2-367",
        "synth-v2-401",
    }
)

SECRET_RE = re.compile(
    r"(?:sk-[a-zA-Z0-9]{10,}|ghp_[a-zA-Z0-9]{10,}|AIza[a-zA-Z0-9_-]{10,}|"
    r"api[_-]?key\s*[:=]|bearer\s+[a-zA-Z0-9._-]{8,}|-----BEGIN|\[REDACTED_)",
    re.I,
)


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)
    path.chmod(0o600)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    os.umask(0o077)
    wa_rep = json.loads((V3_1_DIR / "preprocess_report.json").read_text(encoding="utf-8"))
    assert wa_rep["holdout_groups_seen"] == 0
    assert wa_rep["holdout_example_id_overlap"] == 0
    wa_train_path = V3_1_DIR / "train_1024.jsonl"
    wa_train_sha = file_sha256(wa_train_path)
    assert wa_train_sha == wa_rep["output_sha256"]["train_1024.jsonl"]

    syn_rep = json.loads((SYNTH_EXPORTS / "preprocess_report.json").read_text(encoding="utf-8"))
    assert syn_rep["holdout_groups_seen"] == 0
    syn_train_path = SYNTH_EXPORTS / "train_1024.jsonl"
    assert file_sha256(syn_train_path) == syn_rep["output_sha256"]["train_1024.jsonl"]

    # Confirm our explicit exclusion list covers every scenario flagged in astra_spot_audit.json
    spot_audit_text = (SYNTH_DIR / "astra_spot_audit.json").read_text(encoding="utf-8")
    for sid in FLAGGED_SYNTH_IDS:
        num = sid.split("-")[-1]
        assert num in spot_audit_text, f"Expected flagged ID {sid} in astra_spot_audit.json"

    wa_rows = load_jsonl(wa_train_path)
    syn_rows_all = load_jsonl(syn_train_path)

    dev_eids = {r["example_id"] for r in load_jsonl(SYNTH_EXPORTS / "dev_common_256_1024.jsonl")}
    test_eids = {r["example_id"] for r in load_jsonl(SYNTH_EXPORTS / "test_1024.jsonl")}
    heldout_eids = dev_eids | test_eids

    clean_syn_rows: list[dict] = []
    excluded_syn_ids: list[str] = []
    for row in syn_rows_all:
        assert row["example_id"] not in heldout_eids
        assert not SECRET_RE.search(row["prompt_1024"])
        assert not SECRET_RE.search(row["reply"])
        gid = row.get("group_id", "")
        eid = row.get("example_id", "")
        if gid in FLAGGED_SYNTH_IDS or eid in FLAGGED_SYNTH_IDS:
            excluded_syn_ids.append(gid or eid)
            continue
        clean_syn_rows.append(row)

    assert len(excluded_syn_ids) == 12, f"Expected 12 exclusions, got {len(excluded_syn_ids)}"
    assert len(clean_syn_rows) == len(syn_rows_all) - 12

    clean_syn_path = V3_1_DIR / "synth_v2_1_clean_train_1024.jsonl"
    atomic_write(clean_syn_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_syn_rows))

    wa_tokens = sum(r["reply_tokens"] for r in wa_rows)
    syn_unique_tokens = sum(r["reply_tokens"] for r in clean_syn_rows)

    mix_stats = {}
    output_sha256 = {
        "train_1024.jsonl": wa_train_sha,
        clean_syn_path.name: file_sha256(clean_syn_path),
    }

    for mult in (2, 3):
        rng = random.Random(42 + mult)
        combined = list(wa_rows) + list(clean_syn_rows) * mult
        rng.shuffle(combined)
        out_name = f"mixed_v3_1_{mult}x_train_1024.jsonl"
        out_path = V3_1_DIR / out_name
        atomic_write(out_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined))
        output_sha256[out_name] = file_sha256(out_path)
        syn_toks = syn_unique_tokens * mult
        mix_stats[out_name] = {
            "total_examples": len(combined),
            "whatsapp_examples": len(wa_rows),
            "whatsapp_reply_tokens": wa_tokens,
            "synth_unique_examples": len(clean_syn_rows),
            "synth_multiplier": mult,
            "synth_examples": len(clean_syn_rows) * mult,
            "synth_reply_tokens": syn_toks,
            "synth_token_share": round(syn_toks / (wa_tokens + syn_toks), 4),
        }

    manifest = {
        "status": "step9_v3_1_mixes",
        "holdout_groups_seen": 0,
        "holdout_example_id_overlap": 0,
        "source_whatsapp_report_sha256": file_sha256(V3_1_DIR / "preprocess_report.json"),
        "source_synth_report_sha256": file_sha256(SYNTH_EXPORTS / "preprocess_report.json"),
        "excluded_synth_ids": sorted(excluded_syn_ids),
        "wa_only": {
            "total_examples": len(wa_rows),
            "whatsapp_reply_tokens": wa_tokens,
            "synth_examples": 0,
            "synth_reply_tokens": 0,
            "synth_token_share": 0.0,
        },
        "clean_synth_unique": {
            "examples": len(clean_syn_rows),
            "reply_tokens": syn_unique_tokens,
        },
        "mixes": mix_stats,
        "output_sha256": output_sha256,
    }
    atomic_write(V3_1_DIR / "mix_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
