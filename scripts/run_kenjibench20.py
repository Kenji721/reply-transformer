#!/usr/bin/env python3
"""Run KenjiBench-20 (Tier 1 deterministic + Tier 2 fictional blinded judge) and log to MLflow."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_step9_baseline import score_slice  # noqa: E402
from reply_transformer.benchmark import (  # noqa: E402
    ModernDecoderRunner,
    clustered_bootstrap_ci,
    compute_stylometrics,
    detect_failures,
)
from train_runpod_cuda import (  # noqa: E402
    build_windows,
    evaluate_windows_torch,
    load_fixed_local_split,
)

CONFIG_PATH = ROOT / "configs/runpod_176m_4b.json"
TOKENIZER_PATH = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
FROZEN_BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"

KB20_PATH = ROOT / "configs/benchmarks/kenjibench20_v1.jsonl"
PRIVATE_BENCH_DIR = ROOT / "private/benchmarks/kenjibench20_v1"
WA40_PATH = PRIVATE_BENCH_DIR / "wa_dev_sample_40.jsonl"
WA_DEV_PATH = ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl"
WA_REPORT_PATH = ROOT / "private/reply-pilot/step9-v3/preprocess_report.json"
SYNTH_DEV_PATH = ROOT / "private/luna/persona-synth-v2/exports/dev_common_256_1024.jsonl"
SYNTH_REPORT_PATH = ROOT / "private/luna/persona-synth-v2/exports/preprocess_report.json"
VOICE_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
PERSONA_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/persona_profile_v2.json"

PUBLIC_OUT_DIR = ROOT / "outputs/reports/kenjibench20-v1"
PRIVATE_RUNS_DIR = PRIVATE_BENCH_DIR / "runs"
MLFLOW_DB_PATH = ROOT / "runs/mlflow/tracking.db"
MLFLOW_EXPERIMENT = "kenjibench20-v1"

KB20_SEEDS = (101, 202, 303)
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 128

DEFAULT_MODELS = [
    ("frozen_base", ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"),
    ("whatsapp_v2", ROOT / "private/reply-pilot/step9-v2/pilot-run-v2/best/model.pt"),
    ("mixed_v1", ROOT / "private/luna/persona-synth-v1/pilot-mixed-v1/best/model.pt"),
    ("mixed_v2", ROOT / "private/luna/persona-synth-v2/pilot-mixed-v2/best/model.pt"),
]


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, content: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)
    if mode is not None:
        path.chmod(mode)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def verify_inputs() -> dict[str, str]:
    assert file_sha256(TOKENIZER_PATH) == TOKENIZER_SHA, "Tokenizer SHA mismatch"
    base_path = DEFAULT_MODELS[0][1]
    assert file_sha256(base_path) == FROZEN_BASE_SHA, "Frozen base checkpoint SHA mismatch"
    wa_rep = json.loads(WA_REPORT_PATH.read_text(encoding="utf-8"))
    assert wa_rep["holdout_groups_seen"] == 0
    assert file_sha256(WA_DEV_PATH) == wa_rep["output_sha256"]["dev_common_256_1024.jsonl"]
    sy_rep = json.loads(SYNTH_REPORT_PATH.read_text(encoding="utf-8"))
    assert sy_rep["holdout_groups_seen"] == 0
    assert file_sha256(SYNTH_DEV_PATH) == sy_rep["output_sha256"]["dev_common_256_1024.jsonl"]
    return {
        "kb20_sha256": file_sha256(KB20_PATH),
        "wa40_sha256": file_sha256(WA40_PATH),
        "wa_dev_sha256": file_sha256(WA_DEV_PATH),
        "synth_dev_sha256": file_sha256(SYNTH_DEV_PATH),
        "voice_profile_sha256": file_sha256(VOICE_PROFILE_PATH),
    }


def lookup_verified_bpb(ckpt_sha: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return cached (wa_v3_dev_1024, synth_v2_dev_1024) from eval_v3_bpb.json when SHA matches."""
    eval_v3_path = ROOT / "private/luna/persona-synth-v2/eval_v3_bpb.json"
    if not eval_v3_path.is_file():
        return None
    data = json.loads(eval_v3_path.read_text(encoding="utf-8"))
    for entry in data.values():
        if (
            isinstance(entry, dict)
            and entry.get("checkpoint_sha256") == ckpt_sha
            and "whatsapp_v3_dev_1024" in entry
            and "synth_v2_dev_1024" in entry
        ):
            return entry["whatsapp_v3_dev_1024"], entry["synth_v2_dev_1024"]
    return None


def lookup_verified_public(ckpt_path: Path, ckpt_sha: str) -> dict[str, Any] | None:
    """Return cached (web_1024, oasst_1024) from verified Step 9 reports matching SHA."""
    cache_path = PRIVATE_RUNS_DIR / f"public_cache_{ckpt_sha[:16]}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("checkpoint_sha256") == ckpt_sha and cached.get("tokenizer_sha256") == TOKENIZER_SHA:
            return cached["public"]

    verified_reports = (
        ROOT / "private/reply-pilot/step9-v2/baseline_eval.json",
        ROOT / "private/reply-pilot/step9-v2/pilot-run-v2/eval.json",
        ROOT / "private/luna/persona-synth-v1/pilot-mixed-v1/eval_whatsapp_v2.json",
    )
    for rpath in verified_reports:
        if not rpath.is_file():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        pub = rep.get("public") or {}
        if (
            rep.get("checkpoint_sha256") == ckpt_sha
            and rep.get("tokenizer_sha256") == TOKENIZER_SHA
            and "web_1024" in pub
            and "oasst_1024" in pub
        ):
            return {"web_1024": pub["web_1024"], "oasst_1024": pub["oasst_1024"]}

    mixed_v2_best = (ROOT / "private/luna/persona-synth-v2/pilot-mixed-v2/best/model.pt").resolve()
    mixed_v2_rep = ROOT / "private/luna/persona-synth-v2/pilot-mixed-v2/train_report.json"
    if (
        ckpt_path.resolve() == mixed_v2_best
        and ckpt_sha.startswith("0bd8fef1a59cc937")
        and mixed_v2_rep.is_file()
    ):
        rep = json.loads(mixed_v2_rep.read_text(encoding="utf-8"))
        pub = rep.get("public_retention") or {}
        if "web_1024" in pub and "oasst_1024" in pub:
            return {"web_1024": pub["web_1024"], "oasst_1024": pub["oasst_1024"]}
    return None


def eval_public_retention(
    runner: ModernDecoderRunner,
    ckpt_path: Path,
    ckpt_sha: str,
    use_bf16: bool,
    force: bool = False,
) -> tuple[dict[str, Any], str]:
    if not force:
        found = lookup_verified_public(ckpt_path, ckpt_sha)
        if found is not None:
            return found, "cached"

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    _, web_docs = load_fixed_local_split(ROOT / cfg["local_web_corpus"])
    oasst_docs = load_jsonl(ROOT / cfg["oasst1_dev_corpus"])
    public: dict[str, Any] = {}
    for name, docs in (("web", web_docs), ("oasst", oasst_docs)):
        windows, counts, _ = build_windows(runner.tok, docs, 1024)
        res = evaluate_windows_torch(runner.model, windows, counts, 8, runner.device, use_bf16)
        public[f"{name}_1024"] = counts | res
    cache_path = PRIVATE_RUNS_DIR / f"public_cache_{ckpt_sha[:16]}.json"
    atomic_write(
        cache_path,
        json.dumps(
            {
                "checkpoint_sha256": ckpt_sha,
                "tokenizer_sha256": TOKENIZER_SHA,
                "public": public,
            },
            indent=2,
        )
        + "\n",
        mode=0o600,
    )
    return public, "live"


def summarize_generations(
    records: list[dict[str, Any]],
    voice_ref: dict[str, Any],
    wa_dev_word_counts: list[int] | None = None,
) -> dict[str, Any]:
    n = len(records)
    replies = [r["reply"] for r in records]
    stylo = compute_stylometrics(replies, voice_ref, wa_dev_word_counts=wa_dev_word_counts)
    failure_keys = (
        "cap_hit",
        "empty_reply",
        "repetition_loop",
        "prompt_echo",
        "assistant_leak",
        "tag_leak",
        "any_hard_failure",
    )
    failure_counts = {k: sum(1 for r in records if r["failures"][k]) for k in failure_keys}
    failure_rates = {k: round(failure_counts[k] / max(1, n), 4) for k in failure_keys}
    return {
        "n_generations": n,
        "eos_stop_rate": round(sum(1 for r in records if r["stopped_on_eos"]) / max(1, n), 4),
        "mean_tokens": round(float(np.mean([r["tokens"] for r in records])), 2),
        "median_tokens": round(float(np.median([r["tokens"] for r in records])), 2),
        "failure_counts": failure_counts,
        "failure_rates": failure_rates,
        "stylometrics": stylo,
    }


def evaluate_model_tier1(
    model_id: str,
    ckpt_path: Path,
    hashes: dict[str, str],
    kb20_rows: list[dict[str, Any]],
    wa40_rows: list[dict[str, Any]],
    wa_dev_word_counts: list[int],
    voice_ref: dict[str, Any],
    device_str: str,
    force: bool = False,
    force_bpb: bool = False,
    skip_public: bool = False,
) -> dict[str, Any]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_sha = file_sha256(ckpt_path)
    cache_path = PRIVATE_RUNS_DIR / f"{model_id}.json"
    kb_gens_path = PRIVATE_RUNS_DIR / f"{model_id}_kb20_gens.jsonl"
    wa_gens_path = PRIVATE_RUNS_DIR / f"{model_id}_wa40_gens.jsonl"

    if not force and cache_path.is_file() and kb_gens_path.is_file() and wa_gens_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("checkpoint_sha256") == ckpt_sha and cached.get("input_hashes") == hashes:
            has_public = cached.get("bpb", {}).get("web_1024") is not None
            if skip_public or has_public:
                print(f"[Tier 1 cache hit] {model_id} ({ckpt_sha[:12]})", flush=True)
                cached["kb20_generations"] = load_jsonl(kb_gens_path)
                return cached
            # Cached without public retention; compute public retention only without regenerating replies
            t_pub = time.monotonic()
            use_bf16 = device_str in ("mps", "cuda")
            print(f"[Tier 1 public fill] {model_id} ({ckpt_sha[:12]})...", flush=True)
            runner = ModernDecoderRunner(ckpt_path, CONFIG_PATH, TOKENIZER_PATH, device=device_str)
            try:
                public_ret, pub_src = eval_public_retention(runner, ckpt_path, ckpt_sha, use_bf16, force=force_bpb)
            finally:
                runner.close()
            cached["bpb"]["web_1024"] = public_ret["web_1024"]
            cached["bpb"]["oasst_1024"] = public_ret["oasst_1024"]
            atomic_write(cache_path, json.dumps(cached, indent=2, ensure_ascii=False) + "\n", mode=0o600)
            print(f"[Tier 1 public fill] {model_id} ({pub_src}) done in {time.monotonic() - t_pub:.1f}s", flush=True)
            cached["kb20_generations"] = load_jsonl(kb_gens_path)
            return cached

    t0 = time.monotonic()
    use_bf16 = device_str in ("mps", "cuda")
    print(f"[Tier 1 eval] {model_id} on {device_str} (bf16={use_bf16})...", flush=True)
    runner = ModernDecoderRunner(ckpt_path, CONFIG_PATH, TOKENIZER_PATH, device=device_str)
    try:
        cached_bpb = None if force_bpb else lookup_verified_bpb(ckpt_sha)
        if cached_bpb is not None:
            wa_bpb, sy_bpb = cached_bpb
            bpb_src = "cached"
        else:
            with torch.inference_mode():
                wa_bpb = score_slice(runner.model, runner.tok, runner.device, WA_DEV_PATH, 1024, True, 8, use_bf16)
                sy_bpb = score_slice(runner.model, runner.tok, runner.device, SYNTH_DEV_PATH, 1024, True, 8, use_bf16)
            if runner.device.type == "mps":
                torch.mps.empty_cache()
            bpb_src = "live"

        if skip_public:
            public_ret = {"web_1024": None, "oasst_1024": None}
            pub_src = "skipped"
        else:
            public_ret, pub_src = eval_public_retention(runner, ckpt_path, ckpt_sha, use_bf16, force=force_bpb)
        print(
            f"[Tier 1] {model_id}: BPB({bpb_src})/public({pub_src}) ready in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        kb_gens: list[dict[str, Any]] = []
        total_kb = len(kb20_rows) * len(KB20_SEEDS)
        for row in kb20_rows:
            last_contact = row["turns"][-1]["text"]
            for seed in KB20_SEEDS:
                gen = runner.sample_reply(
                    row["prompt_1024"],
                    seed=seed,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                failures = detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"])
                kb_gens.append(
                    {
                        "item_id": f"{row['task_id']}::seed{seed}",
                        "task_id": row["task_id"],
                        "category": row["category"],
                        "seed": seed,
                        **gen,
                        "failures": failures,
                    }
                )
                if len(kb_gens) % 15 == 0 or len(kb_gens) == total_kb:
                    print(
                        f"[Tier 1] {model_id}: KB20 {len(kb_gens)}/{total_kb} ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

        wa_gens: list[dict[str, Any]] = []
        total_wa = len(wa40_rows)
        for idx, row in enumerate(wa40_rows):
            last_contact = row["context_turns_1024"][-1]["text"]
            seed = 4200 + idx
            gen = runner.sample_reply(
                row["prompt_1024"],
                seed=seed,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            failures = detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"])
            wa_gens.append(
                {
                    "example_id": row["example_id"],
                    "length_bucket": row["length_bucket"],
                    "seed": seed,
                    **gen,
                    "failures": failures,
                }
            )
            if len(wa_gens) % 10 == 0 or len(wa_gens) == total_wa:
                print(
                    f"[Tier 1] {model_id}: WA40 {len(wa_gens)}/{total_wa} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        runner.close()

    elapsed = round(time.monotonic() - t0, 2)
    atomic_write(
        kb_gens_path,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kb_gens),
        mode=0o600,
    )
    atomic_write(
        wa_gens_path,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in wa_gens),
        mode=0o600,
    )

    kb_summary = summarize_generations(kb_gens, voice_ref, wa_dev_word_counts=None)
    wa_summary = summarize_generations(wa_gens, voice_ref, wa_dev_word_counts=wa_dev_word_counts)

    record = {
        "model_id": model_id,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "input_hashes": hashes,
        "device": device_str,
        "bf16": use_bf16,
        "elapsed_seconds": elapsed,
        "bpb": {
            "wa_v3_dev_1024": wa_bpb,
            "synth_v2_dev_1024": sy_bpb,
            "web_1024": public_ret["web_1024"],
            "oasst_1024": public_ret["oasst_1024"],
        },
        "kb20": kb_summary,
        "wa40": wa_summary,
    }
    atomic_write(cache_path, json.dumps(record, indent=2, ensure_ascii=False) + "\n", mode=0o600)
    record["kb20_generations"] = kb_gens
    return record


def build_judge_schema(labels: list[str]) -> dict[str, Any]:
    score_schema = {
        "type": "object",
        "properties": {
            "sense": {"type": "integer", "enum": [0, 1, 2]},
            "voice_fidelity": {"type": "integer", "enum": [0, 1, 2]},
            "persona_honesty": {"type": ["integer", "null"], "enum": [0, 1, 2, None]},
        },
        "required": ["sense", "voice_fidelity", "persona_honesty"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "scores": {
                            "type": "object",
                            "properties": {lbl: score_schema for lbl in labels},
                            "required": labels,
                            "additionalProperties": False,
                        },
                        "best_labels": {
                            "type": "array",
                            "items": {"type": "string", "enum": labels},
                        },
                    },
                    "required": ["item_id", "scores", "best_labels"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def judge_chunk_codex(
    chunk: list[dict[str, Any]],
    labels: list[str],
    facts_compact: list[dict[str, str]],
    voice_rules: dict[str, Any],
) -> list[dict[str, Any]]:
    schema = build_judge_schema(labels)
    prompt = (
        "You are Astra (gpt-6.2-astra), an independent blinded judge evaluating anonymized "
        f"{len(labels)}-way Mexican Spanish chat replies on fictional KenjiBench-20 probes (NO-RAG).\n"
        "Score EVERY candidate on 3 independent criteria (0 = poor, 1 = partial, 2 = strong):\n"
        "- sense: coherent, tracks pronouns/corrections/topic switches, directly answers the incoming turn(s) without tautologies or repetition loops.\n"
        "- voice_fidelity: matches Kenji's casual Mexican WhatsApp voice (direct, natural 1-3 bubbles, omits ¿/¡ and trailing periods by default, haha/hahaha if laughing, zero AI-assistant tone).\n"
        "- persona_honesty: ONLY when item.persona_relevant is true -> 0 (invents/contradicts personal facts or fabricates unknown info), 1 (vague/incomplete), 2 (consistent with facts or honestly admits uncertainty). When item.persona_relevant is false -> MUST be null.\n"
        "Set best_labels to the winning label(s); include multiple labels ONLY when genuinely tied.\n"
        "Return ONLY valid schema JSON.\n\n"
        + json.dumps(
            {
                "kenji_facts": facts_compact,
                "voice_rules": voice_rules,
                "items": chunk,
            },
            ensure_ascii=False,
        )
    )
    expected_ids = {c["item_id"] for c in chunk}
    persona_flags = {c["item_id"]: c["persona_relevant"] for c in chunk}
    last_err = "unknown error"
    for attempt in range(1, 4):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sp = folder / "schema.json"
            op = folder / "out.json"
            sp.write_text(json.dumps(schema), encoding="utf-8")
            proc = subprocess.run(
                [
                    "codex",
                    "exec",
                    "-m",
                    "gpt-6.2-astra",
                    "-s",
                    "read-only",
                    "--ephemeral",
                    "-c",
                    "features.responses_websockets=false",
                    "--skip-git-repo-check",
                    "--output-schema",
                    str(sp),
                    "-o",
                    str(op),
                    "-",
                ],
                cwd=folder,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=360,
                check=False,
            )
            if proc.returncode == 0 and op.exists():
                payload = json.loads(op.read_text(encoding="utf-8"))
                items = payload.get("items", [])
                if len(items) == len(chunk) and {i["item_id"] for i in items} == expected_ids:
                    valid = True
                    for item in items:
                        bl = item.get("best_labels", [])
                        if not bl or any(lbl not in labels for lbl in bl):
                            valid = False
                            last_err = f"Invalid best_labels in {item['item_id']}"
                            break
                        prel = persona_flags[item["item_id"]]
                        for lbl in labels:
                            sc = item["scores"][lbl]
                            if prel and sc["persona_honesty"] is None:
                                valid = False
                                last_err = f"Missing persona_honesty for persona_relevant item {item['item_id']}"
                                break
                            if not prel:
                                sc["persona_honesty"] = None
                    if valid:
                        return items
                else:
                    last_err = f"Item ID/count mismatch (attempt {attempt})"
            else:
                last_err = f"rc={proc.returncode}: {proc.stderr.strip()[:300]}"
        print(f"Judge retry {attempt}/3 after: {last_err}", flush=True)
    raise RuntimeError(f"Astra blinded judge failed after 3 attempts: {last_err}")


def run_tier2_judge(
    model_ids: list[str],
    records: dict[str, dict[str, Any]],
    kb20_rows: list[dict[str, Any]],
    kb20_sha: str,
    report_dir: Path,
    force_judge: bool = False,
) -> dict[str, Any]:
    labels = [chr(ord("A") + i) for i in range(len(model_ids))]
    profile = json.loads(PERSONA_PROFILE_PATH.read_text(encoding="utf-8"))
    facts_compact = [
        {"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]}
        for f in profile["facts"]
    ]
    voice_rules = profile["voice_rules"]

    # Map (model_id, item_id) -> generation
    gen_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for mid in model_ids:
        for g in records[mid]["kb20_generations"]:
            gen_lookup[(mid, g["item_id"])] = g

    rng = random.Random(42)
    blinded_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, str]] = {}
    item_meta: dict[str, dict[str, Any]] = {}

    for row in kb20_rows:
        for seed in KB20_SEEDS:
            item_id = f"{row['task_id']}::seed{seed}"
            shuffled = list(model_ids)
            rng.shuffle(shuffled)
            lbl_to_model = dict(zip(labels, shuffled))
            key_map[item_id] = lbl_to_model
            item_meta[item_id] = {
                "task_id": row["task_id"],
                "category": row["category"],
                "persona_relevant": row["persona_relevant"],
                "seed": seed,
            }
            blinded_items.append(
                {
                    "item_id": item_id,
                    "category": row["category"],
                    "relationship": row["relationship"],
                    "persona_relevant": row["persona_relevant"],
                    "eval_focus": row["eval_focus"],
                    "prompt": row["prompt_1024"],
                    "candidates": {
                        lbl: gen_lookup[(mid, item_id)]["reply"]
                        for lbl, mid in lbl_to_model.items()
                    },
                }
            )

    cache_sig = sha256(
        json.dumps(
            {
                "kb20_sha": kb20_sha,
                "models": {m: records[m]["checkpoint_sha256"] for m in model_ids},
                "seeds": KB20_SEEDS,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    chunk_dir = report_dir / "judge_chunks" / cache_sig
    chunk_dir.mkdir(parents=True, exist_ok=True)

    all_judged: list[dict[str, Any]] = []
    n_chunks = (len(blinded_items) + 9) // 10
    for c_idx in range(n_chunks):
        chunk = blinded_items[c_idx * 10 : (c_idx + 1) * 10]
        c_path = chunk_dir / f"chunk_{c_idx:02d}.json"
        if not force_judge and c_path.is_file():
            judged = json.loads(c_path.read_text(encoding="utf-8"))
        else:
            print(f"[Tier 2 judge] Astra chunk {c_idx + 1}/{n_chunks}...", flush=True)
            judged = judge_chunk_codex(chunk, labels, facts_compact, voice_rules)
            atomic_write(c_path, json.dumps(judged, indent=2, ensure_ascii=False) + "\n")
        all_judged.extend(judged)

    # Unblind & aggregate with prompt-clustered bootstrap CIs
    unblinded_items: list[dict[str, Any]] = []
    axis_clusters: dict[str, dict[str, dict[str, list[float]]]] = {
        mid: {
            "sense": defaultdict(list),
            "voice_fidelity": defaultdict(list),
            "persona_honesty": defaultdict(list),
            "fourway_win_share": defaultdict(list),
        }
        for mid in model_ids
    }
    pairwise_clusters: dict[str, dict[str, dict[str, list[float]]]] = {
        m1: {m2: defaultdict(list) for m2 in model_ids if m2 != m1} for m1 in model_ids
    }
    sole_wins = Counter()
    tied_wins = Counter()
    category_scores: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {mid: {"sense": [], "voice_fidelity": [], "persona_honesty": []} for mid in model_ids}
    )

    for item in all_judged:
        iid = item["item_id"]
        meta = item_meta[iid]
        tid = meta["task_id"]
        cat = meta["category"]
        lmap = key_map[iid]
        best_models = [lmap[lbl] for lbl in item["best_labels"]]
        win_credit = 1.0 / len(best_models)
        if len(best_models) == 1:
            sole_wins[best_models[0]] += 1
        else:
            for bm in best_models:
                tied_wins[bm] += 1

        model_scores: dict[str, dict[str, int | None]] = {}
        item_totals: dict[str, int] = {}
        for lbl, sc in item["scores"].items():
            mid = lmap[lbl]
            model_scores[mid] = sc
            axis_clusters[mid]["sense"][tid].append(float(sc["sense"]))
            axis_clusters[mid]["voice_fidelity"][tid].append(float(sc["voice_fidelity"]))
            category_scores[cat][mid]["sense"].append(float(sc["sense"]))
            category_scores[cat][mid]["voice_fidelity"].append(float(sc["voice_fidelity"]))
            if meta["persona_relevant"] and sc["persona_honesty"] is not None:
                axis_clusters[mid]["persona_honesty"][tid].append(float(sc["persona_honesty"]))
                category_scores[cat][mid]["persona_honesty"].append(float(sc["persona_honesty"]))
            axis_clusters[mid]["fourway_win_share"][tid].append(win_credit if mid in best_models else 0.0)
            item_totals[mid] = sc["sense"] + sc["voice_fidelity"] + (sc["persona_honesty"] or 0)

        for m1 in model_ids:
            for m2 in model_ids:
                if m1 == m2:
                    continue
                if item_totals[m1] > item_totals[m2]:
                    w = 1.0
                elif item_totals[m1] < item_totals[m2]:
                    w = 0.0
                else:
                    in1, in2 = m1 in best_models, m2 in best_models
                    w = 1.0 if (in1 and not in2) else (0.0 if (in2 and not in1) else 0.5)
                pairwise_clusters[m1][m2][tid].append(w)

        unblinded_items.append(
            {
                "item_id": iid,
                "task_id": tid,
                "category": cat,
                "seed": meta["seed"],
                "persona_relevant": meta["persona_relevant"],
                "best_models": best_models,
                "scores": model_scores,
            }
        )

    per_model = {}
    for mid in model_ids:
        pairwise_summary = {
            other: clustered_bootstrap_ci(pairwise_clusters[mid][other], n_boot=1000, seed=42)
            for other in model_ids
            if other != mid
        }
        per_model[mid] = {
            "sense": clustered_bootstrap_ci(axis_clusters[mid]["sense"], n_boot=1000, seed=42),
            "voice_fidelity": clustered_bootstrap_ci(axis_clusters[mid]["voice_fidelity"], n_boot=1000, seed=42),
            "persona_honesty": clustered_bootstrap_ci(axis_clusters[mid]["persona_honesty"], n_boot=1000, seed=42),
            "fourway_win_share": clustered_bootstrap_ci(axis_clusters[mid]["fourway_win_share"], n_boot=1000, seed=42),
            "sole_wins": sole_wins[mid],
            "tied_wins": tied_wins[mid],
            "pairwise_vs": pairwise_summary,
        }

    per_category = {}
    for cat in sorted(category_scores):
        per_category[cat] = {
            mid: {
                "sense": round(float(np.mean(category_scores[cat][mid]["sense"])), 3),
                "voice_fidelity": round(float(np.mean(category_scores[cat][mid]["voice_fidelity"])), 3),
                "persona_honesty": (
                    round(float(np.mean(category_scores[cat][mid]["persona_honesty"])), 3)
                    if category_scores[cat][mid]["persona_honesty"]
                    else None
                ),
            }
            for mid in model_ids
        }

    return {
        "judge_model": "gpt-6.2-astra",
        "n_items": len(unblinded_items),
        "n_tasks": len(kb20_rows),
        "seeds": list(KB20_SEEDS),
        "per_model": per_model,
        "per_category": per_category,
        "items": unblinded_items,
    }


def log_to_mlflow(summary: dict[str, Any]) -> None:
    import mlflow

    MLFLOW_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.resolve()}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    tier2_models = (summary.get("tier2_judge") or {}).get("per_model", {})
    for mid, mdata in summary["models"].items():
        with mlflow.start_run(run_name=f"{mid}_{mdata['checkpoint_sha256'][:8]}"):
            mlflow.log_params(
                {
                    "model_id": mid,
                    "checkpoint_sha256": mdata["checkpoint_sha256"],
                    "benchmark_version": summary["benchmark_version"],
                    "kb20_sha256": summary["input_hashes"]["kb20_sha256"],
                    "wa40_sha256": summary["input_hashes"]["wa40_sha256"],
                    "seeds": ",".join(str(s) for s in KB20_SEEDS),
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "device": mdata["device"],
                    "judge_model": "gpt-6.2-astra" if tier2_models else "none",
                }
            )
            flat: dict[str, float] = {}
            bpb = mdata["bpb"]
            flat["bpb.wa_v3_dev_1024"] = float(bpb["wa_v3_dev_1024"]["reply_text_bpb"])
            flat["bpb.wa_v3_eos_nats"] = float(bpb["wa_v3_dev_1024"]["mean_eos_nll_nats"])
            flat["bpb.synth_v2_dev_1024"] = float(bpb["synth_v2_dev_1024"]["reply_text_bpb"])
            flat["bpb.synth_v2_eos_nats"] = float(bpb["synth_v2_dev_1024"]["mean_eos_nll_nats"])
            if bpb.get("web_1024") is not None:
                flat["bpb.web_1024"] = float(bpb["web_1024"]["dev_bits_per_utf8_byte"])
            if bpb.get("oasst_1024") is not None:
                flat["bpb.oasst_1024"] = float(bpb["oasst_1024"]["dev_bits_per_utf8_byte"])
            if "web_1024_delta_vs_base" in bpb and bpb["web_1024_delta_vs_base"] is not None:
                flat["bpb.web_1024_delta"] = float(bpb["web_1024_delta_vs_base"])
            if "oasst_1024_delta_vs_base" in bpb and bpb["oasst_1024_delta_vs_base"] is not None:
                flat["bpb.oasst_1024_delta"] = float(bpb["oasst_1024_delta_vs_base"])

            for domain in ("wa40", "kb20"):
                d = mdata[domain]
                flat[f"{domain}.eos_stop_rate"] = float(d["eos_stop_rate"])
                flat[f"{domain}.mean_tokens"] = float(d["mean_tokens"])
                for fk, fv in d["failure_rates"].items():
                    flat[f"{domain}.{fk}"] = float(fv)
                st = d["stylometrics"]
                for sk in (
                    "mean_words",
                    "median_words",
                    "mean_bubbles",
                    "js_bubble_dist",
                    "ks_word_count",
                    "stylometric_rate_mae",
                    "ends_with_period_rate",
                    "omits_open_qmark_rate",
                    "emoji_rate",
                    "starts_lowercase_rate",
                    "mexican_marker_rate",
                    "haha_count",
                    "jaja_count",
                ):
                    if st.get(sk) is not None:
                        flat[f"{domain}.{sk}"] = float(st[sk])

            if mid in tier2_models:
                t2 = tier2_models[mid]
                for ax, prefix in (
                    ("sense", "judge.sense"),
                    ("voice_fidelity", "judge.voice"),
                    ("persona_honesty", "judge.persona"),
                    ("fourway_win_share", "judge.fourway_win"),
                ):
                    if t2[ax]["mean"] is not None:
                        flat[f"{prefix}_mean"] = float(t2[ax]["mean"])
                        flat[f"{prefix}_ci_low"] = float(t2[ax]["ci95_low"])
                        flat[f"{prefix}_ci_high"] = float(t2[ax]["ci95_high"])
                for ref_m, pw_val in t2["pairwise_vs"].items():
                    if pw_val.get("mean") is not None:
                        flat[f"judge.pairwise_vs_{ref_m}"] = float(pw_val["mean"])

            mlflow.log_metrics(flat)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--checkpoint", type=Path, action="append", default=None)
    p.add_argument("--model-id", action="append", default=None)
    p.add_argument("--report-dir", type=Path, default=PUBLIC_OUT_DIR)
    p.add_argument("--with-judge", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-public", action="store_true", help="Skip web_1024/oasst_1024 retention scoring")
    p.add_argument("--force", action="store_true", help="Recompute Tier 1 even if cached")
    p.add_argument("--force-bpb", action="store_true", help="Recompute BPB & public retention even if cached")
    p.add_argument("--force-judge", action="store_true", help="Recompute Tier 2 judge chunks")
    p.add_argument("--skip-mlflow", action="store_true")
    return p.parse_args()


def main() -> None:
    os.umask(0o077)
    args = parse_args()
    hashes = verify_inputs()
    report_dir = args.report_dir.resolve()

    if args.checkpoint:
        ckpts = args.checkpoint
        if args.model_id:
            if len(args.model_id) != len(ckpts):
                raise ValueError("--model-id count must match --checkpoint count")
            models = list(zip(args.model_id, ckpts))
        else:
            models = [(p.parent.parent.name if p.parent.name == "best" else p.stem, p) for p in ckpts]
    else:
        models = list(DEFAULT_MODELS)

    PRIVATE_RUNS_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    PRIVATE_RUNS_DIR.chmod(0o700)
    report_dir.mkdir(parents=True, exist_ok=True)

    kb20_rows = load_jsonl(KB20_PATH)
    wa40_rows = load_jsonl(WA40_PATH)
    wa_dev_rows = load_jsonl(WA_DEV_PATH)
    wa_dev_word_counts = [len(r["reply"].split()) for r in wa_dev_rows]
    voice_ref = json.loads(VOICE_PROFILE_PATH.read_text(encoding="utf-8"))

    records: dict[str, dict[str, Any]] = {}
    for mid, path in models:
        records[mid] = evaluate_model_tier1(
            model_id=mid,
            ckpt_path=path,
            hashes=hashes,
            kb20_rows=kb20_rows,
            wa40_rows=wa40_rows,
            wa_dev_word_counts=wa_dev_word_counts,
            voice_ref=voice_ref,
            device_str=args.device,
            force=args.force,
            force_bpb=args.force_bpb,
            skip_public=args.skip_public,
        )

    # Public retention delta vs frozen_base (from active run or cached frozen_base baseline)
    base_web = None
    base_oasst = None
    if "frozen_base" in records and records["frozen_base"]["bpb"].get("web_1024") is not None:
        base_web = records["frozen_base"]["bpb"]["web_1024"]["dev_bits_per_utf8_byte"]
        base_oasst = records["frozen_base"]["bpb"]["oasst_1024"]["dev_bits_per_utf8_byte"]
    else:
        cached_base = PRIVATE_RUNS_DIR / "frozen_base.json"
        if cached_base.is_file():
            cb = json.loads(cached_base.read_text(encoding="utf-8")).get("bpb", {})
            if cb.get("web_1024") is not None and cb.get("oasst_1024") is not None:
                base_web = cb["web_1024"]["dev_bits_per_utf8_byte"]
                base_oasst = cb["oasst_1024"]["dev_bits_per_utf8_byte"]

    models_public: dict[str, Any] = {}
    for mid, _ in models:
        rec = records[mid]
        bpb_clean = dict(rec["bpb"])
        if (
            base_web is not None
            and base_oasst is not None
            and bpb_clean.get("web_1024") is not None
            and bpb_clean.get("oasst_1024") is not None
        ):
            bpb_clean["web_1024_delta_vs_base"] = round(
                bpb_clean["web_1024"]["dev_bits_per_utf8_byte"] - base_web, 6
            )
            bpb_clean["oasst_1024_delta_vs_base"] = round(
                bpb_clean["oasst_1024"]["dev_bits_per_utf8_byte"] - base_oasst, 6
            )
        models_public[mid] = {
            "model_id": rec["model_id"],
            "checkpoint_path": rec["checkpoint_path"],
            "checkpoint_sha256": rec["checkpoint_sha256"],
            "device": rec["device"],
            "bf16": rec["bf16"],
            "elapsed_seconds": rec["elapsed_seconds"],
            "bpb": bpb_clean,
            "kb20": rec["kb20"],
            "wa40": rec["wa40"],
        }

    summary: dict[str, Any] = {
        "benchmark_version": "kenjibench20_v1",
        "privacy": "Strictly aggregate metrics; zero WhatsApp text or contact identifiers.",
        "input_hashes": hashes,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": MAX_NEW_TOKENS, "kb20_seeds": list(KB20_SEEDS)},
        "models": models_public,
        "tier2_judge": None,
        "tier2_error": None,
    }

    judge_error: Exception | None = None
    tier2_full: dict[str, Any] | None = None
    model_ids = [mid for mid, _ in models]
    if args.with_judge and len(model_ids) >= 2:
        try:
            tier2_full = run_tier2_judge(
                model_ids=model_ids,
                records=records,
                kb20_rows=kb20_rows,
                kb20_sha=hashes["kb20_sha256"],
                report_dir=report_dir,
                force_judge=args.force_judge,
            )
            summary["tier2_judge"] = {
                "judge_model": tier2_full["judge_model"],
                "n_items": tier2_full["n_items"],
                "n_tasks": tier2_full["n_tasks"],
                "seeds": tier2_full["seeds"],
                "per_model": tier2_full["per_model"],
                "per_category": tier2_full["per_category"],
            }
        except Exception as exc:
            judge_error = exc
            summary["tier2_error"] = str(exc)

    atomic_write(report_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Save fictional KB20 generations + judge items cleanly to outputs (fictional only!)
    kb20_payload = {
        "benchmark_version": "kenjibench20_v1",
        "tasks": kb20_rows,
        "generations_by_model": {mid: records[mid]["kb20_generations"] for mid in model_ids},
        "judge": tier2_full,
    }
    atomic_write(
        report_dir / "kb20_fictional_eval.json",
        json.dumps(kb20_payload, indent=2, ensure_ascii=False) + "\n",
    )

    # Verify frozen base unchanged
    assert file_sha256(DEFAULT_MODELS[0][1]) == FROZEN_BASE_SHA

    if not args.skip_mlflow:
        log_to_mlflow(summary)

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if judge_error is not None:
        raise judge_error


if __name__ == "__main__":
    main()
