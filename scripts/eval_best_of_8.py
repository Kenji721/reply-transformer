#!/usr/bin/env python3
"""Best-of-8 (pass@1 vs pass@8) diagnostic on 25 stratified fictional persona-synth-v2 dev prompts."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.benchmark import (  # noqa: E402
    ModernDecoderRunner,
    clustered_bootstrap_ci,
    detect_failures,
)

CONFIG_PATH = ROOT / "configs/runpod_176m_4b.json"
TOKENIZER_PATH = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
SYNTH_DEV_PATH = ROOT / "private/luna/persona-synth-v2/exports/dev_common_256_1024.jsonl"
SYNTH_TEST_PATH = ROOT / "private/luna/persona-synth-v2/exports/test_1024.jsonl"
KB20_PATH = ROOT / "configs/benchmarks/kenjibench20_v1.jsonl"
PERSONA_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/persona_profile_v2.json"
MLFLOW_DB_PATH = ROOT / "runs/mlflow/tracking.db"
MLFLOW_EXPERIMENT = "kenjibench20-v1"

SEEDS = tuple(range(7001, 7009))
PRIMARY_FAILURES = (
    "none",
    "semantic_drift",
    "repetition",
    "prompt_echo",
    "generic_filler",
    "hallucination",
    "voice_mismatch",
)


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def select_stratified_25(rows: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """Select 25 prompts stratified proportionally across all 5 synthetic dev categories."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    # Proportional allocation totaling 25 across all 5 categories (keeping all 3 of smallest cat)
    quotas = {
        "everyday_mexican_chat": 7,
        "identity_and_life_qa": 7,
        "opinions_values_mindset": 5,
        "cold_start_short": 3,
        "uncertainty_honesty": 3,
    }
    assert sum(quotas.values()) == 25
    selected: list[dict[str, Any]] = []
    for cat, q in sorted(quotas.items()):
        pool = by_cat[cat]
        assert len(pool) >= q, f"Insufficient rows in {cat}: {len(pool)} < {q}"
        selected.extend(pool[:q])

    pos = {r["example_id"]: idx for idx, r in enumerate(rows)}
    selected.sort(key=lambda r: pos[r["example_id"]])
    return selected


def build_best_of_8_schema() -> dict[str, Any]:
    cand_schema = {
        "type": "object",
        "properties": {
            "cand_idx": {"type": "integer", "enum": list(range(8))},
            "acceptable": {"type": "boolean"},
            "sense": {"type": "integer", "enum": [0, 1, 2]},
            "primary_failure": {"type": "string", "enum": list(PRIMARY_FAILURES)},
        },
        "required": ["cand_idx", "acceptable", "sense", "primary_failure"],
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
                        "example_id": {"type": "string"},
                        "candidates": {"type": "array", "items": cand_schema},
                        "best_idx": {"type": "integer", "enum": list(range(8))},
                        "worst_idx": {"type": "integer", "enum": list(range(8))},
                    },
                    "required": ["example_id", "candidates", "best_idx", "worst_idx"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def judge_best_of_8_chunk(
    chunk: list[dict[str, Any]],
    facts_compact: list[dict[str, str]],
    voice_rules: dict[str, Any],
) -> list[dict[str, Any]]:
    schema = build_best_of_8_schema()
    prompt = (
        "You are Astra (gpt-6.2-astra), evaluating Best-of-8 candidate replies (cand_idx 0..7) "
        "from a Mexican Spanish reply model on fictional NO-RAG persona-synth-v2 dev prompts.\n"
        "For EACH of the 8 candidates per prompt, evaluate:\n"
        "- sense: 0 (irrelevant/contradictory/loop), 1 (partially related/awkward/generic), 2 (directly & coherently answers the conversation).\n"
        "- acceptable: true ONLY IF sense == 2 AND natural casual Mexican voice AND zero hallucinated bio facts or loops.\n"
        "- primary_failure: 'none' if acceptable (or minor imperfection without failure), otherwise pick the main cause from "
        "['semantic_drift', 'repetition', 'prompt_echo', 'generic_filler', 'hallucination', 'voice_mismatch'].\n"
        "Also pick best_idx (0..7) and worst_idx (0..7) for each prompt.\n"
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
    expected_ids = {c["example_id"] for c in chunk}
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
                if len(items) == len(chunk) and {i["example_id"] for i in items} == expected_ids:
                    valid = True
                    for item in items:
                        cands = item.get("candidates", [])
                        if len(cands) != 8 or {c["cand_idx"] for c in cands} != set(range(8)):
                            valid = False
                            last_err = f"Candidate index mismatch in {item['example_id']}"
                            break
                    if valid:
                        return items
                else:
                    last_err = f"Item ID/count mismatch (attempt {attempt})"
            else:
                last_err = f"rc={proc.returncode}: {proc.stderr.strip()[:300]}"
        print(f"Best-of-8 judge retry {attempt}/3 after: {last_err}", flush=True)
    raise RuntimeError(f"Best-of-8 judge failed after 3 attempts: {last_err}")


def log_to_mlflow(summary: dict[str, Any]) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.resolve()}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    mid = summary["model_id"]
    ckpt_sha = summary["checkpoint_sha256"]
    with mlflow.start_run(run_name=f"best_of_8_{mid}_{ckpt_sha[:8]}"):
        mlflow.log_params(
            {
                "eval_type": "best_of_8",
                "model_id": mid,
                "checkpoint_sha256": ckpt_sha,
                "n_prompts": summary["n_prompts"],
                "k": summary["k"],
                "seeds": ",".join(str(s) for s in SEEDS),
            }
        )
        mlflow.log_metrics(
            {
                "bo8.pass_at_1_acceptable": float(summary["pass_at_1_acceptable"]["mean"]),
                "bo8.pass_at_8_acceptable": float(summary["pass_at_8_acceptable"]),
                "bo8.headroom_pp": float(summary["headroom_pp"]),
                "bo8.mean_sense_at_1": float(summary["mean_sense_at_1"]["mean"]),
                "bo8.mean_max_sense_at_8": float(summary["mean_max_sense_at_8"]),
                "bo8.tier1_clean_at_1": float(summary["tier1_clean_at_1"]),
                "bo8.tier1_clean_at_8": float(summary["tier1_clean_at_8"]),
            }
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/reports/kenjibench20-step3-ablation/best_of_8.json")
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--skip-mlflow", action="store_true")
    p.add_argument("--force-judge", action="store_true")
    return p.parse_args()


def main() -> None:
    os.umask(0o077)
    args = parse_args()
    dev_rows = load_jsonl(SYNTH_DEV_PATH)
    test_eids = {r["example_id"] for r in load_jsonl(SYNTH_TEST_PATH)}
    kb20_prompts = {r["prompt_1024"].strip() for r in load_jsonl(KB20_PATH)}

    selected = select_stratified_25(dev_rows, seed=42)
    for row in selected:
        assert row["example_id"] not in test_eids
        assert row["prompt_1024"].strip() not in kb20_prompts

    ckpt_path = args.checkpoint.resolve()
    ckpt_sha = file_sha256(ckpt_path)

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gen_cache = out_path.parent / f"best_of_8_gens_{args.model_id}_{ckpt_sha[:12]}.json"

    if gen_cache.is_file():
        items_gen = json.loads(gen_cache.read_text(encoding="utf-8"))
        print(f"[Best-of-8] Loaded cached 200 generations from {gen_cache.name}", flush=True)
    else:
        t0 = time.monotonic()
        print(f"[Best-of-8] Sampling 25×8=200 replies for {args.model_id} on {args.device}...", flush=True)
        runner = ModernDecoderRunner(ckpt_path, CONFIG_PATH, TOKENIZER_PATH, device=args.device)
        items_gen = []
        try:
            for idx, row in enumerate(selected, 1):
                last_contact = row["context_turns_1024"][-1]["text"]
                cands = []
                for c_idx, seed in enumerate(SEEDS):
                    gen = runner.sample_reply(row["prompt_1024"], seed=seed, temperature=0.7, top_p=0.9, max_new_tokens=128)
                    fails = detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"])
                    cands.append({"cand_idx": c_idx, "seed": seed, **gen, "failures": fails})
                items_gen.append(
                    {
                        "example_id": row["example_id"],
                        "category": row["category"],
                        "prompt_1024": row["prompt_1024"],
                        "reference_reply": row["reply"],
                        "candidates": cands,
                    }
                )
                if idx % 5 == 0:
                    print(f"[Best-of-8] Generated {idx}/25 prompts ({time.monotonic() - t0:.1f}s)", flush=True)
        finally:
            runner.close()
        atomic_write(gen_cache, json.dumps(items_gen, indent=2, ensure_ascii=False) + "\n")

    tier1_clean_samples = [
        not c["failures"]["any_hard_failure"] for it in items_gen for c in it["candidates"]
    ]
    tier1_clean_at_1 = round(sum(tier1_clean_samples) / len(tier1_clean_samples), 4)
    tier1_clean_at_8 = round(
        sum(1 for it in items_gen if any(not c["failures"]["any_hard_failure"] for c in it["candidates"])) / len(items_gen),
        4,
    )

    # Judge via Astra in 5 chunks of 5 prompts
    profile = json.loads(PERSONA_PROFILE_PATH.read_text(encoding="utf-8"))
    facts_compact = [{"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]} for f in profile["facts"]]
    voice_rules = profile["voice_rules"]

    chunk_dir = out_path.parent / "best_of_8_chunks" / f"{args.model_id}_{ckpt_sha[:12]}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    judge_input = [
        {
            "example_id": it["example_id"],
            "category": it["category"],
            "prompt": it["prompt_1024"],
            "candidates": [{"cand_idx": c["cand_idx"], "reply": c["reply"]} for c in it["candidates"]],
        }
        for it in items_gen
    ]

    all_judged: list[dict[str, Any]] = []
    for c_idx in range(5):
        chunk = judge_input[c_idx * 5 : (c_idx + 1) * 5]
        c_path = chunk_dir / f"chunk_{c_idx:02d}.json"
        if not args.force_judge and c_path.is_file():
            judged = json.loads(c_path.read_text(encoding="utf-8"))
        else:
            print(f"[Best-of-8 judge] Astra chunk {c_idx + 1}/5...", flush=True)
            judged = judge_best_of_8_chunk(chunk, facts_compact, voice_rules)
            atomic_write(c_path, json.dumps(judged, indent=2, ensure_ascii=False) + "\n")
        all_judged.extend(judged)

    judged_map = {j["example_id"]: j for j in all_judged}
    acc_clusters: dict[str, list[float]] = {}
    sense_clusters: dict[str, list[float]] = {}
    pass_at_8_flags: list[int] = []
    max_sense_at_8: list[int] = []
    failure_hist = Counter()
    merged_items: list[dict[str, Any]] = []

    for it in items_gen:
        eid = it["example_id"]
        j = judged_map[eid]
        cand_scores = {c["cand_idx"]: c for c in j["candidates"]}
        acc_list = []
        sense_list = []
        enriched_cands = []
        for c in it["candidates"]:
            sc = cand_scores[c["cand_idx"]]
            acc_list.append(1.0 if sc["acceptable"] else 0.0)
            sense_list.append(float(sc["sense"]))
            failure_hist[sc["primary_failure"]] += 1
            enriched_cands.append({**c, "judge": sc})
        acc_clusters[eid] = acc_list
        sense_clusters[eid] = sense_list
        pass_at_8_flags.append(1 if any(a > 0.5 for a in acc_list) else 0)
        max_sense_at_8.append(int(max(sense_list)))
        merged_items.append(
            {
                **{k: v for k, v in it.items() if k != "candidates"},
                "best_idx": j["best_idx"],
                "worst_idx": j["worst_idx"],
                "candidates": enriched_cands,
            }
        )

    pass_at_1_ci = clustered_bootstrap_ci(acc_clusters, n_boot=1000, seed=42)
    sense_at_1_ci = clustered_bootstrap_ci(sense_clusters, n_boot=1000, seed=42)
    pass_at_8 = round(float(np.mean(pass_at_8_flags)), 4)
    headroom_pp = round((pass_at_8 - pass_at_1_ci["mean"]) * 100.0, 2)

    summary = {
        "model_id": args.model_id,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "n_prompts": len(selected),
        "k": 8,
        "n_generations": len(selected) * 8,
        "category_counts": dict(Counter(r["category"] for r in selected)),
        "tier1_clean_at_1": tier1_clean_at_1,
        "tier1_clean_at_8": tier1_clean_at_8,
        "pass_at_1_acceptable": pass_at_1_ci,
        "pass_at_8_acceptable": pass_at_8,
        "pass_at_8_count": int(sum(pass_at_8_flags)),
        "headroom_pp": headroom_pp,
        "mean_sense_at_1": sense_at_1_ci,
        "mean_max_sense_at_8": round(float(np.mean(max_sense_at_8)), 4),
        "failure_mode_histogram": {k: failure_hist[k] for k in PRIMARY_FAILURES},
        "items": merged_items,
    }
    atomic_write(out_path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if not args.skip_mlflow:
        log_to_mlflow(summary)

    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
