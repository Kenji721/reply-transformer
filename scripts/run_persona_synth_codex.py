#!/usr/bin/env python3
"""Sub-batched Codex orchestration for Luna generation and Terra review of persona-synth-v1."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_persona_synth_v1_blueprint import OUT, digest, jsonl, read, rows  # noqa: E402
from preprocess_step9_pilot import TOKENIZER, ByteBPE, encode  # noqa: E402
from validate_persona_synth_v1 import SCORES, bubbles, check_text, require, specs  # noqa: E402

GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario_id": {"type": "string"},
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string", "enum": ["CONTACT", "WRITER"]},
                                "bubbles": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["role", "bubbles"],
                            "additionalProperties": False,
                        },
                    },
                    "writer_intent": {"type": "string"},
                    "reply_bubbles": {"type": "array", "items": {"type": "string"}},
                    "cited_fact_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "scenario_id",
                    "turns",
                    "writer_intent",
                    "reply_bubbles",
                    "cited_fact_ids",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario_id": {"type": "string"},
                    "scores": {
                        "type": "object",
                        "properties": {
                            "grounding": {"type": "integer", "enum": [0, 1, 2]},
                            "naturalness": {"type": "integer", "enum": [0, 1, 2]},
                            "context_fit": {"type": "integer", "enum": [0, 1, 2]},
                            "intent_fit": {"type": "integer", "enum": [0, 1, 2]},
                            "bubble_quality": {"type": "integer", "enum": [0, 1, 2]},
                        },
                        "required": list(SCORES),
                        "additionalProperties": False,
                    },
                    "verdict": {"type": "string", "enum": ["approve", "revise", "reject"]},
                    "cited_fact_ids": {"type": "array", "items": {"type": "string"}},
                    "revised_reply_bubbles": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                    },
                    "review_note": {"type": "string"},
                },
                "required": [
                    "scenario_id",
                    "scores",
                    "verdict",
                    "cited_fact_ids",
                    "revised_reply_bubbles",
                    "review_note",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def expected_roles(n_turns: int) -> list[str]:
    start = "CONTACT" if n_turns % 2 == 1 else "WRITER"
    other = "WRITER" if start == "CONTACT" else "CONTACT"
    return [start if i % 2 == 0 else other for i in range(n_turns)]


def validate_raw_row(spec: dict, row: dict, facts: dict[str, str], tok: ByteBPE) -> None:
    require(row.get("scenario_id") == spec["scenario_id"], "scenario_id mismatch")
    turns = row.get("turns")
    want_roles = expected_roles(spec["target_turns_before_reply"])
    got_roles = [t.get("role") for t in turns] if isinstance(turns, list) else None
    require(
        isinstance(turns, list) and got_roles == want_roles,
        f"{spec['scenario_id']}: expected exact turn roles {want_roles}, got {got_roles}",
    )
    for idx, t in enumerate(turns):
        role = t.get("role")
        max_b = 4 if role == "CONTACT" else 5
        bubbles(t.get("bubbles"), max_b, facts)
        for b in t["bubbles"]:
            encode(tok, b)
        if idx == len(turns) - 1:
            require(
                len(t["bubbles"]) == spec["incoming_bubbles_target"],
                f"{spec['scenario_id']}: final turn incoming_bubbles_target={spec['incoming_bubbles_target']}, got {len(t['bubbles'])}",
            )
    intent = row.get("writer_intent")
    require(
        isinstance(intent, str) and bool(intent.strip()) == spec["include_intent"],
        f"{spec['scenario_id']}: writer_intent presence mismatch",
    )
    if intent:
        check_text(intent, facts)
        encode(tok, intent)
    rb = row.get("reply_bubbles")
    bubbles(rb, 5, facts)
    require(
        len(rb) == spec["outgoing_bubbles_target"],
        f"{spec['scenario_id']}: outgoing_bubbles_target mismatch",
    )
    for b in rb:
        encode(tok, b)
    encode(tok, "\n".join(rb))
    cited = row.get("cited_fact_ids")
    require(
        isinstance(cited, list) and set(cited) <= set(spec["allowed_fact_ids"]),
        f"{spec['scenario_id']}: unauthorized cited_fact_ids",
    )


def validate_review_row(spec: dict, row: dict, facts: dict[str, str], tok: ByteBPE) -> None:
    require(row.get("scenario_id") == spec["scenario_id"], "scenario_id mismatch")
    scores = row.get("scores")
    require(
        isinstance(scores, dict)
        and set(scores) == set(SCORES)
        and all(type(scores[k]) is int and 0 <= scores[k] <= 2 for k in SCORES),
        f"{spec['scenario_id']}: invalid scores",
    )
    verdict = row.get("verdict")
    require(verdict in ("approve", "revise", "reject"), f"{spec['scenario_id']}: invalid verdict")
    cited = row.get("cited_fact_ids")
    require(
        isinstance(cited, list) and set(cited) <= set(spec["allowed_fact_ids"]),
        f"{spec['scenario_id']}: unauthorized cited_fact_ids",
    )
    rev = row.get("revised_reply_bubbles")
    if verdict == "revise":
        bubbles(rev, 5, facts)
        require(
            len(rev) == spec["outgoing_bubbles_target"],
            f"{spec['scenario_id']}: revised_reply_bubbles count mismatch",
        )
        for b in rev:
            encode(tok, b)
        encode(tok, "\n".join(rev))
    else:
        require(rev is None, f"{spec['scenario_id']}: revised_reply_bubbles must be null unless revise")


def call_codex(model: str, prompt_text: str, schema: dict, timeout_s: int = 240) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        schema_path = tmp_dir / "schema.json"
        out_path = tmp_dir / "out.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "-C",
            str(ROOT),
            "-m",
            model,
            "-s",
            "read-only",
            "--ephemeral",
            "-c",
            "features.responses_websockets=false",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"codex exec ({model}) failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


def build_gen_prompt(
    specs_chunk: list[dict],
    facts: dict[str, str],
    style_guide: str,
    smoke_examples: str,
    retry_notes: dict[str, str] | None = None,
) -> str:
    used_fact_ids = sorted({fid for s in specs_chunk for fid in s["allowed_fact_ids"]})
    facts_subset = {fid: facts[fid] for fid in used_fact_ids}
    notes = (
        "\nRetry fixes required for previous validation errors:\n"
        + json.dumps(retry_notes, ensure_ascii=False, indent=2)
        if retry_notes
        else ""
    )
    enriched_specs = [
        {
            **s,
            "required_turn_roles": expected_roles(s["target_turns_before_reply"]),
            "required_final_contact_bubbles": s["incoming_bubbles_target"],
            "required_reply_bubbles": s["outgoing_bubbles_target"],
        }
        for s in specs_chunk
    ]
    return (
        "You are Luna generating fictional everyday Mexican Spanish multi-bubble WhatsApp conversations.\n"
        "Do NOT run any shell commands or read any files. Return ONLY JSON matching the output schema.\n\n"
        "STYLE GUIDE:\n"
        + style_guide
        + "\n\nAPPROVED CALIBRATION EXAMPLES (tone reference):\n"
        + smoke_examples
        + "\n\nALLOWED FACTS FOR THIS CHUNK (fact_id -> statement):\n"
        + json.dumps(facts_subset, ensure_ascii=False, indent=2)
        + "\n\nSCENARIO SPECS TO GENERATE (output one item per spec, exact scenario_id order):\n"
        + json.dumps(enriched_specs, ensure_ascii=False, indent=2)
        + notes
        + "\n\nREMINDERS:\n"
        "- turns MUST match `required_turn_roles` in EXACT order! Notice that when target_turns_before_reply is even (2, 4, or 6), `required_turn_roles` starts with `WRITER` so that the final turn is always `CONTACT`.\n"
        "- Final CONTACT turn bubble count MUST equal `required_final_contact_bubbles` (1..4); earlier CONTACT turns 1..4; WRITER turns 1..5.\n"
        "- `reply_bubbles` length MUST equal `required_reply_bubbles` (1..5).\n"
        "- `writer_intent` must be non-empty concise intent if `include_intent=true`, else `\"\"`.\n"
        "- `cited_fact_ids` must be a subset of `allowed_fact_ids`.\n"
        "- No newlines/\\r inside individual bubbles; no fact IDs or tags (<CONTACT>, [REDACTED_*], etc.) inside text.\n"
        "- Make every reply unique and authentic Mexican Spanish texting.\n"
    )


def build_review_prompt(
    specs_chunk: list[dict],
    raw_chunk: list[dict],
    facts: dict[str, str],
    style_guide: str,
    retry_notes: dict[str, str] | None = None,
) -> str:
    used_fact_ids = sorted({fid for s in specs_chunk for fid in s["allowed_fact_ids"]})
    facts_subset = {fid: facts[fid] for fid in used_fact_ids}
    paired = [
        {"spec": s, "generated": r}
        for s, r in zip(specs_chunk, raw_chunk, strict=True)
    ]
    notes = (
        "\nRetry fixes required for previous validation errors:\n"
        + json.dumps(retry_notes, ensure_ascii=False, indent=2)
        if retry_notes
        else ""
    )
    return (
        "You are Terra performing an independent strict quality and grounding review of Luna's fictional Mexican Spanish conversations.\n"
        "Do NOT run any shell commands or read any files. Return ONLY JSON matching the output schema.\n\n"
        "STYLE GUIDE & RUBRIC:\n"
        + style_guide
        + "\n\nFACTS REFERENCED BY THIS CHUNK:\n"
        + json.dumps(facts_subset, ensure_ascii=False, indent=2)
        + "\n\nREVIEW RUBRIC (0=failure, 1=needs improvement, 2=good):\n"
        "- grounding: personal facts only from allowed_fact_ids or prior conversation; uncertainty_noncommittal never invents commitments/prices/schedules.\n"
        "- naturalness: authentic casual Mexican Spanish texting voice appropriate to relationship (never stiff/AI-like).\n"
        "- context_fit: reply naturally addresses the final incoming CONTACT bubbles in thread context.\n"
        "- intent_fit: aligns with writer_intent when include_intent=true (or stays natural when empty).\n"
        "- bubble_quality: bubble splits feel natural and concise.\n"
        "VERDICT RULES:\n"
        "- 'approve': grounding==2 and all scores>=1 and total>=8/10.\n"
        "- 'revise': context turns are solid/grounded, and rewriting revised_reply_bubbles (exact length outgoing_bubbles_target) fixes tone/intent/grounding/bubbles.\n"
        "- 'reject': unsupported facts planted in earlier context turns, contradictory context, or fundamentally off-spec.\n"
        "- Set revised_reply_bubbles=null unless verdict=='revise'. When verdict=='revise', revised_reply_bubbles MUST have exact length spec.outgoing_bubbles_target, no newlines inside bubbles, and no fact IDs.\n\n"
        "CONVERSATIONS TO REVIEW (output one item per scenario_id in exact order):\n"
        + json.dumps(paired, ensure_ascii=False, indent=2)
        + notes
    )


def run_chunk_generate(
    chunk_idx: int,
    specs_chunk: list[dict],
    facts: dict[str, str],
    style_guide: str,
    smoke_examples: str,
    tok: ByteBPE,
    model: str,
) -> tuple[int, list[dict]]:
    pending = list(specs_chunk)
    accepted: dict[str, dict] = {}
    retry_notes: dict[str, str] = {}
    for attempt in range(3):
        prompt_text = build_gen_prompt(pending, facts, style_guide, smoke_examples, retry_notes or None)
        payload = call_codex(model, prompt_text, GEN_SCHEMA)
        by_id = {r["scenario_id"]: r for r in payload.get("items", []) if isinstance(r, dict) and "scenario_id" in r}
        next_pending = []
        next_notes = {}
        for spec in pending:
            sid = spec["scenario_id"]
            row = by_id.get(sid)
            if row is None:
                next_pending.append(spec)
                next_notes[sid] = "Missing from output items"
                continue
            try:
                validate_raw_row(spec, row, facts, tok)
                accepted[sid] = row
            except Exception as exc:
                next_pending.append(spec)
                next_notes[sid] = str(exc)
        if not next_pending:
            break
        pending = next_pending
        retry_notes = next_notes
        print(f"generate chunk {chunk_idx} attempt {attempt+1} retrying {len(pending)} items", flush=True)
    if len(accepted) != len(specs_chunk):
        raise RuntimeError(f"generate chunk {chunk_idx} failed items: {retry_notes}")
    return chunk_idx, [accepted[s["scenario_id"]] for s in specs_chunk]


def run_chunk_review(
    chunk_idx: int,
    specs_chunk: list[dict],
    raw_chunk: list[dict],
    facts: dict[str, str],
    style_guide: str,
    tok: ByteBPE,
    model: str,
) -> tuple[int, list[dict]]:
    raw_map = {r["scenario_id"]: r for r in raw_chunk}
    pending = list(specs_chunk)
    accepted: dict[str, dict] = {}
    retry_notes: dict[str, str] = {}
    for attempt in range(3):
        prompt_text = build_review_prompt(
            pending,
            [raw_map[s["scenario_id"]] for s in pending],
            facts,
            style_guide,
            retry_notes or None,
        )
        payload = call_codex(model, prompt_text, REVIEW_SCHEMA)
        by_id = {r["scenario_id"]: r for r in payload.get("items", []) if isinstance(r, dict) and "scenario_id" in r}
        next_pending = []
        next_notes = {}
        for spec in pending:
            sid = spec["scenario_id"]
            row = by_id.get(sid)
            if row is None:
                next_pending.append(spec)
                next_notes[sid] = "Missing from output items"
                continue
            try:
                validate_review_row(spec, row, facts, tok)
                accepted[sid] = row
            except Exception as exc:
                next_pending.append(spec)
                next_notes[sid] = str(exc)
        if not next_pending:
            break
        pending = next_pending
        retry_notes = next_notes
        print(f"review chunk {chunk_idx} attempt {attempt+1} retrying {len(pending)} items", flush=True)
    if len(accepted) != len(specs_chunk):
        raise RuntimeError(f"review chunk {chunk_idx} failed items: {retry_notes}")
    return chunk_idx, [accepted[s["scenario_id"]] for s in specs_chunk]


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["generate", "review"], required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--only-batch", type=str, default=None)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--luna-model", default="gpt-6-luna")
    parser.add_argument("--terra-model", default="gpt-6.1-terra")
    args = parser.parse_args()

    manifest, facts = specs()
    tok = ByteBPE.load(ROOT / "configs/tokenizers/byte_bpe_8k_v2.json")
    style_guide = (OUT / "style_guide.md").read_text(encoding="utf-8")
    smoke_examples = (ROOT / "private/luna/persona-v1/approved-smoke.jsonl").read_text(encoding="utf-8")

    batches = [f"batch_{i:02d}" for i in range(1, 6)]
    if args.only_batch:
        batches = [args.only_batch]

    if args.stage == "generate":
        raw_dir = OUT / "raw"
        raw_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        all_tasks: list[tuple[str, int, list[dict]]] = []
        for batch in batches:
            batch_specs = [s for s in manifest if s["batch"] == batch]
            chunks = [batch_specs[i : i + args.chunk_size] for i in range(0, len(batch_specs), args.chunk_size)]
            if args.max_chunks is not None:
                chunks = chunks[: args.max_chunks]
            for idx, ch in enumerate(chunks):
                all_tasks.append((batch, idx, ch))
        results_by_batch: dict[str, dict[int, list[dict]]] = {b: {} for b in batches}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_chunk_generate,
                    idx,
                    ch,
                    facts,
                    style_guide,
                    smoke_examples,
                    tok,
                    args.luna_model,
                ): (batch, idx, len(ch))
                for batch, idx, ch in all_tasks
            }
            for fut in as_completed(futs):
                batch, idx, count = futs[fut]
                _, items = fut.result()
                results_by_batch[batch][idx] = items
                print(f"generated {batch} chunk {idx+1} ({len(items)} rows)", flush=True)
        if args.max_chunks is None:
            merged_all = [
                item
                for batch in batches
                for idx in sorted(results_by_batch[batch])
                for item in results_by_batch[batch][idx]
            ]
            spec_by_id = {s["scenario_id"]: s for s in manifest}
            seen_replies: set[str] = set()
            dupes: list[dict] = []
            for item in merged_all:
                key = unicodedata.normalize("NFC", "\n".join(item["reply_bubbles"])).strip()
                if key in seen_replies:
                    dupes.append(spec_by_id[item["scenario_id"]])
                seen_replies.add(key)
            if dupes:
                _, fixed = run_chunk_generate(
                    99,
                    dupes,
                    facts,
                    style_guide,
                    smoke_examples,
                    tok,
                    args.luna_model,
                )
                fixed_map = {r["scenario_id"]: r for r in fixed}
                merged_all = [fixed_map.get(r["scenario_id"], r) for r in merged_all]
            by_id = {r["scenario_id"]: r for r in merged_all}
            for batch in batches:
                batch_specs = [s for s in manifest if s["batch"] == batch]
                merged = [by_id[s["scenario_id"]] for s in batch_specs]
                dest = raw_dir / f"{batch}.jsonl"
                jsonl(dest, merged)
                print(f"wrote {dest.relative_to(ROOT)} rows={len(merged)} sha256={digest(dest)}", flush=True)
    else:
        rev_dir = OUT / "reviewed"
        rev_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        all_tasks = []
        raw_by_batch = {
            batch: {r["scenario_id"]: r for r in rows(OUT / "raw" / f"{batch}.jsonl")}
            for batch in batches
        }
        for batch in batches:
            batch_specs = [s for s in manifest if s["batch"] == batch]
            chunks = [batch_specs[i : i + args.chunk_size] for i in range(0, len(batch_specs), args.chunk_size)]
            if args.max_chunks is not None:
                chunks = chunks[: args.max_chunks]
            for idx, ch in enumerate(chunks):
                all_tasks.append((batch, idx, ch))
        results_by_batch = {b: {} for b in batches}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_chunk_review,
                    idx,
                    ch,
                    [raw_by_batch[batch][s["scenario_id"]] for s in ch],
                    facts,
                    style_guide,
                    tok,
                    args.terra_model,
                ): (batch, idx)
                for batch, idx, ch in all_tasks
            }
            for fut in as_completed(futs):
                batch, idx = futs[fut]
                _, items = fut.result()
                results_by_batch[batch][idx] = items
                print(f"reviewed {batch} chunk {idx+1} ({len(items)} rows)", flush=True)
        if args.max_chunks is None:
            for batch in batches:
                merged = [item for idx in sorted(results_by_batch[batch]) for item in results_by_batch[batch][idx]]
                dest = rev_dir / f"{batch}.jsonl"
                jsonl(dest, merged)
                print(f"wrote {dest.relative_to(ROOT)} rows={len(merged)} sha256={digest(dest)}", flush=True)


if __name__ == "__main__":
    main()
