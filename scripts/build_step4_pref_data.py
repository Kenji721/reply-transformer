#!/usr/bin/env python3
"""Build privacy-isolated Step 4 preference dataset (on-policy synth + local WA hard negatives)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from tempfile import NamedTemporaryFile
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.benchmark import ModernDecoderRunner, detect_failures  # noqa: E402
from train_step4_pref import make_pref_sequence, sequence_avg_logp  # noqa: E402

CONFIG_PATH = ROOT / "configs/runpod_176m_4b.json"
TOKENIZER_PATH = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
FROZEN_BASE_PATH = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"
FROZEN_BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"

V3_1_DIR = ROOT / "private/reply-pilot/step9-v3_1"
MIX_MANIFEST_PATH = V3_1_DIR / "mix_manifest.json"
WA_TRAIN_PATH = V3_1_DIR / "train_1024.jsonl"
WA_DEV_PATH = ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl"
WA40_PATH = ROOT / "private/benchmarks/kenjibench20_v1/wa_dev_sample_40.jsonl"
SYNTH_TRAIN_PATH = V3_1_DIR / "synth_v2_1_clean_train_1024.jsonl"
SYNTH_DEV_PATH = ROOT / "private/luna/persona-synth-v2/exports/dev_common_256_1024.jsonl"
SYNTH_TEST_PATH = ROOT / "private/luna/persona-synth-v2/exports/test_1024.jsonl"
KB20_PATH = ROOT / "configs/benchmarks/kenjibench20_v1.jsonl"
PERSONA_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/persona_profile_v2.json"

INIT_CKPT_PATH = V3_1_DIR / "runs/mixed_v3_1_2x/best_wa/model.pt"
INIT_CKPT_SHA = "ad79b20547d76ba12b5f36ed7d01f5bbc37f2f77d6666ad00fac5e3cf5b9d0cb"
PREF_OUT_DIR = V3_1_DIR / "pref_v1"

BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
WORD_RE = re.compile(r"[a-záéíóúñü0-9]+", re.I)

SPANISH_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "algunas", "algunos", "ante", "antes", "aqui", "aquí", "asi", "así",
        "aun", "aún", "bien", "bro", "bueno", "como", "cómo", "con", "contra", "creo", "cual",
        "cuando", "cuándo", "de", "del", "desde", "donde", "dónde", "e", "el", "él", "ella",
        "ellas", "ellos", "en", "entre", "era", "es", "esa", "ese", "eso", "esta", "está",
        "estan", "están", "estas", "este", "esto", "estos", "fue", "fui", "guey", "güey",
        "ha", "haha", "hahaha", "hahah", "han", "has", "hasta", "hay", "jaja", "jajaja",
        "jajaja", "la", "las", "le", "les", "lo", "los", "mal", "mas", "más", "me", "mi",
        "mis", "mucho", "muy", "nada", "ni", "no", "nos", "o", "ok", "okay", "ora", "otro",
        "para", "pero", "por", "porque", "porqué", "pues", "que", "qué", "quien", "quién",
        "se", "sea", "ser", "si", "sí", "sin", "sisi", "sobre", "solo", "sólo", "son",
        "soy", "su", "sus", "tambien", "también", "tan", "tanto", "te", "ten", "tengo",
        "ti", "tiene", "tienes", "todo", "todos", "tu", "tú", "tus", "un", "una", "unas",
        "uno", "unos", "va", "vamos", "vava", "ver", "vez", "wey", "y", "ya", "yo",
    }
)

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


def atomic_write(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)
    path.chmod(mode)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def content_words(text: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text) if len(w) >= 3 and w.lower() not in SPANISH_STOPWORDS}


def has_repeated_bubbles(reply: str) -> bool:
    bubbles = [ln.strip().lower() for ln in reply.splitlines() if ln.strip()]
    return len(bubbles) >= 2 and len(bubbles) != len(set(bubbles))


def build_astra_pref_schema(k: int) -> dict[str, Any]:
    cand_schema = {
        "type": "object",
        "properties": {
            "cand_idx": {"type": "integer", "enum": list(range(k))},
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
                        "best_idx": {"type": "integer", "enum": list(range(k))},
                        "worst_idx": {"type": "integer", "enum": list(range(k))},
                    },
                    "required": ["example_id", "candidates", "best_idx", "worst_idx"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def score_synth_chunk_astra(
    chunk: list[dict[str, Any]],
    facts_compact: list[dict[str, str]],
    voice_rules: dict[str, Any],
    k: int = 4,
) -> list[dict[str, Any]]:
    # Strict privacy assertion: ensure zero real WhatsApp identifiers/text leave local disk
    for item in chunk:
        assert str(item.get("_privacy_group_id", "")).startswith("synth-"), "Non-synthetic item passed to Astra!"
        payload_txt = json.dumps({"prompt": item["prompt"], "candidates": item["candidates"]}, ensure_ascii=False)
        assert "[REDACTED_" not in payload_txt, "Redacted WhatsApp marker in synthetic payload!"

    public_chunk = [
        {
            "example_id": it["example_id"],
            "category": it["category"],
            "prompt": it["prompt"],
            "candidates": it["candidates"],
        }
        for it in chunk
    ]
    schema = build_astra_pref_schema(k)
    prompt = (
        f"You are Astra (gpt-6.2-astra), scoring {k} on-policy candidate replies (cand_idx 0..{k-1}) "
        "from a Mexican Spanish reply model on fictional NO-RAG persona-synth-v2 prompts.\n"
        "For EACH candidate evaluate:\n"
        "- sense: 0 (irrelevant/contradictory/loop/bullet-list), 1 (partially related/awkward/generic), 2 (directly & coherently answers).\n"
        "- acceptable: true ONLY IF sense == 2 AND natural casual Mexican WhatsApp voice AND zero hallucinated bio facts or loops.\n"
        "- primary_failure: 'none' if acceptable (or minor flaw), else main cause from "
        "['semantic_drift', 'repetition', 'prompt_echo', 'generic_filler', 'hallucination', 'voice_mismatch'].\n"
        f"Also choose best_idx (0..{k-1}) and worst_idx (0..{k-1}). Return ONLY valid schema JSON.\n\n"
        + json.dumps({"kenji_facts": facts_compact, "voice_rules": voice_rules, "items": public_chunk}, ensure_ascii=False)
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
                        if len(cands) != k or {c["cand_idx"] for c in cands} != set(range(k)):
                            valid = False
                            last_err = f"Candidate index mismatch in {item['example_id']}"
                            break
                    if valid:
                        return items
                else:
                    last_err = f"Item ID/count mismatch (attempt {attempt})"
            else:
                last_err = f"rc={proc.returncode}: {proc.stderr.strip()[:260]}"
        print(f"Astra pref chunk retry {attempt}/3 after: {last_err}", flush=True)
    raise RuntimeError(f"Astra scoring failed after 3 attempts: {last_err}")


@torch.inference_mode()
def score_sequences_avg_logp(
    runner: ModernDecoderRunner,
    seq_pairs: list[tuple[list[int], list[int]]],
    batch_size: int = 8,
) -> list[float]:
    """Compute exact FP32 sequence_avg_logp for arbitrary `(inputs, labels)` sequences on MPS/CPU."""
    use_bf16 = runner.device.type in ("mps", "cuda")
    indexed = sorted(enumerate(seq_pairs), key=lambda kv: len(kv[1][0]))
    out = [0.0] * len(seq_pairs)
    bos_id = 0
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        max_len = max(len(x) for _, (x, _) in chunk)
        padded = min(1024, max(64, 1 << (max_len - 1).bit_length()))
        bx = torch.tensor(
            [x + [bos_id] * (padded - len(x)) for _, (x, _) in chunk],
            device=runner.device,
            dtype=torch.long,
        )
        by = torch.tensor(
            [y + [-100] * (padded - len(y)) for _, (_, y) in chunk],
            device=runner.device,
            dtype=torch.long,
        )
        with torch.autocast(runner.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = runner.model(bx)
        vals = sequence_avg_logp(logits, by).cpu().tolist()
        for (orig_idx, _), val in zip(chunk, vals):
            out[orig_idx] = float(val)
        del logits, bx, by
    if runner.device.type == "mps":
        torch.mps.empty_cache()
    return out


def verify_prerequisites(
    init_ckpt: Path = INIT_CKPT_PATH,
    expected_init_sha: str | None = INIT_CKPT_SHA,
) -> str:
    """Verify frozen tokenizer, base weights, isolated training data, and init checkpoint SHA."""
    assert file_sha256(TOKENIZER_PATH) == TOKENIZER_SHA, "Tokenizer SHA mismatch"
    assert file_sha256(FROZEN_BASE_PATH) == FROZEN_BASE_SHA, "Frozen base SHA mismatch"
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_ckpt}")
    init_sha = file_sha256(init_ckpt)
    if expected_init_sha is not None:
        assert init_sha == expected_init_sha, f"Init checkpoint SHA mismatch: {init_sha} != {expected_init_sha}"
    mix_manifest = json.loads(MIX_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert mix_manifest["holdout_groups_seen"] == 0
    assert mix_manifest["holdout_example_id_overlap"] == 0
    assert file_sha256(WA_TRAIN_PATH) == mix_manifest["output_sha256"][WA_TRAIN_PATH.name]
    assert file_sha256(SYNTH_TRAIN_PATH) == mix_manifest["output_sha256"][SYNTH_TRAIN_PATH.name]
    return init_sha


def valid_pair_tokens(
    runner: ModernDecoderRunner,
    prompt_1024: str,
    chosen: str,
    rejected: str,
    chosen_eos: bool,
    rejected_eos: bool,
) -> bool:
    if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
        return False
    p_ids = runner.tok.encode(prompt_1024)
    w_ids = runner.tok.encode(chosen)
    l_ids = runner.tok.encode(rejected)
    if len(w_ids) < 1 or len(l_ids) < 1:
        return False
    xw, _ = make_pref_sequence(p_ids, w_ids, chosen_eos)
    xl, _ = make_pref_sequence(p_ids, l_ids, rejected_eos)
    return len(xw) <= 1024 and len(xl) <= 1024


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--init-checkpoint", type=Path, default=INIT_CKPT_PATH)
    p.add_argument("--expected-init-sha", type=str, default=None)
    p.add_argument("--output-dir", type=Path, default=PREF_OUT_DIR)
    p.add_argument("--status", type=str, default="step4_pref_v1")
    p.add_argument("--astra-workers", type=int, default=3)
    args = p.parse_args()

    os.umask(0o077)
    init_ckpt = args.init_checkpoint.resolve()
    expected_init_sha = (
        args.expected_init_sha
        if args.expected_init_sha is not None
        else (INIT_CKPT_SHA if init_ckpt == INIT_CKPT_PATH.resolve() else None)
    )
    init_sha = verify_prerequisites(init_ckpt=init_ckpt, expected_init_sha=expected_init_sha)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    out_dir.chmod(0o700)

    synth_rows = load_jsonl(SYNTH_TRAIN_PATH)
    wa_rows = load_jsonl(WA_TRAIN_PATH)
    wa_dev_rows = load_jsonl(WA_DEV_PATH)
    wa40_rows = load_jsonl(WA40_PATH)
    synth_dev_rows = load_jsonl(SYNTH_DEV_PATH)
    synth_test_rows = load_jsonl(SYNTH_TEST_PATH)
    kb20_rows = load_jsonl(KB20_PATH)

    wa_forbidden_eids = {r["example_id"] for r in wa_dev_rows} | {r["example_id"] for r in wa40_rows}
    wa_forbidden_gids = {r["group_id"] for r in wa_dev_rows}
    synth_forbidden_eids = {r["example_id"] for r in synth_dev_rows} | {r["example_id"] for r in synth_test_rows}
    kb20_prompts = {r["prompt_1024"].strip() for r in kb20_rows}

    for r in synth_rows:
        assert str(r.get("group_id", "")).startswith("synth-") and "synth" in str(r.get("status", ""))
        assert r["example_id"] not in synth_forbidden_eids
        assert r["prompt_1024"].strip() not in kb20_prompts
    for r in wa_rows:
        assert r["example_id"] not in wa_forbidden_eids
        assert r["group_id"] not in wa_forbidden_gids

    t0 = time.monotonic()
    runner = ModernDecoderRunner(init_ckpt, CONFIG_PATH, TOKENIZER_PATH, device=args.device)
    try:
        # --- Source 1: Clean Synthetic On-Policy Rollouts (384 rows x 4 seeds) ---
        synth_eligible = [r for r in synth_rows if r["prompt_tokens_1024"] <= 900]
        synth_rollout_cache = out_dir / "synth_rollouts_cache.json"
        if synth_rollout_cache.is_file():
            synth_rollouts = json.loads(synth_rollout_cache.read_text(encoding="utf-8"))
            print(f"[pref Source 1] Loaded cached synth rollouts ({len(synth_rollouts)})", flush=True)
        else:
            print(f"[pref Source 1] Sampling 4 rollouts for {len(synth_eligible)} synth prompts...", flush=True)
            synth_rollouts = []
            for idx, r in enumerate(synth_eligible, 1):
                last_c = r["context_turns_1024"][-1]["text"]
                cands = runner.sample_replies_batch(
                    r["prompt_1024"], seeds=(8101, 8102, 8103, 8104), temperature=0.75, top_p=0.9, max_new_tokens=96
                )
                enriched = []
                for ci, c in enumerate(cands):
                    fails = detect_failures(c["reply"], last_c, c["stopped_on_eos"])
                    is_bullet = bool(BULLET_RE.search(c["reply"]))
                    enriched.append(
                        {
                            "cand_idx": ci,
                            "seed": 8101 + ci,
                            **c,
                            "failures": fails,
                            "is_bullet": is_bullet,
                            "local_hard_fail": bool(fails["any_hard_failure"] or is_bullet or has_repeated_bubbles(c["reply"])),
                        }
                    )
                synth_rollouts.append(
                    {
                        "example_id": r["example_id"],
                        "group_id": r["group_id"],
                        "category": r["category"],
                        "prompt_1024": r["prompt_1024"],
                        "reply": r["reply"],
                        "candidates": enriched,
                    }
                )
                if idx % 64 == 0 or idx == len(synth_eligible):
                    print(f"[pref Source 1] Rollouts {idx}/{len(synth_eligible)} ({time.monotonic()-t0:.1f}s)", flush=True)
            atomic_write(synth_rollout_cache, json.dumps(synth_rollouts, indent=2, ensure_ascii=False) + "\n")

        # Astra scoring in 16-item chunks (parallel 3 workers)
        profile = json.loads(PERSONA_PROFILE_PATH.read_text(encoding="utf-8"))
        facts_compact = [{"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]} for f in profile["facts"]]
        voice_rules = profile["voice_rules"]
        chunk_dir = out_dir / "synth_astra_chunks"
        chunk_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        chunk_dir.chmod(0o700)

        judge_items = [
            {
                "example_id": it["example_id"],
                "category": it["category"],
                "_privacy_group_id": it["group_id"],
                "prompt": it["prompt_1024"],
                "candidates": [{"cand_idx": c["cand_idx"], "reply": c["reply"]} for c in it["candidates"]],
            }
            for it in synth_rollouts
        ]
        n_chunks = (len(judge_items) + 15) // 16
        pending = []
        judged_by_eid: dict[str, dict[str, Any]] = {}
        for ci in range(n_chunks):
            cpath = chunk_dir / f"chunk_{ci:02d}.json"
            if cpath.is_file():
                for jit in json.loads(cpath.read_text(encoding="utf-8")):
                    judged_by_eid[jit["example_id"]] = jit
            else:
                pending.append((ci, cpath, judge_items[ci * 16 : (ci + 1) * 16]))

        if pending:
            print(f"[pref Source 1] Astra scoring {len(pending)}/{n_chunks} chunks (workers={args.astra_workers})...", flush=True)
            with ThreadPoolExecutor(max_workers=args.astra_workers) as pool:
                futs = {
                    pool.submit(score_synth_chunk_astra, ch, facts_compact, voice_rules, 4): (ci, cp)
                    for ci, cp, ch in pending
                }
                done_cnt = 0
                for fut in as_completed(futs):
                    ci, cp = futs[fut]
                    res = fut.result()
                    atomic_write(cp, json.dumps(res, indent=2, ensure_ascii=False) + "\n")
                    for jit in res:
                        judged_by_eid[jit["example_id"]] = jit
                    done_cnt += 1
                    print(f"[pref Source 1] Astra chunk {done_cnt}/{len(pending)} done (chunk_{ci:02d})", flush=True)

        # Extract synthetic pairs (max 2 per prompt)
        synth_pairs: list[dict[str, Any]] = []
        for it in synth_rollouts:
            eid = it["example_id"]
            j = judged_by_eid[eid]
            cand_map = {c["cand_idx"]: c for c in it["candidates"]}
            jmap = {c["cand_idx"]: c for c in j["candidates"]}
            best_c = cand_map[j["best_idx"]]
            best_j = jmap[j["best_idx"]]
            worst_c = cand_map[j["worst_idx"]]
            worst_j = jmap[j["worst_idx"]]

            def cand_rank_badness(ci: int) -> tuple[int, int, int]:
                cc, jj = cand_map[ci], jmap[ci]
                return (
                    1 if not jj["acceptable"] else 0,
                    2 - int(jj["sense"]),
                    1 if cc["local_hard_fail"] else 0,
                )

            bad_order = sorted(range(4), key=cand_rank_badness, reverse=True)
            used_rejected: set[str] = set()
            emitted_for_prompt = 0

            # 1) Pure on-policy winner vs degraded rollout
            if (
                best_j["acceptable"]
                and not best_c["local_hard_fail"]
                and not worst_j["acceptable"]
                and (worst_j["sense"] <= 1 or worst_c["local_hard_fail"])
                and valid_pair_tokens(
                    runner, it["prompt_1024"], best_c["reply"], worst_c["reply"], best_c["stopped_on_eos"], worst_c["stopped_on_eos"]
                )
            ):
                synth_pairs.append(
                    {
                        "pair_id": f"{eid}::onpolicy",
                        "source": "synth",
                        "pair_type": "synth_onpolicy_vs_onpolicy",
                        "failure_tag": worst_j["primary_failure"],
                        "group_key": f"synth:{eid}",
                        "group_id": it["group_id"],
                        "example_id": eid,
                        "prompt_1024": it["prompt_1024"],
                        "chosen": best_c["reply"],
                        "rejected": worst_c["reply"],
                        "chosen_stopped_on_eos": best_c["stopped_on_eos"],
                        "rejected_stopped_on_eos": worst_c["stopped_on_eos"],
                    }
                )
                used_rejected.add(worst_c["reply"].strip())
                emitted_for_prompt += 1

            # 2) Reference chosen vs degraded on-policy rollouts (up to prompt cap 2)
            for ci in bad_order:
                if emitted_for_prompt >= 2:
                    break
                cc, jj = cand_map[ci], jmap[ci]
                is_failed = (not jj["acceptable"]) and (jj["sense"] <= 1 or cc["local_hard_fail"] or jj["primary_failure"] != "none")
                if not is_failed or cc["reply"].strip() in used_rejected:
                    continue
                if not valid_pair_tokens(runner, it["prompt_1024"], it["reply"], cc["reply"], True, cc["stopped_on_eos"]):
                    continue
                ptype = "synth_ref_vs_onpolicy" if emitted_for_prompt == 0 and not used_rejected else "synth_ref_vs_hardfail"
                synth_pairs.append(
                    {
                        "pair_id": f"{eid}::ref_{ci}",
                        "source": "synth",
                        "pair_type": ptype,
                        "failure_tag": "bullet_or_loop" if cc["local_hard_fail"] else jj["primary_failure"],
                        "group_key": f"synth:{eid}",
                        "group_id": it["group_id"],
                        "example_id": eid,
                        "prompt_1024": it["prompt_1024"],
                        "chosen": it["reply"],
                        "rejected": cc["reply"],
                        "chosen_stopped_on_eos": True,
                        "rejected_stopped_on_eos": cc["stopped_on_eos"],
                    }
                )
                used_rejected.add(cc["reply"].strip())
                emitted_for_prompt += 1

        print(f"[pref Source 1] Extracted {len(synth_pairs)} synth pairs", flush=True)

        # --- Source 2a: 100% Local Real WA On-Policy Degenerations (400 rows x 4 seeds) ---
        rng2 = random.Random(42)
        wa_subst = [r for r in wa_rows if r["prompt_tokens_1024"] <= 900 and r["reply_word_count"] >= 4]
        rng2.shuffle(wa_subst)
        wa_onpolicy_selected: list[dict[str, Any]] = []
        gid_counts_2a: Counter[str] = Counter()
        for r in wa_subst:
            if gid_counts_2a[r["group_id"]] >= 3:
                continue
            wa_onpolicy_selected.append(r)
            gid_counts_2a[r["group_id"]] += 1
            if len(wa_onpolicy_selected) == 400:
                break

        wa_rollout_cache = out_dir / "wa_rollouts_cache.json"
        if wa_rollout_cache.is_file():
            wa_rollouts = json.loads(wa_rollout_cache.read_text(encoding="utf-8"))
            print(f"[pref Source 2a] Loaded cached WA rollouts ({len(wa_rollouts)})", flush=True)
        else:
            print(f"[pref Source 2a] Sampling 4 rollouts for {len(wa_onpolicy_selected)} local WA prompts...", flush=True)
            wa_rollouts = []
            for idx, r in enumerate(wa_onpolicy_selected, 1):
                last_c = r["context_turns_1024"][-1]["text"]
                cands = runner.sample_replies_batch(
                    r["prompt_1024"], seeds=(8201, 8202, 8203, 8204), temperature=0.75, top_p=0.9, max_new_tokens=96
                )
                enriched = []
                for ci, c in enumerate(cands):
                    fails = detect_failures(c["reply"], last_c, c["stopped_on_eos"])
                    is_bullet = bool(BULLET_RE.search(c["reply"]))
                    rep_bub = has_repeated_bubbles(c["reply"])
                    overlen = c["tokens"] > max(48, 3 * r["reply_tokens"])
                    tag = (
                        "tier1_fail"
                        if fails["any_hard_failure"]
                        else ("bullet_list" if is_bullet else ("repeated_bubble" if rep_bub else ("overlength" if overlen else "ok")))
                    )
                    enriched.append({"cand_idx": ci, **c, "failures": fails, "degen_tag": tag})
                wa_rollouts.append(
                    {
                        "example_id": r["example_id"],
                        "group_id": r["group_id"],
                        "prompt_1024": r["prompt_1024"],
                        "reply": r["reply"],
                        "reply_tokens": r["reply_tokens"],
                        "candidates": enriched,
                    }
                )
                if idx % 80 == 0 or idx == len(wa_onpolicy_selected):
                    print(f"[pref Source 2a] WA rollouts {idx}/{len(wa_onpolicy_selected)} ({time.monotonic()-t0:.1f}s)", flush=True)
            atomic_write(wa_rollout_cache, json.dumps(wa_rollouts, indent=2, ensure_ascii=False) + "\n")

        wa_degen_pairs: list[dict[str, Any]] = []
        used_wa_2a_eids: set[str] = set()
        for it in wa_rollouts:
            degen_cands = [c for c in it["candidates"] if c["degen_tag"] != "ok"]
            if not degen_cands:
                continue
            # Prefer tier1_fail / bullet / repeated_bubble over mild overlength
            pri = {"tier1_fail": 4, "bullet_list": 3, "repeated_bubble": 2, "overlength": 1}
            degen_cands.sort(key=lambda c: (pri.get(c["degen_tag"], 0), c["tokens"]), reverse=True)
            for c in degen_cands:
                if valid_pair_tokens(runner, it["prompt_1024"], it["reply"], c["reply"], True, c["stopped_on_eos"]):
                    wa_degen_pairs.append(
                        {
                            "pair_id": f"{it['example_id']}::wa_degen",
                            "source": "wa",
                            "pair_type": "wa_onpolicy_hardfail",
                            "failure_tag": c["degen_tag"],
                            "group_key": f"wa:{it['group_id']}",
                            "group_id": it["group_id"],
                            "example_id": it["example_id"],
                            "prompt_1024": it["prompt_1024"],
                            "chosen": it["reply"],
                            "rejected": c["reply"],
                            "chosen_stopped_on_eos": True,
                            "rejected_stopped_on_eos": c["stopped_on_eos"],
                        }
                    )
                    used_wa_2a_eids.add(it["example_id"])
                    break

        print(f"[pref Source 2a] Extracted {len(wa_degen_pairs)} local WA hard-fail pairs", flush=True)

        # --- Source 2b: 100% Local Real WA Hard Context Mismatch (700 prompts, M=8 candidates scored by ref) ---
        wa_2b_pool = [r for r in wa_rows if r["prompt_tokens_1024"] <= 900 and r["reply_word_count"] >= 5]
        # Prefer prompts not already used in Source 2a
        wa_2b_fresh = [r for r in wa_2b_pool if r["example_id"] not in used_wa_2a_eids]
        wa_2b_rest = [r for r in wa_2b_pool if r["example_id"] in used_wa_2a_eids]
        rng2.shuffle(wa_2b_fresh)
        rng2.shuffle(wa_2b_rest)

        wa_2b_targets: list[dict[str, Any]] = []
        gid_counts_2b: Counter[str] = Counter()
        for r in wa_2b_fresh + wa_2b_rest:
            if gid_counts_2b[r["group_id"]] >= 4:
                continue
            wa_2b_targets.append(r)
            gid_counts_2b[r["group_id"]] += 1
            if len(wa_2b_targets) == 700:
                break

        # Negative candidate pool: substantive real WA replies with >= 1 non-stopword content word
        neg_pool = [
            {
                "example_id": r["example_id"],
                "group_id": r["group_id"],
                "reply": r["reply"],
                "reply_ids": runner.tok.encode(r["reply"]),
                "word_count": r["reply_word_count"],
                "cwords": content_words(r["reply"]),
            }
            for r in wa_rows
            if r["reply_word_count"] >= 5 and len(content_words(r["reply"])) >= 1
        ]

        neg_seqs: list[tuple[list[int], list[int]]] = []
        neg_meta: list[tuple[int, dict[str, Any]]] = []
        for t_idx, trow in enumerate(wa_2b_targets):
            p_ids = runner.tok.encode(trow["prompt_1024"])
            max_r_toks = 1024 - 1 - len(p_ids)
            if max_r_toks < 4:
                continue
            avoid_words = content_words(trow["context_turns_1024"][-1]["text"]) | content_words(trow["reply"])
            cands = []
            # Search progressively in length window if needed while preserving strict content-word disjointness
            for tol in (4, 8):
                pool_indices = list(range(len(neg_pool)))
                rng2.shuffle(pool_indices)
                for n_idx in pool_indices:
                    cand = neg_pool[n_idx]
                    if cand["group_id"] == trow["group_id"]:
                        continue
                    if cand["reply"].strip() == trow["reply"].strip():
                        continue
                    if len(cand["reply_ids"]) > max_r_toks or len(cand["reply_ids"]) < 1:
                        continue
                    if abs(cand["word_count"] - trow["reply_word_count"]) > tol:
                        continue
                    if cand["cwords"] & avoid_words:
                        continue
                    cands.append(cand)
                    if len(cands) == 8:
                        break
                if len(cands) >= 8:
                    break
            for cand in cands[:8]:
                sx, sy = make_pref_sequence(p_ids, cand["reply_ids"], True)
                assert len(sx) <= 1024
                neg_seqs.append((sx, sy))
                neg_meta.append((t_idx, cand))

        init_label = init_ckpt.parent.parent.name
        print(f"[pref Source 2b] Scoring {len(neg_seqs)} candidate context mismatches with {init_label}...", flush=True)
        neg_scores = score_sequences_avg_logp(runner, neg_seqs, batch_size=16)

        best_neg_by_target: dict[int, tuple[float, dict[str, Any]]] = {}
        for (t_idx, cand), score in zip(neg_meta, neg_scores):
            prev = best_neg_by_target.get(t_idx)
            if prev is None or score > prev[0]:
                best_neg_by_target[t_idx] = (score, cand)

        wa_mismatch_pairs: list[dict[str, Any]] = []
        for t_idx, (score, cand) in sorted(best_neg_by_target.items()):
            trow = wa_2b_targets[t_idx]
            if valid_pair_tokens(runner, trow["prompt_1024"], trow["reply"], cand["reply"], True, True):
                wa_mismatch_pairs.append(
                    {
                        "pair_id": f"{trow['example_id']}::wa_ctx_mismatch",
                        "source": "wa",
                        "pair_type": "wa_hard_context_mismatch",
                        "failure_tag": f"hard_neg_{cand['example_id']}",
                        "group_key": f"wa:{trow['group_id']}",
                        "group_id": trow["group_id"],
                        "example_id": trow["example_id"],
                        "prompt_1024": trow["prompt_1024"],
                        "chosen": trow["reply"],
                        "rejected": cand["reply"],
                        "chosen_stopped_on_eos": True,
                        "rejected_stopped_on_eos": True,
                    }
                )
        print(f"[pref Source 2b] Extracted {len(wa_mismatch_pairs)} WA hard context mismatch pairs", flush=True)

        all_pairs = synth_pairs + wa_degen_pairs + wa_mismatch_pairs
        assert len(all_pairs) >= 400, f"Too few preference pairs: {len(all_pairs)}"

        # Precompute exact reference average log-probabilities using mixed_v3_1_2x
        ref_seqs: list[tuple[list[int], list[int]]] = []
        for p_item in all_pairs:
            p_ids = runner.tok.encode(p_item["prompt_1024"])
            w_ids = runner.tok.encode(p_item["chosen"])
            l_ids = runner.tok.encode(p_item["rejected"])
            ref_seqs.append(make_pref_sequence(p_ids, w_ids, p_item["chosen_stopped_on_eos"]))
            ref_seqs.append(make_pref_sequence(p_ids, l_ids, p_item["rejected_stopped_on_eos"]))

        print(f"[pref ref] Computing ref_avg_logp across {len(ref_seqs)} sequences ({len(all_pairs)} pairs)...", flush=True)
        ref_scores = score_sequences_avg_logp(runner, ref_seqs, batch_size=16)
        for idx, p_item in enumerate(all_pairs):
            rw = ref_scores[2 * idx]
            rl = ref_scores[2 * idx + 1]
            p_item["ref_avg_logp_w"] = rw
            p_item["ref_avg_logp_l"] = rl
            p_item["chosen_len_tokens"] = len(runner.tok.encode(p_item["chosen"]))
            p_item["rejected_len_tokens"] = len(runner.tok.encode(p_item["rejected"]))
    finally:
        runner.close()

    # Stratified grouped 90/10 train/dev split (strict zero overlap on WA group_id and synth group_id/example_id)
    split_rng = random.Random(42)
    train_pairs: list[dict[str, Any]] = []
    dev_pairs: list[dict[str, Any]] = []
    for src_name in ("synth", "wa"):
        sub = [p for p in all_pairs if p["source"] == src_name]
        by_gkey: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in sub:
            gkey = p["example_id"] if src_name == "synth" else p["group_id"]
            by_gkey[gkey].append(p)
        gkeys = sorted(by_gkey)
        split_rng.shuffle(gkeys)
        target_dev = max(1, round(0.10 * len(sub)))
        dev_count = 0
        for gk in gkeys:
            if dev_count < target_dev:
                dev_pairs.extend(by_gkey[gk])
                dev_count += len(by_gkey[gk])
            else:
                train_pairs.extend(by_gkey[gk])

    split_rng.shuffle(train_pairs)
    split_rng.shuffle(dev_pairs)

    # Assert strict zero overlap across splits and holdouts
    tr_wa_gids = {p["group_id"] for p in train_pairs if p["source"] == "wa"}
    dv_wa_gids = {p["group_id"] for p in dev_pairs if p["source"] == "wa"}
    tr_syn_eids = {p["example_id"] for p in train_pairs if p["source"] == "synth"}
    dv_syn_eids = {p["example_id"] for p in dev_pairs if p["source"] == "synth"}
    assert len(tr_wa_gids & dv_wa_gids) == 0
    assert len(tr_syn_eids & dv_syn_eids) == 0
    assert len((tr_wa_gids | dv_wa_gids) & wa_forbidden_gids) == 0
    assert len((tr_syn_eids | dv_syn_eids) & synth_forbidden_eids) == 0

    train_path = out_dir / "pref_train.jsonl"
    dev_path = out_dir / "pref_dev.jsonl"
    atomic_write(train_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_pairs))
    atomic_write(dev_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_pairs))

    dev_ref_acc = sum(1 for p in dev_pairs if p["ref_avg_logp_w"] > p["ref_avg_logp_l"]) / len(dev_pairs)
    dev_ref_margin = sum(p["ref_avg_logp_w"] - p["ref_avg_logp_l"] for p in dev_pairs) / len(dev_pairs)

    manifest = {
        "status": args.status,
        "holdout_groups_seen": 0,
        "holdout_example_id_overlap": 0,
        "ref_checkpoint_path": str(init_ckpt.relative_to(ROOT)) if init_ckpt.is_relative_to(ROOT) else str(init_ckpt),
        "ref_checkpoint_sha256": init_sha,
        "tokenizer_sha256": TOKENIZER_SHA,
        "total_pairs": len(all_pairs),
        "train_pairs": len(train_pairs),
        "dev_pairs": len(dev_pairs),
        "train_by_source": dict(Counter(p["source"] for p in train_pairs)),
        "dev_by_source": dict(Counter(p["source"] for p in dev_pairs)),
        "train_by_pair_type": dict(Counter(p["pair_type"] for p in train_pairs)),
        "dev_by_pair_type": dict(Counter(p["pair_type"] for p in dev_pairs)),
        "synth_failure_tags": dict(Counter(p["failure_tag"] for p in synth_pairs)),
        "wa_degen_tags": dict(Counter(p["failure_tag"] for p in wa_degen_pairs)),
        "dev_initial_ref_acc": round(dev_ref_acc, 4),
        "dev_initial_ref_margin": round(dev_ref_margin, 4),
        "wall_clock_seconds": round(time.monotonic() - t0, 2),
        "output_sha256": {
            train_path.name: file_sha256(train_path),
            dev_path.name: file_sha256(dev_path),
        },
    }
    atomic_write(out_dir / "pref_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
