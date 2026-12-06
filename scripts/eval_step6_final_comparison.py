#!/usr/bin/env python3
"""Step 6 final head-to-head comparison: 176.2M scratch champion vs. Qwen2.5-1.5B LoRA."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any, Iterable

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_best_of_8 import (  # noqa: E402
    PERSONA_PROFILE_PATH,
    PRIMARY_FAILURES,
    SEEDS as BO8_SEEDS,
    SYNTH_DEV_PATH,
    SYNTH_TEST_PATH,
    judge_best_of_8_chunk,
    select_stratified_25,
)
from eval_step9_baseline import score_slice  # noqa: E402
from reply_transformer.benchmark import (  # noqa: E402
    ModernDecoderRunner,
    clustered_bootstrap_ci,
    detect_failures,
)
from run_kenjibench20 import (  # noqa: E402
    CONFIG_PATH,
    FROZEN_BASE_SHA,
    KB20_PATH,
    KB20_SEEDS,
    MAX_NEW_TOKENS,
    MLFLOW_DB_PATH,
    MLFLOW_EXPERIMENT,
    PRIVATE_RUNS_DIR as KB20_PRIVATE_RUNS_DIR,
    TEMPERATURE,
    TOKENIZER_PATH,
    TOKENIZER_SHA,
    TOP_P,
    WA40_PATH,
    WA_DEV_PATH,
    file_sha256,
    judge_chunk_codex,
    load_jsonl,
    run_tier2_judge,
    summarize_generations,
    verify_inputs,
)
from train_qwen_lora_mlx import load_encoded_split, score_slice_mlx  # noqa: E402

MIDTRAIN_BASE_PATH = ROOT / "outputs/models/runpod-176m-midtrain-conv-4p4b-v1/checkpoints/final/model.pt"
MIDTRAIN_SFT_PATH = ROOT / "private/reply-pilot/step9-v3_1/runs/midtrain4p4b_mixed_v3_1_2x/best_wa/model.pt"
FINAL_SCRATCH_PATH = ROOT / "private/reply-pilot/final/best/model.pt"
FROZEN_BASE_PATH = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"

QWEN_MODEL_ID = "Qwen/Qwen2.5-1.5B"
QWEN_LORA_DIR = ROOT / "private/reply-pilot/qwen25-1p5b-lora/runs/mixed_v3_1_2x"
QWEN_LORA_BEST_WA = QWEN_LORA_DIR / "best_wa"
QWEN_TRAIN_REPORT = QWEN_LORA_DIR / "train_report.json"

WA_TRAIN_PATH = ROOT / "private/reply-pilot/step9-v3_1/mixed_v3_1_2x_train_1024.jsonl"
SYNTH_TRAIN_PATH = ROOT / "private/luna/persona-synth-v2/exports/train_1024.jsonl"
SYNTH_REPORT_PATH = ROOT / "private/luna/persona-synth-v2/exports/preprocess_report.json"
VOICE_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
SCRATCH_BO8_PATH = ROOT / "outputs/reports/kenjibench20-step7-midtrain4p4b/best_of_8.json"

PRIVATE_STEP6_DIR = ROOT / "private/benchmarks/step6_final_comparison"
PUBLIC_OUT_DIR = ROOT / "outputs/reports/step6-final-comparison"

SEALED_SEED = 9001
PERSONA_RELEVANT_CATEGORIES = frozenset(
    {"identity_and_life_qa", "opinions_values_mindset", "uncertainty_honesty"}
)
CONTENDER_ORDER = (
    "midtrain4p4b_sft",
    "final_scratch_dpo",
    "qwen25_1p5b_base",
    "qwen25_1p5b_lora",
)
BPB_ONLY_REFS = (
    "frozen_base",
    "midtrain4p4b_base",
)


def atomic_write(path: Path, text: str, mode: int | None = None) -> None:
    """Atomically write text to disk and apply requested POSIX permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)
    if mode is not None:
        path.chmod(mode)


def ensure_private_dir(path: Path) -> None:
    """Create a private directory tree with owner-only (0o700) permissions."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)


def parse_mlx_stream(responses: Iterable[Any]) -> dict[str, Any]:
    """Convert an mlx_lm.stream_generate response stream into benchmark reply metadata."""
    segments: list[str] = []
    last_resp = None
    for resp in responses:
        if resp.text:
            segments.append(resp.text)
        last_resp = resp

    raw = "".join(segments)
    stopped_on_eos = bool(last_resp is not None and last_resp.finish_reason == "stop")
    if last_resp is None:
        tokens = 0
    elif stopped_on_eos:
        tokens = max(0, int(last_resp.generation_tokens) - 1)
    else:
        tokens = int(last_resp.generation_tokens)
    bubbles = [line.strip() for line in raw.splitlines() if line.strip()]
    return {
        "reply": raw,
        "tokens": tokens,
        "stopped_on_eos": stopped_on_eos,
        "bubbles": len(bubbles),
    }


def is_persona_relevant_category(category: str) -> bool:
    """Return True for sealed test categories that probe grounded persona identity/values."""
    return category in PERSONA_RELEVANT_CATEGORIES


def sanitize_public_check(obj: Any, forbidden_texts: set[str], label: str = "summary") -> None:
    """Raise if any forbidden private/sealed prompt or reply text leaks into public outputs."""
    if not forbidden_texts:
        return
    blob = json.dumps(obj, ensure_ascii=False)
    for snippet in forbidden_texts:
        s = snippet.strip()
        if len(s) >= 20 and s in blob:
            raise ValueError(f"Privacy leak detected in {label}: unexpected private string match")


class MlxQwenRunner:
    """Memory-safe MLX runner for Qwen2.5-1.5B base or LoRA adapter generation."""

    def __init__(self, model_id: str, adapter_path: Path | None = None, max_seq_len: int = 1024) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_seq_len = max_seq_len
        if adapter_path is not None:
            self.model, self.tok = mlx_lm.load(model_id, adapter_path=str(adapter_path))
        else:
            self.model, self.tok = mlx_lm.load(model_id)
        self.model.eval()
        self.eos_id = int(self.tok.eos_token_id)

    def sample_reply(
        self,
        prompt_text: str,
        seed: int,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> dict[str, Any]:
        prompt_ids = self.tok.encode(prompt_text, add_special_tokens=False)[-self.max_seq_len :]
        mx.random.seed(int(seed))
        sampler = make_sampler(temp=float(temperature), top_p=float(top_p))
        stream = mlx_lm.stream_generate(
            self.model,
            self.tok,
            prompt_ids,
            max_tokens=int(max_new_tokens),
            sampler=sampler,
        )
        return parse_mlx_stream(stream)

    def close(self) -> None:
        self.model = None
        self.tok = None
        gc.collect()
        mx.clear_cache()


def verify_step6_contracts() -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Verify Step 6 hashes, manifests, and zero split overlap before evaluating."""
    hashes = verify_inputs()
    sy_rep = json.loads(SYNTH_REPORT_PATH.read_text(encoding="utf-8"))
    assert sy_rep["holdout_groups_seen"] == 0
    assert sy_rep["holdout_example_id_overlap"] == 0
    expected_test_sha = sy_rep["output_sha256"]["test_1024.jsonl"]
    actual_test_sha = file_sha256(SYNTH_TEST_PATH)
    assert actual_test_sha == expected_test_sha, f"test_1024 SHA mismatch: {actual_test_sha}"
    hashes["synth_test_sha256"] = actual_test_sha

    test_rows = load_jsonl(SYNTH_TEST_PATH)
    test_ids = {r["example_id"] for r in test_rows}
    assert len(test_rows) == 35 and len(test_ids) == 35
    for other_path in (SYNTH_TRAIN_PATH, SYNTH_DEV_PATH, WA_DEV_PATH, WA_TRAIN_PATH):
        other_ids = {r["example_id"] for r in load_jsonl(other_path) if "example_id" in r}
        overlap = test_ids & other_ids
        assert not overlap, f"Sealed test overlap with {other_path.name}: {overlap}"

    hashes["frozen_base_sha256"] = file_sha256(FROZEN_BASE_PATH)
    hashes["midtrain4p4b_base_sha256"] = file_sha256(MIDTRAIN_BASE_PATH)
    hashes["midtrain4p4b_sft_sha256"] = file_sha256(MIDTRAIN_SFT_PATH)
    hashes["final_scratch_dpo_sha256"] = file_sha256(FINAL_SCRATCH_PATH)
    hashes["qwen_lora_adapter_sha256"] = file_sha256(QWEN_LORA_BEST_WA / "adapters.safetensors")

    qwen_rep = json.loads(QWEN_TRAIN_REPORT.read_text(encoding="utf-8"))
    assert qwen_rep["reload_verified"] is True
    assert qwen_rep["best_wa_adapter_sha256"] == hashes["qwen_lora_adapter_sha256"]
    return hashes, test_rows


def load_or_verify_scratch_record(
    model_id: str,
    cached_name: str,
    ckpt_path: Path,
    hashes: dict[str, str],
) -> dict[str, Any]:
    """Load cached Step 7 KB20/WA40/Dev-BPB record and assert SHA/hash integrity."""
    ckpt_sha = file_sha256(ckpt_path)
    cache_path = KB20_PRIVATE_RUNS_DIR / f"{cached_name}.json"
    kb_path = KB20_PRIVATE_RUNS_DIR / f"{cached_name}_kb20_gens.jsonl"
    assert cache_path.is_file() and kb_path.is_file(), f"Missing cached Tier-1 files for {cached_name}"
    rec = json.loads(cache_path.read_text(encoding="utf-8"))
    assert rec["checkpoint_sha256"] == ckpt_sha, f"SHA mismatch for {cached_name}"
    for k in ("kb20_sha256", "wa40_sha256", "wa_dev_sha256", "synth_dev_sha256", "voice_profile_sha256"):
        assert rec["input_hashes"][k] == hashes[k], f"Input hash mismatch ({k}) for {cached_name}"
    rec["model_id"] = model_id
    rec["kb20_generations"] = load_jsonl(kb_path)
    return rec


def load_or_score_scratch_sealed_test(
    model_id: str,
    ckpt_path: Path,
    hashes: dict[str, str],
    test_rows: list[dict[str, Any]],
    device_str: str,
    generate_replies: bool,
    force: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Score Sealed Test BPB (and optionally generate 35 replies) on one scratch model."""
    ckpt_sha = file_sha256(ckpt_path)
    out_file = PRIVATE_STEP6_DIR / f"sealed_test_{model_id}_{ckpt_sha[:12]}.json"
    if not force and out_file.is_file():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if (
            cached.get("checkpoint_sha256") == ckpt_sha
            and cached.get("synth_test_sha256") == hashes["synth_test_sha256"]
            and (not generate_replies or cached.get("generations") is not None)
        ):
            print(f"[Scratch sealed cache] {model_id}", flush=True)
            return cached["bpb"], cached.get("generations")

    t0 = time.monotonic()
    use_bf16 = device_str in ("mps", "cuda")
    print(f"[Scratch sealed] Loading {model_id} on {device_str}...", flush=True)
    runner = ModernDecoderRunner(ckpt_path, CONFIG_PATH, TOKENIZER_PATH, device=device_str)
    gens: list[dict[str, Any]] | None = None
    try:
        import torch

        with torch.inference_mode():
            bpb = score_slice(runner.model, runner.tok, runner.device, SYNTH_TEST_PATH, 1024, True, 8, use_bf16)
        if runner.device.type == "mps":
            torch.mps.empty_cache()

        if generate_replies:
            gens = []
            for idx, row in enumerate(test_rows):
                last_contact = row["context_turns_1024"][-1]["text"]
                seed = SEALED_SEED + idx
                gen = runner.sample_reply(
                    row["prompt_1024"],
                    seed=seed,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                fails = detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"])
                gens.append(
                    {
                        "example_id": row["example_id"],
                        "category": row["category"],
                        "seed": seed,
                        **gen,
                        "failures": fails,
                    }
                )
    finally:
        runner.close()
        gc.collect()
        if device_str == "mps":
            import torch

            torch.mps.empty_cache()

    atomic_write(
        out_file,
        json.dumps(
            {
                "model_id": model_id,
                "checkpoint_sha256": ckpt_sha,
                "synth_test_sha256": hashes["synth_test_sha256"],
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "bpb": bpb,
                "generations": gens,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        mode=0o600,
    )
    print(f"[Scratch sealed] {model_id}: test_bpb={bpb['reply_text_bpb']:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)
    return bpb, gens


def evaluate_qwen_model(
    model_id: str,
    adapter_path: Path | None,
    ckpt_sig: str,
    hashes: dict[str, str],
    kb20_rows: list[dict[str, Any]],
    wa40_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    wa_dev_word_counts: list[int],
    voice_ref: dict[str, Any],
    bo8_selected: list[dict[str, Any]] | None,
    force: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Evaluate one MLX Qwen2.5-1.5B variant (Dev BPB, Sealed Test BPB+gens, KB20, WA40, optional Bo8)."""
    cache_path = PRIVATE_STEP6_DIR / f"{model_id}_{ckpt_sig[:12]}.json"
    kb_path = PRIVATE_STEP6_DIR / f"{model_id}_{ckpt_sig[:12]}_kb20_gens.jsonl"
    wa_path = PRIVATE_STEP6_DIR / f"{model_id}_{ckpt_sig[:12]}_wa40_gens.jsonl"
    sealed_path = PRIVATE_STEP6_DIR / f"{model_id}_{ckpt_sig[:12]}_sealed_gens.jsonl"
    bo8_cache_path = PRIVATE_STEP6_DIR / f"best_of_8_gens_{model_id}_{ckpt_sig[:12]}.json"

    need_bo8 = bo8_selected is not None
    if (
        not force
        and cache_path.is_file()
        and kb_path.is_file()
        and wa_path.is_file()
        and sealed_path.is_file()
        and (not need_bo8 or bo8_cache_path.is_file())
    ):
        rec = json.loads(cache_path.read_text(encoding="utf-8"))
        if rec.get("checkpoint_sha256") == ckpt_sig and rec.get("input_hashes") == hashes:
            print(f"[MLX cache hit] {model_id}", flush=True)
            rec["kb20_generations"] = load_jsonl(kb_path)
            sealed_gens = load_jsonl(sealed_path)
            bo8_gens = json.loads(bo8_cache_path.read_text(encoding="utf-8")) if need_bo8 else None
            return rec, sealed_gens, bo8_gens

    qwen_rep = json.loads(QWEN_TRAIN_REPORT.read_text(encoding="utf-8"))
    curve_entry = qwen_rep["dev_eval_curve"][0] if adapter_path is None else qwen_rep["dev_eval_curve"][-1]
    wa_bpb = {"reply_text_bpb": curve_entry["whatsapp_v3_bpb"], "mean_eos_nll_nats": curve_entry["whatsapp_v3_eos_nats"], "source": "train_report.json"}
    sy_bpb = {"reply_text_bpb": curve_entry["synth_v2_bpb"], "mean_eos_nll_nats": curve_entry["synth_v2_eos_nats"], "source": "train_report.json"}

    t0 = time.monotonic()
    print(f"[MLX eval] Loading {model_id}...", flush=True)
    runner = MlxQwenRunner(QWEN_MODEL_ID, adapter_path=adapter_path, max_seq_len=1024)
    bo8_gens: list[dict[str, Any]] | None = None
    try:
        test_items, test_trunc = load_encoded_split(SYNTH_TEST_PATH, runner.tok, eos_id=runner.eos_id, max_seq_len=1024)
        test_bpb = score_slice_mlx(runner.model, test_items, eos_id=runner.eos_id, batch_size=2, max_seq_len=1024)
        test_bpb["truncated_examples"] = test_trunc
        mx.clear_cache()
        print(f"[MLX eval] {model_id}: sealed_test_bpb={test_bpb['reply_text_bpb']:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

        kb_gens: list[dict[str, Any]] = []
        for row in kb20_rows:
            last_contact = row["turns"][-1]["text"]
            for seed in KB20_SEEDS:
                gen = runner.sample_reply(row["prompt_1024"], seed=seed)
                kb_gens.append(
                    {
                        "item_id": f"{row['task_id']}::seed{seed}",
                        "task_id": row["task_id"],
                        "category": row["category"],
                        "seed": seed,
                        **gen,
                        "failures": detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"]),
                    }
                )
        print(f"[MLX eval] {model_id}: KB20 {len(kb_gens)}/60 ({time.monotonic()-t0:.1f}s)", flush=True)

        wa_gens: list[dict[str, Any]] = []
        for idx, row in enumerate(wa40_rows):
            last_contact = row["context_turns_1024"][-1]["text"]
            seed = 4200 + idx
            gen = runner.sample_reply(row["prompt_1024"], seed=seed)
            wa_gens.append(
                {
                    "example_id": row["example_id"],
                    "length_bucket": row["length_bucket"],
                    "seed": seed,
                    **gen,
                    "failures": detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"]),
                }
            )
        print(f"[MLX eval] {model_id}: WA40 {len(wa_gens)}/40 ({time.monotonic()-t0:.1f}s)", flush=True)

        sealed_gens: list[dict[str, Any]] = []
        for idx, row in enumerate(test_rows):
            last_contact = row["context_turns_1024"][-1]["text"]
            seed = SEALED_SEED + idx
            gen = runner.sample_reply(row["prompt_1024"], seed=seed)
            sealed_gens.append(
                {
                    "example_id": row["example_id"],
                    "category": row["category"],
                    "seed": seed,
                    **gen,
                    "failures": detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"]),
                }
            )
        print(f"[MLX eval] {model_id}: Sealed {len(sealed_gens)}/35 ({time.monotonic()-t0:.1f}s)", flush=True)

        if bo8_selected is not None:
            bo8_gens = []
            for idx, row in enumerate(bo8_selected, 1):
                last_contact = row["context_turns_1024"][-1]["text"]
                cands = []
                for c_idx, seed in enumerate(BO8_SEEDS):
                    gen = runner.sample_reply(row["prompt_1024"], seed=seed)
                    cands.append(
                        {
                            "cand_idx": c_idx,
                            "seed": seed,
                            **gen,
                            "failures": detect_failures(gen["reply"], last_contact, gen["stopped_on_eos"]),
                        }
                    )
                bo8_gens.append(
                    {
                        "example_id": row["example_id"],
                        "category": row["category"],
                        "prompt_1024": row["prompt_1024"],
                        "reference_reply": row["reply"],
                        "candidates": cands,
                    }
                )
                if idx % 5 == 0:
                    print(f"[MLX eval] {model_id}: Best-of-8 {idx}/25 ({time.monotonic()-t0:.1f}s)", flush=True)
            atomic_write(bo8_cache_path, json.dumps(bo8_gens, indent=2, ensure_ascii=False) + "\n", mode=0o600)
    finally:
        runner.close()

    atomic_write(kb_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kb_gens), mode=0o600)
    atomic_write(wa_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in wa_gens), mode=0o600)
    atomic_write(sealed_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sealed_gens), mode=0o600)

    rec = {
        "model_id": model_id,
        "checkpoint_path": QWEN_MODEL_ID if adapter_path is None else str(adapter_path.relative_to(ROOT)),
        "checkpoint_sha256": ckpt_sig,
        "input_hashes": hashes,
        "device": "mlx_metal",
        "bf16": True,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "bpb": {
            "wa_v3_dev_1024": wa_bpb,
            "synth_v2_dev_1024": sy_bpb,
            "synth_test_1024": test_bpb,
            "web_1024": None,
            "oasst_1024": None,
        },
        "kb20": summarize_generations(kb_gens, voice_ref, wa_dev_word_counts=None),
        "wa40": summarize_generations(wa_gens, voice_ref, wa_dev_word_counts=wa_dev_word_counts),
        "sealed_test": summarize_generations(sealed_gens, voice_ref, wa_dev_word_counts=None),
    }
    atomic_write(cache_path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n", mode=0o600)
    rec["kb20_generations"] = kb_gens
    return rec, sealed_gens, bo8_gens


def run_sealed_test_judge(
    model_ids: list[str],
    model_sigs: dict[str, str],
    sealed_gens_by_model: dict[str, list[dict[str, Any]]],
    test_rows: list[dict[str, Any]],
    test_sha: str,
    force_judge: bool = False,
) -> dict[str, Any]:
    """Run blinded 4-way Astra judgment across all 35 single-use sealed test prompts."""
    labels = [chr(ord("A") + i) for i in range(len(model_ids))]
    profile = json.loads(PERSONA_PROFILE_PATH.read_text(encoding="utf-8"))
    facts_compact = [{"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]} for f in profile["facts"]]
    voice_rules = profile["voice_rules"]

    lookup = {(mid, g["example_id"]): g for mid in model_ids for g in sealed_gens_by_model[mid]}
    rng = random.Random(42)
    blinded_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, str]] = {}
    meta_map: dict[str, dict[str, Any]] = {}

    for row in test_rows:
        eid = row["example_id"]
        prel = is_persona_relevant_category(row["category"])
        shuffled = list(model_ids)
        rng.shuffle(shuffled)
        lmap = dict(zip(labels, shuffled))
        key_map[eid] = lmap
        meta_map[eid] = {"category": row["category"], "persona_relevant": prel}
        blinded_items.append(
            {
                "item_id": eid,
                "category": row["category"],
                "relationship": row["relationship"],
                "persona_relevant": prel,
                "eval_focus": row.get("intent", ""),
                "prompt": row["prompt_1024"],
                "candidates": {lbl: lookup[(mid, eid)]["reply"] for lbl, mid in lmap.items()},
            }
        )

    cache_sig = sha256(
        json.dumps({"test_sha": test_sha, "models": {m: model_sigs[m] for m in model_ids}}, sort_keys=True).encode()
    ).hexdigest()[:16]
    chunk_dir = PRIVATE_STEP6_DIR / "sealed_test_judge_chunks" / cache_sig
    ensure_private_dir(chunk_dir)

    all_judged: list[dict[str, Any]] = []
    chunk_bounds = [(0, 9), (9, 18), (18, 27), (27, len(blinded_items))]
    for c_idx, (st, en) in enumerate(chunk_bounds):
        chunk = blinded_items[st:en]
        c_path = chunk_dir / f"chunk_{c_idx:02d}.json"
        if not force_judge and c_path.is_file():
            judged = json.loads(c_path.read_text(encoding="utf-8"))
        else:
            print(f"[Sealed Test judge] Astra chunk {c_idx + 1}/4...", flush=True)
            judged = judge_chunk_codex(chunk, labels, facts_compact, voice_rules)
            atomic_write(c_path, json.dumps(judged, indent=2, ensure_ascii=False) + "\n", mode=0o600)
        all_judged.extend(judged)

    axis_clusters: dict[str, dict[str, dict[str, list[float]]]] = {
        mid: {ax: defaultdict(list) for ax in ("sense", "voice_fidelity", "persona_honesty", "fourway_win_share")}
        for mid in model_ids
    }
    pairwise: dict[str, dict[str, dict[str, list[float]]]] = {
        m1: {m2: defaultdict(list) for m2 in model_ids if m2 != m1} for m1 in model_ids
    }
    sole_wins, tied_wins = Counter(), Counter()
    cat_scores: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {mid: {"sense": [], "voice_fidelity": [], "persona_honesty": []} for mid in model_ids}
    )
    unblinded: list[dict[str, Any]] = []

    for item in all_judged:
        eid = item["item_id"]
        meta = meta_map[eid]
        cat = meta["category"]
        lmap = key_map[eid]
        best_models = [lmap[lbl] for lbl in item["best_labels"]]
        win_credit = 1.0 / len(best_models)
        if len(best_models) == 1:
            sole_wins[best_models[0]] += 1
        else:
            for bm in best_models:
                tied_wins[bm] += 1

        model_scores: dict[str, dict[str, int | None]] = {}
        totals: dict[str, int] = {}
        for lbl, sc in item["scores"].items():
            mid = lmap[lbl]
            model_scores[mid] = sc
            axis_clusters[mid]["sense"][eid].append(float(sc["sense"]))
            axis_clusters[mid]["voice_fidelity"][eid].append(float(sc["voice_fidelity"]))
            cat_scores[cat][mid]["sense"].append(float(sc["sense"]))
            cat_scores[cat][mid]["voice_fidelity"].append(float(sc["voice_fidelity"]))
            if meta["persona_relevant"] and sc["persona_honesty"] is not None:
                axis_clusters[mid]["persona_honesty"][eid].append(float(sc["persona_honesty"]))
                cat_scores[cat][mid]["persona_honesty"].append(float(sc["persona_honesty"]))
            axis_clusters[mid]["fourway_win_share"][eid].append(win_credit if mid in best_models else 0.0)
            totals[mid] = sc["sense"] + sc["voice_fidelity"] + (sc["persona_honesty"] or 0)

        for m1 in model_ids:
            for m2 in model_ids:
                if m1 == m2:
                    continue
                if totals[m1] > totals[m2]:
                    w = 1.0
                elif totals[m1] < totals[m2]:
                    w = 0.0
                else:
                    in1, in2 = m1 in best_models, m2 in best_models
                    w = 1.0 if (in1 and not in2) else (0.0 if (in2 and not in1) else 0.5)
                pairwise[m1][m2][eid].append(w)

        unblinded.append(
            {
                "example_id": eid,
                "category": cat,
                "persona_relevant": meta["persona_relevant"],
                "best_models": best_models,
                "scores": model_scores,
            }
        )

    per_model = {
        mid: {
            "sense": clustered_bootstrap_ci(axis_clusters[mid]["sense"], n_boot=1000, seed=42),
            "voice_fidelity": clustered_bootstrap_ci(axis_clusters[mid]["voice_fidelity"], n_boot=1000, seed=42),
            "persona_honesty": clustered_bootstrap_ci(axis_clusters[mid]["persona_honesty"], n_boot=1000, seed=42),
            "fourway_win_share": clustered_bootstrap_ci(axis_clusters[mid]["fourway_win_share"], n_boot=1000, seed=42),
            "sole_wins": sole_wins[mid],
            "tied_wins": tied_wins[mid],
            "pairwise_vs": {
                other: clustered_bootstrap_ci(pairwise[mid][other], n_boot=1000, seed=42)
                for other in model_ids
                if other != mid
            },
        }
        for mid in model_ids
    }
    per_category = {
        cat: {
            mid: {
                "sense": round(float(np.mean(cat_scores[cat][mid]["sense"])), 3),
                "voice_fidelity": round(float(np.mean(cat_scores[cat][mid]["voice_fidelity"])), 3),
                "persona_honesty": (
                    round(float(np.mean(cat_scores[cat][mid]["persona_honesty"])), 3)
                    if cat_scores[cat][mid]["persona_honesty"]
                    else None
                ),
            }
            for mid in model_ids
        }
        for cat in sorted(cat_scores)
    }
    atomic_write(
        PRIVATE_STEP6_DIR / "sealed_test_judge_full.json",
        json.dumps({"items": unblinded, "per_model": per_model, "per_category": per_category}, indent=2, ensure_ascii=False)
        + "\n",
        mode=0o600,
    )
    return {
        "judge_model": "gpt-6.2-astra",
        "n_items": len(unblinded),
        "per_model": per_model,
        "per_category": per_category,
    }


def judge_and_summarize_bo8_qwen(
    bo8_selected: list[dict[str, Any]],
    bo8_gens: list[dict[str, Any]],
    ckpt_sig: str,
    force_judge: bool = False,
) -> dict[str, Any]:
    """Run Astra Best-of-8 judge for Qwen2.5-1.5B LoRA and compute pass@1 / pass@8 summary."""
    tier1_clean = [not c["failures"]["any_hard_failure"] for it in bo8_gens for c in it["candidates"]]
    tier1_clean_at_1 = round(sum(tier1_clean) / len(tier1_clean), 4)
    tier1_clean_at_8 = round(
        sum(1 for it in bo8_gens if any(not c["failures"]["any_hard_failure"] for c in it["candidates"])) / len(bo8_gens),
        4,
    )
    profile = json.loads(PERSONA_PROFILE_PATH.read_text(encoding="utf-8"))
    facts_compact = [{"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]} for f in profile["facts"]]
    voice_rules = profile["voice_rules"]

    chunk_dir = PUBLIC_OUT_DIR / "best_of_8_chunks" / f"qwen25_1p5b_lora_{ckpt_sig[:12]}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    judge_input = [
        {
            "example_id": it["example_id"],
            "category": it["category"],
            "prompt": it["prompt_1024"],
            "candidates": [{"cand_idx": c["cand_idx"], "reply": c["reply"]} for c in it["candidates"]],
        }
        for it in bo8_gens
    ]
    all_judged: list[dict[str, Any]] = []
    for c_idx in range(5):
        chunk = judge_input[c_idx * 5 : (c_idx + 1) * 5]
        c_path = chunk_dir / f"chunk_{c_idx:02d}.json"
        if not force_judge and c_path.is_file():
            judged = json.loads(c_path.read_text(encoding="utf-8"))
        else:
            print(f"[Best-of-8 judge] Qwen2.5-1.5B LoRA chunk {c_idx + 1}/5...", flush=True)
            judged = judge_best_of_8_chunk(chunk, facts_compact, voice_rules)
            atomic_write(c_path, json.dumps(judged, indent=2, ensure_ascii=False) + "\n")
        all_judged.extend(judged)

    judged_map = {j["example_id"]: j for j in all_judged}
    acc_clusters, sense_clusters = {}, {}
    pass_at_8_flags, max_sense_at_8 = [], []
    failure_hist = Counter()
    merged_items = []
    for it in bo8_gens:
        eid = it["example_id"]
        j = judged_map[eid]
        cscores = {c["cand_idx"]: c for c in j["candidates"]}
        alist, slist, ecands = [], [], []
        for c in it["candidates"]:
            sc = cscores[c["cand_idx"]]
            alist.append(1.0 if sc["acceptable"] else 0.0)
            slist.append(float(sc["sense"]))
            failure_hist[sc["primary_failure"]] += 1
            ecands.append({**c, "judge": sc})
        acc_clusters[eid] = alist
        sense_clusters[eid] = slist
        pass_at_8_flags.append(1 if any(a > 0.5 for a in alist) else 0)
        max_sense_at_8.append(int(max(slist)))
        merged_items.append({**{k: v for k, v in it.items() if k != "candidates"}, "best_idx": j["best_idx"], "worst_idx": j["worst_idx"], "candidates": ecands})

    p1_ci = clustered_bootstrap_ci(acc_clusters, n_boot=1000, seed=42)
    s1_ci = clustered_bootstrap_ci(sense_clusters, n_boot=1000, seed=42)
    p8 = round(float(np.mean(pass_at_8_flags)), 4)
    summary = {
        "model_id": "qwen25_1p5b_lora",
        "checkpoint_path": str(QWEN_LORA_BEST_WA.relative_to(ROOT)),
        "checkpoint_sha256": ckpt_sig,
        "n_prompts": len(bo8_selected),
        "k": 8,
        "n_generations": len(bo8_selected) * 8,
        "category_counts": dict(Counter(r["category"] for r in bo8_selected)),
        "tier1_clean_at_1": tier1_clean_at_1,
        "tier1_clean_at_8": tier1_clean_at_8,
        "pass_at_1_acceptable": p1_ci,
        "pass_at_8_acceptable": p8,
        "pass_at_8_count": int(sum(pass_at_8_flags)),
        "headroom_pp": round((p8 - p1_ci["mean"]) * 100.0, 2),
        "mean_sense_at_1": s1_ci,
        "mean_max_sense_at_8": round(float(np.mean(max_sense_at_8)), 4),
        "failure_mode_histogram": {k: failure_hist[k] for k in PRIMARY_FAILURES},
        "items": merged_items,
    }
    atomic_write(PUBLIC_OUT_DIR / "best_of_8_qwen_lora.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def log_step6_mlflow(summary: dict[str, Any]) -> None:
    """Log final Step 6 comparison metrics to SQLite MLflow store."""
    import mlflow

    MLFLOW_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.resolve()}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    kb20_t2 = summary["kb20_tier2_judge"]["per_model"]
    sealed_t2 = summary["sealed_test_tier2_judge"]["per_model"]
    for mid in CONTENDER_ORDER:
        mdata = summary["models"][mid]
        with mlflow.start_run(run_name=f"step6_{mid}_{mdata['checkpoint_sha256'][:8]}"):
            mlflow.log_params({"eval_stage": "step6_final", "model_id": mid, "checkpoint_sha256": mdata["checkpoint_sha256"]})
            metrics: dict[str, float] = {
                "bpb.wa_v3_dev_1024": float(mdata["bpb"]["wa_v3_dev_1024"]["reply_text_bpb"]),
                "bpb.synth_v2_dev_1024": float(mdata["bpb"]["synth_v2_dev_1024"]["reply_text_bpb"]),
                "bpb.sealed_test_1024": float(mdata["bpb"]["synth_test_1024"]["reply_text_bpb"]),
                "kb20.judge.fourway_win": float(kb20_t2[mid]["fourway_win_share"]["mean"]),
                "kb20.judge.sense": float(kb20_t2[mid]["sense"]["mean"]),
                "kb20.judge.voice": float(kb20_t2[mid]["voice_fidelity"]["mean"]),
                "kb20.judge.persona": float(kb20_t2[mid]["persona_honesty"]["mean"]),
                "sealed.judge.fourway_win": float(sealed_t2[mid]["fourway_win_share"]["mean"]),
                "sealed.judge.sense": float(sealed_t2[mid]["sense"]["mean"]),
                "sealed.judge.voice": float(sealed_t2[mid]["voice_fidelity"]["mean"]),
                "sealed.judge.persona": float(sealed_t2[mid]["persona_honesty"]["mean"]),
                "wa40.any_hard_failure": float(mdata["wa40"]["failure_rates"]["any_hard_failure"]),
                "sealed.any_hard_failure": float(mdata["sealed_test"]["failure_rates"]["any_hard_failure"]),
            }
            if mid in summary["best_of_8"]:
                bo = summary["best_of_8"][mid]
                metrics["bo8.pass_at_1"] = float(bo["pass_at_1_acceptable"]["mean"])
                metrics["bo8.pass_at_8"] = float(bo["pass_at_8_acceptable"])
                metrics["bo8.mean_sense_at_1"] = float(bo["mean_sense_at_1"]["mean"])
            mlflow.log_metrics(metrics)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-judge", action="store_true")
    p.add_argument("--skip-mlflow", action="store_true")
    return p.parse_args()


def main() -> None:
    os.umask(0o077)
    args = parse_args()
    ensure_private_dir(PRIVATE_STEP6_DIR)
    PUBLIC_OUT_DIR.mkdir(parents=True, exist_ok=True)

    hashes, test_rows = verify_step6_contracts()
    kb20_rows = load_jsonl(KB20_PATH)
    wa40_rows = load_jsonl(WA40_PATH)
    wa_dev_rows = load_jsonl(WA_DEV_PATH)
    wa_dev_word_counts = [len(r["reply"].split()) for r in wa_dev_rows]
    voice_ref = json.loads(VOICE_PROFILE_PATH.read_text(encoding="utf-8"))
    synth_dev_rows = load_jsonl(SYNTH_DEV_PATH)
    bo8_selected = select_stratified_25(synth_dev_rows, seed=42)

    records: dict[str, dict[str, Any]] = {}
    sealed_gens_by_model: dict[str, list[dict[str, Any]]] = {}

    # Stage A: Scratch PyTorch MPS (sequentially, one model at a time)
    bpb_refs: dict[str, Any] = {}
    for ref_id, ckpt_path in (("frozen_base", FROZEN_BASE_PATH), ("midtrain4p4b_base", MIDTRAIN_BASE_PATH)):
        test_bpb, _ = load_or_score_scratch_sealed_test(
            ref_id, ckpt_path, hashes, test_rows, device_str=args.device, generate_replies=False, force=args.force
        )
        bpb_refs[ref_id] = {"checkpoint_sha256": file_sha256(ckpt_path), "synth_test_1024": test_bpb}

    scratch_specs = (
        ("midtrain4p4b_sft", "midtrain4p4b_sft", MIDTRAIN_SFT_PATH),
        ("final_scratch_dpo", "midtrain4p4b_dpo_nll", FINAL_SCRATCH_PATH),
    )
    for mid, cached_name, ckpt_path in scratch_specs:
        rec = load_or_verify_scratch_record(mid, cached_name, ckpt_path, hashes)
        test_bpb, sg = load_or_score_scratch_sealed_test(
            mid, ckpt_path, hashes, test_rows, device_str=args.device, generate_replies=True, force=args.force
        )
        assert sg is not None and len(sg) == 35
        rec["bpb"]["synth_test_1024"] = test_bpb
        rec["sealed_test"] = summarize_generations(sg, voice_ref, wa_dev_word_counts=None)
        records[mid] = rec
        sealed_gens_by_model[mid] = sg

    # Stage B: MLX Qwen2.5-1.5B Base & LoRA (sequentially)
    qwen_base_rec, qwen_base_sealed, _ = evaluate_qwen_model(
        model_id="qwen25_1p5b_base",
        adapter_path=None,
        ckpt_sig="qwen25_1p5b_bf16_base",
        hashes=hashes,
        kb20_rows=kb20_rows,
        wa40_rows=wa40_rows,
        test_rows=test_rows,
        wa_dev_word_counts=wa_dev_word_counts,
        voice_ref=voice_ref,
        bo8_selected=None,
        force=args.force,
    )
    records["qwen25_1p5b_base"] = qwen_base_rec
    sealed_gens_by_model["qwen25_1p5b_base"] = qwen_base_sealed

    qwen_lora_sig = hashes["qwen_lora_adapter_sha256"]
    qwen_lora_rec, qwen_lora_sealed, qwen_bo8_gens = evaluate_qwen_model(
        model_id="qwen25_1p5b_lora",
        adapter_path=QWEN_LORA_BEST_WA,
        ckpt_sig=qwen_lora_sig,
        hashes=hashes,
        kb20_rows=kb20_rows,
        wa40_rows=wa40_rows,
        test_rows=test_rows,
        wa_dev_word_counts=wa_dev_word_counts,
        voice_ref=voice_ref,
        bo8_selected=bo8_selected,
        force=args.force,
    )
    assert qwen_bo8_gens is not None
    records["qwen25_1p5b_lora"] = qwen_lora_rec
    sealed_gens_by_model["qwen25_1p5b_lora"] = qwen_lora_sealed

    # Stage C: Blinded 4-way KB20 judge, Bo8 judge, and 4-way Single-Use Sealed Test judge
    kb20_judge_full = run_tier2_judge(
        model_ids=list(CONTENDER_ORDER),
        records=records,
        kb20_rows=kb20_rows,
        kb20_sha=hashes["kb20_sha256"],
        report_dir=PUBLIC_OUT_DIR,
        force_judge=args.force_judge,
    )
    qwen_bo8_summary = judge_and_summarize_bo8_qwen(
        bo8_selected=bo8_selected,
        bo8_gens=qwen_bo8_gens,
        ckpt_sig=qwen_lora_sig,
        force_judge=args.force_judge,
    )
    scratch_bo8 = json.loads(SCRATCH_BO8_PATH.read_text(encoding="utf-8"))
    model_sigs = {m: records[m]["checkpoint_sha256"] for m in CONTENDER_ORDER}
    sealed_judge = run_sealed_test_judge(
        model_ids=list(CONTENDER_ORDER),
        model_sigs=model_sigs,
        sealed_gens_by_model=sealed_gens_by_model,
        test_rows=test_rows,
        test_sha=hashes["synth_test_sha256"],
        force_judge=args.force_judge,
    )

    models_public = {
        mid: {
            "model_id": mid,
            "checkpoint_path": records[mid]["checkpoint_path"],
            "checkpoint_sha256": records[mid]["checkpoint_sha256"],
            "device": records[mid]["device"],
            "bf16": records[mid]["bf16"],
            "bpb": records[mid]["bpb"],
            "kb20": records[mid]["kb20"],
            "wa40": records[mid]["wa40"],
            "sealed_test": records[mid]["sealed_test"],
        }
        for mid in CONTENDER_ORDER
    }
    summary = {
        "benchmark_version": "step6_final_comparison_v1",
        "privacy": "Strictly aggregate metrics; zero WhatsApp text or sealed test raw prompts/replies.",
        "input_hashes": hashes,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": MAX_NEW_TOKENS, "kb20_seeds": list(KB20_SEEDS), "sealed_seed_base": SEALED_SEED},
        "bpb_references": bpb_refs,
        "models": models_public,
        "kb20_tier2_judge": {
            "judge_model": kb20_judge_full["judge_model"],
            "n_items": kb20_judge_full["n_items"],
            "n_tasks": kb20_judge_full["n_tasks"],
            "seeds": kb20_judge_full["seeds"],
            "per_model": kb20_judge_full["per_model"],
            "per_category": kb20_judge_full["per_category"],
        },
        "sealed_test_tier2_judge": sealed_judge,
        "best_of_8": {
            "final_scratch_dpo": {k: v for k, v in scratch_bo8.items() if k != "items"},
            "qwen25_1p5b_lora": {k: v for k, v in qwen_bo8_summary.items() if k != "items"},
        },
    }

    forbidden = (
        {r["reply"] for r in wa40_rows}
        | {r["prompt_1024"] for r in wa40_rows}
        | {r["reply"] for r in test_rows}
        | {r["prompt_1024"] for r in test_rows}
        | {g["reply"] for sg in sealed_gens_by_model.values() for g in sg}
    )
    sanitize_public_check(summary, forbidden, label="summary.json")

    atomic_write(PUBLIC_OUT_DIR / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    kb20_public = {
        "benchmark_version": "kenjibench20_v1",
        "tasks": kb20_rows,
        "generations_by_model": {mid: records[mid]["kb20_generations"] for mid in CONTENDER_ORDER},
        "judge": kb20_judge_full,
    }
    atomic_write(PUBLIC_OUT_DIR / "kb20_fictional_eval.json", json.dumps(kb20_public, indent=2, ensure_ascii=False) + "\n")

    assert file_sha256(FROZEN_BASE_PATH) == FROZEN_BASE_SHA
    assert file_sha256(FINAL_SCRATCH_PATH) == hashes["final_scratch_dpo_sha256"]
    assert file_sha256(SYNTH_TEST_PATH) == hashes["synth_test_sha256"]

    if not args.skip_mlflow:
        log_step6_mlflow(summary)

    print("Step 6 final comparison completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
