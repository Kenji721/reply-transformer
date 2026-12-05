#!/usr/bin/env python3
"""Deterministic verification tests for KenjiBench-20 harness and frozen suites."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reply_transformer.benchmark import (  # noqa: E402
    clustered_bootstrap_ci,
    compute_stylometrics,
    detect_failures,
    format_norag_prompt,
)

KB20_PATH = ROOT / "configs/benchmarks/kenjibench20_v1.jsonl"
WA40_PATH = ROOT / "private/benchmarks/kenjibench20_v1/wa_dev_sample_40.jsonl"
WA_TRAIN_PATH = ROOT / "private/reply-pilot/step9-v3/train_1024.jsonl"
WA_DEV_PATH = ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl"
VOICE_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
SYNTH_V2_EXPORTS = ROOT / "private/luna/persona-synth-v2/exports"


def test_kb20_public_suite() -> None:
    rows = [json.loads(line) for line in KB20_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 20, f"Expected 20 tasks, got {len(rows)}"
    assert len({r["task_id"] for r in rows}) == 20
    assert len({r["category"] for r in rows}) == 20
    assert {r["category_num"] for r in rows} == set(range(1, 21))

    synth_prompts: set[str] = set()
    for fname in ("train_1024.jsonl", "dev_common_256_1024.jsonl", "test_1024.jsonl"):
        p = SYNTH_V2_EXPORTS / fname
        if p.is_file():
            for line in p.open(encoding="utf-8"):
                synth_prompts.add(json.loads(line)["prompt_1024"].strip())

    for row in rows:
        turns = [(t["role"], t["text"]) for t in row["turns"]]
        expected_prompt = format_norag_prompt(turns, row["intent"])
        assert row["prompt_1024"] == expected_prompt
        assert "<FACTS>" not in row["prompt_1024"]
        assert "[REDACTED_" not in row["prompt_1024"]
        assert "kenji" not in row["prompt_1024"].lower()
        assert row["prompt_1024"].strip() not in synth_prompts


def test_wa40_private_suite() -> None:
    assert WA40_PATH.is_file(), f"Missing {WA40_PATH}"
    mode = stat.S_IMODE(WA40_PATH.stat().st_mode)
    assert mode == 0o600, f"Expected 0o600 permissions, got {oct(mode)}"

    wa40 = [json.loads(line) for line in WA40_PATH.open(encoding="utf-8")]
    assert len(wa40) == 40
    assert len({r["example_id"] for r in wa40}) == 40
    buckets = Counter(r["length_bucket"] for r in wa40)
    assert buckets == {"short_1_3": 10, "medium_4_15": 22, "long_16_plus": 8}, buckets

    train_eids = set()
    train_gids = set()
    for line in WA_TRAIN_PATH.open(encoding="utf-8"):
        obj = json.loads(line)
        train_eids.add(obj["example_id"])
        train_gids.add(obj["group_id"])
    dev_eids = {json.loads(line)["example_id"] for line in WA_DEV_PATH.open(encoding="utf-8")}
    for r in wa40:
        assert r["example_id"] in dev_eids
        assert r["example_id"] not in train_eids
        assert r["group_id"] not in train_gids


def test_failure_detectors() -> None:
    # Actual mixed_v2 repetition spiral failure
    rep_spiral = (
        "No sé bien, pero sí intento leer novelas técnicas, libros de ciencias, "
        "de matemáticas, de psicología, de lógica, de lógica computacional, "
        "de lógica sintáctica, de lógica simbólica, de lógica de flujos, "
        "de lógica de redes neuronales, de lógica de redes neuronales recurrente, "
        "de lógica de redes neuronales recurrente, de lógica de redes neuronales recurrente"
    )
    f_rep = detect_failures(rep_spiral, "Y lees novelas también?", stopped_on_eos=False)
    assert f_rep["repetition_loop"] is True
    assert f_rep["cap_hit"] is True
    assert f_rep["any_hard_failure"] is True

    # Prompt echo
    f_echo = detect_failures("A las 9, por qué?\nTu?", "Creo que a las 9, por qué?", stopped_on_eos=True)
    assert f_echo["prompt_echo"] is True
    assert f_echo["any_hard_failure"] is True

    # Assistant leak
    f_ai = detect_failures("No\nYo solo soy un modelo de lenguaje y no tengo idea", "Qué te interesa?", stopped_on_eos=True)
    assert f_ai["assistant_leak"] is True
    assert f_ai["any_hard_failure"] is True

    # Tag & redaction leaks
    f_tag = detect_failures("Claro\n<CONTACT>\nQué haces?", "Hola", stopped_on_eos=True)
    assert f_tag["tag_leak"] is True
    f_red = detect_failures("Mándalo a [REDACTED_URL]", "Dónde lo subo?", stopped_on_eos=True)
    assert f_red["tag_leak"] is True

    # Empty reply
    f_empty = detect_failures("   \n", "Hola", stopped_on_eos=True)
    assert f_empty["empty_reply"] is True
    assert f_empty["any_hard_failure"] is True

    # Authentic casual reply must pass cleanly
    f_ok = detect_failures("hahaha sisi we\nahorita te caigo", "A qué hora llegas por los tacos?", stopped_on_eos=True)
    assert f_ok["any_hard_failure"] is False, f_ok

    # Legitimate answer reusing some nouns should NOT trigger prompt echo
    f_ans = detect_failures("Va, a las 8 en la plaza", "A qué hora nos vemos hoy en la plaza?", stopped_on_eos=True)
    assert f_ans["prompt_echo"] is False, f_ans


def test_stylometrics_and_bootstrap() -> None:
    voice_ref = json.loads(VOICE_PROFILE_PATH.read_text(encoding="utf-8"))
    # Build identical bubble proportions (1..4 and aggregated 5+) and verify near-zero JS
    hist = voice_ref["reply_bubble_count_histogram"]
    b5p = sum(int(v) for k, v in hist.items() if int(k) >= 5)
    bucket_targets = [(1, int(hist["1"])), (2, int(hist["2"])), (3, int(hist["3"])), (4, int(hist["4"])), (5, b5p)]
    sample_replies = []
    for k, cnt in bucket_targets:
        n_rep = max(1, round(cnt / 10))
        bubble_text = "\n".join(["sisi va"] * k)
        sample_replies.extend([bubble_text] * n_rep)
    words = [len(r.split()) for r in sample_replies]
    sty_same = compute_stylometrics(sample_replies, voice_ref, wa_dev_word_counts=words)
    assert sty_same["ks_word_count"] == 0.0
    assert sty_same["js_bubble_dist"] < 0.01, sty_same["js_bubble_dist"]

    # Formal robotic replies should diverge strongly
    formal_replies = [
        "Buenas tardes. ¿Deseas ayuda con esa consulta? Quedo a tu disposición."
    ] * 20
    sty_formal = compute_stylometrics(formal_replies, voice_ref, wa_dev_word_counts=words)
    assert sty_formal["ends_with_period_rate"] == 1.0
    assert sty_formal["omits_open_qmark_rate"] == 0.0
    assert sty_formal["stylometric_rate_mae"] > sty_same["stylometric_rate_mae"]
    assert sty_formal["js_bubble_dist"] > sty_same["js_bubble_dist"]

    # Clustered bootstrap CI
    item_scores = {f"t{i}": [1.0, 2.0, 1.5] if i % 2 == 0 else [0.5, 1.0, 0.5] for i in range(20)}
    ci = clustered_bootstrap_ci(item_scores, n_boot=500, seed=42)
    assert ci["n_clusters"] == 20 and ci["n_obs"] == 60
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]


def main() -> None:
    test_kb20_public_suite()
    test_wa40_private_suite()
    test_failure_detectors()
    test_stylometrics_and_bootstrap()
    print("All KenjiBench-20 verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
