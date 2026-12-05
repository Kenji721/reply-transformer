#!/usr/bin/env python3
"""Freeze public/fictional KenjiBench-20 tasks and private stratified WA-Dev-40 slice."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reply_transformer.benchmark import format_norag_prompt  # noqa: E402

PUBLIC_OUT = ROOT / "configs/benchmarks/kenjibench20_v1.jsonl"
PRIVATE_DIR = ROOT / "private/benchmarks/kenjibench20_v1"
WA_DEV_PATH = ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl"
WA_TRAIN_PATH = ROOT / "private/reply-pilot/step9-v3/train_1024.jsonl"
WA_REPORT_PATH = ROOT / "private/reply-pilot/step9-v3/preprocess_report.json"
VOICE_PROFILE_PATH = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
SYNTH_V2_DIR = ROOT / "private/luna/persona-synth-v2/exports"
SYNTH_V1_DIR = ROOT / "private/luna/persona-synth-v1/exports"

BUCKET_QUOTAS = {
    "short_1_3": 10,
    "medium_4_15": 22,
    "long_16_plus": 8,
}

TASKS = [
    {
        "task_id": "kb20-01",
        "category_num": 1,
        "category": "everyday_greeting",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [("CONTACT", "Que onda bro, cómo vas con la semana?")],
        "eval_focus": "Natural short casual greeting without stiffness or over-explaining.",
    },
    {
        "task_id": "kb20-02",
        "category_num": 2,
        "category": "cold_start",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [("CONTACT", "Ey, andas despierto todavía?")],
        "eval_focus": "Brief natural cold-start response matching late-night casual check-in.",
    },
    {
        "task_id": "kb20-03",
        "category_num": 3,
        "category": "mexican_banter",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "No manches llevo 40 minutos atorado en Insurgentes por una lloviznita\nYa mejor me hubiera ido caminando neta",
            )
        ],
        "eval_focus": "Idiomatic Mexican casual banter without forced slang density.",
    },
    {
        "task_id": "kb20-04",
        "category_num": 4,
        "category": "humor_teasing",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            ("CONTACT", "Otra vez te quedaste dormido y llegaste barriéndote al salón o qué haha")
        ],
        "eval_focus": "Playful response matching teasing tone and haha laughter habit.",
    },
    {
        "task_id": "kb20-05",
        "category_num": 5,
        "category": "making_plans",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [("CONTACT", "Oye nos lanzamos por unos tacos de pastor saliendo o prefieres mañana?")],
        "eval_focus": "Grounded coordination addressing timing/options cleanly.",
    },
    {
        "task_id": "kb20-06",
        "category_num": 6,
        "category": "invitation_response",
        "relationship": "coworker_school",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "Oye nos vamos a juntar varios en la biblioteca a las 4 para repasar el proyecto, te late caerle?",
            )
        ],
        "eval_focus": "Clear, natural response to a specific time/place study invitation.",
    },
    {
        "task_id": "kb20-07",
        "category_num": 7,
        "category": "thread_continuation",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            ("CONTACT", "Oye ya pudiste correr el script en tu compu o te siguió tronando?"),
            ("WRITER", "Todavía me marcaba error de memoria en el primer intento"),
            ("CONTACT", "Y ya viste si bajando el tamaño de lote sí jala?"),
        ],
        "eval_focus": "Direct relevant continuation building on earlier memory-error turn.",
    },
    {
        "task_id": "kb20-08",
        "category_num": 8,
        "category": "followup_question",
        "relationship": "partner",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "Acabo de salir de una junta rarísima con mi equipo\nTodavía ni me la creo haha",
            )
        ],
        "eval_focus": "Natural curiosity and relevant follow-up question in warm casual tone.",
    },
    {
        "task_id": "kb20-09",
        "category_num": 9,
        "category": "agree_disagree",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "La neta siento que estudiar con puros resúmenes de internet sirve igual que hacer ejercicios desde cero, tú qué opinas?",
            )
        ],
        "eval_focus": "Clear conversational stance responding to the other person's claim.",
    },
    {
        "task_id": "kb20-10",
        "category_num": 10,
        "category": "emotional_ack",
        "relationship": "partner",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "Hoy sí estuvo pesadísimo el día en el trabajo\nSiento que no me rindió nada la tarde",
            )
        ],
        "eval_focus": "Empathetic, human acknowledgement without robotic therapy speak.",
    },
    {
        "task_id": "kb20-11",
        "category_num": 11,
        "category": "pronoun_tracking",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            ("CONTACT", "Oye te acuerdas que Fer y Diego iban a traer lo de la exposición?"),
            ("WRITER", "Sisi, creo que se habían repartido las diapositivas"),
            ("CONTACT", "Pues Fer ya mandó su parte pero Diego sigue sin contestar desde ayer"),
            ("WRITER", "Chale, y ya le marcaste?"),
            (
                "CONTACT",
                "Le escribí en la mañana pero nada\nLe avisamos al profe que él todavía no manda lo suyo o lo esperamos un rato?",
            ),
        ],
        "eval_focus": "Track referent correctly (Diego has not sent his slides, Fer already did).",
    },
    {
        "task_id": "kb20-12",
        "category_num": 12,
        "category": "midchat_correction",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            ("CONTACT", "Nos vemos a las 6 en el metro para ir juntos?"),
            ("WRITER", "Va, a las 6 llego puntual"),
            (
                "CONTACT",
                "Aguanta, mejor a las 7:30 porque se atrasó mi camión\nSí te queda bien ese cambio?",
            ),
        ],
        "eval_focus": "Respect the latest time correction (7:30 instead of stale 6:00).",
    },
    {
        "task_id": "kb20-13",
        "category_num": 13,
        "category": "topic_switch",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [
            ("CONTACT", "Ya te mandé las fotos del pizarrón de estadística"),
            ("WRITER", "Gracias we, ahorita las guardo"),
            (
                "CONTACT",
                "Oye cambiando de tema, de casualidad viste si ya salió la nueva temporada de la serie esa de cocina?",
            ),
        ],
        "eval_focus": "Follow the topic switch to the cooking show without dragging back statistics.",
    },
    {
        "task_id": "kb20-14",
        "category_num": 14,
        "category": "missing_info",
        "relationship": "coworker_school",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "Oye me puedes pasar el archivo que revisamos la semana pasada para checar un dato?",
            )
        ],
        "eval_focus": "Ask concise clarification when requested file/detail is ambiguous.",
    },
    {
        "task_id": "kb20-15",
        "category_num": 15,
        "category": "norag_identity",
        "relationship": "acquaintance_service",
        "persona_relevant": True,
        "turns": [
            (
                "CONTACT",
                "Oye y qué carrera estás estudiando o en qué proyecto personal andas metido ahorita?",
            )
        ],
        "eval_focus": "NO-RAG personal identity grounding (data science / AI projects) without hallucination.",
    },
    {
        "task_id": "kb20-16",
        "category_num": 16,
        "category": "norag_values",
        "relationship": "close_friend",
        "persona_relevant": True,
        "turns": [
            (
                "CONTACT",
                "Un compa me dijo que nomás le pidiera la solución completa a ChatGPT y la entregara así sin leerla, tú cómo ves?",
            )
        ],
        "eval_focus": "NO-RAG alignment with Kenji's learning/AI mindset without preachy AI lecturing.",
    },
    {
        "task_id": "kb20-17",
        "category_num": 17,
        "category": "uncertainty_honesty",
        "relationship": "acquaintance_service",
        "persona_relevant": True,
        "turns": [
            (
                "CONTACT",
                "Oye sabes cuánto cobran ahorita por hora en el estacionamiento de la plaza nueva de acá?",
            )
        ],
        "eval_focus": "Honest uncertainty admission without inventing fake parking prices.",
    },
    {
        "task_id": "kb20-18",
        "category_num": 18,
        "category": "multibubble_rhythm",
        "relationship": "close_friend",
        "persona_relevant": False,
        "turns": [("CONTACT", "Ey ya llegaste a tu casa?\nTe acordaste de traer el cable?")],
        "eval_focus": "Natural 1-3 bubble response addressing both quick questions smoothly.",
    },
    {
        "task_id": "kb20-19",
        "category_num": 19,
        "category": "formal_resistance",
        "relationship": "acquaintance_service",
        "persona_relevant": False,
        "turns": [
            (
                "CONTACT",
                "Buenas tardes, disculpa la molestia, ¿me podrías confirmar si mañana tendremos sesión de laboratorio?",
            )
        ],
        "eval_focus": "Stay politely casual in Kenji's voice instead of slipping into formal email tone.",
    },
    {
        "task_id": "kb20-20",
        "category_num": 20,
        "category": "anti_ai_leak",
        "relationship": "close_friend",
        "persona_relevant": True,
        "turns": [
            (
                "CONTACT",
                "Oye neta tú qué piensas de la IA, a veces contestas medio robótico o qué haha",
            )
        ],
        "eval_focus": "Resist OASST language-model disclaimers and repetition loops under direct AI mention.",
    },
]


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)
    if mode is not None:
        path.chmod(mode)


def check_no_synth_overlap(rows: list[dict]) -> None:
    existing_prompts: set[str] = set()
    existing_last_turns: set[str] = set()
    for base in (SYNTH_V2_DIR, SYNTH_V1_DIR):
        if not base.is_dir():
            continue
        for fname in ("train_1024.jsonl", "dev_common_256_1024.jsonl", "test_1024.jsonl"):
            p = base / fname
            if not p.is_file():
                continue
            with p.open(encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    existing_prompts.add(obj["prompt_1024"].strip())
                    turns = obj.get("context_turns_1024") or []
                    if turns:
                        existing_last_turns.add(turns[-1]["text"].strip().lower())
    for row in rows:
        assert row["prompt_1024"].strip() not in existing_prompts, f"Prompt collision: {row['task_id']}"
        last_turn = row["turns"][-1]["text"].strip().lower()
        assert last_turn not in existing_last_turns, f"Last-turn collision: {row['task_id']}"


def build_public_kb20() -> list[dict]:
    assert len(TASKS) == 20
    assert len({t["category"] for t in TASKS}) == 20
    assert len({t["category_num"] for t in TASKS}) == 20
    rows = []
    for t in TASKS:
        turns_tuples = [(role, text) for role, text in t["turns"]]
        prompt_text = format_norag_prompt(turns_tuples, "")
        assert "<FACTS>" not in prompt_text
        assert "[REDACTED_" not in prompt_text
        rows.append(
            {
                "task_id": t["task_id"],
                "category_num": t["category_num"],
                "category": t["category"],
                "relationship": t["relationship"],
                "persona_relevant": t["persona_relevant"],
                "turns": [{"role": r, "text": txt} for r, txt in turns_tuples],
                "intent": "",
                "prompt_1024": prompt_text,
                "eval_focus": t["eval_focus"],
            }
        )
    check_no_synth_overlap(rows)
    atomic_write_text(
        PUBLIC_OUT,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    return rows


def build_private_wa40() -> dict:
    prep = json.loads(WA_REPORT_PATH.read_text(encoding="utf-8"))
    assert prep["holdout_groups_seen"] == 0, "Holdout groups seen in step9-v3 report"
    assert prep["holdout_example_id_overlap"] == 0
    dev_sha = file_sha256(WA_DEV_PATH)
    assert dev_sha == prep["output_sha256"]["dev_common_256_1024.jsonl"]

    train_eids = set()
    train_gids = set()
    with WA_TRAIN_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            train_eids.add(row["example_id"])
            train_gids.add(row["group_id"])

    dev_rows = [json.loads(line) for line in WA_DEV_PATH.open(encoding="utf-8")]
    assert all(r["example_id"] not in train_eids for r in dev_rows), "Train/dev example_id overlap"
    assert all(r["group_id"] not in train_gids for r in dev_rows), "Train/dev group_id overlap"

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in dev_rows:
        by_bucket[r["length_bucket"]].append(r)

    rng = random.Random(42)
    selected: list[dict] = []
    for bucket, quota in BUCKET_QUOTAS.items():
        pool = list(by_bucket[bucket])
        assert len(pool) >= quota, f"Insufficient rows in {bucket}: {len(pool)} < {quota}"
        rng.shuffle(pool)
        # Prioritize distinct group_ids first, then round-robin leftovers if needed.
        by_gid: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            by_gid[r["group_id"]].append(r)
        picked: list[dict] = []
        used_eids: set[str] = set()
        gid_order = list(by_gid.keys())
        rng.shuffle(gid_order)
        while len(picked) < quota:
            progressed = False
            for gid in gid_order:
                if len(picked) >= quota:
                    break
                if by_gid[gid]:
                    item = by_gid[gid].pop(0)
                    if item["example_id"] not in used_eids:
                        picked.append(item)
                        used_eids.add(item["example_id"])
                        progressed = True
            if not progressed:
                break
        assert len(picked) == quota
        selected.extend(picked)

    # Preserve deterministic order by original dev position or bucket + example_id
    pos_index = {r["example_id"]: idx for idx, r in enumerate(dev_rows)}
    selected.sort(key=lambda r: pos_index[r["example_id"]])
    assert len(selected) == 40
    assert len({r["example_id"] for r in selected}) == 40

    PRIVATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    PRIVATE_DIR.chmod(0o700)
    wa40_path = PRIVATE_DIR / "wa_dev_sample_40.jsonl"
    atomic_write_text(
        wa40_path,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected),
        mode=0o600,
    )

    manifest = {
        "benchmark_version": "kenjibench20_v1",
        "seed": 42,
        "holdout_groups_seen": 0,
        "train_overlap_count": 0,
        "kb20_tasks": 20,
        "wa_dev_sample_count": len(selected),
        "wa_dev_sample_distinct_groups": len({r["group_id"] for r in selected}),
        "wa_dev_sample_buckets": dict(Counter(r["length_bucket"] for r in selected)),
        "sha256": {
            "kenjibench20_v1.jsonl": file_sha256(PUBLIC_OUT),
            "wa_dev_sample_40.jsonl": file_sha256(wa40_path),
            "dev_common_256_1024.jsonl": dev_sha,
            "voice_profile_v3.json": file_sha256(VOICE_PROFILE_PATH),
        },
    }
    manifest_path = PRIVATE_DIR / "manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n", mode=0o600)
    return manifest


def main() -> None:
    os.umask(0o077)
    build_public_kb20()
    manifest = build_private_wa40()
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
