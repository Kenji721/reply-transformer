#!/usr/bin/env python3
"""Step 4A: Invoke Codex Astra (gpt-6.2-astra) to synthesize persona_profile_v2.json
from Kenji's Obsidian vault (including 12_Notion/), notion-facts.json, and voice_profile_v3.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OBSIDIAN_ROOT = Path(os.environ.get("OBSIDIAN_VAULT_ROOT", ""))
NOTION_FACTS = ROOT / "private/luna/persona-v1/notion-facts.json"
VOICE_PROFILE = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
OUT_PROFILE = ROOT / "private/luna/persona-synth-v2/persona_profile_v2.json"

SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "minItems": 40,
            "maxItems": 65,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "identity",
                            "studies_tech_ai",
                            "work_projects",
                            "hobbies_interests",
                            "daily_life_tastes",
                            "values_mindset",
                            "goals_aspirations",
                            "social_preferences",
                        ],
                    },
                    "casual_es": {"type": "string"},
                    "qualification": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["id", "category", "casual_es", "qualification", "source"],
                "additionalProperties": False,
            },
        },
        "voice_rules": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "mexican_slang_and_markers": {"type": "array", "items": {"type": "string"}},
                "punctuation_and_laughter_habits": {"type": "array", "items": {"type": "string"}},
                "register_by_relationship": {
                    "type": "object",
                    "properties": {
                        "close_friend": {"type": "string"},
                        "partner": {"type": "string"},
                        "family": {"type": "string"},
                        "coworker_school": {"type": "string"},
                        "acquaintance_service": {"type": "string"},
                    },
                    "required": [
                        "close_friend",
                        "partner",
                        "family",
                        "coworker_school",
                        "acquaintance_service",
                    ],
                    "additionalProperties": False,
                },
                "anti_ai_rules": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "summary",
                "mexican_slang_and_markers",
                "punctuation_and_laughter_habits",
                "register_by_relationship",
                "anti_ai_rules",
            ],
            "additionalProperties": False,
        },
        "work_division": {
            "type": "object",
            "properties": {
                "sol_categories": {"type": "array", "items": {"type": "string"}},
                "luna_categories": {"type": "array", "items": {"type": "string"}},
                "terra_review_focus": {"type": "string"},
                "astra_audit_focus": {"type": "string"},
            },
            "required": [
                "sol_categories",
                "luna_categories",
                "terra_review_focus",
                "astra_audit_focus",
            ],
            "additionalProperties": False,
        },
    },
    "required": ["facts", "voice_rules", "work_division"],
    "additionalProperties": False,
}


def main() -> None:
    os.umask(0o077)
    assert OBSIDIAN_ROOT.is_dir(), "Set OBSIDIAN_VAULT_ROOT to your local Obsidian vault directory."
    voice_data = VOICE_PROFILE.read_text(encoding="utf-8")
    notion_data = NOTION_FACTS.read_text(encoding="utf-8")

    prompt = (
        "You are Astra (gpt-6.2-astra), lead architect for Kenji's personal Spanish reply model.\n"
        "Explore Kenji's Obsidian vault read-only to extract a rich, accurate personal profile for training a NO-RAG Spanish chat model that sounds and thinks like Kenji.\n\n"
        f"OBSIDIAN VAULT PATH: {OBSIDIAN_ROOT}\n"
        "Focus on these directories/files inside the Obsidian vault:\n"
        "- `00_ホーム.md`, `00_案内/`, `Personal info/`, `02_InsideMyHead/`, `03_University/`, `04_Projects/`, `07_Gym/`, `08_Books/`, `09_Learning/`, and `12_Notion/` (which contains Kenji's imported Notion workspace: `暮らし/`, `研究と実験/`, `読書/`, `キャリアと副業/`, `健康と習慣/`, `プロジェクト/`, `大学/`).\n"
        "STRICT PRIVACY/SAFETY RULES:\n"
        "- Do NOT read `11_Finance/`, passwords, credentials, bank details, or private third-party names/phones/addresses.\n"
        "- Do NOT read `private/whatsapp/` or any real WhatsApp messages.\n"
        "- Generalize or omit sensitive third-party details; keep facts strictly about Kenji himself.\n\n"
        "EXISTING CURATED NOTION FACTS:\n"
        f"{notion_data}\n\n"
        "ANONYMIZED REAL WHATSAPP VOICE STATS (Step 9 v3 train-only):\n"
        f"{voice_data}\n\n"
        "TASK:\n"
        "1. Extract 45 to 60 concrete, grounded, distinct facts about Kenji across the 8 categories (`identity`, `studies_tech_ai`, `work_projects`, `hobbies_interests`, `daily_life_tastes`, `values_mindset`, `goals_aspirations`, `social_preferences`).\n"
        "   - Write each `casual_es` statement in natural first-person casual Mexican Spanish (how Kenji would actually say it in chat, avoiding stiff academic/corporate AI Spanish).\n"
        "   - Include accurate `qualification` (e.g., whether it's an aspiration, past experience, active habit, university study, etc.) and exact `source` (relative Obsidian path or Notion URL).\n"
        "   - Use unique kebab-case `id` values.\n"
        "2. Synthesize `voice_rules` grounded in `voice_profile_v3.json`:\n"
        "   - Notice Kenji writes `haha`/`hahaha` (NOT `jajaja`), omits opening `¿` almost 100% of the time, rarely puts trailing periods `.` at the end of bubbles, uses very few emojis (<1%), and naturally uses Mexican markers like `we`, `vava`, `va`, `sisi`, `que onda`, `ahorita`, `igual`, `justo`, `órale`, `jalo`, `neta`, `nomas`, `okok` with friends/close contacts while staying naturally polite-casual with coworkers/family/acquaintances.\n"
        "3. Specify `work_division` for generating 500 NO-RAG synthetic scenarios:\n"
        "   - `sol_categories`: `['identity_and_life_qa', 'opinions_values_mindset']` (nuanced identity/mindset Q&A -> gpt-6.2-sol)\n"
        "   - `luna_categories`: `['everyday_mexican_chat', 'cold_start_short', 'uncertainty_honesty']` (everyday banter/cold-starts/uncertainty -> gpt-6-luna)\n"
        "   - `terra_review_focus` and `astra_audit_focus`: clear QA instructions.\n"
        "Return ONLY JSON matching the output schema.\n"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        schema_path = tmp_dir / "schema.json"
        out_path = tmp_dir / "out.json"
        schema_path.write_text(json.dumps(SCHEMA), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "-C",
            str(ROOT),
            "--add-dir",
            str(OBSIDIAN_ROOT),
            "-m",
            "gpt-6.2-astra",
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
        proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=480, check=False)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                f"Astra extraction failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}"
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    # Deduplicate/verify unique IDs
    ids = [f["id"] for f in payload["facts"]]
    assert len(ids) == len(set(ids)), "Duplicate fact IDs generated by Astra"
    OUT_PROFILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT_PROFILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_PROFILE.chmod(0o600)
    print(f"Wrote {OUT_PROFILE.relative_to(ROOT)} with {len(payload['facts'])} facts")


if __name__ == "__main__":
    main()
