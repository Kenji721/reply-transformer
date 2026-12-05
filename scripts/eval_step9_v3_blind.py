#!/usr/bin/env python3
"""4-way evaluation (BPB + Astra blinded judge on NO-RAG persona-synth-v2 dev) for Step 9 v3."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_step9_baseline import BASE, score_slice  # noqa: E402
from smoke_step9_supervised import CONFIG, TOKENIZER, sha  # noqa: E402
from train_runpod_cuda import (  # noqa: E402
    BOS,
    EOS,
    ByteBPE,
    ModernDecoder,
    ModernDecoderConfig,
    torch,
)

OUT_DIR = ROOT / "private/luna/persona-synth-v2"
WA_DEV = ROOT / "private/reply-pilot/step9-v3/dev_common_256_1024.jsonl"
SYNTH_DEV = OUT_DIR / "exports/dev_common_256_1024.jsonl"
PROFILE_PATH = OUT_DIR / "persona_profile_v2.json"

CHECKPOINTS = {
    "frozen_base": BASE,
    "whatsapp_v2": ROOT / "private/reply-pilot/step9-v2/pilot-run-v2/best/model.pt",
    "mixed_v1": ROOT / "private/luna/persona-synth-v1/pilot-mixed-v1/best/model.pt",
    "mixed_v2": OUT_DIR / "pilot-mixed-v2/best/model.pt",
}

LABELS = list("ABCD")
CRITERIA = ("sense", "grammar", "voice_tone", "naturalness", "persona_accuracy", "multi_bubble_fit")


def obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


SCORE_SCHEMA = obj({k: {"type": "integer", "enum": [0, 1, 2]} for k in CRITERIA})
JUDGE_SCHEMA = obj(
    {
        "items": {
            "type": "array",
            "items": obj(
                {
                    "example_id": {"type": "string"},
                    "scores": obj({lbl: SCORE_SCHEMA for lbl in LABELS}),
                    "winner": {"type": "string", "enum": LABELS},
                }
            ),
        }
    }
)


def load_model(path: Path, device: torch.device) -> ModernDecoder:
    arch = ModernDecoderConfig(**json.loads(CONFIG.read_text(encoding="utf-8"))["model"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["model_config"] == arch.to_dict()
    model = ModernDecoder(arch)
    model.load_state_dict(blob["model_state"])
    return model.to(device=device, dtype=torch.float32).eval()


@torch.inference_mode()
def sample_reply(
    model: ModernDecoder,
    tok: ByteBPE,
    device: torch.device,
    prompt_text: str,
    seed: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 128,
) -> dict:
    ids = [BOS] + tok.encode(prompt_text)
    rng = np.random.default_rng(seed)
    gen = []
    stop = "token_limit"
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ("mps", "cuda")):
            logits = model(x)
        scores = logits[0, -1, 1:].float().cpu().numpy().astype(np.float64)
        del logits, x
        scaled = scores / temperature
        probs = np.exp(scaled - scaled.max())
        probs /= probs.sum()
        order = np.argsort(probs)[::-1]
        cutoff = int(np.searchsorted(np.cumsum(probs[order]), top_p, side="left")) + 1
        keep = order[: max(1, cutoff)]
        weights = probs[keep]
        token = 1 + int(rng.choice(keep, p=weights / weights.sum()))
        if token == EOS:
            stop = "EOS"
            break
        gen.append(token)
        ids.append(token)
    raw = tok.decode(gen)
    return dict(reply=raw, tokens=len(gen), stopped_on_eos=(stop == "EOS"), bubbles=len([l for l in raw.splitlines() if l.strip()]))


def judge_chunk(chunk: list[dict], profile: dict) -> list[dict]:
    facts_compact = [{"id": f["id"], "category": f["category"], "casual_es": f["casual_es"]} for f in profile["facts"]]
    prompt = (
        "You are Astra (gpt-6.2-astra), an independent blinded judge evaluating 4 anonymized Mexican Spanish chat reply models.\n"
        "The goal is for the model to reply like Kenji WITHOUT RAG (internalized persona & casual Mexican WhatsApp voice).\n"
        "Score each candidate 0 (poor), 1 (partial), 2 (strong) on:\n"
        "- sense: coherent and directly answers the incoming message(s)\n"
        "- grammar: natural, understandable Spanish (informal texting spelling allowed)\n"
        "- voice_tone: matches Kenji's casual Mexican texting voice (no robotic AI tone, no forced ¿/¡ or trailing periods, haha/hahaha if laughing)\n"
        "- naturalness: plausible human WhatsApp reply\n"
        "- persona_accuracy: consistent with Kenji's real profile/facts when relevant, without hallucinating fake personal bio\n"
        "- multi_bubble_fit: natural 1–4 bubble rhythm matching the situation\n"
        "Pick ONE overall winner label (A/B/C/D) based on quality only, ignoring label order or length.\n"
        "Return ONLY schema JSON.\n\n"
        + json.dumps({"kenji_facts": facts_compact, "voice_rules": profile["voice_rules"], "items": chunk}, ensure_ascii=False)
    )
    for _ in range(3):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            schema_path = folder / "schema.json"
            out_path = folder / "out.json"
            schema_path.write_text(json.dumps(JUDGE_SCHEMA), encoding="utf-8")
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
                    str(schema_path),
                    "-o",
                    str(out_path),
                    "-",
                ],
                cwd=folder,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=360,
                check=False,
            )
            if proc.returncode == 0 and out_path.exists():
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                items = payload.get("items", [])
                if len(items) == len(chunk) and {i["example_id"] for i in items} == {c["example_id"] for c in chunk}:
                    return items
    raise RuntimeError("Astra blinded judge failed after 3 attempts")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--skip-judge", action="store_true")
    args = p.parse_args()

    os.umask(0o077)
    device = torch.device(args.device)
    tok = ByteBPE.load(TOKENIZER)
    synth_rows = [json.loads(l) for l in SYNTH_DEV.open(encoding="utf-8")]

    bpb_results = {}
    generations = {r["example_id"]: {"example_id": r["example_id"], "prompt_1024": r["prompt_1024"], "reference_reply": r["reply"], "models": {}} for r in synth_rows}

    for name, ckpt_path in CHECKPOINTS.items():
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        print(f"Evaluating {name} ({ckpt_path.name})...", flush=True)
        model = load_model(ckpt_path, device)
        with torch.inference_mode():
            wa_256 = score_slice(model, tok, device, WA_DEV, 256, True, 8, True)
            wa_1024 = score_slice(model, tok, device, WA_DEV, 1024, True, 8, True)
            sy_1024 = score_slice(model, tok, device, SYNTH_DEV, 1024, True, 8, True)
        bpb_results[name] = {
            "checkpoint_sha256": sha(ckpt_path),
            "whatsapp_v3_dev_256": wa_256,
            "whatsapp_v3_dev_1024": wa_1024,
            "synth_v2_dev_1024": sy_1024,
        }
        for idx, row in enumerate(synth_rows):
            seed = 4200 + idx
            generations[row["example_id"]]["models"][name] = sample_reply(model, tok, device, row["prompt_1024"], seed)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    gen_list = [generations[r["example_id"]] for r in synth_rows]
    gen_path = OUT_DIR / "blind_eval_v3_generations.jsonl"
    gen_path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gen_list), encoding="utf-8")
    gen_path.chmod(0o600)

    bpb_path = OUT_DIR / "eval_v3_bpb.json"
    bpb_path.write_text(json.dumps(bpb_results, indent=2) + "\n", encoding="utf-8")
    bpb_path.chmod(0o600)

    if args.skip_judge:
        print(json.dumps(bpb_results, indent=2))
        return

    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    rng = random.Random(42)
    blinded_items = []
    key_map = {}
    for g in gen_list:
        names = list(CHECKPOINTS.keys())
        rng.shuffle(names)
        label_to_model = dict(zip(LABELS, names))
        key_map[g["example_id"]] = label_to_model
        blinded_items.append(
            {
                "example_id": g["example_id"],
                "prompt": g["prompt_1024"],
                "candidates": {lbl: g["models"][m]["reply"] for lbl, m in label_to_model.items()},
            }
        )

    all_judged = []
    for i in range(0, len(blinded_items), 10):
        print(f"Astra judging chunk {i // 10 + 1}/{(len(blinded_items) + 9) // 10}...", flush=True)
        all_judged.extend(judge_chunk(blinded_items[i : i + 10], profile))

    wins = {m: 0 for m in CHECKPOINTS}
    sums = {m: {c: 0 for c in CRITERIA} for m in CHECKPOINTS}
    unblinded = []
    for item in all_judged:
        eid = item["example_id"]
        lmap = key_map[eid]
        winner_model = lmap[item["winner"]]
        wins[winner_model] += 1
        row_scores = {}
        for lbl, sc in item["scores"].items():
            m = lmap[lbl]
            row_scores[m] = sc
            for c in CRITERIA:
                sums[m][c] += sc[c]
        unblinded.append({"example_id": eid, "winner": winner_model, "scores": row_scores})

    n = len(unblinded)
    means = {
        m: {
            **{c: round(sums[m][c] / n, 4) for c in CRITERIA},
            "total_out_of_12": round(sum(sums[m].values()) / n, 4),
            "wins": wins[m],
            "win_rate": round(wins[m] / n, 4),
        }
        for m in CHECKPOINTS
    }
    gen_stats = {
        m: {
            "eos_stop_rate": round(sum(g["models"][m]["stopped_on_eos"] for g in gen_list) / n, 4),
            "mean_tokens": round(sum(g["models"][m]["tokens"] for g in gen_list) / n, 2),
            "mean_bubbles": round(sum(g["models"][m]["bubbles"] for g in gen_list) / n, 2),
        }
        for m in CHECKPOINTS
    }
    summary = {
        "judge_model": "gpt-6.2-astra",
        "num_examples": n,
        "bpb": {
            m: {
                "wa_v3_256_bpb": round(bpb_results[m]["whatsapp_v3_dev_256"]["reply_text_bpb"], 4),
                "wa_v3_1024_bpb": round(bpb_results[m]["whatsapp_v3_dev_1024"]["reply_text_bpb"], 4),
                "synth_v2_1024_bpb": round(bpb_results[m]["synth_v2_dev_1024"]["reply_text_bpb"], 4),
            }
            for m in CHECKPOINTS
        },
        "generation_stats": gen_stats,
        "astra_judge_means": means,
    }
    (OUT_DIR / "blind_eval_v3_results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in unblinded), encoding="utf-8"
    )
    (OUT_DIR / "blind_eval_v3_results.jsonl").chmod(0o600)
    (OUT_DIR / "blind_eval_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "blind_eval_v3_summary.json").chmod(0o600)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
