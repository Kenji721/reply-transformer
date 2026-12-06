"""Generate paired synthetic dev replies without logging conversation text."""
import json
import os
import random
import statistics
from pathlib import Path

from generate_step9_blind_review import generate_batch
from smoke_step9_supervised import BASE, TOKENIZER, TOKENIZER_SHA, sha
from train_step9_pilot import BASE_SHA, load_model, write_json
from train_runpod_cuda import torch, ByteBPE

ROOT = Path("private/luna/persona-synth-v1")
MODELS = {
    "frozen_base": BASE,
    "whatsapp_v2": Path("private/reply-pilot/step9-v2/pilot-run-v2/best/model.pt"),
    "pilot_synth_only": ROOT / "pilot-synth-only/best/model.pt",
    "pilot_mixed_v1": ROOT / "pilot-mixed-v1/best/model.pt",
}


@torch.inference_mode()
def main():
    os.umask(0o077)
    assert torch.backends.mps.is_available()
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    src = ROOT / "exports/dev_common_256_1024.jsonl"
    manifest = json.loads((src.parent / "preprocess_report.json").read_text())
    assert sha(src) == manifest["output_sha256"][src.name]
    rows = [json.loads(line) for line in src.open()]
    assert len(rows) == 18
    rng = random.Random(42)
    seeds = [rng.randrange(2**32) for _ in rows]
    tok = ByteBPE.load(TOKENIZER)
    output = [
        dict(example_id=r["example_id"], prompt_1024=r["prompt_1024"],
             reference_reply=r["reply"],
             metadata={k: v for k, v in r.items()
                       if k not in {"example_id", "prompt_1024", "prompt_256", "reply"}},
             seed=seed, models={})
        for r, seed in zip(rows, seeds)
    ]
    stats = {}
    for name, path in MODELS.items():
        model = load_model(path).eval()
        records = []
        for start in range(0, len(rows), 4):
            batch = generate_batch(model, tok, rows[start:start+4], seeds[start:start+4], True)
            for i, item in enumerate(batch, start):
                reply = item["continuation"]
                record = dict(reply=reply, tokens_generated=item["tokens"],
                              stopped_on_eos=item["stop"] == "EOS",
                              hit_cap=item["stop"] == "token_limit",
                              bubble_count=sum(bool(line.strip()) for line in reply.splitlines()))
                output[i]["models"][name] = record
                records.append(record)
                print(name, i+1, record["tokens_generated"], item["stop"], flush=True)
            torch.mps.empty_cache()
        del model
        torch.mps.empty_cache()
        n = len(records)
        stats[name] = dict(
            examples=n,
            mean_tokens=statistics.mean(r["tokens_generated"] for r in records),
            median_tokens=statistics.median(r["tokens_generated"] for r in records),
            eos_stop_rate=sum(r["stopped_on_eos"] for r in records)/n,
            cap_hit_rate=sum(r["hit_cap"] for r in records)/n,
            newline_multi_bubble_rate=sum(r["bubble_count"] > 1 for r in records)/n,
            avg_bubbles_generated=statistics.mean(r["bubble_count"] for r in records),
            empty_reply_rate=sum(not r["reply"].strip() for r in records)/n,
            exact_bytes_generated_mean=statistics.mean(len(r["reply"].encode("utf-8")) for r in records),
            checkpoint_sha256=sha(path), seed=42, temperature=.7, top_p=.9,
            max_new_tokens=128, autocast_dtype="torch.bfloat16")
    assert sha(BASE) == BASE_SHA
    dest = ROOT / "synth_dev_generations.jsonl"
    with dest.open("w") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    dest.chmod(0o600)
    dest = ROOT / "synth_dev_generation_stats.json"
    write_json(dest, stats)
    dest.chmod(0o600)


if __name__ == "__main__":
    main()
