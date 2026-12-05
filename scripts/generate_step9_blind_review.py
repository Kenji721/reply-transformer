"""Generate private paired, blinded diagnostic review material."""
import argparse
import json
import re
import os
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from eval_step9_baseline import OUT, STATUS, BUCKETS
from smoke_step9_supervised import BASE, TOKENIZER, TOKENIZER_SHA, sha
from train_step9_pilot import BASE_SHA, load_model, write_json
from train_runpod_cuda import torch, ByteBPE, BOS, EOS


def generate_batch(model, tok, rows, seeds, bf16):
    """Right padding is causally invisible to real positions; reuse bounded shapes."""
    ids = [[BOS] + tok.encode(r["prompt_1024"]) for r in rows]
    generators = [np.random.default_rng(seed) for seed in seeds]
    generated = [[] for _ in rows]
    stops = ["token_limit"] * len(rows)
    for _ in range(128):
        active = [i for i in range(len(rows)) if stops[i] != "EOS"]
        if not active:
            break
        slices = [seq[-1024:] for seq in ids]
        lengths = [len(seq) for seq in slices]
        padded = min(1024, max(64, 1 << (max(lengths)-1).bit_length()))
        x = torch.tensor([seq+[BOS]*(padded-len(seq)) for seq in slices], device="mps")
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=bf16):
            logits = model(x)
        scores = logits[torch.arange(len(rows), device="mps"), torch.tensor(lengths,device="mps")-1, 1:].float().cpu().numpy().astype(np.float64)
        for i in active:
            scaled = scores[i]/.7
            probs = np.exp(scaled-scaled.max())
            probs /= probs.sum()
            order = np.argsort(probs)[::-1]
            cutoff = int(np.searchsorted(np.cumsum(probs[order]), .9, side="left"))+1
            keep = order[:max(1,cutoff)]
            weights = probs[keep]
            token = 1+int(generators[i].choice(keep,p=weights/weights.sum()))
            if token == EOS:
                stops[i] = "EOS"
            else:
                generated[i].append(token)
                ids[i].append(token)
        del logits, x
    return [dict(continuation=tok.decode(g),tokens=len(g),stop=stop) for g,stop in zip(generated,stops)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=OUT)
    parser.add_argument("--pilot-checkpoint", type=Path, default=OUT/"pilot-run-v1/best/model.pt")
    parser.add_argument("--out-dir", type=Path, default=OUT/"blind-review-v1")
    args = parser.parse_args()
    os.umask(0o077)
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    src = args.data_dir/"dev_common_256_1024.jsonl"
    prep = json.loads((args.data_dir/"preprocess_report.json").read_text())
    assert sha(src) == prep["output_sha256"][src.name]
    rows = [json.loads(line) for line in src.open()]
    out = args.out_dir
    out.mkdir(mode=0o700, exist_ok=True)
    rng = random.Random(42)
    buckets = {b:[r for r in rows if r["length_bucket"]==b] for b in BUCKETS}
    quotas = {b:40*len(v)/len(rows) for b,v in buckets.items()}
    counts = {b:int(v) for b,v in quotas.items()}
    for b in sorted(BUCKETS,key=lambda b:quotas[b]-counts[b],reverse=True)[:40-sum(counts.values())]:
        counts[b]+=1
    selected = [r for b in BUCKETS for r in rng.sample(buckets[b],counts[b])]
    rng.shuffle(selected)
    seeds = [rng.randrange(2**32) for _ in selected]
    assignments = [rng.choice([True,False]) for _ in selected]
    tok=ByteBPE.load(TOKENIZER)
    pilot=args.pilot_checkpoint
    results={}
    report=json.loads((pilot.parent.parent/"train_report.json").read_text())
    bf16=report["autocast_dtype"]=="torch.bfloat16"
    for name,path in (("base",BASE),("pilot",pilot)):
        model=load_model(path).eval()
        results[name]=[]
        for start in range(0,len(selected),4):
            batch=generate_batch(model,tok,selected[start:start+4],seeds[start:start+4],bf16)
            results[name].extend(batch)
            for i,result in enumerate(batch,start+1):
                print(name,"pair",i,"tokens",result["tokens"],"stop",result["stop"],flush=True)
            torch.mps.empty_cache()
        del model
        torch.mps.empty_cache()
    def metadata(r):
        return dict(generated_tokens=r["tokens"],stop=r["stop"],empty=not r["continuation"].strip())
    with (out/"pairs_blinded.jsonl").open("w") as pairs,(out/"key_private.jsonl").open("w") as key:
        for i,row in enumerate(selected):
            base,pilot_result=results["base"][i],results["pilot"][i]
            a,b=(base,pilot_result) if assignments[i] else (pilot_result,base)
            pair_id=f"pair-{i+1:03}"
            pairs.write(json.dumps(dict(status=STATUS,pair_id=pair_id,prompt_1024=row["prompt_1024"],length_bucket=row["length_bucket"],context_turns=row.get("context_turns_1024"),candidate_a=a["continuation"],candidate_b=b["continuation"],meta={"context_limit":1024}),ensure_ascii=False)+"\n")
            key.write(json.dumps(dict(status=STATUS,pair_id=pair_id,a_model="base" if assignments[i] else "pilot",b_model="pilot" if assignments[i] else "base",base_stats=metadata(base),pilot_stats=metadata(pilot_result),gold_reply_length_bucket=row["length_bucket"],seed=seeds[i]))+"\n")
    def aggregate(rs):
        n=len(rs); eos=sum(r["stop"]=="EOS" for r in rs); cap=sum(r["stop"]=="token_limit" for r in rs)
        return dict(mean_generated_tokens=statistics.mean(r["tokens"] for r in rs),median_generated_tokens=statistics.median(r["tokens"] for r in rs),eos_stop_count=eos,eos_stop_rate=eos/n,cap_hit_count=cap,cap_hit_rate=cap/n,empty_reply_count=sum(not r["continuation"].strip() for r in rs))
    stats=dict(status=STATUS,num_pairs=len(selected),length_bucket_counts=counts,decoding=dict(seed=42,temperature=.7,top_p=.9,max_new_tokens=128,context=1024,batch_size=4,autocast_dtype="torch.bfloat16" if bf16 else None),base=aggregate(results["base"]),pilot=aggregate(results["pilot"]),base_checkpoint_sha256=sha(BASE),pilot_checkpoint_sha256=sha(pilot))
    japanese = re.compile(r"[぀-ヿ一-鿿]")
    contamination = re.compile(r"[぀-ヿ一-鿿‎]|含まれていません")
    stats["prompt_contamination_count"] = sum(bool(contamination.search(r["prompt_1024"])) for r in selected)
    stats["candidate_a_japanese_count"] = sum(bool(japanese.search((results["base"][i] if assignments[i] else results["pilot"][i])["continuation"])) for i in range(len(selected)))
    stats["candidate_b_japanese_count"] = sum(bool(japanese.search((results["pilot"][i] if assignments[i] else results["base"][i])["continuation"])) for i in range(len(selected)))
    write_json(out/"generation_stats.json",stats)
    print(json.dumps(stats,indent=2),flush=True)

if __name__=="__main__":
    main()
