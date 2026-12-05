"""Validate frozen synthetic specs, then independently reviewed rows and exports."""
import argparse
import json
import os
import random
import re
import unicodedata
from collections import Counter
from statistics import mean
from build_persona_synth_v1_blueprint import OUT, ROOT, catalog, rows, read, digest, write, jsonl

STATUS = "synthetic_persona_v1"
SCORES = ("grounding","naturalness","context_fit","intent_fit","bubble_quality")
BAD = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]|\[REDACTED_[^\]]*\]|<(?:CONTACT|WRITER|FACTS|INTENT|REPLY|CONTEXT)>", re.I)
SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def index(items):
    result = {r["scenario_id"]:r for r in items}
    require(len(result)==len(items), "duplicate scenario IDs")
    return result

def specs():
    facts = read(OUT/"facts_catalog.json")
    require(facts==catalog(), "catalog differs from verified sources")
    manifest = rows(OUT/"manifest.jsonl")
    require(len(index(manifest))==200 and len({s["situation_seed"] for s in manifest})==200,"scenario count/uniqueness")
    require(Counter(s["split"] for s in manifest)=={"train":160,"development":20,"test":20},"split counts")
    for i in range(5):
        batch = f"batch_{i+1:02d}"
        subset = rows(OUT/"specs"/(batch+".jsonl"))
        require(len(subset)==40 and subset==manifest[i*40:(i+1)*40] and all(s["batch"]==batch for s in subset),"batch membership")
        require(all((s["split"]=="train")==(i<4) for s in subset),"batch split")
    for key, expected in [("category",{"fact_grounded":90,"everyday_banter":80,"uncertainty_noncommittal":30}),("relationship",{"close_friend":70,"partner":40,"family":30,"coworker_school":40,"acquaintance_service":20}),("include_intent",{True:140,False:60})]:
        require(Counter(s[key] for s in manifest)==expected,"distribution")
    for s in manifest:
        ids=s["allowed_fact_ids"]
        require(len(ids)==len(set(ids)) and set(ids)<={f["id"] for f in facts},"fact membership")
        require(1<=len(ids)<=3 if s["category"]=="fact_grounded" else not ids,"fact count")
        require(2<=s["target_turns_before_reply"]<=6 and 1<=s["incoming_bubbles_target"]<=4 and 1<=s["outgoing_bubbles_target"]<=5,"turn targets")
    for p in [OUT,*OUT.rglob("*")]:
        require(not p.is_symlink() and p.stat().st_mode & 0o777 == (0o700 if p.is_dir() else 0o600),"private permissions")
    return manifest, {f["id"]:f["statement"] for f in facts}

def prompt(turns,intent,facts_block=""):
    return "<CONTEXT>\n"+"".join(f"<{role}>\n{text}\n" for role,text in turns)+(f"<FACTS>\n{facts_block}\n" if facts_block else "")+"\n<INTENT>\n"+intent+"\n<REPLY>\n"

def variant(tokenizer,turns,intent,reply_ids,limit,facts_block=""):
    from preprocess_step9_pilot import encode
    for start in range(len(turns)):
        text=prompt(turns[start:],intent,facts_block)
        n=len(encode(tokenizer,text))
        if n+len(reply_ids)+1<=limit:
            return text,n,start
    return None,None,None

def batch_index(folder,manifest):
    result=[]
    for i in range(1,6):
        batch=f"batch_{i:02d}"
        items=rows(OUT/folder/(batch+".jsonl"))
        require(set(index(items))=={s["scenario_id"] for s in manifest if s["batch"]==batch},"batch IDs mismatch")
        result.extend(items)
    return index(result)

def check_text(s, facts):
    require(isinstance(s,str) and bool(s.strip()) and s==s.strip() and not BAD.search(s) and not any(unicodedata.category(c)=="Cf" or c in "\n\r" for c in s) and not any(f.casefold() in s.casefold() for f in facts),"invalid message text")

def bubbles(items,maximum,facts):
    require(isinstance(items,list) and 1<=len(items)<=maximum,"bubble count")
    for t in items: check_text(t,facts)

def export(manifest,facts):
    from preprocess_step9_pilot import TOKENIZER, ByteBPE, encode, BUCKETS, prompt as original_prompt
    require(digest(TOKENIZER)==SHA,"tokenizer hash")
    require(prompt([("CONTACT","Hola")],"")==original_prompt([("CONTACT","Hola")],""),"prompt compatibility")
    tok=ByteBPE.load(TOKENIZER)
    raw,review=(batch_index(d,manifest) for d in ("raw","reviewed"))
    datasets={n:[] for n in ("train_1024","dev_common_256_1024","dev_1024_only","test_1024")}
    verdicts=Counter(); scores={k:[] for k in SCORES}; hist={k:Counter() for k in ("incoming","outgoing","turns")}
    seen={}
    for s in manifest:
        sid=s["scenario_id"]; r=raw[sid]; v=review[sid]; verdict=v["verdict"]
        require(verdict in ("approve","revise","reject"),"invalid verdict")
        require(set(v["scores"])==set(SCORES) and all(type(x)==int and 0<=x<=2 for x in v["scores"].values()),"invalid rubric")
        verdicts[verdict]+=1
        for k in SCORES: scores[k].append(v["scores"][k])
        if verdict=="reject": continue
        allowed=set(s["allowed_fact_ids"])
        for item in (r,v):
            ids=item["cited_fact_ids"]
            require(isinstance(ids,list) and set(ids)<=allowed,"unauthorized citations")
        turns=r["turns"]
        require(len(turns)==s["target_turns_before_reply"] and turns[-1]["role"]=="CONTACT","turn count/end")
        pairs=[]
        for t in turns:
            role=t["role"]
            require(role in ("CONTACT","WRITER") and (not pairs or pairs[-1][0]!=role),"turn order")
            bubbles(t["bubbles"],4 if role=="CONTACT" else 5,facts)
            pairs.append((role,"\n".join(t["bubbles"])))
        require(len(turns[-1]["bubbles"])==s["incoming_bubbles_target"],"incoming target")
        reply_bubbles=r["reply_bubbles"] if verdict=="approve" else v["revised_reply_bubbles"]
        bubbles(reply_bubbles,5,facts)
        require(len(reply_bubbles)==s["outgoing_bubbles_target"],"outgoing target")
        intent=r["writer_intent"]
        require(isinstance(intent,str) and bool(intent.strip())==s["include_intent"],"intent target")
        if intent: check_text(intent,facts)
        reply="\n".join(reply_bubbles); ids=encode(tok,reply)
        facts_block="\n".join(facts[f] for f in s["allowed_fact_ids"])
        words=len(reply.split()); split=s["split"]
        row=dict(group_id=sid,example_id=sid,source_split=split,status=STATUS,reply=reply,reply_tokens=len(ids),intent=intent,utf8_reply_bytes=len(reply.encode()),reply_word_count=words,length_bucket=BUCKETS[0 if words<=3 else 1 if words<=15 else 2])
        def unique(kind,value):
            key=(kind,unicodedata.normalize("NFC",value).strip())
            require(seen.setdefault(key,split)==split,"cross-split duplicate")
        unique("reply",reply); unique("prompt",prompt(pairs,intent,facts_block))
        for role,t in pairs: encode(tok,t)
        for limit in (256,1024):
            p,n,start=variant(tok,pairs,intent,ids,limit,facts_block)
            row[f"prompt_{limit}"]=p; row[f"prompt_tokens_{limit}"]=n
            if p: unique("prompt",p)
            if limit==1024:
                require(p is not None,"kept row exceeds 1024")
                row["context_turns_1024"]=[dict(role=a,text=b) for a,b in pairs[start:]]
        name="train_1024" if split=="train" else "test_1024" if split=="test" else "dev_common_256_1024" if row["prompt_256"] else "dev_1024_only"
        datasets[name].append(row)
        hist["incoming"][len(turns[-1]["bubbles"])]+=1; hist["outgoing"][len(reply_bubbles)]+=1; hist["turns"][len(turns)]+=1
    report=dict(status=STATUS,tokenizer_sha256=SHA,manifest_sha256=digest(OUT/"manifest.jsonl"),output_sha256={},holdout_groups_seen=0,holdout_example_id_overlap=0,terra_verdict_counts=dict(verdicts),mean_terra_scores={k:mean(v) for k,v in scores.items()},bubble_count_histograms=hist)
    for name,data in datasets.items():
        path=OUT/"exports"/(name+".jsonl")
        jsonl(path,data)
        report["output_sha256"][path.name]=digest(path)
        report[name]=dict(examples=len(data),reply_tokens=sum(r["reply_tokens"] for r in data),utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in data))
    write(OUT/"exports/preprocess_report.json",json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

def mixed(multiplier):
    dest=OUT/"exports"
    report=read(dest/"preprocess_report.json")
    real=ROOT/"private/reply-pilot/step9-v2"
    real_report=read(real/"preprocess_report.json")
    for base,rep in ((real,real_report),(dest,report)):
        require(rep["tokenizer_sha256"]==SHA and digest(base/"train_1024.jsonl")==rep["output_sha256"]["train_1024.jsonl"],"train source hash")
    a,b=rows(real/"train_1024.jsonl"),rows(dest/"train_1024.jsonl")
    require(all(r["source_split"]=="train" for r in a+b),"nontrain row")
    data=a+b*multiplier
    random.Random(42).shuffle(data)
    path=dest/"mixed_train_1024.jsonl"; jsonl(path,data)
    report["output_sha256"][path.name]=digest(path)
    report["mixed_train_1024"]=dict(examples=len(data),real_examples=len(a),synthetic_examples=len(b),synthetic_multiplier=multiplier)
    write(dest/"preprocess_report.json",json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["mixed_train_1024"]),path,digest(path))

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check-specs-only",action="store_true")
    mode.add_argument("--make-mixed",action="store_true")
    parser.add_argument("--synthetic-multiplier",type=int,default=3)
    args=parser.parse_args()
    manifest,facts=specs()
    print(json.dumps(dict(scenarios=len(manifest),facts=len(facts),splits=Counter(s["split"] for s in manifest),manifest_sha256=digest(OUT/"manifest.jsonl"))))
    if args.check_specs_only: return
    if args.make_mixed:
        require(args.synthetic_multiplier>=1,"positive multiplier required")
        mixed(args.synthetic_multiplier)
    elif not (OUT/"reviewed").exists():
        return
    else: export(manifest,facts)

if __name__=="__main__":
    main()
