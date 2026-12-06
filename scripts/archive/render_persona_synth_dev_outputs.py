"""Render a private side-by-side review of synthetic dev generations."""
import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "private/luna/persona-synth-v1"

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
def esc(x): return html.escape(str(x), quote=True)
def main():
    gens=read_jsonl(DATA/"synth_dev_generations.jsonl")
    judges=read_jsonl(DATA/"synth_dev_judge_results.jsonl")
    byid={str(x.get('example_id',x.get('id'))):x for x in judges}
    names=[("frozen_base","Frozen Base"),("whatsapp_v2","WhatsApp v2"),("pilot_synth_only","Synth-only"),("pilot_mixed_v1","Mixed v1")]
    cards=[]
    for i,g in enumerate(gens):
        key=str(g.get('example_id',g.get('id',i))); j=byid.get(key,{})
        bubbles=[]
        for role in ('context','contact','writer'):
            vals=g.get(role+'_bubbles',[])
            for v in vals: bubbles.append(f'<div class="bubble {"writer" if role=="writer" else "contact"}"><b>{esc(role.upper())}</b> {esc(v)}</div>')
        facts=g.get('facts'); intent=g.get('intent')
        if facts: bubbles.append(f'<p>&lt;FACTS&gt; {esc(json.dumps(facts,ensure_ascii=False))}</p>')
        if intent: bubbles.append(f'<p>&lt;INTENT&gt; {esc(intent)}</p>')
        bubbles.append(f'<p><b>Reference reply:</b> {esc(" / ".join(g.get("reference_reply_bubbles",g.get("reference_reply",[])) if isinstance(g.get("reference_reply_bubbles",g.get("reference_reply",[])),list) else [g.get("reference_reply","")]))}</p>')
        panes=[]
        for k,label in names:
            val=g.get(k,{})
            reply=val.get('reply_bubbles',val.get('text',val.get('reply',''))) if isinstance(val,dict) else val
            score=j.get('scores_by_model',j.get('scores',{})).get(k,{})
            scoretext=' · '.join(f'{esc(a)} {esc(b)}/2' for a,b in score.items()) if isinstance(score,dict) else esc(score)
            total=score.get('total_out_of_12','?') if isinstance(score,dict) else '?'
            win=j.get('winner')==k
            panes.append(f'<section class="model"><h3>{label}{" 🏆 Winner" if win else ""}</h3><div>{"".join(f"<div class=\"bubble writer\">{esc(x)}</div>" for x in (reply if isinstance(reply,list) else [reply]))}</div><p>{scoretext}</p><b>Total {esc(total)}/12</b></section>')
        cards.append(f'<article><h2>Example {i+1}</h2><div class="prompt">{"".join(bubbles)}</div><div class="grid">{"".join(panes)}</div></article>')
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Private dev output review</title><style>body{max-width:1200px;margin:30px auto;padding:0 18px;background:#fffdf9;color:#222;font:15px/1.5 system-ui}h1,h2,h3{font-family:Georgia;color:#990f3d}article{margin:20px 0;padding:18px;background:white;border:1px solid #e6dfd8;border-top:4px solid #990f3d;border-radius:10px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}.model{padding:12px;border:1px solid #e6dfd8;border-radius:8px}.bubble{margin:7px 0;padding:9px 12px;border-radius:12px;background:#f1f2f4;white-space:pre-wrap;overflow-wrap:anywhere}.writer{background:#f8e8ee}.prompt{border-bottom:1px solid #e6dfd8;margin-bottom:12px;padding-bottom:10px}@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}}@media(max-width:500px){.grid{grid-template-columns:1fr}}</style></head><body><h1>Persona synth · 18 dev outputs</h1>'+''.join(cards)+'</body></html>'
    out=DATA/'dev_outputs_review.html';out.write_text(page,encoding='utf-8');out.chmod(0o600)
    print(f"cards={len(cards)} mode={oct(out.stat().st_mode & 0o777)} bytes={out.stat().st_size}")
if __name__=='__main__': main()
