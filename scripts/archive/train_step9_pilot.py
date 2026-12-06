"""Private, provisional Step 9 local training."""
import argparse
import ast
import json
import math
import os
import random
import resource
import time
from pathlib import Path

from eval_step9_baseline import OUT, STATUS, score_slice, supervised_sequence
from smoke_step9_supervised import BASE, CONFIG, TOKENIZER, TOKENIZER_SHA, sha
from train_runpod_cuda import torch, F, ByteBPE, ModernDecoder, ModernDecoderConfig

BASE_SHA = "c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"
TRAIN = OUT / "train_1024.jsonl"
DEV = OUT / "dev_common_256_1024.jsonl"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    path.chmod(0o600)


def load_model(path):
    arch = ModernDecoderConfig(**json.loads(CONFIG.read_text())["model"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["model_config"] == arch.to_dict()
    model = ModernDecoder(arch)
    model.load_state_dict(blob["model_state"])
    return model.to("mps", dtype=torch.float32)


def rng():
    return dict(python=repr(random.getstate()), cpu=torch.get_rng_state().tolist(),
                mps=torch.mps.get_rng_state().tolist())


def restore(value):
    random.setstate(ast.literal_eval(value["python"]))
    torch.set_rng_state(torch.tensor(value["cpu"], dtype=torch.uint8))
    torch.mps.set_rng_state(torch.tensor(value["mps"], dtype=torch.uint8))
    assert rng() == value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=OUT)
    p.add_argument("--train-file", type=Path, default=Path("train_1024.jsonl"))
    p.add_argument("--dev-dir", type=Path, default=None)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--verify-resume", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-minutes", type=float, default=30)
    p.add_argument("--eval-every", type=int, default=50)
    a = p.parse_args()
    os.umask(0o077)
    data_dir = a.data_dir.resolve()
    if a.grad_accum < 1:
        p.error("--grad-accum must be positive")
    train = data_dir / a.train_file
    dev_dir = a.dev_dir.resolve() if a.dev_dir is not None else data_dir
    dev = dev_dir / "dev_common_256_1024.jsonl"
    dev_only = dev_dir / "dev_1024_only.jsonl"
    out = a.output_dir.resolve()
    assert out not in (data_dir, data_dir.parent) and (out.is_relative_to(data_dir) or out.is_relative_to(data_dir.parent))
    assert sha(BASE) == BASE_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    for directory, paths in ((data_dir, (train,)), (dev_dir, (dev, dev_only))):
        try:
            prep = json.loads((directory / "preprocess_report.json").read_text())
            for path in paths:
                expected = prep.get("output_sha256", {}).get(path.name)
                if not expected or not path.is_file() or sha(path) != expected:
                    p.error(f"Missing file or SHA-256 mismatch: {path}")
        except (OSError, ValueError) as exc:
            p.error(f"Cannot verify dataset manifest: {type(exc).__name__}")
    if not dev.stat().st_size:
        p.error("Common dev must contain examples for checkpoint selection")
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    random.seed(42)
    torch.manual_seed(42)
    torch.mps.manual_seed(42)
    tok = ByteBPE.load(TOKENIZER)
    data = []
    for line in train.open():
        row = json.loads(line)
        x, y = supervised_sequence(tok.encode(row["prompt_1024"]), tok.encode(row["reply"]))
        assert len(x) <= 1024 and sum(t != -100 for t in y) == row["reply_tokens"] + 1
        data.append((x, y, row["reply_tokens"]))
    if a.resume_from:
        assert a.resume_from.resolve().is_relative_to(data_dir) or a.resume_from.resolve().is_relative_to(data_dir.parent)
    model = load_model(a.resume_from / "model.pt" if a.resume_from else BASE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, betas=(.9,.95))
    total = math.ceil(len(data)/a.grad_accum)*a.epochs
    warm = max(1, math.ceil(total*.05))
    def schedule(i):
        if i < warm:
            return (i+1)/warm
        return .1+.9*(1+math.cos(math.pi*min(1,(i-warm)/max(1,total-warm-1))))/2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    order = list(range(len(data)))
    random.shuffle(order)
    s = dict(status=STATUS, update_step=0, epoch=0, sample_cursor=0, shuffled_indices=order,
             train_examples_seen=0, supervised_reply_tokens=0, supervised_eos_tokens=0,
             dev_eval_curve=[], best_update_step=None, best_bpb=None, bf16=True,
             grad_checkpointing=a.grad_checkpoint or not a.verify_resume, train_sha256=sha(train), epochs=a.epochs, grad_accum=a.grad_accum,
             peak_mps_allocated_mib=0, peak_rss_mib=0, wall_clock_seconds=0)
    if a.resume_from:
        assert a.resume_from.resolve().is_relative_to(data_dir) or a.resume_from.resolve().is_relative_to(data_dir.parent)
        s = json.loads((a.resume_from/"trainer_state.json").read_text())
        assert s["train_sha256"] == sha(train) and s["epochs"] == a.epochs
        if s.get("grad_accum", 16) != a.grad_accum:
            p.error("Resume gradient accumulation mismatch")
        s["grad_accum"] = a.grad_accum
        opt.load_state_dict(torch.load(a.resume_from/"optimizer.pt", map_location="cpu", weights_only=True))
        sched.load_state_dict(s["scheduler"])
        s["grad_checkpointing"] = s["grad_checkpointing"] or a.grad_checkpoint
        torch.mps.empty_cache()
        restore(s["rng"])
        assert sched.last_epoch == s["update_step"]
        assert all(int(v["step"]) == s["update_step"] for v in opt.state.values())
        assert s["train_examples_seen"] == s["supervised_eos_tokens"]
        assert s["supervised_reply_tokens"] == sum(data[i][2] for i in s["shuffled_indices"][:s["sample_cursor"]]) if s["epoch"] == 0 else True
        print("resume verified", s["update_step"], s["supervised_reply_tokens"], flush=True)
    resumed_rng = rng() if a.resume_from else None
    start = time.monotonic()
    previous_wall = s["wall_clock_seconds"]
    start_step = s["update_step"]
    target = start_step + (2 if a.resume_from else 4) if a.verify_resume else total
    def sample_memory():
        s["peak_mps_allocated_mib"] = max(s["peak_mps_allocated_mib"], torch.mps.current_allocated_memory()/2**20)
        s["peak_rss_mib"] = max(s["peak_rss_mib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    def checkpoint(name, optimizer):
        d = out/name
        d.mkdir(exist_ok=True, mode=0o700)
        s.update(rng=rng(), scheduler=sched.state_dict(), wall_clock_seconds=previous_wall+time.monotonic()-start)
        torch.save(dict(status=STATUS, model_config=model.cfg.to_dict(), model_state={k:v.detach().cpu() for k,v in model.state_dict().items()}), d/"model.pt")
        if optimizer:
            torch.save(opt.state_dict(), d/"optimizer.pt")
        write_json(d/"trainer_state.json", s)
    def evaluate():
        model.eval()
        with torch.inference_mode():
            m = score_slice(model,tok,torch.device("mps"),dev,1024,True,8,s["bf16"])
        entry = dict(update_step=s["update_step"], reply_text_bpb=m["reply_text_bpb"], mean_eos_nll_nats=m["mean_eos_nll_nats"])
        s["dev_eval_curve"].append(entry)
        print("dev", json.dumps(entry), flush=True)
        if s["best_bpb"] is None or entry["reply_text_bpb"] < s["best_bpb"]:
            s.update(best_bpb=entry["reply_text_bpb"], best_update_step=s["update_step"])
            checkpoint("best", False)
        checkpoint("latest", True)
    cap = True
    while s["update_step"] < target and s["epoch"] < a.epochs:
        if not a.verify_resume and cap and s["update_step"] > start_step and time.monotonic()-start >= a.max_minutes*60:
            break
        window = s["shuffled_indices"][s["sample_cursor"]:s["sample_cursor"]+a.grad_accum]
        tokens = sum(data[i][2]+1 for i in window)
        model.train()
        while True:
            opt.zero_grad(set_to_none=True)
            model.gradient_checkpointing = s["grad_checkpointing"]
            try:
                nll=0.
                for i in window:
                    x,y,_ = data[i]
                    # Reuse a small set of MPS kernel shapes; padding is masked.
                    padded=min(1024,max(64,1 << (len(x)-1).bit_length()))
                    x=torch.tensor([x+[0]*(padded-len(x))],device="mps")
                    y=torch.tensor(y+[-100]*(padded-len(y)),device="mps")
                    with torch.autocast("mps",dtype=torch.bfloat16,enabled=s["bf16"]):
                        logits=model(x)
                    loss=F.cross_entropy(logits.reshape(-1,model.cfg.vocab_size).float(),y,ignore_index=-100,reduction="sum")
                    val=loss.item()
                    if not math.isfinite(val): raise FloatingPointError("nonfinite loss")
                    nll+=val
                    sample_memory()
                    (loss/tokens).backward()
                    sample_memory()
                    del logits,loss,x,y
                    if s["grad_checkpointing"]:
                        torch.mps.empty_cache()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.).item()
                if not math.isfinite(norm): raise FloatingPointError("nonfinite gradient")
                break
            except (RuntimeError,FloatingPointError) as exc:
                if "out of memory" in str(exc).lower() and not s["grad_checkpointing"]:
                    s["grad_checkpointing"]=True
                    print("retry with activation checkpointing",flush=True)
                elif "out of memory" in str(exc).lower():
                    print("MPS allocation failure; stopping at last completed update", flush=True)
                    raise
                elif s["bf16"]:
                    s["bf16"]=False
                    print("retry with FP32:",type(exc).__name__, str(exc),flush=True)
                else: raise
                opt.zero_grad(set_to_none=True)
                torch.mps.empty_cache()
        opt.step()
        sched.step()
        sample_memory()
        opt.zero_grad(set_to_none=True)
        s["update_step"]+=1
        s["sample_cursor"]+=len(window)
        s["train_examples_seen"]+=len(window)
        s["supervised_reply_tokens"]+=tokens-len(window)
        s["supervised_eos_tokens"]+=len(window)
        if s["sample_cursor"] == len(data):
            s["epoch"]+=1
            s["sample_cursor"]=0
            random.shuffle(s["shuffled_indices"])
        print("update",s["update_step"],"tokens",tokens,"loss",nll/tokens,"grad",norm,"bf16",s["bf16"],"peak_mps_mib",s["peak_mps_allocated_mib"],"seconds",round(time.monotonic()-start,1),flush=True)
        if s["update_step"] == 5 and not a.verify_resume:
            projected=(time.monotonic()-start)/5*total/60
            cap=projected>35
            print("projected epoch minutes",projected,"cap",cap,flush=True)
        if not a.verify_resume and s["update_step"]%a.eval_every==0:
            evaluate()
        elif not a.verify_resume and s["update_step"]%5==0:
            checkpoint("latest", True)
    if a.verify_resume:
        assert s["update_step"] == target
        if a.resume_from:
            assert s["update_step"] == 6 and s["sample_cursor"] == 6*a.grad_accum
            assert s["supervised_reply_tokens"] == sum(data[i][2] for i in s["shuffled_indices"][:6*a.grad_accum])
            assert rng() == resumed_rng
            print("exact restored RNG, step, cursor and supervised tokens verified", flush=True)
        checkpoint("latest",True)
    elif not s["dev_eval_curve"] or s["dev_eval_curve"][-1]["update_step"] != s["update_step"]:
        evaluate()
    after=sha(BASE)
    assert after==BASE_SHA
    report={k:s[k] for k in ("train_examples_seen","supervised_reply_tokens","supervised_eos_tokens","peak_mps_allocated_mib","peak_rss_mib","dev_eval_curve","best_update_step","grad_checkpointing")}
    report.update(status=STATUS,base_checkpoint_sha256_before=BASE_SHA,base_checkpoint_sha256_after=after,
                  dtype="torch.float32",autocast_dtype="torch.bfloat16" if s["bf16"] else None,
                  updates=s["update_step"],epochs_completed=s["epoch"],wall_clock_seconds=previous_wall+time.monotonic()-start)
    write_json(out/"train_report.json",report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
