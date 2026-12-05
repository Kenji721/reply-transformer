"""Score a Step 9 checkpoint using frozen membership and trainer public windows."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from train_runpod_cuda import (ROOT, torch, F, BOS, EOS, ByteBPE, ModernDecoder,
                              ModernDecoderConfig, build_windows, evaluate_windows_torch,
                              load_fixed_local_split)
from smoke_step9_supervised import sha

OUT = ROOT / "private/reply-pilot/step9-v1"
STATUS = "provisional_diagnostic_pilot"
BASE = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"
BUCKETS = ("short_1_3", "medium_4_15", "long_16_plus")


def save(path, report):
    if not path.resolve().is_relative_to((ROOT / "private").resolve()):
        raise ValueError("Output must be private")
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)
    print(json.dumps(report, indent=2), flush=True)
    print(path.name, sha(path), flush=True)


def metrics(counts):
    out = {k: counts[k] for k in ("examples", "reply_tokens", "utf8_reply_bytes",
           "eos_count", "reply_text_nll_nats", "reply_eos_nll_nats")}
    text, eos = counts["reply_text_nll_nats"], counts["reply_eos_nll_nats"]
    denom = math.log(2) * counts["utf8_reply_bytes"]
    out.update(reply_text_bpb=text / denom if denom else None,
               reply_bpb_incl_eos=(text + eos) / denom if denom else None,
               mean_eos_nll_nats=eos / counts["examples"] if counts["examples"] else None,
               nats_per_reply_token=text / counts["reply_tokens"] if counts["reply_tokens"] else None)
    return out


def supervised_sequence(prompt_ids, reply_ids):
    inputs = [BOS] + prompt_ids + reply_ids
    labels = [-100] * len(prompt_ids) + reply_ids + [EOS]
    return inputs, labels


@torch.inference_mode()
def score_slice(model, tokenizer, device, path, limit, common, batch_size=8, bf16=False):
    total = Counter()
    buckets = {key: Counter() for key in BUCKETS}
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    rows.sort(key=lambda row: row[f"prompt_tokens_{limit}"] + row["reply_tokens"])
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        sequences, targets = [], []
        for row in batch:
            prompt = tokenizer.encode(row[f"prompt_{limit}"])
            reply = tokenizer.encode(row["reply"])
            inputs, labels = supervised_sequence(prompt, reply)
            assert len(inputs) <= limit and len(reply) == row["reply_tokens"]
            assert len(prompt) == row[f"prompt_tokens_{limit}"]
            assert len(row["reply"].encode()) == row["utf8_reply_bytes"]
            sequences.append(torch.tensor(inputs))
            targets.append(torch.tensor(labels))
        x = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=BOS).to(device)
        y = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-100).to(device)
        # Bound the number of shapes cached by MPS attention kernels.
        padded_length = min(limit, 1 << (x.size(1) - 1).bit_length())
        padding = (0, padded_length - x.size(1))
        x = F.pad(x, padding, value=BOS)
        y = F.pad(y, padding, value=-100)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(x)
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.flatten(),
                                 reduction="none", ignore_index=-100).reshape_as(y).cpu()
        for i, row in enumerate(batch):
            n = row[f"prompt_tokens_{limit}"]
            end = n + row["reply_tokens"]
            count = dict(examples=1, eos_count=1, reply_tokens=row["reply_tokens"],
                         utf8_reply_bytes=row["utf8_reply_bytes"],
                         reply_text_nll_nats=sum(losses[i, n:end].tolist()),
                         reply_eos_nll_nats=losses[i, end].item())
            total.update(count)
            buckets[row["length_bucket"]].update(count)
    result = metrics(total)
    if common:
        result["by_length_bucket"] = {key: metrics(value) for key, value in buckets.items()}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=OUT)
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT / "baseline_eval.json")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--merge-public", type=Path)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cfg = json.loads((ROOT / "configs/runpod_176m_4b.json").read_text())
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    arch = ModernDecoderConfig(**cfg["model"])
    assert arch.to_dict() == ckpt["model_config"]
    model = ModernDecoder(arch)
    model.load_state_dict(ckpt["model_state"])
    del ckpt
    model.to(device=device, dtype=torch.float32).eval()
    tokenizer_path = ROOT / cfg["tokenizer_path"]
    tokenizer = ByteBPE.load(tokenizer_path)
    report = dict(status=STATUS, device=str(device), dtype=str(next(model.parameters()).dtype),
                  checkpoint_sha256=sha(args.checkpoint), tokenizer_sha256=sha(tokenizer_path),
                  scope="public_only" if args.public_only else "public_and_reply", public={})
    report.update(batch_size=args.batch_size, autocast_dtype="torch.bfloat16" if args.bf16 else None)
    if args.merge_public:
        cached = json.loads(args.merge_public.read_text())
        for key in ("checkpoint_sha256", "tokenizer_sha256"):
            if cached[key] != report[key]:
                raise ValueError(f"Public cache mismatch: {key}")
        if set(cached["public"]) != {"web_256", "web_1024", "oasst_256", "oasst_1024"}:
            raise ValueError("Incomplete public cache")
        report.update(public=cached["public"], public_cache_sha256=sha(args.merge_public),
                      public_dtype=cached["dtype"], public_autocast_dtype=cached.get("autocast_dtype"))
    else:
        _, web = load_fixed_local_split(ROOT / cfg["local_web_corpus"])
        oasst = [json.loads(line) for line in (ROOT / cfg["oasst1_dev_corpus"]).read_text().splitlines() if line.strip()]
        for name, docs in (("web", web), ("oasst", oasst)):
            for limit in (256, 1024):
                windows, counts, _ = build_windows(tokenizer, docs, limit)
                result = evaluate_windows_torch(model, windows, counts, args.batch_size, device, args.bf16)
                report["public"][f"{name}_{limit}"] = counts | result
                print(name, limit, result["dev_bits_per_utf8_byte"], flush=True)
    if not args.public_only:
        prep = json.loads((args.data_dir / "preprocess_report.json").read_text())
        assert prep["holdout_groups_seen"] == 0 and prep["tokenizer_sha256"] == report["tokenizer_sha256"]
        report["preprocess_report_sha256"] = sha(args.data_dir / "preprocess_report.json")
        report["reply"] = {}
        for name, limits in (("dev_common_256_1024", [256, 1024]), ("dev_1024_only", [1024])):
            path = args.data_dir / (name + ".jsonl")
            assert sha(path) == prep["output_sha256"][path.name]
            for limit in limits:
                report["reply"][f"{name}_at_{limit}"] = score_slice(model, tokenizer, device, path, limit, len(limits) == 2, args.batch_size, args.bf16)
    save(args.output, report)


if __name__ == "__main__":
    main()
