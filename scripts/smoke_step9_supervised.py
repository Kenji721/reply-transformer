#!/usr/bin/env python3
"""One-update local supervised smoke test; output is private and experimental.

The input is JSONL with context, intent, reply strings. This script does not
construct a train/test split or perform evaluation and never edits base weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reply_transformer.modern_decoder import ModernDecoder, ModernDecoderConfig
from reply_transformer.tokenization import BOS, EOS, ByteBPE

BASE = ROOT / "outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt"
CONFIG = ROOT / "configs/runpod_176m_4b.json"
TOKENIZER = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
PRIVATE = (ROOT / "private").resolve()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_examples(path: Path, tokenizer: ByteBPE, max_context: int) -> list[dict]:
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank JSONL row {number}")
        row = json.loads(line)
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) for key in ("context", "intent", "reply")
        ):
            raise ValueError(f"Row {number} needs string context, intent and reply")
        if not row["context"].strip() or not row["reply"].strip():
            raise ValueError(f"Row {number} has empty context or reply")
        prompt = (
            "<CONTEXT>\n"
            + row["context"]
            + "\n<INTENT>\n"
            + row["intent"]
            + "\n<REPLY>\n"
        )
        prompt_ids = tokenizer.encode(prompt)
        reply_ids = tokenizer.encode(row["reply"])
        if (
            tokenizer.decode(prompt_ids) != prompt
            or tokenizer.decode(reply_ids) != row["reply"]
        ):
            raise ValueError(f"Tokenizer did not round-trip row {number}")
        sequence = [BOS] + prompt_ids + reply_ids + [EOS]
        if len(sequence) - 1 > max_context:
            raise ValueError(
                f"Row {number} exceeds context ({len(sequence)-1} > {max_context}); complete target retained, no truncation"
            )
        inputs = sequence[:-1]
        labels = [-100] * len(prompt_ids) + reply_ids + [EOS]
        if (
            len(inputs) != len(labels)
            or labels[-1] != EOS
            or any(x != -100 for x in labels[: len(prompt_ids)])
        ):
            raise RuntimeError("Invalid target mask")
        if [x for x in labels if x != -100] != reply_ids + [EOS]:
            raise RuntimeError("Reply target alignment mismatch")
        examples.append(
            {
                "inputs": inputs,
                "labels": labels,
                "prompt_tokens": len(prompt_ids),
                "reply_tokens": len(reply_ids),
            }
        )
    if not examples:
        raise ValueError("No examples")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE:
        raise ValueError("Output directory must be inside private/")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be new or empty")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    if sha(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Tokenizer fingerprint mismatch")
    model_cfg = ModernDecoderConfig.from_dict(json.loads(CONFIG.read_text())["model"])
    tok = ByteBPE.load(TOKENIZER)
    data = load_examples(args.input, tok, model_cfg.context)
    ckpt_hash = sha(BASE)
    blob = torch.load(BASE, map_location="cpu", weights_only=True)
    if blob["model_config"] != model_cfg.to_dict():
        raise ValueError("Checkpoint model configuration does not match pinned config")
    model = ModernDecoder(model_cfg)
    model.load_state_dict(blob["model_state"], strict=True)
    del blob
    device = torch.device(args.device)
    model.to(device).train()
    model.gradient_checkpointing = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)
    # Snapshot one probe tensor to demonstrate a real update, without materializing
    # a second model on the accelerator.
    probe = next(model.parameters())
    before = probe.detach().cpu().clone()
    total_supervised = sum(row["reply_tokens"] + 1 for row in data)
    total_nll = 0.0
    for row in data:
        x = torch.tensor([row["inputs"]], dtype=torch.long, device=device)
        y = torch.tensor([row["labels"]], dtype=torch.long, device=device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, model_cfg.vocab_size).float(),
            y.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        if not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite loss")
        total_nll += loss.item()
        (loss / total_supervised).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not math.isfinite(grad_norm.item()) or grad_norm.item() <= 0:
        raise RuntimeError("Invalid gradient")
    optimizer.step()
    change = (probe.detach().cpu() - before).abs().max().item()
    if not math.isfinite(change) or change <= 0:
        raise RuntimeError("No parameter update observed")
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    out.chmod(0o700)
    path = out / "model.pt"
    torch.save(
        {
            "model_config": model_cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        path,
    )
    path.chmod(0o600)
    saved_probe = probe.detach().cpu().clone()
    del optimizer, model, probe
    if device.type == "mps":
        torch.mps.empty_cache()
    reloaded = torch.load(path, map_location="cpu", weights_only=True)
    first = next(iter(reloaded["model_state"].values()))
    if not torch.equal(first, saved_probe):
        raise RuntimeError("Reloaded weights mismatch")
    base_hash_after = sha(BASE)
    if base_hash_after != ckpt_hash:
        raise RuntimeError("Base checkpoint changed during smoke")
    report = {
        "kind": "one_update_local_supervised_smoke",
        "device": args.device,
        "input_sha256": sha(args.input),
        "base_checkpoint_sha256": ckpt_hash,
        "base_checkpoint_sha256_after": base_hash_after,
        "tokenizer_sha256": TOKENIZER_SHA,
        "output_checkpoint_sha256": sha(path),
        "examples": len(data),
        "prompt_tokens_masked": sum(x["prompt_tokens"] for x in data),
        "reply_tokens_supervised": sum(x["reply_tokens"] for x in data),
        "eos_tokens_supervised": len(data),
        "optimizer_updates": 1,
        "token_weighted_loss": total_nll / total_supervised,
        "gradient_norm_before_clipping": grad_norm.item(),
        "probe_max_abs_weight_change": change,
        "saved_probe_exact_after_reload": True,
        "optimizer_state_saved": False,
        "resumable_training_checkpoint": False,
        "note": "Smoke test only; no held-out evaluation, pilot advancement, or production model promotion.",
    }
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    report_path.chmod(0o600)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
