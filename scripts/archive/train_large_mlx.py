"""Train a local Spanish causal LM. Requires an available Hugging Face tokenizers runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import unicodedata

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reply_transformer.mlx_training import forward
from reply_transformer.models import Decoder


def split_docs(docs, cfg):
    rng = random.Random(cfg["seed"])
    rng.shuffle(docs)
    selected = []
    seen = set()
    for doc in docs:
        key = " ".join(unicodedata.normalize("NFC", doc["text"]).casefold().split())
        if key and key not in seen:
            selected.append(doc)
            seen.add(key)
        if len(selected) == cfg["max_documents"]:
            break
    n = int(len(selected) * cfg["train_group_fraction"])
    return selected[:n], selected[n:]


def fit_tokenizer(docs, size):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=size, min_frequency=2, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>"])
    tokenizer.train_from_iterator((doc["text"] for doc in docs), trainer=trainer)
    return tokenizer


def window_array(tokenizer, docs, context):
    rows = []
    eos = tokenizer.token_to_id("<|endoftext|>")
    for encoded in tokenizer.encode_batch([d["text"] for d in docs]):
        ids = encoded.ids + [eos]
        for i in range(0, len(ids)-1, context):
            row = ids[i:i+context+1]
            rows.append(row + [-1] * (context+1-len(row)))
    return np.asarray(rows, dtype=np.int32)


def bigram_loss(train, dev, size):
    counts = np.ones((size, size), dtype=np.int32)
    for start in range(0, len(train), 512):
        batch = train[start:start+512]
        x, y = batch[:, :-1], batch[:, 1:]
        valid = y >= 0
        np.add.at(counts, (x[valid], y[valid]), 1)
    x, y = dev[:, :-1], dev[:, 1:]
    valid = y >= 0
    totals = counts.sum(axis=1)
    return float(-np.log(counts[x[valid], y[valid]] / totals[x[valid]]).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mlx_large_subword.json")
    cfg = json.loads(parser.parse_args().config.read_text())
    if cfg["tokenizer"] != "byte_level_bpe":
        parser.error("This experiment uses the byte-level BPE training path")
    corpus = ROOT / cfg["corpus"]
    blob = corpus.read_bytes()
    train_docs, dev_docs = split_docs([json.loads(s) for s in blob.splitlines()], cfg)
    tokenizer = fit_tokenizer(train_docs, cfg["vocab_size"])
    vocab = tokenizer.get_vocab_size()
    train = window_array(tokenizer, train_docs, cfg["context"])
    all_dev = window_array(tokenizer, dev_docs, cfg["context"])
    rng = np.random.default_rng(cfg["seed"])
    dev = all_dev[rng.choice(len(all_dev), min(len(all_dev), cfg["development_windows"]), replace=False)]
    baseline = bigram_loss(train, dev, vocab)
    torch.manual_seed(cfg["seed"])
    mx.random.seed(cfg["seed"])
    mx.set_default_device(mx.gpu)
    net = Decoder(vocab, cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
    weights = {name: mx.array(value.numpy()) for name, value in net.state_dict().items()}
    optimizer = optim.AdamW(cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    optimizer.init(weights)
    report_root = ROOT / "outputs/reports"
    report_root.mkdir(parents=True, exist_ok=True)
    report_dir = Path(tempfile.mkdtemp(prefix="spanish-bpe-", dir=report_root))
    model_dir = ROOT / "outputs/models" / report_dir.name
    model_dir.mkdir(parents=True)
    tokenizer.save(str(model_dir / "tokenizer.json"))
    report = dict(config=cfg, corpus_sha256=hashlib.sha256(blob).hexdigest(),
                  train_ids=[d["id"] for d in train_docs], development_ids=[d["id"] for d in dev_docs],
                  parameters=sum(p.numel() for p in net.parameters()), actual_vocab=vocab,
                  device=mx.device_info()["device_name"], tokenizer_version=tokenizers.__version__,
                  train_windows=len(train), dev_windows=len(dev),
                  unique_training_positions=int((train[:,1:]>=0).sum()),
                  dev_positions=int((dev[:,1:]>=0).sum()), bigram_loss=baseline, curve=[])
    print("Artifacts", report_dir, "parameters", report["parameters"], "docs", len(train_docs), len(dev_docs), flush=True)

    def logits(params, ids):
        low = {name: value.astype(mx.bfloat16) for name, value in params.items()}
        return forward(low, ids, cfg["layers"], cfg["heads"]).astype(mx.float32)

    def objective(params, batch):
        targets = batch[:,1:]
        valid = targets >= 0
        scores = logits(params, mx.maximum(batch[:,:-1], 0))
        ce = nn.losses.cross_entropy(scores, mx.maximum(targets, 0))
        return (ce * valid).sum() / valid.sum()

    grad_fn = mx.value_and_grad(objective)

    @mx.compile
    def update(params, opt_state, batch):
        optimizer.state = opt_state
        loss, grads = grad_fn(params, batch)
        params = optimizer.apply_gradients(grads, params)
        return params, optimizer.state, loss

    eval_batch = mx.compile(objective)
    state = optimizer.state
    targets = step = 0
    train_seconds = 0.
    started = time.perf_counter()

    def record():
        total = 0.
        for i in range(0, len(dev), cfg["batch_size"]):
            batch = dev[i:i+cfg["batch_size"]]
            total += float(eval_batch(weights, mx.array(batch))) * (batch[:,1:] >= 0).sum()
        loss = total/report["dev_positions"]
        samples = {}
        for prompt in cfg["prompts"]:
            ids = tokenizer.encode(prompt).ids
            generated = []
            for _ in range(cfg["sample_tokens"]):
                scores = logits(weights, mx.array([ids[-cfg["context"]:]]))[0,-1]
                token = int(mx.argmax(scores))
                if token == tokenizer.token_to_id("<|endoftext|>"):
                    break
                ids.append(token)
                generated.append(token)
            samples[prompt] = tokenizer.decode(generated)
        entry = dict(step=step, targets=targets, dev_loss=loss, greedy=samples)
        report["curve"].append(entry)
        report.update(train_seconds=train_seconds, elapsed_seconds=time.perf_counter()-started)
        (report_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(entry, "train seconds", round(train_seconds,2), flush=True)

    record()
    while targets < cfg["training_targets"]:
        tick = time.perf_counter()
        batch = train[rng.integers(len(train), size=cfg["batch_size"])]
        weights, state, loss = update(weights, state, mx.array(batch))
        mx.eval(weights, state, loss)
        targets += int((batch[:,1:] >= 0).sum())
        step += 1
        train_seconds += time.perf_counter()-tick
        if step % cfg["eval_every_steps"] == 0 or targets >= cfg["training_targets"]:
            record()
    net.load_state_dict({name: torch.from_numpy(np.array(value)) for name, value in weights.items()})
    torch.save(net.state_dict(), model_dir / "final.pt")


if __name__ == "__main__":
    main()
