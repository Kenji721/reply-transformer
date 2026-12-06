"""One-pass matched-raw-text comparison: byte BPE versus whole words plus bytes."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

from train_large_mlx import (
    ROOT, Decoder, forward, mx, nn, np, optim, torch, tokenizers, split_docs,
    Tokenizer, models, pre_tokenizers, decoders, trainers,
)

from reply_transformer.tokenization import BOS, EOS, Hybrid


class BPE:
    def __init__(self, docs, size):
        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=size-2, min_frequency=2, show_progress=False,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        self.tokenizer.train_from_iterator((doc["text"] for doc in docs), trainer=trainer)
        assert self.tokenizer.get_vocab_size() == size-2

    @classmethod
    def load(cls, path):
        spec = json.loads(path.with_name('adapter.json').read_text())
        assert (spec['bos_id'], spec['eos_id'], spec['native_id_offset']) == (BOS, EOS, 2)
        self = cls.__new__(cls)
        self.tokenizer = Tokenizer.from_file(str(path))
        return self

    def encode(self, text):
        return [i+2 for i in self.tokenizer.encode(text).ids]

    def decode(self, ids):
        return self.tokenizer.decode([i-2 for i in ids if i >= 2])

    def save(self, path):
        self.tokenizer.save(str(path))
        path.with_name('adapter.json').write_text(json.dumps(dict(
            bos_id=BOS, eos_id=EOS, pad_id=-1, native_id_offset=2,
            native_vocab_size=self.tokenizer.get_vocab_size(), tokenizer='tokenizer.json'), indent=2))


def windows(tokenizer, docs, context):
    rows, counts, per_doc = [], Counter(), []
    for doc in docs:
        text = doc["text"]
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, f"Round-trip failed: {doc['id']}"
        counts.update(documents=1, bytes=len(text.encode("utf-8")), text_tokens=len(ids), eos=1)
        per_doc.append(dict(id=doc['id'], bytes=len(text.encode('utf-8')), text_tokens=len(ids), first_window=len(rows)))
        ids = [BOS] + ids + [EOS]
        # Adjacent windows overlap by one *input* token; every text/EOS target
        # occurs exactly once. Subsequent windows reset absolute positions.
        for i in range(0, len(ids)-1, context):
            row = ids[i:i+context+1]
            rows.append(row + [-1]*(context+1-len(row)))
    data = np.asarray(rows, dtype=np.int32)
    counts["windows"] = len(data)
    assert (data[:, 1:] >= 0).sum() == counts["text_tokens"]+counts["eos"]
    assert (data[:, 1:] == EOS).sum() == counts["eos"]
    return data, dict(counts), per_doc


def run(name, tokenizer_cls, cfg, train_docs, dev_docs, model_dir, report, save):
    started = time.perf_counter()
    tokenizer = tokenizer_cls(train_docs, cfg["vocab_size"])
    tokenizer_time = time.perf_counter()-started
    folder = model_dir/name
    folder.mkdir()
    tokenizer.save(folder/"tokenizer.json")
    train, train_counts, _ = windows(tokenizer, train_docs, cfg["context"])
    dev, dev_counts, dev_doc_meta = windows(tokenizer, dev_docs, cfg["context"])
    preparation = time.perf_counter()-started
    print(name, "train", train_counts, "development", dev_counts, flush=True)
    torch.manual_seed(cfg["seed"])
    mx.random.seed(cfg["seed"])
    mx.set_default_device(mx.gpu)
    net = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
    weights = {key: mx.array(value.numpy()) for key, value in net.state_dict().items()}
    optimizer = optim.AdamW(cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    optimizer.init(weights)
    state = optimizer.state
    rng = np.random.default_rng(cfg["seed"])
    mx.reset_peak_memory()

    def logits(params, ids):
        low = {key: value.astype(mx.bfloat16) for key, value in params.items()}
        return forward(low, ids, cfg["layers"], cfg["heads"]).astype(mx.float32)

    def losses(params, batch):
        targets = batch[:, 1:]
        return nn.losses.cross_entropy(logits(params, mx.maximum(batch[:, :-1], 0)), mx.maximum(targets, 0))

    def objective(params, batch):
        valid = batch[:, 1:] >= 0
        return (losses(params, batch)*valid).sum()/valid.sum()

    grad_fn = mx.value_and_grad(objective)

    @mx.compile
    def update(params, opt_state, batch):
        optimizer.state = opt_state
        loss, grads = grad_fn(params, batch)
        params = optimizer.apply_gradients(grads, params)
        return params, optimizer.state, loss

    @mx.compile
    def eval_batch(params, batch):
        targets = batch[:, 1:]
        ce = losses(params, batch)
        return (ce*(targets >= 2)).sum(axis=1), (ce*(targets == EOS)).sum(axis=1)

    result = dict(train=train_counts, development=dev_counts,
                  parameters=sum(p.numel() for p in net.parameters()),
                  tokenizer_fit_seconds=tokenizer_time, preparation_seconds=preparation, curve=[])
    report["runs"][name] = result
    targets = steps = train_seconds = 0

    def evaluate(epoch):
        tick = time.perf_counter()
        text_rows, eos_rows = [], []
        for i in range(0, len(dev), cfg["batch_size"]):
            text_ce, eos_ce = eval_batch(weights, mx.array(dev[i:i+cfg["batch_size"]]))
            text_rows.extend(np.array(text_ce).tolist())
            eos_rows.extend(np.array(eos_ce).tolist())
        nll, eos_nll = math.fsum(text_rows), math.fsum(eos_rows)
        per_document = []
        for j, d in enumerate(dev_doc_meta):
            begin = d['first_window']
            end = dev_doc_meta[j+1]['first_window'] if j+1 < len(dev_doc_meta) else len(dev)
            per_document.append(dict(id=d['id'], bytes=d['bytes'], text_tokens=d['text_tokens'], text_nll_nats=math.fsum(text_rows[begin:end]), eos_nll_nats=math.fsum(eos_rows[begin:end])))
        result.setdefault('per_document', {})[str(epoch)] = per_document
        denominator = dev_counts["bytes"]*math.log(2)
        samples = {}
        for prompt in cfg["prompts"]:
            ids = [BOS] + tokenizer.encode(prompt)
            gen = []
            terminated = None
            for _ in range(cfg["sample_tokens"]):
                scores = logits(weights, mx.array([ids[-cfg["context"]:]]))[0,-1]
                token = 1 + int(mx.argmax(scores[1:]))
                if token == EOS:
                    terminated = "EOS"
                    break
                gen.append(token)
                ids.append(token)
            samples[prompt] = dict(continuation=tokenizer.decode(gen), tokens=len(gen),
                                   stop=terminated or "token_limit")
        entry = dict(epoch=epoch, targets=targets, steps=steps, raw_train_bytes=train_counts["bytes"]*epoch,
                     dev_text_nll_nats=nll, dev_eos_nll_nats=eos_nll,
                     dev_bits_per_utf8_byte=nll/denominator,
                     dev_bits_per_utf8_byte_including_eos=(nll+eos_nll)/denominator,
                     dev_nats_per_text_token=nll/dev_counts["text_tokens"],
                     dev_nats_per_eos=eos_nll/dev_counts["eos"],
                     evaluation_seconds=time.perf_counter()-tick, greedy=samples)
        result["curve"].append(entry)
        result.update(train_seconds=train_seconds, elapsed_seconds=time.perf_counter()-started,
                      mx_peak_memory_bytes=mx.get_peak_memory())
        save()
        print(name, "evaluation", entry, "train seconds", train_seconds, flush=True)

    evaluate(0)
    for epoch in range(1, cfg["epochs"]+1):
        order = rng.permutation(len(train))
        for i in range(0, len(train), cfg["batch_size"]):
            tick = time.perf_counter()
            batch = train[order[i:i+cfg["batch_size"]]]
            weights, state, loss = update(weights, state, mx.array(batch))
            mx.eval(weights, state, loss)
            targets += int((batch[:, 1:] >= 0).sum())
            steps += 1
            train_seconds += time.perf_counter()-tick
            if steps % 500 == 0:
                print(name, "progress", steps, "targets", targets, "seconds", round(train_seconds, 2), flush=True)
        assert targets == epoch*(train_counts["text_tokens"]+train_counts["eos"])
        evaluate(epoch)
    net.load_state_dict({key: torch.from_numpy(np.array(value)) for key, value in weights.items()})
    torch.save(net.state_dict(), folder/"final.pt")
    result["complete"] = True
    save()
    mx.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/mlx_paired_tokenizers.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    corpus = ROOT/cfg["corpus"]
    blob = corpus.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    manifest = json.loads((corpus.parent/"manifest.json").read_text())
    assert sha == manifest["documents_sha256"]
    docs = [json.loads(line) for line in blob.splitlines()]
    assert len(docs) == manifest["documents"] == len({d["id"] for d in docs})
    train_docs, dev_docs = split_docs(docs, cfg)
    assert not set(d["id"] for d in train_docs) & set(d["id"] for d in dev_docs)
    (ROOT/"outputs/reports").mkdir(parents=True, exist_ok=True)
    (ROOT/"outputs/models").mkdir(parents=True, exist_ok=True)
    report_dir = Path(tempfile.mkdtemp(prefix="paired-tokenizers-", dir=ROOT/"outputs/reports"))
    model_dir = ROOT/"outputs/models"/report_dir.name
    model_dir.mkdir()
    print("REPORT:", report_dir, flush=True)
    report = dict(config=cfg, corpus_sha256=sha, train_ids=[d["id"] for d in train_docs],
                  development_ids=[d["id"] for d in dev_docs],
                  device=mx.device_info()["device_name"], tokenizer_version=tokenizers.__version__,
                  protocol=dict(bos_id=BOS, eos_id=EOS, pad_id=-1, bpe_id_offset=2,
                                evaluation="All raw text targets plus separately reported EOS; non-overlapping targets and context reset every 128 positions. Canonical tokenizer-sequence likelihood, not summed over alternative segmentations.",
                                exposure="Every window once each epoch; token counts and optimizer steps differ; same document text and architecture."), runs={})
    def save():
        temporary = report_dir/"results.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temporary.replace(report_dir/"results.json")
    save()
    for name, cls in [("byte_bpe", BPE), ("whole_word_bytes", Hybrid)]:
        run(name, cls, cfg, train_docs, dev_docs, model_dir, report, save)
    print("COMPLETE:", report_dir, flush=True)


if __name__ == "__main__":
    main()
