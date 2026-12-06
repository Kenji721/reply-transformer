"""Compare final checkpoints with paired document uncertainty and train-only bigrams."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from train_paired_tokenizers import BPE, BOS, EOS, Hybrid, ROOT


def bigram_reference(tokenizer, train, development, vocab_size):
    counts = np.ones((vocab_size, vocab_size), dtype=np.int32)
    for text in train:
        seq = np.asarray([BOS, *tokenizer.encode(text), EOS], dtype=np.int32)
        np.add.at(counts, (seq[:-1], seq[1:]), 1)
    totals = counts.sum(axis=1)
    nats = 0.
    for text in development:
        ids = np.asarray([BOS, *tokenizer.encode(text)], dtype=np.int32)
        nats += (np.log(totals[ids[:-1]]) - np.log(counts[ids[:-1], ids[1:]].astype(float))).sum()
    return nats / (math.log(2) * sum(len(text.encode()) for text in development))


def summarize(report_dir):
    report = json.loads((report_dir / "results.json").read_text())
    cfg = report["config"]
    data = (ROOT / cfg["corpus"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != report["corpus_sha256"]:
        raise ValueError("Corpus checksum differs from the training run")
    docs = {d["id"]: d["text"] for d in map(json.loads, data.splitlines())}
    train = [docs[doc_id] for doc_id in report["train_ids"]]
    dev = [docs[doc_id] for doc_id in report["development_ids"]]
    sizes = np.asarray([len(text.encode()) for text in dev])
    nll = {}
    methods = {}
    for name, codec in (("byte_bpe", BPE), ("whole_word_bytes", Hybrid)):
        run = report["runs"][name]
        if not run.get("complete"):
            raise ValueError(f"Incomplete training run for {name}")
        rows = run["per_document"][str(cfg["epochs"])]
        if [r["id"] for r in rows] != report["development_ids"]:
            raise ValueError("Mismatched development documents")
        assert np.array_equal(sizes, [r["bytes"] for r in rows])
        nll[name] = np.asarray([r["text_nll_nats"] for r in rows])
        model_dir = ROOT / "outputs/models" / report_dir.name / name
        tokenizer = codec.load(model_dir / "tokenizer.json")
        methods[name] = {
            "bits_per_byte": nll[name].sum() / (math.log(2) * sizes.sum()),
            "smoothed_bigram_bits_per_byte": bigram_reference(tokenizer, train, dev, cfg["vocab_size"]),
            "checks": {s: tokenizer.decode(tokenizer.encode(s)) == s for s in
                       ["mañanita", "jajajaj", "Siiiiiii 😅", "¿Vienes?\n\n  Sí."]},
        }

    delta = nll["whole_word_bytes"] - nll["byte_bpe"]
    rng = np.random.default_rng(cfg["seed"])
    replicates = []
    for _ in range(2000):
        i = rng.integers(len(dev), size=len(dev))
        replicates.append(delta[i].sum() / (math.log(2) * sizes[i].sum()))
    summary = {
        "methods": methods, "winner_on_development": min(methods, key=lambda name: methods[name]["bits_per_byte"]),
        "difference_word_minus_bpe": delta.sum() / (math.log(2) * sizes.sum()),
        "paired_document_bootstrap_95_percent_interval": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "bootstrap_replicates": len(replicates),
        "scope": "Canonical text token NLL per original UTF-8 byte, excluding EOS. One training seed. "
                 "Document bootstrap measures development-sample variability conditional on trained weights.",
    }
    (report_dir / "selection.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().report_directory), indent=2))
