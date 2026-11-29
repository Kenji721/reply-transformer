"""Verify saved paired-run tokenizers and reproduce final greedy samples from checkpoints."""
import argparse
import json
from pathlib import Path

from train_paired_tokenizers import BPE, Hybrid, BOS, EOS, ROOT, Decoder, mx, torch, forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    cfg = report["config"]
    model_dir = ROOT/"outputs/models"/args.report.parent.name
    result = {}
    corpus = [json.loads(line) for line in (ROOT/cfg["corpus"]).read_text().splitlines()]
    by_id = {doc["id"]: doc["text"] for doc in corpus}
    mx.set_default_device(mx.gpu)
    for name, cls in [("byte_bpe", BPE), ("whole_word_bytes", Hybrid)]:
        folder = model_dir/name
        tokenizer = cls.load(folder/"tokenizer.json")
        examples = ["mañana", "mañanita", "jajajajaja", "Hola, ¿cómo estás? 😊\n  𐍈", "<|endoftext|>\r\n", "  ñ "]
        assert all(tokenizer.decode(tokenizer.encode(s)) == s for s in examples)
        assert all(tokenizer.decode(tokenizer.encode(by_id[i])) == by_id[i]
                   for i in report["train_ids"] + report["development_ids"])
        net = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
        net.load_state_dict(torch.load(folder/"final.pt", map_location="cpu", weights_only=True))
        weights = {k: mx.array(v.numpy()).astype(mx.bfloat16) for k, v in net.state_dict().items()}
        samples = {}
        for prompt in cfg["prompts"]:
            ids = [BOS] + tokenizer.encode(prompt)
            gen = []
            terminated = None
            for _ in range(cfg["sample_tokens"]):
                scores = forward(weights, mx.array([ids[-cfg["context"]:]]), cfg["layers"], cfg["heads"]).astype(mx.float32)[0,-1]
                token = 1 + int(mx.argmax(scores[1:]))
                if token == EOS:
                    terminated = "EOS"
                    break
                gen.append(token)
                ids.append(token)
            samples[prompt] = dict(continuation=tokenizer.decode(gen), tokens=len(gen), stop=terminated or "token_limit")
        expected = report["runs"][name]["curve"][-1]["greedy"]
        assert samples == expected
        result[name] = dict(round_trip_documents=len(corpus), exact_samples=len(samples),
                            encodings={s: tokenizer.encode(s) for s in examples},
                            greedy=samples)
    (args.report.parent/"reload_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
