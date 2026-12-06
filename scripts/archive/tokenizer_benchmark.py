"""Compare lossless byte BPE, bytes, and train-only word tokens on a fixed split.

Run: python scripts/tokenizer_benchmark.py [--fetch-public --public] [--output PATH]
The BPE implementation is deliberately small and intended for inspection, not training speed.
"""
from collections import Counter, defaultdict
import hashlib
import argparse
import heapq
import json
from pathlib import Path
import re
import random
import unicodedata
from urllib.request import urlopen
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/tokenizer_benchmark.toml'
CONFIG = tomllib.loads(CONFIG_PATH.read_text())
CORPUS = ROOT / CONFIG['corpus']
MANIFEST = ROOT / CONFIG['manifest']
ARTIFACT_DIR = ROOT / 'outputs/reports/tokenizer-comparison'
PUBLIC = {
    'beto': ('dccuchile/bert-base-spanish-wwm-cased', 'c4d86612f51b4f46759c8390d1798c2febe71b93', 'ea7a58026720ba45a8a401d9f86bbe8337f2725d3b02d3a1011305c46cbbd9cd'),
    'bne': ('joancipria/gpt2-base-bne-FineTunedEmoEvent', '0a7f109e64a7132029e4a17ca2c70ca59abf83f4', '84e2d14229fb501ab1991b5c25b067db080e76087d85f85856f4a71e6245f37e'),
}
DEEPESP_REV = '1b935e39cf9893108bd2f4fb5317f48ae1c3ab5e'
DEEPESP_FILES = {
    'vocab.json': '57b3f551f41150d99055f8f1b562249ab288fda32ac85f8417549ccc32876ef1',
    'merges.txt': '41c9d6040a998344841c7cfc104471a177a3f832b87297e0e973f742a4577885',
    'tokenizer_config.json': 'c814acd7e896de121235d5872523d27abdc2fe697b516f0d546f7ac226ecd86d',
    'special_tokens_map.json': '7fba960e491019c061ea91ae93c016788a1ba44c156d4f228c5efeb8f44f093a',
}
# Preserve every character, including punctuation and whitespace.
PATTERN = re.compile(r'\w+|[^\w\s]+|\s+', re.UNICODE)


def pieces(text):
    return PATTERN.findall(text)


def fit_bpe(texts, target):
    counts = Counter(tuple(p.encode('utf-8')) for text in texts for p in pieces(text))
    words = list(counts)
    freq = list(counts.values())
    index = defaultdict(set)
    totals = Counter()
    for i, word in enumerate(words):
        for pair, n in Counter(zip(word, word[1:])).items():
            index[pair].add(i)
            totals[pair] += n * freq[i]
    heap = [(-count, pair) for pair, count in totals.items()]
    heapq.heapify(heap)
    merges = {}
    token_bytes = [bytes([i]) for i in range(256)]
    while len(token_bytes) < target and heap:
        neg, pair = heapq.heappop(heap)
        if -neg != totals[pair] or not -neg:
            continue
        # Merging an occurrence that appears only once adds no compression on train.
        if -neg < CONFIG['bpe_min_pair_frequency']:
            break
        new_id = len(token_bytes)
        merges[pair] = new_id
        token_bytes.append(token_bytes[pair[0]] + token_bytes[pair[1]])
        for i in list(index[pair]):
            old = words[i]
            before = Counter(zip(old, old[1:]))
            new = []
            j = 0
            while j < len(old):
                if j + 1 < len(old) and (old[j], old[j + 1]) == pair:
                    new.append(new_id)
                    j += 2
                else:
                    new.append(old[j])
                    j += 1
            word = tuple(new)
            words[i] = word
            after = Counter(zip(word, word[1:]))
            for p in before.keys() | after.keys():
                delta = after[p] - before[p]
                if delta:
                    totals[p] += delta * freq[i]
                    heapq.heappush(heap, (-totals[p], p))
                if after[p]:
                    index[p].add(i)
                else:
                    index[p].discard(i)
    return merges, token_bytes


def encode_bpe(text, merges):
    result = []
    for p in pieces(text):
        seq = list(p.encode('utf-8'))
        while len(seq) > 1:
            choices = [(merges[(a, b)], i) for i, (a, b) in enumerate(zip(seq, seq[1:])) if (a, b) in merges]
            if not choices:
                break
            token, i = min(choices)
            seq[i:i + 2] = [token]
        result.extend(seq)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', action='store_true', help='Evaluate pinned BETO and BNE artifacts; needs tokenizers installed')
    parser.add_argument('--fetch-public', action='store_true', help='Download pinned public tokenizer artifacts and verify SHA-256')
    parser.add_argument('--output', type=Path, help='Save JSON to this path; otherwise print only')
    parser.add_argument('--overwrite', action='store_true', help='Allow replacing an existing output file')
    args = parser.parse_args()
    raw = CORPUS.read_bytes()
    docs = [json.loads(line) for line in raw.splitlines()]
    by_id = {doc['id']: doc['text'] for doc in docs}
    assert len(by_id) == len(docs), 'Duplicate document IDs'
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        assert hashlib.sha256(raw).hexdigest() == manifest['corpus_sha256'], 'Corpus hash differs from manifest'
        train_ids, dev_ids = manifest['train_ids'], manifest['development_ids']
        split_description = str(MANIFEST.relative_to(ROOT))
    else:
        groups = {}
        for doc in docs:
            key = ' '.join(unicodedata.normalize('NFC', doc['text']).casefold().split())
            groups.setdefault(key, []).append(doc['id'])
        keys = sorted(groups)
        random.Random(CONFIG['split_seed']).shuffle(keys)
        boundary = int(CONFIG['train_fraction'] * len(keys))
        train_ids, dev_ids = ([i for key in part for i in groups[key]] for part in (keys[:boundary], keys[boundary:]))
        split_description = f"Reconstructed seed {CONFIG['split_seed']} grouped split; original manifest absent"
    assert not set(train_ids) & set(dev_ids)
    assert set(train_ids) | set(dev_ids) == set(by_id)
    train, dev = ([by_id[i] for i in ids] for ids in (train_ids, dev_ids))
    dev_bytes = sum(len(t.encode('utf-8')) for t in dev)
    report = {'corpus_sha256': hashlib.sha256(raw).hexdigest(), 'manifest': split_description,
              'configuration': CONFIG, 'train_documents': len(train), 'development_documents': len(dev),
              'train_bytes': sum(len(t.encode('utf-8')) for t in train), 'development_bytes': dev_bytes,
              'notes': ['Custom tokenizers are fitted only on training documents; BETO is pretrained and its training data is outside this split.',
                        'Word pieces preserve punctuation and whitespace; unseen pieces become [UNK].',
                        'Byte BPE merges only within word, punctuation or whitespace pieces; no normalization or special tokens.',
                        'No BOS, EOS, padding or model-specific special tokens are added. These are tokenization metrics, not model quality.'],
              'results': {}}
    vocab = set(p for text in train for p in pieces(text))
    test_pieces = [p for text in dev for p in pieces(text)]
    unknown = sum(p not in vocab for p in test_pieces)
    lexical = [p for p in test_pieces if p[0].isalnum() or p[0] == '_']
    lexical_unknown = sum(p not in vocab for p in lexical)
    report['results']['word'] = {'vocabulary_size': len(vocab) + 1, 'unknown_token': '[UNK]',
        'tokens': len(test_pieces), 'unknown_tokens': unknown, 'unknown_fraction': unknown / len(test_pieces),
        'lexical_pieces': len(lexical), 'unknown_lexical_pieces': lexical_unknown, 'unknown_lexical_fraction': lexical_unknown / len(lexical),
        'tokens_per_byte': len(test_pieces) / dev_bytes, 'bytes_per_token': dev_bytes / len(test_pieces),
        'exact_roundtrip_documents': sum(all(p in vocab for p in pieces(t)) for t in dev)}
    def fallback_encode(text):
        return [('piece', p) if p in vocab else ('bytes', p.encode('utf-8')) for p in pieces(text)]
    fallback_encoded = [fallback_encode(text) for text in dev]
    fallback_tokens = sum(1 if kind == 'piece' else len(value) + 2 for doc in fallback_encoded for kind, value in doc)
    fallback_exact = sum(''.join(value if kind == 'piece' else value.decode('utf-8') for kind, value in doc) == text
                         for doc, text in zip(fallback_encoded, dev))
    report['results']['word_byte_fallback'] = {'vocabulary_size': len(vocab) + 256 + 2,
        'description': 'Known pieces use one token; each unknown piece uses start marker, UTF-8 bytes, end marker.',
        'fallback_pieces': unknown, 'tokens': fallback_tokens, 'unknown_tokens': 0,
        'tokens_per_byte': fallback_tokens / dev_bytes, 'bytes_per_token': dev_bytes / fallback_tokens,
        'exact_roundtrip_documents': fallback_exact}
    report['results']['byte'] = {'vocabulary_size': 256, 'tokens': dev_bytes, 'unknown_tokens': 0,
        'tokens_per_byte': 1.0, 'bytes_per_token': 1.0,
        'exact_roundtrip_documents': sum(bytes(t.encode()).decode() == t for t in dev)}
    for size in CONFIG['bpe_vocabulary_targets']:
        start = time.perf_counter()
        merges, token_bytes = fit_bpe(train, size)
        fit_seconds = time.perf_counter() - start
        encoded = [encode_bpe(t, merges) for t in dev]
        count = sum(map(len, encoded))
        report['results'][f'byte_bpe_{size}'] = {'target_vocabulary_size': size, 'vocabulary_size': len(token_bytes),
            'fit_seconds': fit_seconds, 'tokens': count, 'unknown_tokens': 0,
            'tokens_per_byte': count / dev_bytes, 'bytes_per_token': dev_bytes / count,
            'exact_roundtrip_documents': sum(b''.join(token_bytes[i] for i in ids).decode('utf-8') == text for ids, text in zip(encoded, dev))}
    if args.public or args.fetch_public:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        for name, (repo, revision, expected_hash) in PUBLIC.items():
            path = ARTIFACT_DIR / f'{name}-tokenizer.json'
            url = f'https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json'
            if args.fetch_public:
                data = urlopen(url).read()
                if hashlib.sha256(data).hexdigest() != expected_hash:
                    raise ValueError(f'Checksum mismatch from {url}')
                path.write_bytes(data)
            if args.public:
                if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f'Missing or invalid {path}; run with --fetch-public')
                from tokenizers import Tokenizer, __version__ as tokenizers_version
                tokenizer = Tokenizer.from_file(str(path))
                tokenizer.no_truncation()
                tokenizer.no_padding()
                encoded = [tokenizer.encode(t, add_special_tokens=False) for t in dev]
                count = sum(len(e.ids) for e in encoded)
                unk_id = tokenizer.token_to_id('[UNK]' if name == 'beto' else '<|endoftext|>')
                report['results'][f'published_{name}'] = {
                    'source': f'https://huggingface.co/{repo}', 'revision': revision,
                    'artifact_sha256': expected_hash, 'tokenizers_version': tokenizers_version,
                    'vocabulary_size': tokenizer.get_vocab_size(), 'tokens': count,
                    'unknown_tokens': sum(e.ids.count(unk_id) for e in encoded),
                    'tokens_per_byte': count / dev_bytes, 'bytes_per_token': dev_bytes / count,
                    'exact_roundtrip_documents': sum(tokenizer.decode(e.ids, skip_special_tokens=False) == t for e, t in zip(encoded, dev)),
                    'note': ('BETO normalizes and does not retain original formatting.' if name == 'beto' else
                             'BNE tokenizer from a public fine-tuned model; config identifies PlanTL-GOB-ES/gpt2-base-bne as its source. The original repository currently contains only a model card; exact identity with the original artifact is not independently verified.')}
    if args.public or args.fetch_public:
        directory = ARTIFACT_DIR / 'deepesp'
        directory.mkdir(parents=True, exist_ok=True)
        for filename, expected_hash in DEEPESP_FILES.items():
            path = directory / filename
            url = f'https://huggingface.co/DeepESP/gpt2-spanish/resolve/{DEEPESP_REV}/{filename}'
            if args.fetch_public:
                data = urlopen(url).read()
                if hashlib.sha256(data).hexdigest() != expected_hash:
                    raise ValueError(f'Checksum mismatch from {url}')
                path.write_bytes(data)
            if args.public and (not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash):
                raise ValueError(f'Missing or invalid {path}; run with --fetch-public')
        if args.public:
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders
            special_map = json.loads((directory / 'special_tokens_map.json').read_text())
            tokenizer = Tokenizer(models.BPE.from_file(str(directory / 'vocab.json'), str(directory / 'merges.txt'), unk_token=special_map['unk_token']))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            specials = list(dict.fromkeys([special_map['bos_token'], special_map['eos_token'], special_map['unk_token'], special_map['pad_token'], *special_map['additional_special_tokens']]))
            tokenizer.add_special_tokens(specials)
            encoded = [tokenizer.encode(t, add_special_tokens=False) for t in dev]
            count = sum(len(e.ids) for e in encoded)
            unk_id = tokenizer.token_to_id(special_map['unk_token'])
            report['results']['published_deepesp_reconstructed'] = {
                'source': 'https://huggingface.co/DeepESP/gpt2-spanish', 'revision': DEEPESP_REV,
                'artifact_sha256': DEEPESP_FILES, 'tokenizers_version': tokenizers_version,
                'vocabulary_size': tokenizer.get_vocab_size(), 'tokens': count,
                'unknown_or_literal_eos_tokens': sum(e.ids.count(unk_id) for e in encoded),
                'tokens_per_byte': count / dev_bytes, 'bytes_per_token': dev_bytes / count,
                'exact_roundtrip_documents': sum(tokenizer.decode(e.ids, skip_special_tokens=False) == t for e, t in zip(encoded, dev)),
                'note': 'Reconstructed GPT-2 byte-level BPE from published vocab, merges and special-token metadata. Uses add_prefix_space=False; special tokens registered and no BOS/EOS inserted. Exact parity with the original transformers implementation was not independently verified.'}
    if args.output:
        if args.output.exists() and not args.overwrite:
            raise FileExistsError(f'{args.output} already exists; pass --overwrite to replace')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
