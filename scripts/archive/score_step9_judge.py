"""Aggregate frozen Step 9 development judgments without logging source rows."""
import argparse
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "private/reply-pilot/step9-v2/blind-review-v2"
CRITERIA = "makes_sense grammar_spanish voice_tone naturalness stopping_conciseness grounded_no_hallucination".split()
FLAGS = ["acceptable", "repetition", "topic_drift"]
BUCKETS = ["short_1_3", "medium_4_15", "long_16_plus"]
IDS = [f"pair-{i:03}" for i in range(1, 41)]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(ok):
    if not ok:
        raise ValueError("Invalid review data")


def rate(n, d):
    return n / d if d else None


def summarize(rows):
    means = {k: rate(sum(scores[k] for scores, _ in rows), len(rows)) for k in CRITERIA}
    result = dict(mean_criterion_scores=means, mean_composite_0_to_12=composite(rows))
    for flag in FLAGS + ["combined_failure"]:
        count = sum(flags[flag] for _, flags in rows)
        result[flag + "_count"] = count
        result[flag + "_rate"] = rate(count, len(rows))
    return result


def composite(rows):
    return rate(sum(sum(scores.values()) for scores, _ in rows), len(rows))


def main():
    parser = argparse.ArgumentParser()
    for name, filename in [('judge', 'llm_judge_blinded.jsonl'), ('key', 'key_private.jsonl'),
                           ('output', 'llm_judge_summary.json')]:
        parser.add_argument('--' + name, type=Path, default=ROOT / filename)
    args = parser.parse_args()
    judges, keys = read(args.judge), read(args.key)
    require([r['pair_id'] for r in judges] == IDS and sorted(r['pair_id'] for r in keys) == IDS)
    lookup = {r['pair_id']: r for r in keys}
    valid = []
    for r in judges:
        k = lookup[r['pair_id']]
        entry = {}
        require(type(r['invalid_prompt']) is bool and r['preference'] in ('A', 'B', 'Tie'))
        for side in 'ab':
            scores = r[side + '_scores']
            flags = {f: r[side + '_' + f] for f in FLAGS}
            require(set(scores) == set(CRITERIA) and all(type(x) is int and 0 <= x <= 2 for x in scores.values()))
            require(all(type(x) is bool for x in flags.values()))
            flags['combined_failure'] = flags['repetition'] or flags['topic_drift']
            label = k[side + '_model'].lower()
            matches = [m for m in ('pilot', 'base') if m in label]
            require(len(matches) == 1)
            model = matches[0]
            entry[model] = (scores, flags)
            if r['preference'] == side.upper():
                entry['winner'] = model
        require('base' in entry and 'pilot' in entry)
        entry.setdefault('winner', 'Tie')
        entry['bucket'] = k['gold_reply_length_bucket']
        require(entry['bucket'] in BUCKETS)
        if not r['invalid_prompt']:
            valid.append(entry)
    def wins(rows, model):
        return sum(r['winner'] == model for r in rows)
    p, b = (wins(valid, m) for m in ('pilot', 'base'))
    out = dict(status='provisional_diagnostic_pilot', judge_model='gpt-6.2-astra', total_pairs=len(IDS),
               valid_pairs=len(valid), invalid_prompts=len(IDS)-len(valid), non_tied_valid_pairs=p+b,
               ties_valid_pairs=len(valid)-p-b, pilot_wins=p, base_wins=b, pilot_win_rate_non_tied=rate(p,p+b))
    for m in ('base', 'pilot'):
        out[m] = summarize([r[m] for r in valid])
    def delta(x, y):
        return x-y if x is not None and y is not None else None
    diffs = {k: delta(out['pilot'][k], out['base'][k]) for k in out['pilot'] if k.endswith(('_rate','_12'))}
    diffs['mean_criterion_scores'] = {k: delta(out['pilot']['mean_criterion_scores'][k],
                                              out['base']['mean_criterion_scores'][k]) for k in CRITERIA}
    out['deltas_pilot_minus_base'] = diffs
    out['by_length_bucket'] = {}
    for bucket in BUCKETS:
        rows = [r for r in valid if r['bucket'] == bucket]
        stats = {m+'_wins': wins(rows,m) for m in ('base','pilot')}
        stats['ties'] = wins(rows,'Tie')
        for m in ('base','pilot'):
            stats[m+'_mean_composite_0_to_12'] = composite([r[m] for r in rows])
        out['by_length_bucket'][bucket] = stats
    with tempfile.NamedTemporaryFile(mode='w', dir=args.output.parent, delete=False) as f:
        json.dump(out,f,indent=2)
        f.write('\n')
    os.replace(f.name,args.output)


if __name__ == '__main__':
    main()
