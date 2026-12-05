"""Freeze train and development reply datasets from the audited source revision."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from eval_step9_baseline import OUT, ROOT, STATUS, BUCKETS, save, sha, supervised_sequence
from whatsapp_inventory import load_chats
from audit_step9_provisional import mid
from prepare_step9_multiturn import AUDIT, TOKENIZER, TOKENIZER_SHA
from reply_transformer.tokenization import BOS, EOS, ByteBPE

MANIFEST = AUDIT / "manifest-provisional-v1.json"
MANIFEST_SHA = "f04ccf5ee4c061da13e9bb35a3439d5ad8c7894b4bc83bbb0d0a610cd5870bd1"
PATTERNS = [
    ("URL", re.compile(r"https?://[^\s<>]+", re.I)),
    ("EMAIL", re.compile(r"[\w.%+-]+@[\w.-]+\.[^\W\d_]{2,}")),
    ("PHONE", re.compile(r"(?<!\w)\+?\(?\d(?:[ ().-]*\d){6,14}(?!\w)")),
]


def redact(text, counts):
    def replace(match, key):
        value = match.group()
        tail = ""
        if key == "URL":
            clean = value.rstrip(".,;:!?)]}")
            tail = value[len(clean):]
        counts[key] += 1
        return f"[REDACTED_{key}]" + tail
    for key, pattern in PATTERNS:
        text = pattern.sub(lambda m: replace(m, key), text)
    return text


def encode(tokenizer, text):
    ids = tokenizer.encode(text)
    if tokenizer.decode(ids).encode() != text.encode():
        raise ValueError("Byte round-trip failed")
    return ids


def prompt(turns, intent):
    return "<CONTEXT>\n" + "".join(f"<{role}>\n{text}\n" for role, text in turns) + "\n<INTENT>\n" + intent + "\n<REPLY>\n"


def variant(tokenizer, turns, intent, reply_ids, limit):
    contacts = [i for i, (role, _) in enumerate(turns) if role == "CONTACT"]
    if not contacts:
        return None, "no_contact_fits"
    # Whole tagged turns add tokens. Find the longest eligible suffix ending
    # at the reply, with the most recent contact as the latest possible start.
    low, high = 0, contacts[-1]
    best = None
    while low <= high:
        start = (low + high) // 2
        text = prompt(turns[start:], intent)
        size = len(encode(tokenizer, text))
        if size + len(reply_ids) + 1 <= limit:
            best = (text, size)
            high = start - 1
        else:
            low = start + 1
    return (best, None) if best else (None, "essential_context_and_reply_exceed_limit")



def validate(tokenizer):
    cases = []
    for line in (ROOT / "examples/luna_multiturn_fictional.jsonl").read_text().splitlines():
        row = json.loads(line)
        p, r = row["packet"], row["response"]
        turns = [("WRITER" if t["speaker"] == "writer" else "CONTACT", t["text"]) for t in p["turns"]]
        cases.append((turns, p["writer_intent"], r["reply"] or r["clarification"]))
    for line in (ROOT / "examples/luna_tone_pilot.jsonl").read_text().splitlines():
        row = json.loads(line)
        cases.extend(([("CONTACT", row["context"])], row["intent"], c["reply"]) for c in row["candidates"])
    turns = [("WRITER", "antes " * 100), ("CONTACT", "Dijiste «mañana» 😅")]
    reply = "Sí, mañana\n¡Va! 👍"
    cases.append((turns, "", reply))
    for context, intent, target in cases:
        ids = encode(tokenizer, target)
        (text, n), reason = variant(tokenizer, context, intent, ids, 1024)
        sequence = [BOS] + tokenizer.encode(text) + ids + [EOS]
        inputs, labels = supervised_sequence(tokenizer.encode(text), ids)
        assert inputs == sequence[:-1]
        assert reason is None and labels[n:] == sequence[1:][n:] and len(labels) == len(sequence)-1
        assert labels[:n] == [-100] * n
    exact = len(encode(tokenizer, prompt(turns[-1:], ""))) + len(ids) + 1
    assert variant(tokenizer, turns, "", ids, exact)[0][0] == prompt(turns[-1:], "")
    assert variant(tokenizer, turns, "", ids, exact-1)[0] is None
    assert redact("niño +52 55 1234 5678, a@b.mx\nhttps://a.mx!", Counter()) == "niño [REDACTED_PHONE], [REDACTED_EMAIL]\n[REDACTED_URL]!"
    return dict(passed=True, fictional_examples=len(cases)-1, synthetic_examples=1)


def export(groups, sealed, sealed_examples, tokenizer, report):
    outputs = {name: [] for name in ("train_1024", "dev_common_256_1024", "dev_1024_only")}
    chats, _ = load_chats(ROOT / "private/whatsapp")
    revision = sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
    audit = json.loads((AUDIT / "report-provisional-v1.json").read_text())
    assert revision == audit["source_revision_sha256"]
    report["source_revision_sha256"] = revision
    senders = {c["chat_id"]: {m.sender for m in c["messages"]} for c in chats}
    frequencies = Counter(sender for names in senders.values() for sender in names)
    top = frequencies.most_common(2)
    assert len(top) == 2 and top[0][1] > top[1][1]
    writer = top[0][0]
    lookup = {c["chat_id"]: c for c in chats}
    positions = {}
    visited = set()
    for split in ("train", "development"):
        counts, pii = Counter(), Counter({key: 0 for key, _ in PATTERNS})
        for group in (g for g in groups if g["split"] == split):
            gid = group["group_id"]
            assert gid not in sealed and Path(gid).name == gid
            visited.add(gid)
            cid = group["chat_id"]
            if len(senders[cid]) != 2 or writer not in senders[cid]:
                counts["excluded_non_two_sender_groups"] += 1
                continue
            counts["included_two_sender_groups"] += 1
            chat = lookup[cid]
            if cid not in positions:
                positions[cid] = {mid(chat, i): i for i in range(len(chat["messages"]))}
            indices = [positions[cid][key] for key in group["message_ids"]]
            assert indices == sorted(set(indices))
            messages = []
            for key, i in zip(group["message_ids"], indices):
                msg = chat["messages"][i]
                messages.append(dict(message_id=key, text=msg.text,
                                     role="WRITER" if msg.sender == writer else "CONTACT"))
            index = {m["message_id"]: i for i, m in enumerate(messages)}
            for target in group["target_message_ids"]:
                pos = [index[t] for t in target]
                assert pos == sorted(pos) and all(messages[i]["role"] == "WRITER" for i in pos)
                turns = []
                for msg in messages[:pos[0]]:
                    role, text = msg["role"], redact(msg["text"], pii)
                    assert role in ("WRITER", "CONTACT")
                    if turns and turns[-1][0] == role:
                        turns[-1][1] += "\n" + text
                    else:
                        turns.append([role, text])
                reply = "\n".join(redact(messages[i]["text"], pii) for i in pos)
                encode(tokenizer, prompt(turns, ""))
                ids = encode(tokenizer, reply)
                words = len(reply.split())
                row = dict(group_id=gid, source_split=split, status=STATUS, intent="", reply=reply,
                           example_id=sha256(("example-v1:"+"".join(target)).encode()).hexdigest(),
                           reply_tokens=len(ids), utf8_reply_bytes=len(reply.encode()), reply_word_count=words,
                           length_bucket=BUCKETS[0 if words<=3 else 1 if words<=15 else 2])
                counts["candidates"] += 1
                for limit in (256, 1024):
                    fitted, reason = variant(tokenizer, turns, "", ids, limit)
                    counts[f"{limit}_{reason or 'eligible'}"] += 1
                    row[f"prompt_{limit}"], row[f"prompt_tokens_{limit}"] = fitted or (None, None)
                if row["prompt_1024"] is not None:
                    name = "train_1024" if split=="train" else ("dev_common_256_1024" if row["prompt_256"] else "dev_1024_only")
                    outputs[name].append(row)
        report[split] = dict(counts=counts, redactions=pii)
    report["output_sha256"] = {}
    for name, rows in outputs.items():
        assert not sealed.intersection(r["group_id"] for r in rows)
        assert not sealed_examples.intersection(r["example_id"] for r in rows)
        dest = OUT / (name + ".jsonl")
        with NamedTemporaryFile(mode="w", dir=OUT, delete=False) as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(handle.name, dest)
        report["output_sha256"][dest.name] = sha(dest)
        report[name] = dict(examples=len(rows), reply_tokens=sum(r["reply_tokens"] for r in rows),
                            utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in rows))
    report["holdout_groups_seen"] = len(visited & sealed)
    assert report["holdout_groups_seen"] == 0
    report["holdout_example_id_overlap"] = 0
    save(OUT / "preprocess_report.json", report)


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    assert sha(TOKENIZER) == TOKENIZER_SHA and sha(MANIFEST) == MANIFEST_SHA
    tokenizer = ByteBPE.load(TOKENIZER)
    groups = json.loads(MANIFEST.read_text())
    allowed = {g["group_id"] for g in groups if g["split"] in ("train", "development")}
    sealed = {g["group_id"] for g in groups if g["split"] in ("test", "retrospective_holdout")}
    assert allowed.isdisjoint(sealed)
    fixtures = ("luna_multiturn_fictional.jsonl", "luna_tone_pilot.jsonl")
    report = dict(status=STATUS, manifest_sha256=MANIFEST_SHA, tokenizer_sha256=TOKENIZER_SHA,
                  fixture_sha256={name: sha(ROOT / "examples" / name) for name in fixtures},
                  fixture_validation=validate(tokenizer))
    permitted = [g for g in groups if g["split"] in ("train", "development")]
    forbidden_messages = {key for g in groups if g["split"] not in ("train", "development")
                          for key in g["message_ids"]}
    assert all(forbidden_messages.isdisjoint(g["message_ids"]) for g in permitted)
    sealed_examples = {sha256(("example-v1:" + "".join(target)).encode()).hexdigest()
                       for g in groups if g["group_id"] in sealed for target in g["target_message_ids"]}
    export(permitted, sealed, sealed_examples, tokenizer, report)


if __name__ == "__main__":
    main()
