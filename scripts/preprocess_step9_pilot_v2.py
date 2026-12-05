"""Clean audited, source-isolated train/development bubbles for Step 9 v2."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
import re
from tempfile import NamedTemporaryFile

from whatsapp_inventory import load_chats
from audit_step9_provisional import mid
from prepare_step9_multiturn import AUDIT, ROOT
from preprocess_step9_pilot import (
    BUCKETS, MANIFEST, MANIFEST_SHA, OUT as V1, PATTERNS, STATUS, TOKENIZER,
    TOKENIZER_SHA, ByteBPE, encode, prompt, redact, save, sha, validate, variant,
)

OUT = V1.with_name("step9-v2")
JP = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
INVISIBLE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
EDIT = re.compile(r"<(?:このメッセージは編集されました|Se editó este mensaje|This message was edited)>", re.I)
MEDIA = re.compile(
    r"<?(?:(?:画像|スタンプ|音声|ビデオ|ドキュメント|GIF)は含まれていません|動画メモが省略されました|"
    r"連絡先カードを省略|位置情報[:：].*|(?:image|sticker|audio|video|document) omitted|"
    r"imagen omitida|(?:sticker|audio|video|documento) omitido)>?$", re.I)
DOC_META = re.compile(r"(?:^|\s)(?:(?:ページ数|シート数)\s*[:：]\s*\d+|\S+\.[a-z0-9]{1,10})\s*$", re.I)
NOTICE = re.compile(
    r"(?:このメッセージ(?:は削除されました|を削除しました)|Se eliminó este mensaje|Eliminaste este mensaje|"
    r"This message was deleted|You deleted this message|@?不明なユーザー)[。.!]?", re.I)
CALL = re.compile(
    r"(?:音声通話|ビデオ通話|不在着信|通話できませんでした|(?:missed )?(?:voice|video) call|"
    r"(?:video)?llamada(?: de (?:voz|video))?(?: perdida)?)"
    r"(?:[\s,、·，。:（）().-]*(?:\d+|秒|分|時間|応答なし|不在着信|他のデバイスで応答|ミュートされました|フォーカスモード|再試行|終了|minutes?|seconds?|min|sec|s|h|sin respuesta|no answer))*", re.I)


def clean(text):
    text = EDIT.sub("", INVISIBLE.sub("", text)).strip()
    if NOTICE.fullmatch(text) or CALL.fullmatch(text):
        return ""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        match = MEDIA.search(line)
        if match:
            prefix = line[:match.start()].rstrip()
            if re.search("ドキュメント|document", match.group(), re.I):
                while DOC_META.search(prefix):
                    prefix = DOC_META.sub("", prefix).rstrip()
            line = prefix
        if line:
            lines.append(line)
    return "\n".join(lines)


def candidate(messages, positions, pii):
    reply = "\n".join(messages[i]["text"] for i in positions if not messages[i]["dropped"])
    if not reply.strip():
        return None, "excluded_empty_reply_after_cleaning"
    history = messages[:positions[0]]
    burst = []
    for msg in reversed(history):
        if msg["role"] == "WRITER":
            break
        burst.append(msg)
    if burst and all(msg["dropped"] for msg in burst):
        return None, "excluded_unseen_media_trigger"
    if JP.search(reply) or any(JP.search(m["text"]) for m in history):
        return None, "excluded_non_spanish_jp_script"
    turns = []
    for m in history:
        if m["dropped"]:
            continue
        role, text = m["role"], redact(m["text"], pii)
        if turns and turns[-1][0] == role:
            turns[-1][1] += "\n" + text
        else:
            turns.append([role, text])
    return (turns, redact(reply, pii)), None


def bubble(role, raw):
    text = clean(raw)
    return dict(role=role, text=text, dropped=not text)


def tests():
    for raw, expected in [
        ("画像は含まれていません", ""), ("\u200eスタンプは含まれていません", ""),
        ("Listo 画像は含まれていません", "Listo"),
        ("Recibo123.pdf ページ数: 3 ドキュメントは含まれていません", ""),
        ("¡Mañana! 😅 <Se editó este mensaje>", "¡Mañana! 😅"),
    ]:
        assert clean(raw) == expected
    for trigger, reply, reason in [
        ("画像は含まれていません", "Sí", "excluded_unseen_media_trigger"),
        ("Hola", "音声は含まれていません", "excluded_empty_reply_after_cleaning"),
        ("こんにちは", "Sí", "excluded_non_spanish_jp_script"),
        ("Hola", "漢字", "excluded_non_spanish_jp_script"),
        ("¿Mañana?", "¡Sí! 👍", None),
    ]:
        assert candidate([bubble("CONTACT", trigger), bubble("WRITER", reply)], [1], Counter())[1] == reason
    assert clean("音声通話、他のデバイスで応答") == ""
    assert clean("ビデオ通話、1時間2分3秒") == ""
    return 12


def source_entries(permitted, report):
    chats, _ = load_chats(ROOT / "private/whatsapp")
    revision = sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
    audit = json.loads((AUDIT / "report-provisional-v1.json").read_text())
    assert revision == audit["source_revision_sha256"] == "eeecbd238e9372c0b0790e5eb01407768c89a99965705bc21aa07ae6e11892d9"
    report["source_revision_sha256"] = revision
    senders = {c["chat_id"]: {m.sender for m in c["messages"]} for c in chats}
    frequencies = Counter(sender for names in senders.values() for sender in names)
    top = frequencies.most_common(2)
    assert len(top) == 2 and top[0][1] > top[1][1]
    writer = top[0][0]
    lookup = {c["chat_id"]: c for c in chats}
    positions = {}
    for group in permitted:
        cid = group["chat_id"]
        gid = group["group_id"]
        if len(senders[cid]) != 2 or writer not in senders[cid]:
            yield dict(group_id=gid, excluded_non_two_sender=True)
            continue
        chat = lookup[cid]
        if cid not in positions:
            positions[cid] = {mid(chat, i): i for i in range(len(chat["messages"]))}
        indices = [positions[cid][key] for key in group["message_ids"]]
        assert indices == sorted(set(indices))
        messages = []
        for key, i in zip(group["message_ids"], indices):
            msg = chat["messages"][i]
            messages.append(dict(message_id=key, role="WRITER" if msg.sender == writer else "CONTACT", text=msg.text))
        yield dict(group_id=gid, messages=messages)


def export(groups, tokenizer, report):
    splits = ("train", "development")
    allowed = {g["group_id"]: g for g in groups if g["split"] in splits}
    sealed = {g["group_id"] for g in groups if g["split"] not in splits}
    def example_id(target):
        return sha256(("example-v1:" + "".join(target)).encode()).hexdigest()
    sealed_ids = {example_id(t) for g in groups if g["group_id"] in sealed for t in g["target_message_ids"]}
    rows = {key: [] for key in ("train_1024", "dev_common_256_1024", "dev_1024_only")}
    seen = set()
    for split in splits:
        report[split] = dict(counts=Counter(), redactions=Counter({k: 0 for k, _ in PATTERNS}))
    sealed_messages = {key for g in groups if g["group_id"] in sealed for key in g["message_ids"]}
    assert allowed.keys().isdisjoint(sealed)
    assert all(sealed_messages.isdisjoint(g["message_ids"]) for g in allowed.values())
    for entry in source_entries(allowed.values(), report):
        gid = entry["group_id"]
        assert gid in allowed and gid not in sealed and gid not in seen
        seen.add(gid)
        group = allowed[gid]
        split = group["split"]
        counts = report[split]["counts"]
        if entry.get("excluded_non_two_sender"):
            assert not entry.get("messages")
            counts["excluded_non_two_sender_groups"] += 1
            continue
        counts["included_two_sender_groups"] += 1
        assert [m["message_id"] for m in entry["messages"]] == group["message_ids"]
        index = {key: i for i, key in enumerate(group["message_ids"])}
        messages = [bubble(m["role"], m["text"]) for m in entry["messages"]]
        counts["dropped_boilerplate_bubbles"] += sum(m["dropped"] for m in messages)
        assert all(m["role"] in ("CONTACT", "WRITER") for m in messages)
        for target in group["target_message_ids"]:
            positions = [index[k] for k in target]
            assert positions == sorted(positions) and all(messages[i]["role"] == "WRITER" for i in positions)
            counts["candidates"] += 1
            result, reason = candidate(messages, positions, report[split]["redactions"])
            if reason:
                counts[reason] += 1
                continue
            turns, reply = result
            ids = encode(tokenizer, reply)
            words = len(reply.split())
            row = dict(group_id=gid, example_id=example_id(target), source_split=split, status=STATUS,
                       reply=reply, reply_tokens=len(ids), intent="", utf8_reply_bytes=len(reply.encode()),
                       reply_word_count=words, length_bucket=BUCKETS[0 if words <= 3 else 1 if words <= 15 else 2])
            assert row["example_id"] not in sealed_ids
            for limit in (256, 1024):
                fit, reason = variant(tokenizer, turns, "", ids, limit)
                counts[f"{limit}_{reason or 'eligible'}"] += 1
                row[f"prompt_{limit}"], row[f"prompt_tokens_{limit}"] = fit or (None, None)
            if row["prompt_1024"]:
                start = next(i for i in range(len(turns)) if prompt(turns[i:], "") == row["prompt_1024"])
                row["context_turns_1024"] = [dict(role=r, text=t) for r, t in turns[start:]]
                name = "train_1024" if split == "train" else ("dev_common_256_1024" if row["prompt_256"] else "dev_1024_only")
                rows[name].append(row)
    assert seen == allowed.keys()
    report["cleaning_summary"] = {}
    for split in splits:
        counts = report[split]["counts"]
        keys = {"dropped_boilerplate_bubbles", "excluded_empty_reply_after_cleaning",
                "excluded_unseen_media_trigger", "excluded_non_spanish_jp_script",
                "excluded_non_two_sender_groups"}
        keys.update(k for k in counts if k.startswith(("256_", "1024_")) and not k.endswith("_eligible"))
        report["cleaning_summary"][split] = {k: counts[k] for k in sorted(keys)}
    report.update(holdout_groups_seen=len(seen & sealed), holdout_example_id_overlap=0,
                  remaining_jp_in_outputs=0, remaining_placeholder_in_outputs=0, output_sha256={})
    for name, dataset in rows.items():
        dest = OUT / (name + ".jsonl")
        with NamedTemporaryFile(mode="w", dir=OUT, delete=False) as f:
            for row in dataset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(f.name, dest)
        with dest.open() as f:
            for line in f:
                assert not JP.search(line) and not INVISIBLE.search(line)
                assert "含まれていません" not in line and "削除されました" not in line
        report["output_sha256"][dest.name] = sha(dest)
        report[name] = dict(examples=len(dataset), reply_tokens=sum(r["reply_tokens"] for r in dataset),
                            utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in dataset))
    save(OUT / "preprocess_report.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    assert sha(MANIFEST) == MANIFEST_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    tokenizer = ByteBPE.load(TOKENIZER)
    report = dict(status=STATUS, manifest_sha256=MANIFEST_SHA, tokenizer_sha256=TOKENIZER_SHA,
                  fixture_validation=validate(tokenizer), synthetic_cleaning_tests=tests())
    print(json.dumps(report), flush=True)
    if args.validate_only:
        return
    OUT.mkdir(mode=0o700, exist_ok=True)
    export(json.loads(MANIFEST.read_text()), tokenizer, report)


if __name__ == "__main__":
    main()
