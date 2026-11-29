from .config import EOS, WINDOW


def encode_prompt(item):
    return f"Context: {item['context']}\nIntent: {item['intent']}\nReply: ".encode()


def reply_example(item):
    prefix = encode_prompt(item)
    reply = item["reply"].encode()
    if not reply or len(prefix) + len(reply) > WINDOW:
        raise ValueError("Smoke replies must be nonempty and fit the context window")
    ids = [*prefix, *reply, EOS]
    return ids[:-1], [-100] * (len(prefix) - 1) + [*reply, EOS]
