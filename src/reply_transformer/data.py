import json

from .config import EOS, WINDOW
from .features import reply_example


def examples(path, post_training):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if post_training:
            item = json.loads(line)
            rows.append(reply_example(item))
        else:
            ids = [*line.encode(), EOS]
            for start in range(0, len(ids) - 1, WINDOW):
                chunk = ids[start:start + WINDOW + 1]
                rows.append((chunk[:-1], chunk[1:]))
    return rows
