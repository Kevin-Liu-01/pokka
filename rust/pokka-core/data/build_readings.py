"""Regenerate fallback readings with pypinyin 0.55.0 and ToJyutping 3.2.0."""

import gzip
import json
from pathlib import Path

from pypinyin import Style, lazy_pinyin
from pypinyin.constants import PHRASES_DICT, PINYIN_DICT
from ToJyutping.Trie import root

HERE = Path(__file__).parent


def save(name, rows):
    data = json.dumps(dict(rows), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    (HERE / name).write_bytes(gzip.compress(data.encode(), mtime=0))


def jyutping(node, prefix=""):
    if node.v:
        # One entry per character. A single character can expand to several syllables.
        first = node.v[0]
        yield prefix, [first.jyutping] if len(prefix) == 1 else [part.jyutping for part in first]
    for char, child in node.items():
        yield from jyutping(child, prefix + char)


def pinyin():
    for word in [*map(chr, PINYIN_DICT), *PHRASES_DICT]:
        reading = lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, errors=list)
        if len(word) == len(reading):
            yield word, reading


if __name__ == "__main__":
    save("yue.json.gz", jyutping(root))
    save("zh.json.gz", pinyin())
