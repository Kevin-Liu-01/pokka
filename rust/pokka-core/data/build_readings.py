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


# Spoken Mainland single-char defaults where pypinyin puts a rarer/archaic reading first
# (compounds taking the secondary reading like 长大/得到/心脏/似的/一切/子弹/咀嚼 are
# already covered by zh_phrases.json.gz), plus high-frequency missing multi-char readings.
ZH_OVERRIDES: dict[str, list[str]] = {
    "谁": ["shei2"],
    "长": ["chang2"],
    "得": ["de5"],
    "脏": ["zang1"],
    "似": ["si4"],
    "切": ["qie1"],
    "弹": ["tan2"],
    "嚼": ["jiao2"],
    "没还": ["mei2", "huan2"],
    "还鞘": ["huan2", "qiao4"],
    "还我": ["huan2", "wo3"],
    "还你": ["huan2", "ni3"],
    "还他": ["huan2", "ta1"],
    "还她": ["huan2", "ta1"],
    "白切": ["bai2", "qie1"],
    "弹吉他": ["tan2", "ji2", "ta1"],
}


def pinyin():
    rows: dict[str, list[str]] = {}
    for word in [*map(chr, PINYIN_DICT), *PHRASES_DICT]:
        reading = lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True, errors=list)
        if len(word) == len(reading):
            rows[word] = reading
    rows.update(ZH_OVERRIDES)
    yield from rows.items()


if __name__ == "__main__":
    save("yue.json.gz", jyutping(root))
    save("zh.json.gz", pinyin())
