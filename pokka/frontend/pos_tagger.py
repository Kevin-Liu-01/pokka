"""Pure-Python zero-dependency Averaged Perceptron English POS tagger & Misaki heteronym resolver.

Bit-exact mirror of `rust/pokka-core/src/pos_tagger.rs` reading the same compact
`PPOS` v1 binary asset (`en_pos.bin.gz`). Uses exact int32 accumulation over int8
weights so Python and Rust (native + WASM) produce 100% identical POS tags.
"""

from __future__ import annotations

import gzip
import struct
from functools import lru_cache
from pathlib import Path

# Non-POS semantic, phonological, or weak/strong-prosody keys in Misaki dicts.
# Entries containing any of these keys are skipped to raw BPE so Prefix-LM
# handles context-dependent reduction / semantic disambiguation natively.
NON_POS_KEYS = frozenset({"STRONG", "CONSONANT", "VOWEL", "ARGUE", "DRAIN", "SEW", "None"})

_EXACT_PTB_KEYS = frozenset({"VBD", "VBN", "DT"})


def _norm_word(w: str) -> str:
    if len(w) == 4 and w.isascii() and w.isdigit():
        return "!YEAR"
    if w and w[0].isascii() and w[0].isdigit():
        return "!DIGITS"
    return w.lower()


def _word_shape(raw: str, is_start: bool) -> str:
    if len(raw) > 1:
        has_upper = False
        has_lower = False
        for ch in raw:
            if ch.isupper():
                has_upper = True
            elif ch.islower():
                has_lower = True
                break
        if has_upper and not has_lower:
            return "U"
    if raw and raw[0].isupper():
        return "S" if is_start else "T"
    return "l"


def _suffix3(s: str) -> str:
    return s[-3:] if len(s) >= 3 else s


def is_resolvable_heteronym(entry: dict) -> bool:
    """Return True if a Misaki dict entry is POS-keyed (and not semantic/phonological)."""
    for k in entry:
        if k in NON_POS_KEYS:
            return False
    return True


def resolve_en_heteronym(
    word: str,
    entry: dict[str, str | None],
    tag: str,
    next_word: str | None = None,
) -> str | None:
    """Resolve a Misaki heteronym dict using a Penn Treebank POS tag.

    Returns Misaki IPA string, or `None` to fall back to raw BPE (e.g. ALL-CAPS
    acronyms where `NOUN: None` or non-POS entries).
    """
    if not is_resolvable_heteronym(entry):
        return None

    low = word.lower()

    # `used`: /jˈust/ ONLY when immediately followed by "to" (case-insensitive);
    # otherwise /jˈuzd/ ("He used a hammer").
    if low == "used":
        key = "VBD" if (next_word is not None and next_word.lower() == "to") else "DEFAULT"
        return entry.get(key)

    # `Polish` vs `polish`: capitalized `Polish` -> /pˈOlɪʃ/ unless verb ("Polish the silver");
    # lowercase `polish` (verb or noun, e.g. "nail polish") -> /pˈɑlɪʃ/.
    if low == "polish":
        if word == "Polish" and not tag.startswith("VB"):
            return entry.get("ADJ")
        return entry.get("VERB")

    # Exact PTB tag first (VBD, VBN, DT only — intentionally excluding VBP so
    # present non-3sg "I read books" uses DEFAULT /ɹˈid/ instead of past tense!).
    if tag in _EXACT_PTB_KEYS and tag in entry:
        return entry[tag]

    # Coarse Penn Treebank -> Misaki tag mapping.
    mapped: str | None = None
    if tag.startswith("NN"):
        mapped = "NOUN"
    elif tag.startswith("VB"):
        mapped = "VERB"
    elif tag.startswith("JJ"):
        mapped = "ADJ"
    elif tag.startswith("RB"):
        mapped = "ADV"

    if mapped is not None and mapped in entry:
        return entry[mapped]

    return entry.get("DEFAULT")


class EnPosTagger:
    """Zero-dependency Averaged Perceptron English POS tagger (`PPOS` v1 format)."""

    __slots__ = ("classes", "tagdict", "weights", "_n_classes")

    def __init__(
        self,
        classes: tuple[str, ...],
        tagdict: dict[str, str],
        weights: dict[str, tuple[tuple[int, int], ...]],
    ) -> None:
        self.classes = classes
        self.tagdict = tagdict
        self.weights = weights
        self._n_classes = len(classes)

    @classmethod
    def from_bytes(cls, data: bytes) -> EnPosTagger:
        if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
            data = gzip.decompress(data)
        if len(data) < 8 or data[:4] != b"PPOS":
            raise ValueError("Invalid en_pos binary header (expected PPOS magic)")
        version, flags, n_classes = struct.unpack_from("<BBH", data, 4)
        if version != 1 or flags != 0:
            raise ValueError(f"Unsupported PPOS version={version} flags={flags}")
        pos = 8

        classes: list[str] = []
        for _ in range(n_classes):
            clen = data[pos]
            pos += 1
            classes.append(data[pos : pos + clen].decode("utf-8"))
            pos += clen

        (n_tagdict,) = struct.unpack_from("<I", data, pos)
        pos += 4
        tagdict: dict[str, str] = {}
        for _ in range(n_tagdict):
            wlen = data[pos]
            tag_idx = data[pos + 1]
            pos += 2
            word = data[pos : pos + wlen].decode("utf-8")
            pos += wlen
            tagdict[word] = classes[tag_idx]

        (n_features,) = struct.unpack_from("<I", data, pos)
        pos += 4
        weights: dict[str, tuple[tuple[int, int], ...]] = {}
        unpack_pair = struct.Struct("<Bb").unpack_from
        for _ in range(n_features):
            flen, nw = struct.unpack_from("<HB", data, pos)
            pos += 3
            feat = data[pos : pos + flen].decode("utf-8")
            pos += flen
            pairs: list[tuple[int, int]] = []
            for _ in range(nw):
                ci, w = unpack_pair(data, pos)
                pos += 2
                pairs.append((ci, w))
            weights[feat] = tuple(pairs)

        return cls(tuple(classes), tagdict, weights)

    @classmethod
    def from_file(cls, path: Path | str) -> EnPosTagger:
        return cls.from_bytes(Path(path).read_bytes())

    def tag(self, tokens: list[str]) -> list[str]:
        """Tag a sequence of English word/punctuation tokens with Penn Treebank POS tags."""
        n = len(tokens)
        if n == 0:
            return []
        classes = self.classes
        n_cls = self._n_classes
        tagdict = self.tagdict
        weights = self.weights

        raw_words = ["", ""] + tokens + ["", ""]
        context = ["-START-", "-START2-"] + [_norm_word(w) for w in tokens] + ["-END-", "-END2-"]

        prev = "-START-"
        prev2 = "-START2-"
        out: list[str] = []

        for j in range(n):
            tok = tokens[j]
            guess = tagdict.get(tok)
            if guess is None:
                i = j + 2
                w = context[i]
                w_m1 = context[i - 1]
                w_m2 = context[i - 2]
                w_p1 = context[i + 1]
                w_p2 = context[i + 2]
                s0 = _suffix3(w)
                sh = _word_shape(raw_words[i], i == 2)
                feats = (
                    "b",
                    "s0:" + s0,
                    "p0:" + (w[0] if w else ""),
                    "t1:" + prev,
                    "t2:" + prev2,
                    "t12:" + prev + " " + prev2,
                    "w0:" + w,
                    "tw:" + prev + " " + w,
                    "wm1:" + w_m1,
                    "sm1:" + _suffix3(w_m1),
                    "wm2:" + w_m2,
                    "wp1:" + w_p1,
                    "sp1:" + _suffix3(w_p1),
                    "wp2:" + w_p2,
                    "sh:" + sh,
                    "ts:" + prev + " " + s0,
                    "w-10:" + w_m1 + " " + w,
                    "w0+1:" + w + " " + w_p1,
                )
                scores = [0] * n_cls
                for f in feats:
                    wf = weights.get(f)
                    if wf is not None:
                        for ci, v in wf:
                            scores[ci] += v
                best_ci = 0
                best_s = scores[0]
                for ci in range(1, n_cls):
                    s = scores[ci]
                    if s > best_s:
                        best_s = s
                        best_ci = ci
                guess = classes[best_ci]
            out.append(guess)
            prev2 = prev
            prev = guess
        return out


@lru_cache(maxsize=4)
def load_en_pos_tagger(path_str: str) -> EnPosTagger:
    """Process-wide cached loader for `en_pos.bin.gz`."""
    return EnPosTagger.from_file(path_str)
