"""Unified Pokka v5 text normalization, phonetic routing, and dropout frontend.

Pure Python, zero GPL, zero spaCy/espeak-ng. Shared identically by Pokka v5 421M
and Pokka-Mini v5 (12L / 8L) across offline BYU RC tokenization and on-device MLX.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import unicodedata as ud
from functools import lru_cache
from pathlib import Path
from typing import Callable

import regex
from tokenizers import Tokenizer

from pokka.constants import (
    ASSET_FILES,
    LANGUAGES,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
    VARIETIES,
    VARIETY_TO_LANG,
)
from pokka.frontend.cjk import (
    ARABIC_OPTIONAL_DIACRITICS_RE,
    CONTROLS,
    JAMO,
    ONSETS,
    PINYIN,
    RIMES,
    RUNS as CJK_RUNS,
    _kana_tokens,
    fullcontext_tokens,
    has_arabic_diacritics,
    jyutping_tokens,
    phonetic_token_inventory as v4_phonetic_token_inventory,
    strip_arabic_diacritics,
)
from pokka.frontend.dictionaries import (
    EN_IPA_SET,
    EN_IPA_SYMBOLS,
    FR_IPA_SET,
    FR_IPA_SYMBOLS,
)
from pokka.frontend.normalizer import NORMALIZER_VERSION, clean_text, normalize_text

INVENTORY_VERSION = 2

# Stressed Russian Cyrillic vowel tokens (18 atomic tokens: vowel + U+0301).
RU_STRESSED_VOWELS = tuple(
    c + "\u0301" for c in "аеиоуыэюяАЕИОУЫЭЮЯ"
)

# Reserved tag prefix guard so raw text cannot inject control or phonetic tokens.
_RESERVED_RE = re.compile(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)")

# ---------------------------------------------------------------------------
# English phonetic helpers (possessives, contractions, inline IPA, idioms)
# ---------------------------------------------------------------------------

_EN_SIBILANTS = frozenset(("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"))
_EN_VOICELESS = frozenset(("p", "t", "k", "f", "θ"))

# Standard IPA -> Misaki 50-symbol canonicalization for inline `[word](/ipa/)`.
_EN_INLINE_MULTI = (
    ("tʃ", "ʧ"),
    ("t͡ʃ", "ʧ"),
    ("dʒ", "ʤ"),
    ("d͡ʒ", "ʤ"),
    ("eɪ", "A"),
    ("aɪ", "I"),
    ("oʊ", "O"),
    ("əʊ", "Q"),
    ("aʊ", "W"),
    ("ɔɪ", "Y"),
    ("ɜr", "ɜɹ"),
    ("ɜɹ", "ɜɹ"),
    ("ɝ", "ɜɹ"),
    ("ɚ", "əɹ"),
)
_EN_INLINE_CHAR = {
    "r": "ɹ",
    "g": "ɡ",
    "ɫ": "l",
    "ɨ": "ᵻ",
    "e": "ɛ",
    "o": "ɔ",
    "ɐ": "ʌ",
    "ʉ": "u",
    "ɵ": "ə",
}

# French elision prefixes split before stem lookup (longest first).
_FR_ELISIONS: tuple[tuple[str, str], ...] = (
    ("jusqu'", "ʒysk"),
    ("lorsqu'", "lɔʁsk"),
    ("puisqu'", "pɥisk"),
    ("quelqu'", "kɛlk"),
    ("qu'", "k"),
    ("l'", "l"),
    ("d'", "d"),
    ("j'", "ʒ"),
    ("n'", "n"),
    ("s'", "s"),
    ("c'", "s"),
    ("t'", "t"),
    ("m'", "m"),
)

# High-frequency French liaison trigger words left as raw BPE so Prefix-LM
# bidirectional attention produces natural liaison against a following vowel.
FR_LIAISON_SKIP = frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "un", "aux", "en", "on", "est", "sont", "était", "étaient",
    "nous", "vous", "ils", "elles", "très", "tout", "tous",
    "dans", "sans", "sous", "chez", "mais", "plus", "moins", "bien",
    "trop", "quand", "dont", "deux", "trois", "six", "dix",
    "grand", "petit", "bon",
})

# Classic French homographs with context-dependent pronunciation (e.g., noun vs 3pl verb -ent,
# fils /fis/ vs /fil/, fier /fjɛʁ/ vs /fje/, os /ɔs/ vs /o/, sens /sɑ̃s/ vs /sɑ̃/).
# Left as raw BPE so Prefix-LM disambiguates from full-sentence context.
FR_HOMOGRAPH_SKIP = frozenset({
    "fils", "sens", "os", "but", "soit", "as", "vis", "fier", "fiers", "lions",
    "couvent", "président", "résident", "parent", "violent", "négligent",
    "excellent", "content", "absent", "urgent", "portions", "éditions",
    "mentions", "convient", "affluent", "influent", "équivalent",
    "coïncident", "expédient",
})

_FR_SKIP = FR_LIAISON_SKIP | FR_HOMOGRAPH_SKIP
_FR_EUPHONIC_T_FOLLOWERS = frozenset({"il", "ils", "elle", "elles", "on"})

_FR_INLINE_CHAR = {
    "ɡ": "g",
    "ʼ": "ʔ",
    "r": "ʁ",
    "ʀ": "ʁ",
    "ɪ": "i",
    "ʊ": "u",
    "x": "ʁ",
}

# Tokenizing regexes that preserve exact spaces, punctuation, and literal <...> tags.
_EN_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"  # inline override [word](/ipa/)
    r"|<[^>\s]{1,32}>"  # angle-bracketed tag kept literal (anti-injection)
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿ]+)*"  # word (incl. contractions/hyphens)
    r"|[^A-Za-zÀ-ÖØ-öø-ÿ\[<]+"  # whitespace / punctuation run
    r"|."  # stray '[' or '<' fallback
)
_FR_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"
    r"|<[^>\s]{1,32}>"
    r"|[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+)*"
    r"|[^A-Za-zÀ-ÖØ-öø-ÿŒœÆæ\[<]+"
    r"|."
)
_RU_WORD_RE = re.compile(r"([А-Яа-яЁё]+(?:\u0301[А-Яа-яЁё]*)*)|([^А-Яа-яЁё]+)")
_RU_VOWELS = frozenset("аеиоуыэюяёАЕИОУЫЭЮЯЁ")
_OVERRIDE_PARSE_RE = re.compile(r"^\[([^\[\]]+)\]\(/([^/]+)/\)$")


def phonetic_token_inventory() -> dict[str, list[str]]:
    """Return all v5 phonetic tokens grouped by language (v4 CJK + v5 EN/FR)."""
    inv = v4_phonetic_token_inventory()
    inv["en"] = [f"<en:{s}>" for s in EN_IPA_SYMBOLS]
    inv["fr"] = [f"<fr:{s}>" for s in FR_IPA_SYMBOLS]
    return inv


def v5_added_phonetic_tokens() -> list[str]:
    """Phonetic tokens added in v5 (not present in v4)."""
    return [f"<en:{s}>" for s in EN_IPA_SYMBOLS] + [f"<fr:{s}>" for s in FR_IPA_SYMBOLS]


def all_phonetic_tokens() -> list[str]:
    return [tok for group in phonetic_token_inventory().values() for tok in group]


def _canonicalize_en_ipa(raw_ipa: str) -> list[str]:
    s = raw_ipa.strip().strip("/[]").replace(".", "").replace(" ", "")
    if not s:
        return []
    for src, dst in _EN_INLINE_MULTI:
        s = s.replace(src, dst)
    out: list[str] = []
    for ch in s:
        ch = _EN_INLINE_CHAR.get(ch, ch)
        if ch not in EN_IPA_SET:
            return []
        out.append(ch)
    return out


def _canonicalize_fr_ipa(raw_ipa: str) -> list[str]:
    s = raw_ipa.strip().strip("/[]").replace("ˈ", "").replace("ˌ", "").replace(".", "").replace(" ", "")
    if not s:
        return []
    s = ud.normalize("NFD", s)
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = _FR_INLINE_CHAR.get(s[i], s[i])
        if i + 1 < len(s) and s[i + 1] == "\u0303":
            nasal = ch + "\u0303"
            if nasal not in FR_IPA_SET:
                return []
            out.append(nasal)
            i += 2
            continue
        if ch not in FR_IPA_SET:
            return []
        out.append(ch)
        i += 1
    return out


def _split_fr_ipa_symbols(ipa: str) -> list[str]:
    """Split a pre-normalized French IPA string into FR_IPA_SET atomic symbols."""
    out: list[str] = []
    i = 0
    n = len(ipa)
    while i < n:
        if i + 1 < n and ipa[i + 1] == "\u0303":
            sym = ipa[i : i + 2]
            if sym in FR_IPA_SET:
                out.append(sym)
            i += 2
        else:
            if ipa[i] in FR_IPA_SET:
                out.append(ipa[i])
            i += 1
    return out


def _en_plural_or_possessive_suffix(stem_ipa: str) -> str:
    if not stem_ipa:
        return "z"
    last = stem_ipa[-1]
    if last in _EN_SIBILANTS:
        return "ɪz"
    if last in _EN_VOICELESS:
        return "s"
    return "z"


@lru_cache(maxsize=16)
def _load_gz_json(path_str: str) -> dict:
    with gzip.open(path_str, "rt", encoding="utf-8") as f:
        return json.load(f)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cjk_segments(lang: str, text: str, overrides: bool):
    run = CJK_RUNS.get(lang)
    if not run:
        yield "literal", text
        return
    cursor = 0
    pattern = {
        "zh": r"[a-züê:]+[1-5]",
        "yue": r"[a-z]+[1-6]",
        "ja": r"[ぁ-ゖァ-ヺー]+",
    }.get(lang)
    for match in run.finditer(text):
        if match.start() < cursor:
            continue
        yield "literal", text[cursor : match.start()]
        cursor = match.end()
        override = (
            re.match(r"\[(" + pattern + r")\]", text[cursor:])
            if overrides and pattern
            else None
        )
        if override:
            if len(match[0]) > 1:
                yield lang, match[0][:-1]
            yield "override", (match[0][-1], override[1])
            cursor += override.end()
        else:
            yield lang, match[0]
    yield "literal", text[cursor:]


# ---------------------------------------------------------------------------
# Lightweight language="auto" detector (zero heavy dependencies, <0.05 ms)
# ---------------------------------------------------------------------------

_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(("the", "and", "that", "have", "with", "this", "from", "they", "would", "there")),
    "fr": frozenset(("les", "des", "une", "dans", "pour", "avec", "est", "sont", "mais", "nous", "vous", "c'est")),
    "es": frozenset(("que", "los", "las", "una", "para", "con", "por", "como", "pero", "más", "está")),
    "de": frozenset(("der", "die", "das", "und", "ist", "nicht", "ich", "ein", "eine", "mit", "auf", "für")),
    "it": frozenset(("che", "non", "per", "una", "sono", "con", "della", "anche", "questo", "gli")),
    "pt": frozenset(("que", "não", "para", "com", "uma", "por", "mais", "como", "está", "você", "são")),
    "nl": frozenset(("het", "een", "van", "dat", "niet", "voor", "zijn", "maar", "met", "ook", "naar")),
    "pl": frozenset(("nie", "się", "jest", "jak", "ale", "tylko", "przez", "tego", "może", "bardzo")),
    "cs": frozenset(("jsem", "jsou", "není", "ale", "jako", "také", "který", "nebo", "byl", "před")),
    "sv": frozenset(("och", "att", "det", "som", "inte", "för", "med", "har", "den", "till", "var")),
    "tr": frozenset(("bir", "ve", "bu", "için", "ile", "olan", "daha", "gibi", "ama", "çok")),
    "id": frozenset(("yang", "dan", "ini", "untuk", "dengan", "tidak", "dari", "pada", "adalah", "akan")),
    "vi": frozenset(("của", "không", "những", "được", "trong", "người", "này", "một", "các", "với")),
}

_LATIN_DIACRITIC_HINTS = (
    ("vi", set("ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")),
    ("pl", set("ąćęłńśźż")),
    ("cs", set("čďěňřšťůž")),
    ("tr", set("ğışİ")),
    ("sv", set("åäö")),
    ("de", set("ßäöü")),
    ("pt", set("ãõç")),
    ("es", set("ñ¿¡")),
    ("fr", set("œçàèùêîôû")),
)


def detect_language(text: str, default: str = "en") -> str:
    """Fast heuristic language detector over the 25 Pokka v5 languages."""
    if not text or not text.strip():
        return default
    # 1. Script-unique languages first.
    counts = {
        "hangul": len(regex.findall(r"[\p{Script=Hangul}]", text)),
        "kana": len(regex.findall(r"[\p{Script=Hiragana}\p{Script=Katakana}]", text)),
        "han": len(regex.findall(r"[\p{Script=Han}]", text)),
        "cyrillic": len(regex.findall(r"[\p{Script=Cyrillic}]", text)),
        "arabic": len(regex.findall(r"[\p{Script=Arabic}]", text)),
        "deva": len(regex.findall(r"[\p{Script=Devanagari}]", text)),
        "bengali": len(regex.findall(r"[\p{Script=Bengali}]", text)),
        "thai": len(regex.findall(r"[\p{Script=Thai}]", text)),
        "latin": len(regex.findall(r"[\p{Script=Latin}]", text)),
    }
    if counts["hangul"] >= 2:
        return "ko"
    if counts["kana"] >= 1:
        return "ja"
    if counts["thai"] >= 2:
        return "th"
    if counts["deva"] >= 2:
        return "hi"
    if counts["bengali"] >= 2:
        return "bn"
    if counts["han"] >= 2 and counts["han"] >= counts["latin"]:
        # Distinguish Cantonese markers from Mandarin.
        if any(c in text for c in "嘅喺唔咗佢哋嘢畀係咁"):
            return "yue"
        return "zh"
    if counts["cyrillic"] >= 2 and counts["cyrillic"] >= counts["latin"]:
        if any(c in text.lower() for c in "іїєґ"):
            return "uk"
        return "ru"
    if counts["arabic"] >= 2 and counts["arabic"] >= counts["latin"]:
        if any(c in text for c in "ٹڈڑںےھہ"):
            return "ur"
        if any(c in text for c in "پچژگکی"):
            return "fa"
        return "ar"

    # 2. Latin-script languages: stopwords + distinctive diacritics.
    lower = text.lower()
    words = set(re.findall(r"[a-zà-öø-ÿœæ']+", lower))
    scores: dict[str, float] = {lang: 0.0 for lang in _LATIN_STOPWORDS}
    for lang, sw in _LATIN_STOPWORDS.items():
        scores[lang] += 2.0 * len(words & sw)
    chars = set(lower)
    for lang, hints in _LATIN_DIACRITIC_HINTS:
        hit = len(chars & hints)
        if hit:
            scores[lang] += 1.5 * hit
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_lang if best_score > 0 else default


# ---------------------------------------------------------------------------
# Main PokkaV5Frontend class
# ---------------------------------------------------------------------------


class PokkaV5Frontend:
    """Unified Pokka v5 frontend (normalizer + EN/FR/RU/AR/CJK G2P + 12,160-ID BPE)."""

    def __init__(
        self,
        tokenizer_path: Path | str = V5_TOKENIZER_PATH,
        pin_path: Path | str | None = None,
        assets_dir: Path | str | None = None,
        *,
        verify_pin: bool = True,
        g2p_backend: str = "pypinyin_phrase",
        g2pw_model_dir: str | None = None,
        g2pw_tokenizer_dir: str | None = None,
        ja_backend: str = "pyopenjtalk",
        ar_diacritizer: Callable[[str], str] | None = None,
    ):
        path = Path(tokenizer_path)
        pin = Path(pin_path) if pin_path else path.with_name(V5_FRONTEND_PIN_PATH.name)
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else (path.parent / "assets" if (path.parent / "assets").is_dir() else V5_ASSETS_DIR)
        )
        data = path.read_bytes()
        pin_obj = json.loads(pin.read_text()) if pin.exists() else None
        if verify_pin and pin_obj is not None:
            if hashlib.sha256(data).hexdigest() != pin_obj["tokenizer_sha256"]:
                raise ValueError(f"Tokenizer SHA-256 mismatch for {path}")
            if pin_obj.get("normalizer_version") != NORMALIZER_VERSION:
                raise ValueError(
                    f"Normalizer version mismatch: expected {pin_obj.get('normalizer_version')}, "
                    f"got {NORMALIZER_VERSION}"
                )
            for key, expected_sha in (pin_obj.get("asset_sha256") or {}).items():
                asset_path = self.assets_dir / ASSET_FILES[key]
                if not asset_path.exists():
                    raise FileNotFoundError(f"Missing pinned asset: {asset_path}")
                actual_sha = _sha256_file(asset_path)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Asset SHA-256 mismatch for {key} ({asset_path}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

        self.tokenizer = Tokenizer.from_str(data.decode())
        self.vocab_size = self.tokenizer.get_vocab_size()
        vocab = self.tokenizer.get_vocab()
        self.lang_token_ids = {l: vocab[f"<|lang:{l}|>"] for l in LANGUAGES}
        self.variety_token_ids = {v: vocab[f"<|var:{v}|>"] for v in VARIETIES}
        self.units = {u: vocab[u] for u in all_phonetic_tokens()}

        self.g2p_backend = g2p_backend.lower()
        if self.g2p_backend not in {"pypinyin_phrase", "g2pw", "pypinyin"}:
            raise ValueError(f"Unknown zh g2p_backend: {g2p_backend!r}")
        if ja_backend not in {"pyopenjtalk", "g2p", "fugashi"}:
            raise ValueError(f"Unknown ja_backend: {ja_backend!r}")
        self.ja_backend = ja_backend
        self.model_dir = g2pw_model_dir or os.getenv("POKKA_G2PW_MODEL_DIR")
        self.tokenizer_dir = g2pw_tokenizer_dir or os.getenv("POKKA_G2PW_TOKENIZER_DIR")
        self.ar_diacritizer = ar_diacritizer
        self._converter = None
        self._tagger = None

        # Lazy-loaded Stage 1 dictionaries (cached process-wide by path).
        self._en_us: dict | None = None
        self._en_gb: dict | None = None
        self._en_us_multi: dict[str, str] | None = None
        self._en_gb_multi: dict[str, str] | None = None
        self._fr_ipa: dict[str, str] | None = None
        self._ru_stress: dict[str, int] | None = None
        self._zh_phrases: dict[str, str] | None = None
        self._zh_max_len: int = 5

    # ---- Lazy dictionary loaders ----

    def _get_en_dict(self, variety: str | None) -> tuple[dict, dict[str, str]]:
        use_gb = variety in ("en-GB", "en-AU")
        if use_gb:
            if self._en_gb is None:
                d = _load_gz_json(str((self.assets_dir / ASSET_FILES["en_gb"]).resolve()))
                self._en_gb = d
                self._en_gb_multi = {k.lower(): v for k, v in d.items() if " " in k and isinstance(v, str)}
            return self._en_gb, self._en_gb_multi  # type: ignore[return-value]
        if self._en_us is None:
            d = _load_gz_json(str((self.assets_dir / ASSET_FILES["en_us"]).resolve()))
            self._en_us = d
            self._en_us_multi = {k.lower(): v for k, v in d.items() if " " in k and isinstance(v, str)}
        return self._en_us, self._en_us_multi  # type: ignore[return-value]

    def _get_fr_dict(self) -> dict[str, str]:
        if self._fr_ipa is None:
            self._fr_ipa = _load_gz_json(str((self.assets_dir / ASSET_FILES["fr_ipa"]).resolve()))
        return self._fr_ipa

    def _get_ru_dict(self) -> dict[str, int]:
        if self._ru_stress is None:
            self._ru_stress = _load_gz_json(str((self.assets_dir / ASSET_FILES["ru_stress"]).resolve()))
        return self._ru_stress

    def _get_zh_phrases(self) -> dict[str, str]:
        if self._zh_phrases is None:
            self._zh_phrases = _load_gz_json(str((self.assets_dir / ASSET_FILES["zh_phrases"]).resolve()))
            self._zh_max_len = max((len(k) for k in self._zh_phrases), default=5)
        return self._zh_phrases

    # ---- Low-level BPE literal helper ----

    def _literal(self, text: str) -> list[int]:
        if not text:
            return []
        parts = re.split("(<)", text) if _RESERVED_RE.search(text) else [text]
        return [
            i
            for part in parts
            if part
            for i in self.tokenizer.encode(part, add_special_tokens=False).ids
        ]

    # ---- English phonetic routing ----

    def _lookup_en_word(self, word: str, lex: dict) -> str | None:
        """Return Misaki IPA string for unambiguous English word, or None (heteronym / OOV)."""
        # 1. Check exact case first (important for NASA, NATO, Polish, I've).
        val = lex.get(word)
        low = word.lower()
        low_val = lex.get(low) if low != word else val

        # Automatic heteronym skip: if EITHER exact or lowercase entry is a dict, skip!
        if isinstance(val, dict) or isinstance(low_val, dict):
            return None
        if isinstance(val, str):
            return val
        if isinstance(low_val, str):
            return low_val

        # 2. Possessive 's rule (e.g., colonel's, Worcestershire's).
        if low.endswith("'s") and len(low) > 2:
            stem = word[:-2]
            stem_ipa = self._lookup_en_word(stem, lex)
            if stem_ipa is not None:
                return stem_ipa + _en_plural_or_possessive_suffix(stem_ipa)
            return None

        # 3. Common contractions fallback if not directly listed.
        for suf, phone in (("'ll", "l"), ("'d", "d"), ("'ve", "v")):
            if low.endswith(suf) and len(low) > len(suf):
                stem_ipa = self._lookup_en_word(word[: -len(suf)], lex)
                if stem_ipa is not None:
                    return stem_ipa + phone
                return None

        # 5. Hyphenated compounds (e.g., twenty-five, eighty-two).
        if "-" in word:
            parts = word.split("-")
            if all(parts):
                sub_ipas = [self._lookup_en_word(p, lex) for p in parts]
                if all(s is not None for s in sub_ipas):
                    return " ".join(sub_ipas)  # type: ignore[arg-type]
        return None

    def _en_ipa_to_ids(self, ipa: str) -> list[int]:
        ids: list[int] = []
        space_ids: list[int] | None = None
        for ch in ipa:
            if ch == " ":
                if space_ids is None:
                    space_ids = self._literal(" ")
                ids.extend(space_ids)
            elif ch in EN_IPA_SET:
                ids.append(self.units[f"<en:{ch}>"])
        return ids

    def _encode_en_chunks(
        self,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        """Return per-chunk `(phon_ids, raw_ids, is_droppable)` for EN text.

        Preserves every whitespace and punctuation character verbatim.
        """
        rand = rng if rng is not None else random
        lex, multi = self._get_en_dict(variety)
        norm = normalize_text(
            text,
            "en",
            en_known_words=lex,
            variety=variety,
            preserve_overrides=allow_overrides,
        )
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]

        tokens = _EN_ITEM_RE.findall(norm)
        chunks: list[tuple[str, list[int] | None, bool]] = []
        # Each entry: (raw_text, phon_ids_or_None, is_droppable)
        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            # Inline override [word](/ipa/)
            if allow_overrides and tok.startswith("["):
                m = _OVERRIDE_PARSE_RE.match(tok)
                if m:
                    syms = _canonicalize_en_ipa(m.group(2))
                    if syms:
                        chunks.append(
                            (m.group(1), [self.units[f"<en:{s}>"] for s in syms], False)
                        )
                    else:
                        chunks.append((m.group(1), None, False))
                    i += 1
                    continue
            # Check multi-word idioms (3 words, then 2 words) when separated by single space.
            if tok[0].isalpha():
                matched_multi = False
                for k_words in (3, 2):
                    end_idx = i + 2 * k_words - 1
                    if end_idx <= n:
                        span_toks = tokens[i:end_idx]
                        if all(
                            span_toks[j] == " " for j in range(1, len(span_toks), 2)
                        ) and all(
                            span_toks[j][0].isalpha() for j in range(0, len(span_toks), 2)
                        ):
                            phrase = "".join(span_toks)
                            ipa = multi.get(phrase.lower())
                            if ipa:
                                dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                                chunks.append(
                                    (phrase, None if dropped else self._en_ipa_to_ids(ipa), True)
                                )
                                i = end_idx
                                matched_multi = True
                                break
                if matched_multi:
                    continue

                ipa = self._lookup_en_word(tok, lex)
                if ipa:
                    dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                    chunks.append(
                        (tok, None if dropped else self._en_ipa_to_ids(ipa), True)
                    )
                else:
                    chunks.append((tok, None, False))
            else:
                chunks.append((tok, None, False))
            i += 1

        return self._pack_chunks(chunks)

    # ---- French phonetic routing ----

    def _lookup_fr_word(self, word: str, lex: dict[str, str]) -> list[str] | None:
        """Return list of FR_IPA_SET symbols for unambiguous French word, or None."""
        # Exact-case lookup for single letters so uppercase initialisms ("S N C F") emit
        # French letter names while lowercase 'y' emits /i/ and stray lowercase letters skip.
        if len(word) == 1:
            ipa = lex.get(word)
            return _split_fr_ipa_symbols(ipa) if ipa else None

        low = word.lower()
        # Liaison triggers & homographs stay raw BPE for Prefix-LM disambiguation.
        if low in _FR_SKIP:
            return None
        # Direct lookup first.
        ipa = lex.get(low)
        if ipa:
            return _split_fr_ipa_symbols(ipa)

        # Elision splitting (l', d', j', n', s', c', t', m', qu', jusqu', etc.).
        for prefix, pref_ipa in _FR_ELISIONS:
            if low.startswith(prefix) and len(low) > len(prefix):
                stem = low[len(prefix) :]
                if stem in _FR_SKIP:
                    return None
                stem_ipa = lex.get(stem)
                if stem_ipa:
                    return _split_fr_ipa_symbols(pref_ipa) + _split_fr_ipa_symbols(stem_ipa)
                return None

        # Hyphenated French compounds (e.g., trente-sept, peut-être, a-t-il, va-t-elle).
        if "-" in low:
            parts = low.split("-")
            if all(parts) and not any(p in _FR_SKIP for p in parts):
                sub: list[list[str] | None] = []
                for idx, p in enumerate(parts):
                    # Euphonic '-t-' in inverted questions (a-t-il, va-t-elle, parle-t-on) -> /t/
                    if (
                        p == "t"
                        and 0 < idx < len(parts) - 1
                        and parts[idx + 1] in _FR_EUPHONIC_T_FOLLOWERS
                    ):
                        sub.append(["t"])
                    else:
                        sub.append(self._lookup_fr_word(p, lex))
                if all(s is not None for s in sub):
                    out: list[str] = []
                    for idx, s in enumerate(sub):
                        if idx > 0:
                            out.append(" ")
                        out.extend(s)  # type: ignore[arg-type]
                    return out
        return None

    def _fr_syms_to_ids(self, syms: list[str]) -> list[int]:
        ids: list[int] = []
        space_ids: list[int] | None = None
        for sym in syms:
            if sym == " ":
                if space_ids is None:
                    space_ids = self._literal(" ")
                ids.extend(space_ids)
            elif sym in FR_IPA_SET:
                ids.append(self.units[f"<fr:{sym}>"])
        return ids

    def _encode_fr_chunks(
        self,
        text: str,
        *,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        rand = rng if rng is not None else random
        lex = self._get_fr_dict()
        norm = normalize_text(text, "fr", preserve_overrides=allow_overrides)
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]

        tokens = _FR_ITEM_RE.findall(norm)
        chunks: list[tuple[str, list[int] | None, bool]] = []
        for tok in tokens:
            if allow_overrides and tok.startswith("["):
                m = _OVERRIDE_PARSE_RE.match(tok)
                if m:
                    syms = _canonicalize_fr_ipa(m.group(2))
                    if syms:
                        chunks.append((m.group(1), self._fr_syms_to_ids(syms), False))
                    else:
                        chunks.append((m.group(1), None, False))
                    continue
            if tok[0].isalpha():
                syms = self._lookup_fr_word(tok, lex)
                if syms:
                    dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                    chunks.append(
                        (tok, None if dropped else self._fr_syms_to_ids(syms), True)
                    )
                else:
                    chunks.append((tok, None, False))
            else:
                chunks.append((tok, None, False))
        return self._pack_chunks(chunks)

    # ---- Russian lexical stress marking ----

    def apply_russian_stress(
        self,
        text: str,
        *,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> str:
        """Insert acute stress (U+0301) on unambiguous Russian words (preserving case)."""
        rand = rng if rng is not None else random
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            return text
        stress_dict = self._get_ru_dict()
        out: list[str] = []
        for m in _RU_WORD_RE.finditer(text):
            word = m.group(1)
            if word is None:
                out.append(m.group(2))
                continue
            if "\u0301" in word or "ё" in word.lower():
                out.append(word)
                continue
            idx = stress_dict.get(word.lower())
            if idx is not None and 0 <= idx < len(word):
                if word_drop_prob > 0.0 and rand.random() < word_drop_prob:
                    out.append(word)
                else:
                    out.append(word[: idx + 1] + "\u0301" + word[idx + 1 :])
            else:
                out.append(word)
        return "".join(out)

    def _encode_ru_chunks(
        self,
        text: str,
        *,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        """Return per-word `(stressed_ids, unstressed_ids, is_droppable)` for RU."""
        rand = rng if rng is not None else random
        norm = normalize_text(text, "ru")
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]
        stress_dict = self._get_ru_dict()
        # Attach leading space to each Russian word so BPE word-initial 'Ġ' merges cleanly!
        pieces = re.findall(r"(?: ?[А-Яа-яЁё]+(?:\u0301[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)", norm)
        out: list[tuple[list[int], list[int], bool]] = []
        for piece in pieces:
            lead = " " if piece.startswith(" ") else ""
            word = piece[1:] if lead else piece
            if word and word[0].isalpha() and "\u0301" not in word and "ё" not in word.lower():
                idx = stress_dict.get(word.lower())
                if idx is not None and 0 <= idx < len(word):
                    stressed = lead + word[: idx + 1] + "\u0301" + word[idx + 1 :]
                    raw_ids = self._literal(piece)
                    if word_drop_prob > 0.0 and rand.random() < word_drop_prob:
                        out.append((raw_ids, raw_ids, True))
                    else:
                        out.append((self._literal(stressed), raw_ids, True))
                    continue
            raw_ids = self._literal(piece)
            out.append((raw_ids, raw_ids, False))
        return out

    def _pack_chunks(
        self, chunks: list[tuple[str, list[int] | None, bool]]
    ) -> list[tuple[list[int], list[int], bool]]:
        """Coalesce adjacent literal pieces while preserving per-word raw/phon pairs."""
        # Attach a single preceding space to a droppable phonetic word's raw_ids so
        # swapping phon -> raw yields natural ByteLevel BPE ('Ġword') with zero space bugs!
        packed: list[tuple[list[int], list[int], bool]] = []
        lit_buf: list[str] = []

        def flush_lit() -> None:
            if lit_buf:
                ids = self._literal("".join(lit_buf))
                if ids:
                    packed.append((ids, ids, False))
                lit_buf.clear()

        for raw_txt, phon_ids, droppable in chunks:
            if phon_ids is None:
                lit_buf.append(raw_txt)
            else:
                # If lit_buf ends with a single space, attach that space to this word's chunk:
                # phon_ids = literal(" ") + phon_ids; raw_ids = literal(" " + raw_txt)
                if lit_buf and lit_buf[-1] == " ":
                    lit_buf.pop()
                    flush_lit()
                    p_ids = self._literal(" ") + phon_ids
                    r_ids = self._literal(" " + raw_txt)
                elif lit_buf and lit_buf[-1].endswith(" "):
                    prefix_no_sp = lit_buf[-1][:-1]
                    lit_buf[-1] = prefix_no_sp
                    flush_lit()
                    p_ids = self._literal(" ") + phon_ids
                    r_ids = self._literal(" " + raw_txt)
                else:
                    flush_lit()
                    p_ids = phon_ids
                    r_ids = self._literal(raw_txt)
                packed.append((p_ids, r_ids, droppable))
        flush_lit()
        return packed

    # ---- Mandarin lightweight phrase-segmented pypinyin + offline g2pW ----

    def _zh_phrase_segment(self, span: str) -> list[str]:
        """Forward Maximum Matching segmentation using bundled zh_phrases + pypinyin fallback."""
        from pypinyin import Style, lazy_pinyin

        phrases = self._get_zh_phrases()
        max_len = self._zh_max_len
        out: list[str] = []
        i = 0
        n = len(span)
        unmatched_start = -1

        def flush_unmatched(end: int) -> None:
            nonlocal unmatched_start
            if unmatched_start >= 0:
                sub = span[unmatched_start:end]
                out.extend(
                    lazy_pinyin(
                        sub,
                        style=Style.TONE3,
                        neutral_tone_with_five=True,
                        errors=lambda s: list(s),
                    )
                )
                unmatched_start = -1

        while i < n:
            matched = None
            upper = min(max_len, n - i)
            for length in range(upper, 1, -1):
                cand = span[i : i + length]
                py = phrases.get(cand)
                if py is not None:
                    matched = (length, py)
                    break
            if matched is not None:
                flush_unmatched(i)
                length, py = matched
                out.extend(py.split())
                i += length
            else:
                if unmatched_start < 0:
                    unmatched_start = i
                i += 1
        flush_unmatched(n)
        return out

    def _zh_rows(self, spans: list[str]) -> list[list[str | None]]:
        if self.g2p_backend == "pypinyin_phrase":
            return [self._zh_phrase_segment(s) for s in spans]
        if self.g2p_backend == "pypinyin":
            return [[None] * len(s) for s in spans]
        if self._converter is None:
            from g2pw import G2PWConverter

            kwargs: dict[str, object] = {}
            if self.model_dir:
                if not (Path(self.model_dir) / "version").is_file():
                    raise FileNotFoundError(
                        f"Incomplete g2pW model directory: {self.model_dir}"
                    )
                kwargs["model_dir"] = str(self.model_dir)
            if self.tokenizer_dir:
                kwargs["model_source"] = str(self.tokenizer_dir)
            req_device = os.getenv("POKKA_G2PW_DEVICE", "auto").lower()
            if req_device != "cpu":
                try:
                    import onnxruntime as ort
                    import torch

                    if (
                        "CUDAExecutionProvider" in ort.get_available_providers()
                        and torch.cuda.is_available()
                    ):
                        kwargs["use_cuda"] = True
                except Exception:
                    if req_device == "cuda":
                        raise
                if req_device == "cuda" and not kwargs.get("use_cuda"):
                    raise RuntimeError(
                        "POKKA_G2PW_DEVICE=cuda requested, but CUDAExecutionProvider or CUDA GPU is unavailable"
                    )
            self._converter = G2PWConverter(
                style="pinyin", enable_non_tradional_chinese=True, **kwargs
            )
            if req_device == "cuda":
                sess = getattr(self._converter, "session_g2pw", None)
                active = sess.get_providers() if sess is not None else []
                if "CUDAExecutionProvider" not in active:
                    raise RuntimeError(
                        f"POKKA_G2PW_DEVICE=cuda requested, but g2pW fell back to {active}"
                    )
            self._converter.num_workers = 0
            zh_bs = os.getenv("POKKA_G2PW_BATCH_SIZE")
            if zh_bs:
                self._converter.batch_size = int(zh_bs)
        return self._converter(spans)

    def _cjk_reading(self, lang: str, raw: str, reading: str | None) -> list[int]:
        if lang == "zh":
            m = re.fullmatch(
                r"([a-züê]+)([1-5])",
                (reading or "").replace("u:", "ü").replace("v", "ü"),
            )
            units = [f"<zh:{m[1]}>", f"<zh:t{m[2]}>"] if m else []
        elif lang == "yue":
            units = jyutping_tokens(reading)
        else:
            units = _kana_tokens(reading or "")
        return (
            [self.units[u] for u in units]
            if units and all(u in self.units for u in units)
            else self._literal(raw)
        )

    def _japanese(self, span: str) -> list[int]:
        if self.ja_backend == "fugashi":
            import fugashi

            if self._tagger is None:
                self._tagger = fugashi.Tagger()
            return [
                i
                for w in self._tagger(span)
                for i in self._cjk_reading(
                    "ja", w.surface, w.feature.pron or w.feature.kana or w.surface
                )
            ]
        import pyopenjtalk

        if self.ja_backend == "g2p":
            return self._cjk_reading("ja", span, pyopenjtalk.g2p(span, kana=True))
        try:
            tokens = fullcontext_tokens(pyopenjtalk.extract_fullcontext(span))
        except KeyError:
            tokens = []
        if not tokens:
            return self._cjk_reading("ja", span, pyopenjtalk.g2p(span, kana=True))
        return [self.units[u] for u in tokens]

    # ---- Public API ----

    def encode_with_word_spans(
        self,
        language: str,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
    ) -> tuple[list[int], list[int], list[tuple[int, int, bool]]]:
        """Encode EN/FR/RU body (no prefix) returning `(phon_ids, raw_ids, spans)`.

        Each span is `(phon_len, raw_len, is_droppable)`, enabling O(1) exact
        word-level & sentence-level dropout during training without reloading dicts.
        """
        if language == "en":
            chunks = self._encode_en_chunks(
                text, variety=variety, allow_overrides=allow_overrides
            )
        elif language == "fr":
            chunks = self._encode_fr_chunks(text, allow_overrides=allow_overrides)
        elif language == "ru":
            chunks = self._encode_ru_chunks(text)
        else:
            raise ValueError(f"encode_with_word_spans only supports en/fr/ru, got {language!r}")

        phon_ids: list[int] = []
        raw_ids: list[int] = []
        spans: list[tuple[int, int, bool]] = []
        for p_ids, r_ids, droppable in chunks:
            phon_ids.extend(p_ids)
            raw_ids.extend(r_ids)
            spans.append((len(p_ids), len(r_ids), droppable))
        return phon_ids, raw_ids, spans

    def encode_batch(
        self,
        language: str,
        texts: list[str],
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        batch_size: int = 128,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        ar_strip_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[list[int]]:
        """Encode a batch of texts into v5 token IDs prefixed with `<|lang:*|>` (+ optional `<|var:*|>`)."""
        if language == "auto":
            return [
                self.encode(
                    "auto",
                    t,
                    variety=variety,
                    allow_overrides=allow_overrides,
                    word_drop_prob=word_drop_prob,
                    sent_drop_prob=sent_drop_prob,
                    ar_strip_prob=ar_strip_prob,
                    rng=rng,
                )
                for t in texts
            ]
        if language not in self.lang_token_ids or batch_size < 1:
            raise ValueError(f"Invalid language {language!r} or batch size {batch_size}")
        prefix = [self.lang_token_ids[language]]
        if variety is not None:
            if VARIETY_TO_LANG.get(variety) != language:
                raise ValueError(f"Invalid variety {variety!r} for {language}")
            prefix.append(self.variety_token_ids[variety])

        rand = rng if rng is not None else random

        # 1. English & French: lexicon IPA + punctuation preservation + dropout.
        if language == "en":
            out = []
            for t in texts:
                chunks = self._encode_en_chunks(
                    t,
                    variety=variety,
                    allow_overrides=allow_overrides,
                    word_drop_prob=word_drop_prob,
                    sent_drop_prob=sent_drop_prob,
                    rng=rand,
                )
                ids = prefix.copy()
                for p_ids, _, _ in chunks:
                    ids.extend(p_ids)
                out.append(ids)
            return out

        if language == "fr":
            out = []
            for t in texts:
                chunks = self._encode_fr_chunks(
                    t,
                    allow_overrides=allow_overrides,
                    word_drop_prob=word_drop_prob,
                    sent_drop_prob=sent_drop_prob,
                    rng=rand,
                )
                ids = prefix.copy()
                for p_ids, _, _ in chunks:
                    ids.extend(p_ids)
                out.append(ids)
            return out

        # 2. Russian: static lexical stress marking + unstressed dropout.
        if language == "ru":
            out = []
            for t in texts:
                chunks = self._encode_ru_chunks(
                    t,
                    word_drop_prob=word_drop_prob,
                    sent_drop_prob=sent_drop_prob,
                    rng=rand,
                )
                ids = prefix.copy()
                for p_ids, _, _ in chunks:
                    ids.extend(p_ids)
                out.append(ids)
            return out

        # 3. Arabic: variety-aware diacritization (ar-MSA vocalized / optional CATT; dialects raw).
        if language == "ar":
            out = []
            for t in texts:
                norm = normalize_text(t, "ar")
                if variety == "ar-MSA":
                    if (
                        self.ar_diacritizer is not None
                        and norm
                        and not has_arabic_diacritics(norm)
                    ):
                        norm = self.ar_diacritizer(norm)
                    if ar_strip_prob > 0.0 and has_arabic_diacritics(norm):
                        if rand.random() < ar_strip_prob:
                            norm = strip_arabic_diacritics(norm)
                out.append(prefix + self._literal(norm))
            return out

        # 4. CJK phonetic languages (zh, yue, ja, ko).
        if language in CJK_RUNS:
            plans = [
                list(
                    _cjk_segments(
                        language,
                        normalize_text(t, language, preserve_overrides=allow_overrides),
                        allow_overrides,
                    )
                )
                for t in texts
            ]
            spans = [s for plan in plans for kind, s in plan if kind == "zh"]
            rows = (
                row
                for i in range(0, len(spans), batch_size)
                for row in self._zh_rows(spans[i : i + batch_size])
            )
            to_jyutping = None
            if language == "yue":
                import ToJyutping as to_jyutping

            result: list[list[int]] = []
            for plan in plans:
                ids = prefix.copy()
                for kind, span in plan:
                    if kind == "literal":
                        ids.extend(self._literal(span))
                    elif kind == "override":
                        ids.extend(self._cjk_reading(language, *span))
                    elif kind == "zh":
                        row = next(rows)
                        if None in row:
                            fallback = self._zh_phrase_segment(span)
                            row = [r or f for r, f in zip(row, fallback, strict=True)]
                        for c, reading in zip(span, row, strict=True):
                            ids.extend(self._cjk_reading(kind, c, reading))
                    elif kind == "yue":
                        for raw, reading in to_jyutping.get_jyutping_list(span):
                            units = [jyutping_tokens(s) for s in (reading or "").split()]
                            if units and all(units):
                                ids.extend(
                                    self.units[u] for syllable in units for u in syllable
                                )
                            else:
                                ids.extend(self._literal(raw))
                    elif kind == "ja":
                        ids.extend(self._japanese(span))
                    else:
                        for c in ud.normalize("NFKD", span):
                            if c in JAMO:
                                ids.append(self.units[f"<ko:{JAMO[c]}:{c}>"])
                            else:
                                ids.extend(self._literal(c))
                result.append(ids)
            return result

        # 5. Transparent 17 languages: normalized raw BPE (fast batched path).
        cleaned = [normalize_text(t, language) for t in texts]
        fast_idx = [
            i for i, s in enumerate(cleaned) if s and not _RESERVED_RE.search(s)
        ]
        fast_enc = (
            self.tokenizer.encode_batch(
                [cleaned[i] for i in fast_idx], add_special_tokens=False
            )
            if fast_idx
            else []
        )
        result = [None] * len(cleaned)  # type: ignore[list-item]
        for i, enc in zip(fast_idx, fast_enc, strict=True):
            result[i] = prefix + enc.ids
        for i, s in enumerate(cleaned):
            if result[i] is None:
                result[i] = prefix + self._literal(s) if s else prefix.copy()
        return result

    def encode(
        self,
        language: str,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        ar_strip_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[int]:
        if language == "auto":
            language = detect_language(text)
            if variety is not None and VARIETY_TO_LANG.get(variety) != language:
                variety = None
        return self.encode_batch(
            language,
            [text],
            variety=variety,
            allow_overrides=allow_overrides,
            word_drop_prob=word_drop_prob,
            sent_drop_prob=sent_drop_prob,
            ar_strip_prob=ar_strip_prob,
            rng=rng,
        )[0]


__all__ = [
    "ARABIC_OPTIONAL_DIACRITICS_RE",
    "CONTROLS",
    "EN_IPA_SET",
    "EN_IPA_SYMBOLS",
    "FR_HOMOGRAPH_SKIP",
    "FR_IPA_SET",
    "FR_IPA_SYMBOLS",
    "FR_LIAISON_SKIP",
    "INVENTORY_VERSION",
    "NORMALIZER_VERSION",
    "PokkaV5Frontend",
    "RU_STRESSED_VOWELS",
    "all_phonetic_tokens",
    "clean_text",
    "detect_language",
    "fullcontext_tokens",
    "has_arabic_diacritics",
    "jyutping_tokens",
    "normalize_text",
    "phonetic_token_inventory",
    "strip_arabic_diacritics",
    "v5_added_phonetic_tokens",
]
