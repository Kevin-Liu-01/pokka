"""Pure-Python multilingual rule-based text normalizer for Pokka v5 (<200 KB).

Runs identically during offline V5_ROOT tokenization and on-device inference so
training and inference text distributions match 1:1.

Design invariants:
  - Zero GPL, zero external NLP dependencies (stdlib + regex only).
  - Conservative on non-target scripts: never mangles Arabic/Indic numerals,
    Ukrainian apostrophe (U+02BC), Persian/Urdu/Indic ZWNJ/ZWJ, or inline
    phonetic overrides `[word](/ipa/)`.
  - Preserves punctuation and whitespace cleanly for downstream prosody.
"""

from __future__ import annotations

import re
import unicodedata as ud
from typing import AbstractSet

import regex

NORMALIZER_VERSION = "5.0.2"

# ---------------------------------------------------------------------------
# Unicode cleanup (strict superset of v4 clean_text, preserving v4 invariants)
# ---------------------------------------------------------------------------

_EMOJI = regex.compile(
    r"\p{Extended_Pictographic}[\ufe0e\ufe0f\p{Emoji_Modifier}]*(?:\u200d\p{Extended_Pictographic}[\ufe0e\ufe0f\p{Emoji_Modifier}]*)+|"
    r"[#*0-9]\ufe0f?\u20e3|[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}\u2700-\u27bf\ufe0e\ufe0f\u0640]"
)
_CONTROL = regex.compile(r"[\p{Cc}\p{Cf}\p{Cs}]")
_KEEP_JOINER_LANGS = frozenset(("fa", "ur", "ar", "hi", "bn", "th"))
_LATIN_APOS_LANGS = frozenset(
    ("en", "fr", "es", "de", "it", "pt", "nl", "cs", "pl", "sv", "tr", "id", "vi")
)

# Protect inline overrides `[word](/ipa/)` or `字[pin1]` and literal reserved tags `<|...|>` during normalization.
_RESERVED_TAG_RE = re.compile(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)[^>\s]{1,32}>")
_EN_FR_OVERRIDE_RE = re.compile(r"\[[^\[\]]+\]\(/[^/]+/\)")
_CJK_OVERRIDE_RE = re.compile(r"\[(?:[a-züê:]+[1-6]|[ぁ-ゖァ-ヺー]+)\]")


def clean_text(text: str, language: str) -> str:
    """Clean control characters, emoji, and whitespace while keeping script joiners."""
    keep_joiners = language in _KEEP_JOINER_LANGS
    text = _EMOJI.sub("", ud.normalize("NFC", text))
    text = " ".join(text.split())
    text = _CONTROL.sub(
        lambda m: m[0] if keep_joiners and m[0] in "\u200c\u200d" else "", text
    )
    if language in _LATIN_APOS_LANGS:
        # Normalize typographic right single quote to ASCII apostrophe for Latin scripts.
        text = text.replace("\u2019", "'").replace("\u2018", "'")
    return ud.normalize("NFC", " ".join(text.split()))


# ---------------------------------------------------------------------------
# English number-to-words helpers
# ---------------------------------------------------------------------------

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
)
_EN_SCALES = ("", "thousand", "million", "billion", "trillion")

_EN_ORDINAL_IRREG = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def en_int_to_words(n: int, *, neg_word: str = "negative") -> str:
    if n < 0:
        return f"{neg_word} " + en_int_to_words(-n, neg_word=neg_word)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        q, r = divmod(n, 10)
        return _EN_TENS[q] if r == 0 else f"{_EN_TENS[q]}-{_EN_ONES[r]}"
    if n < 1000:
        q, r = divmod(n, 100)
        head = f"{_EN_ONES[q]} hundred"
        return head if r == 0 else f"{head} {en_int_to_words(r)}"
    parts: list[str] = []
    scale_idx = 0
    while n > 0:
        n, chunk = divmod(n, 1000)
        if chunk:
            words = en_int_to_words(chunk)
            scale = _EN_SCALES[scale_idx] if scale_idx < len(_EN_SCALES) else ""
            parts.append(f"{words} {scale}".strip())
        scale_idx += 1
    return " ".join(reversed(parts))


def en_ordinal_to_words(n: int) -> str:
    base = en_int_to_words(n)
    if "-" in base:
        prefix, last = base.rsplit("-", 1)
        sep = "-"
    elif " " in base:
        prefix, last = base.rsplit(" ", 1)
        sep = " "
    else:
        prefix, last, sep = "", base, ""
    if last in _EN_ORDINAL_IRREG:
        ord_last = _EN_ORDINAL_IRREG[last]
    elif last.endswith("y"):
        ord_last = last[:-1] + "ieth"
    else:
        ord_last = last + "th"
    return f"{prefix}{sep}{ord_last}" if prefix else ord_last


def en_decimal_to_words(num_str: str, *, neg_word: str = "negative") -> str:
    neg = num_str.startswith("-")
    pos = num_str.startswith("+")
    s = num_str.lstrip("+-").replace(",", "")
    if "." not in s:
        val = en_int_to_words(int(s), neg_word=neg_word)
    else:
        int_part, frac_part = s.split(".", 1)
        head = en_int_to_words(int(int_part), neg_word=neg_word) if int_part else "zero"
        digits = " ".join(_EN_ONES[int(d)] for d in frac_part)
        val = f"{head} point {digits}"
    if neg:
        return f"{neg_word} {val}"
    if pos:
        return f"plus {val}"
    return val


def en_year_to_words(year: int) -> str:
    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return f"two thousand {_EN_ONES[year - 2000]}"
    if 2010 <= year <= 2099:
        return f"twenty {en_int_to_words(year - 2000)}"
    hi, lo = divmod(year, 100)
    if lo == 0:
        return f"{en_int_to_words(hi)} hundred"
    if lo < 10:
        return f"{en_int_to_words(hi)} oh {_EN_ONES[lo]}"
    return f"{en_int_to_words(hi)} {en_int_to_words(lo)}"


def en_digits_to_words(s: str) -> str:
    return " ".join(_EN_ONES[int(d)] for d in s if d.isdigit())


# ---------------------------------------------------------------------------
# English ALL-CAPS acronyms & initialisms
# ---------------------------------------------------------------------------

# High-confidence initialisms always read letter-by-letter (even inside caps runs).
EN_INITIALISMS = frozenset({
    "AI", "API", "ATM", "AWS", "BBC", "BGP", "BPM", "BYU", "CBS", "CD",
    "CDC", "CEO", "CFO", "CIA", "CLI", "CNN", "COO", "CPU", "CSS", "CST", "CTO",
    "CVS", "DC", "DDP", "DIY", "DMV", "DNA", "DNS", "DOJ", "DOT", "DVD", "ECG",
    "EEG", "EKG", "EMA", "EMT", "EPA", "ESPN", "EST", "ETA", "EU", "FAA", "FAQ",
    "FBI", "FCC", "FDA", "FDIC", "FM", "FPS", "FTC", "FYI", "GCP", "GDP", "GMT",
    "GOP", "GPS", "GPU", "GUI", "HBO", "HD", "HDD", "HIV", "HMO", "HR", "HTML",
    "HTTP", "HTTPS", "IBM", "ICU", "ID", "IMF", "IPO", "IQ", "IRA", "IRS", "ISP",
    "JFK", "KGB", "KPI", "KPH", "LCD", "LED", "LGBT", "LLC", "LLM",
    "LP", "MBA", "MD", "MIT", "ML", "MLB", "MLS", "MPH", "MRI", "MST", "MTV",
    "NAACP", "NBA", "NBC", "NCAA", "NFL", "NGO", "NHL", "NIH", "NLP", "NPR",
    "NSA", "NSF", "NY", "NYC", "NYPD", "NYU", "PBS", "PC", "PCM", "PDF", "PGA",
    "PHD", "PHP", "POW", "PR", "PST", "PTSD", "PVC", "RGB", "RNA", "ROI",
    "RPM", "RSVP", "RTX", "RV", "SDK", "SEC", "SF", "SMS", "SQL", "SSD", "SSH",
    "SSL", "SUV", "TBA", "TBD", "TCP", "TLS", "TMI", "TSA", "TTS", "TV", "UCLA",
    "UDP", "UFO", "UK", "UN", "UPS", "URL", "US", "USA", "USB", "USDA", "USPS",
    "UTC", "UV", "VA", "VC", "VCR", "VHS", "VIP", "VPN", "VS", "WHO", "WTO",
    "WWII", "XML",
})

# Pronounceable acronyms kept whole (never spelled out).
EN_PRONOUNCEABLE_ACRONYMS = frozenset({
    "AIDS", "ASAP", "ASCII", "AWOL", "BASIC", "COBOL", "COVID", "DARPA",
    "FEMA", "FIFA", "FLAC", "FORTRAN", "GIF", "ICANN", "JPEG", "LASER",
    "NAFTA", "NASA", "NATO", "NORAD", "OPEC", "OSHA", "PIN", "POTUS",
    "RADAR", "RAM", "ROM", "SCOTUS", "SCUBA", "SIM", "SONAR", "STEM",
    "SWAT", "UNESCO", "UNICEF", "YAML", "ZIP",
})

# Common ALL-CAPS short English words that must NEVER be spelled out as initialisms.
_EN_COMMON_SHORT_CAPS = frozenset({
    "A", "I", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "GO", "HE", "HI", "IF",
    "IN", "IS", "IT", "ME", "MY", "NO", "OF", "OH", "OK", "ON", "OR", "SO", "TO",
    "UP", "WE", "ALL", "AND", "ANY", "ARE", "BAD", "BIG", "BUT", "CAN", "DAY",
    "DID", "END", "FAR", "FOR", "GET", "GOD", "GOT", "HAD", "HAS", "HER", "HIM",
    "HIS", "HOT", "HOW", "ITS", "LET", "MAN", "MAY", "NEW", "NOT", "NOW", "OFF",
    "OLD", "ONE", "OUR", "OUT", "OWN", "PUT", "RAN", "RED", "RUN", "SAW", "SAY",
    "SEA", "SEE", "SET", "SHE", "SIT", "SIX", "SUN", "TEN", "THE", "TOO", "TOP",
    "TRY", "TWO", "USE", "WAR", "WAS", "WAY", "WHO", "WHY", "WIN", "WON", "YES",
    "YET", "YOU", "ACT", "BOOK", "CHAPTER", "PART", "SCENE", "STOP",
    "HELP", "WAIT", "LOOK", "HERE", "THERE", "WHAT", "WHEN", "WHERE", "LOVE",
    "LIVE", "GOOD", "BEST", "FREE", "REAL", "TRUE", "NEWS", "TIME", "LIFE",
    "WORK", "HOME", "BACK", "DOWN", "OVER", "JUST", "ONLY", "VERY", "MUCH",
    "MORE", "MOST", "SOME", "SUCH", "THAN", "THAT", "THEM", "THEN", "THEY",
    "THIS", "WANT", "WELL", "WERE", "WILL", "WITH", "YOUR", "FROM",
    "HAVE", "BEEN", "INTO", "LIKE", "MAKE", "MADE", "SAID", "SAYS", "TOLD",
    "CALL", "CAME", "COME", "DONE", "EACH", "EVEN", "EVER", "FIND", "FIVE",
    "FOUR", "GAVE", "GIVE", "GOES", "GONE", "HALF", "HAND", "HARD", "HEAD",
    "HEAR", "HIGH", "HOLD", "KEEP", "KIND", "KNEW", "KNOW", "LAST", "LEFT",
    "LESS", "LONG", "MEAN", "MIND", "MOVE", "MUST", "NAME", "NEAR", "NEED",
    "NEXT", "NINE", "NONE", "ONCE", "OPEN", "PLAY", "READ", "REST", "ROOM",
    "SAME", "SEEM", "SEEN", "SEND", "SENT", "SHOW", "SIDE", "SOON", "SURE",
    "TAKE", "TALK", "TELL", "TOOK", "TURN", "UPON", "USED", "YEAR",
    "ZERO", "OKAY", "YEAH", "HELLO", "PLEASE", "THANKS", "SORRY", "NEVER",
})

_EN_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", "", ""),
}

_EN_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9/])([+-])?([$€£¥])\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|billion|trillion|thousand))?\b",
    re.IGNORECASE,
)
_EN_PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9/])([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?\s*%"
)
_EN_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_EN_TIME_RE = re.compile(
    r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*(a\.?m\.?|p\.?m\.?))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EN_HOUR_AMPM_RE = re.compile(
    r"\b([1-9]|1[0-2])\s*(a\.?m\.?|p\.?m\.?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EN_PHONE_RE = re.compile(r"\b(\d{3})-(\d{3})-(\d{4})\b")
_EN_DECADE_RE = re.compile(r"\b(1[5-9]\d0|20[0-2]0)s\b")
_EN_UNIT_COMPOUND_RE = re.compile(
    r"\b(km/h|kph|mph|m/s|ft/s|mi/h|g/cm3|kg/m3)\b", re.IGNORECASE
)
_EN_NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9/])([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+(?:\.\d+)?)\s*"
    r"(km/h|m/s|mph|kph|°C|°F|°|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|GW|dB|km|cm|mm|kg|mg|ml|ms)(?![A-Za-z0-9])"
)
_EN_ALNUM_CODE_RE = re.compile(
    r"\b(Q[1-4]|F1|MP3|MP4|CO2|H2O|B2B|B2C|3D|4K|5G|4G|3G|2D|8K|FP16|FP32|BF16|INT8)\b"
)
_EN_FRACTION_RE = re.compile(r"(?<!\d/)\b([1-9])/(2|3|4|5|6|8|10)\b(?!/)")
_EN_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9/])([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?(?![A-Za-z0-9/])"
)

_EN_COMPOUND_UNITS = {
    "km/h": "kilometers per hour",
    "kph": "kilometers per hour",
    "mph": "miles per hour",
    "mi/h": "miles per hour",
    "m/s": "meters per second",
    "ft/s": "feet per second",
    "g/cm3": "grams per cubic centimeter",
    "kg/m3": "kilograms per cubic meter",
}

_EN_UNITS_SING_PLUR = {
    "°C": ("degree Celsius", "degrees Celsius"),
    "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "°": ("degree", "degrees"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "ml": ("milliliter", "milliliters"),
    "ms": ("millisecond", "milliseconds"),
    "Hz": ("hertz", "hertz"),
    "kHz": ("kilohertz", "kilohertz"),
    "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"),
    "KB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"),
    "GB": ("gigabyte", "gigabytes"),
    "TB": ("terabyte", "terabytes"),
    "kW": ("kilowatt", "kilowatts"),
    "MW": ("megawatt", "megawatts"),
    "GW": ("gigawatt", "gigawatts"),
    "dB": ("decibel", "decibels"),
    "mph": ("mile per hour", "miles per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "m/s": ("meter per second", "meters per second"),
}

_EN_ALNUM_MAP = {
    "Q1": "Q one",
    "Q2": "Q two",
    "Q3": "Q three",
    "Q4": "Q four",
    "F1": "F one",
    "MP3": "M P three",
    "MP4": "M P four",
    "CO2": "C O two",
    "H2O": "H two O",
    "B2B": "B two B",
    "B2C": "B two C",
    "3D": "three D",
    "2D": "two D",
    "4K": "four K",
    "8K": "eight K",
    "5G": "five G",
    "4G": "four G",
    "3G": "three G",
    "FP16": "F P sixteen",
    "FP32": "F P thirty-two",
    "BF16": "B F sixteen",
    "INT8": "int eight",
}

_EN_TITLE_ABBREVS = (
    (re.compile(r"\bDr\.(?=\s+[A-Z])"), "Doctor"),
    (re.compile(r"\bMr\.(?=\s+[A-Z])"), "Mister"),
    (re.compile(r"\bMrs\.(?=\s+[A-Z])"), "Missus"),
    (re.compile(r"\bMs\.(?=\s+[A-Z])"), "Miz"),
    (re.compile(r"\bProf\.(?=\s+[A-Z])"), "Professor"),
    (re.compile(r"\bRev\.(?=\s+[A-Z])"), "Reverend"),
    (re.compile(r"\bGen\.(?=\s+[A-Z])"), "General"),
    (re.compile(r"\bCol\.(?=\s+[A-Z])"), "Colonel"),
    (re.compile(r"\bCapt\.(?=\s+[A-Z])"), "Captain"),
    (re.compile(r"\bLt\.(?=\s+[A-Z])"), "Lieutenant"),
    (re.compile(r"\bSgt\.(?=\s+[A-Z])"), "Sergeant"),
    (re.compile(r"\bSen\.(?=\s+[A-Z])"), "Senator"),
    (re.compile(r"\bRep\.(?=\s+[A-Z])"), "Representative"),
    (re.compile(r"\bGov\.(?=\s+[A-Z])"), "Governor"),
    (re.compile(r"\bPres\.(?=\s+[A-Z])"), "President"),
    (re.compile(r"\bSt\.(?=\s+[A-Z])"), "Saint"),
    (re.compile(r"(?<=[A-Za-z0-9])\s+St\.(?=(?:\s|,|;|:|\)|$))"), " Street"),
    (re.compile(r"(?<=[A-Za-z0-9])\s+Ave\.(?=(?:\s|,|;|:|\)|$))"), " Avenue"),
    (re.compile(r"(?<=[A-Za-z0-9])\s+Blvd\.(?=(?:\s|,|;|:|\)|$))"), " Boulevard"),
    (re.compile(r"(?<=[A-Za-z0-9])\s+Rd\.(?=(?:\s|,|;|:|\)|$))"), " Road"),
    (re.compile(r"\bJr\."), "Junior"),
    (re.compile(r"\bSr\."), "Senior"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bapprox\.", re.IGNORECASE), "approximately"),
    (re.compile(r"\bNo\.(?=\s*\d)"), "Number"),
    (re.compile(r"\bVol\.(?=\s*\d)"), "Volume"),
    (re.compile(r"\bFig\.(?=\s*\d)"), "Figure"),
    (re.compile(r"\bPh\.D\.(?![A-Za-z0-9])"), "P H D"),
    (re.compile(r"\bInc\."), "Incorporated"),
    (re.compile(r"\bCorp\."), "Corporation"),
    (re.compile(r"\bLtd\."), "Limited"),
)

_EN_ALLCAPS_WORD_RE = re.compile(r"\b([A-Z]{2,6})\b")


def _expand_en_acronyms(
    text: str, known_words: AbstractSet[str] | None = None
) -> str:
    """Expand ALL-CAPS initialisms while preserving NASA/NATO and shouted sentences."""
    # Detect ALL-CAPS shouted utterances so regular words like HELLO/CHAPTER aren't spelled.
    alpha_words = re.findall(r"[A-Za-z]{2,}", text)
    shouted = (
        len(alpha_words) >= 3
        and sum(1 for w in alpha_words if w.isupper()) / len(alpha_words) >= 0.6
    )

    def repl(m: re.Match[str]) -> str:
        w = m.group(1)
        if w in EN_PRONOUNCEABLE_ACRONYMS:
            return w
        if w in EN_INITIALISMS:
            # Guard 'US', 'ID', 'VS' in shouted text
            if shouted and w in {"ID", "US", "VS"}:
                return w
            return " ".join(w)
        if shouted or w in _EN_COMMON_SHORT_CAPS:
            return w
        # If lexicon knows the exact ALL-CAPS token (e.g. NASA, NATO, UNESCO) keep whole.
        if known_words is not None:
            if w in known_words:
                return w
            if w.lower() in known_words:
                return w
        # Unknown short ALL-CAPS with no vowels (e.g., KGB, BFF, SNCF, PTSD) -> spell out.
        if not any(c in "AEIOUY" for c in w):
            return " ".join(w)
        return w

    # Handle dotted initialisms like U.S.A. / U.S. / U.K. / F.B.I. / A.M. / P.M.
    text = re.sub(
        r"\b(?:[A-Z]\.){2,5}",
        lambda m: " ".join(m.group(0).replace(".", "")),
        text,
    )
    # Handle alphanumeric codes like Q3, 5G, 4K, MP3, CO2
    text = _EN_ALNUM_CODE_RE.sub(lambda m: _EN_ALNUM_MAP[m.group(1)], text)
    return _EN_ALLCAPS_WORD_RE.sub(repl, text)


def _en_replace_currency(m: re.Match[str], *, neg_word: str = "negative") -> str:
    sign, sym, int_part, frac_part, scale = (
        m.group(1),
        m.group(2),
        m.group(3),
        m.group(4),
        m.group(5),
    )
    prefix = f"{neg_word} " if sign == "-" else ("plus " if sign == "+" else "")
    sing, plur, sub_sing, sub_plur = _EN_CURRENCIES[sym]
    n_int = int(int_part.replace(",", ""))
    if scale:
        num_str = f"{int_part}.{frac_part}" if frac_part else int_part
        return f"{prefix}{en_decimal_to_words(num_str, neg_word=neg_word)} {scale.lower()} {plur}"
    if frac_part and sub_plur and len(frac_part) == 2:
        cents = int(frac_part)
        unit = sing if n_int == 1 else plur
        if cents == 0:
            return f"{prefix}{en_int_to_words(n_int)} {unit}"
        c_unit = sub_sing if cents == 1 else sub_plur
        if n_int == 0:
            return f"{prefix}{en_int_to_words(cents)} {c_unit}"
        return f"{prefix}{en_int_to_words(n_int)} {unit} and {en_int_to_words(cents)} {c_unit}"
    if frac_part:
        return f"{prefix}{en_decimal_to_words(f'{int_part}.{frac_part}', neg_word=neg_word)} {plur}"
    unit = sing if n_int == 1 else plur
    return f"{prefix}{en_int_to_words(n_int)} {unit}"


def _en_replace_time(m: re.Match[str]) -> str:
    hh, mm, ampm = int(m.group(1)), int(m.group(2)), m.group(3)
    h_words = en_int_to_words(hh)
    if mm == 0:
        out = f"{h_words} o'clock" if not ampm else h_words
    elif mm < 10:
        out = f"{h_words} oh {_EN_ONES[mm]}"
    else:
        out = f"{h_words} {en_int_to_words(mm)}"
    if ampm:
        suffix = "A M" if ampm.lower().startswith("a") else "P M"
        out = f"{out} {suffix}"
    return out


def _en_replace_hour_ampm(m: re.Match[str]) -> str:
    hh, ampm = int(m.group(1)), m.group(2)
    suffix = "A M" if ampm.lower().startswith("a") else "P M"
    return f"{en_int_to_words(hh)} {suffix}"


def _en_replace_num_unit(m: re.Match[str], *, neg_word: str = "negative") -> str:
    num_s, unit = m.group(1), m.group(2)
    sing, plur = _EN_UNITS_SING_PLUR[unit]
    val_f = float(num_s.replace(",", ""))
    words = en_decimal_to_words(num_s, neg_word=neg_word)
    label = sing if abs(abs(val_f) - 1.0) < 1e-9 else plur
    return f"{words} {label}"


def _en_replace_fraction(m: re.Match[str]) -> str:
    num, den = int(m.group(1)), int(m.group(2))
    den_names = {
        2: ("half", "halves"),
        3: ("third", "thirds"),
        4: ("quarter", "quarters"),
        5: ("fifth", "fifths"),
        6: ("sixth", "sixths"),
        8: ("eighth", "eighths"),
        10: ("tenth", "tenths"),
    }
    sing, plur = den_names[den]
    return f"{en_int_to_words(num)} {sing if num == 1 else plur}"


def _en_replace_number(m: re.Match[str], *, neg_word: str = "negative") -> str:
    int_part, frac_part = m.group(1), m.group(2)
    if frac_part is not None:
        return en_decimal_to_words(f"{int_part}.{frac_part}", neg_word=neg_word)
    # Bare 4-digit years (no comma, no sign, 1500..2099) -> year pronunciation.
    if (
        "," not in int_part
        and not int_part.startswith(("-", "+"))
        and len(int_part) == 4
        and 1500 <= int(int_part) <= 2099
    ):
        return en_year_to_words(int(int_part))
    pos = int_part.startswith("+")
    n = int(int_part.replace(",", ""))
    if abs(n) >= 10**15:
        return en_digits_to_words(int_part)
    words = en_int_to_words(n, neg_word=neg_word)
    return f"plus {words}" if pos else words


def _en_replace_decade(m: re.Match[str]) -> str:
    yr = int(m.group(1))
    hi, lo = divmod(yr, 100)
    if lo == 0:
        return f"{en_int_to_words(hi)} hundreds"
    tens = _EN_TENS[lo // 10]
    plural_tens = tens[:-1] + "ies" if tens.endswith("y") else tens + "s"
    return f"{en_int_to_words(hi)} {plural_tens}"


def normalize_en(
    text: str,
    known_words: AbstractSet[str] | None = None,
    *,
    variety: str | None = None,
) -> str:
    neg_word = "minus" if variety in ("en-GB", "en-AU") else "negative"
    # 1. Phone numbers before general numbers.
    text = _EN_PHONE_RE.sub(
        lambda m: ", ".join(en_digits_to_words(g) for g in m.groups()), text
    )
    # 2. Times (e.g. 3:30 pm, 8 AM, 10 a.m.).
    text = _EN_TIME_RE.sub(_en_replace_time, text)
    text = _EN_HOUR_AMPM_RE.sub(_en_replace_hour_ampm, text)
    # 3. Currencies ($1,482.50, -$5.20, $2.5 million, £42.50).
    text = _EN_CURRENCY_RE.sub(lambda m: _en_replace_currency(m, neg_word=neg_word), text)
    # 4. Percentages (37.5%, +3.5%, -5%).
    text = _EN_PERCENT_RE.sub(
        lambda m: f"{en_decimal_to_words(m.group(1) + ('.' + m.group(2) if m.group(2) else ''), neg_word=neg_word)} percent",
        text,
    )
    # 5. Ordinals (1st, 2nd, 19th).
    text = _EN_ORDINAL_RE.sub(lambda m: en_ordinal_to_words(int(m.group(1))), text)
    # 6. Decades (1990s -> nineteen nineties).
    text = _EN_DECADE_RE.sub(_en_replace_decade, text)
    # 7. Number + unit (24 kHz, 100 km/h, -42.5°C, 45°).
    text = _EN_NUM_UNIT_RE.sub(lambda m: _en_replace_num_unit(m, neg_word=neg_word), text)
    # 8. Standalone compound units (km/h, mph, m/s).
    text = _EN_UNIT_COMPOUND_RE.sub(
        lambda m: _EN_COMPOUND_UNITS[m.group(1).lower()], text
    )
    # 9. Abbreviations (Dr., St., vs., Ph.D., etc.).
    for pat, repl in _EN_TITLE_ABBREVS:
        text = pat.sub(repl, text)
    # 10. ALL-CAPS acronyms & alphanumeric codes (BEFORE lowercasing / IPA lookup).
    text = _expand_en_acronyms(text, known_words=known_words)
    # 11. Simple fractions (1/2, 3/4).
    text = _EN_FRACTION_RE.sub(_en_replace_fraction, text)
    # 12. Remaining numbers, decimals, and years.
    text = _EN_NUMBER_RE.sub(lambda m: _en_replace_number(m, neg_word=neg_word), text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# French normalizer
# ---------------------------------------------------------------------------

_FR_UNITS = (
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
    "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
    "dix-sept", "dix-huit", "dix-neuf",
)
_FR_TENS = ("", "dix", "vingt", "trente", "quarante", "cinquante", "soixante")


def fr_int_to_words(n: int) -> str:
    if n < 0:
        return "moins " + fr_int_to_words(-n)
    if n < 20:
        return _FR_UNITS[n]
    if n < 70:
        q, r = divmod(n, 10)
        if r == 0:
            return _FR_TENS[q]
        if r == 1:
            return f"{_FR_TENS[q]} et un"
        return f"{_FR_TENS[q]}-{_FR_UNITS[r]}"
    if n < 80:
        r = n - 60
        if r == 11:
            return "soixante et onze"
        return f"soixante-{_FR_UNITS[r]}"
    if n < 100:
        r = n - 80
        if r == 0:
            return "quatre-vingts"
        return f"quatre-vingt-{_FR_UNITS[r]}"
    if n < 1000:
        q, r = divmod(n, 100)
        head = "cent" if q == 1 else (f"{_FR_UNITS[q]} cents" if r == 0 else f"{_FR_UNITS[q]} cent")
        return head if r == 0 else f"{head} {fr_int_to_words(r)}"
    if n < 1_000_000:
        q, r = divmod(n, 1000)
        head = "mille" if q == 1 else f"{fr_int_to_words(q)} mille"
        return head if r == 0 else f"{head} {fr_int_to_words(r)}"
    if n < 1_000_000_000:
        q, r = divmod(n, 1_000_000)
        head = "un million" if q == 1 else f"{fr_int_to_words(q)} millions"
        return head if r == 0 else f"{head} {fr_int_to_words(r)}"
    q, r = divmod(n, 1_000_000_000)
    head = "un milliard" if q == 1 else f"{fr_int_to_words(q)} milliards"
    return head if r == 0 else f"{head} {fr_int_to_words(r)}"


def fr_ordinal_to_words(n: int, suffix: str) -> str:
    suf = suffix.lower()
    if n == 1:
        return "première" if suf in ("re", "ère", "ere") else "premier"
    base = fr_int_to_words(n)
    if base.endswith("e"):
        base = base[:-1]
    elif base.endswith("f"):
        base = base[:-1] + "v"
    elif base.endswith("cinq"):
        base = base + "u"
    return base + "ième"


def fr_decimal_to_words(num_s: str) -> str:
    neg = num_s.startswith("-")
    s = num_s.lstrip("+-").replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    sep = "," if "," in s else "."
    if sep not in s:
        val = fr_int_to_words(int(s))
    else:
        ip, fp = s.split(sep, 1)
        head = fr_int_to_words(int(ip)) if ip else "zéro"
        # Read 1-2 decimal digits naturally (e.g. 37,5 -> trente-sept virgule cinq)
        if len(fp) <= 2 and not fp.startswith("0"):
            tail = fr_int_to_words(int(fp))
        else:
            tail = " ".join(_FR_UNITS[int(d)] for d in fp)
        val = f"{head} virgule {tail}"
    return f"moins {val}" if neg else val


def _fr_currency_to_words(num_s: str, sing: str, plur: str, sub_sing: str, sub_plur: str) -> str:
    neg = num_s.startswith("-")
    prefix = "moins " if neg else ""
    s = num_s.lstrip("+-").replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    sep = "," if "," in s else ("." if "." in s else "")
    if sep:
        ip, fp = s.split(sep, 1)
        n_int = int(ip) if ip else 0
        if len(fp) == 2:
            cents = int(fp)
            unit = sing if n_int == 1 else plur
            if cents == 0:
                return f"{prefix}{fr_int_to_words(n_int)} {unit}"
            if n_int == 0:
                c_unit = sub_sing if cents == 1 else sub_plur
                return f"{prefix}{fr_int_to_words(cents)} {c_unit}"
            return f"{prefix}{fr_int_to_words(n_int)} {unit} {fr_int_to_words(cents)}"
        return f"{prefix}{fr_decimal_to_words(s)} {plur}"
    n_int = int(s)
    unit = sing if n_int == 1 else plur
    return f"{prefix}{fr_int_to_words(n_int)} {unit}"


def _fr_replace_time(m: re.Match[str]) -> str:
    hh = int(m.group(1))
    mm_s = m.group(2)
    if hh == 0:
        head = "zéro heure"
    elif hh == 1:
        head = "une heure"
    else:
        head = f"{fr_int_to_words(hh)} heures"
    if mm_s is None:
        return head
    mm = int(mm_s)
    if mm == 0:
        return head
    return f"{head} {fr_int_to_words(mm)}"


_FR_INITIALISMS = frozenset({
    "SNCF", "TGV", "RATP", "ONU", "UE", "PDG", "TVA", "PIB", "SMIC", "RSA",
    "CAF", "EDF", "GDF", "AFP", "TF1", "BFM", "FBI", "CIA", "API", "GPU",
    "CPU", "URL", "PDF", "USB", "GPS", "ADN", "IRM", "VIP", "USA", "UK",
    "AI", "IA", "LLM", "TTS", "TV", "CD", "DVD", "SMS",
})

_FR_INT_PAT = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
_FR_TIME_RE = re.compile(
    r"(?<![A-Za-zÀ-ÿ0-9.,])([01]?\d|2[0-3])\s*h(?:\s*([0-5]\d))?(?![A-Za-zÀ-ÿ0-9])",
    re.IGNORECASE,
)
_FR_NUMERO_RE = re.compile(r"\bn°\s*(\d+)\b", re.IGNORECASE)
_FR_PERCENT_RE = re.compile(rf"(?<![A-Za-zÀ-ÿ0-9/])(-?{_FR_INT_PAT})(?:[,.](\d+))?\s*%")
_FR_EURO_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9/])(-?{_FR_INT_PAT}(?:[,.]\d+)?)\s*€|(?<![A-Za-zÀ-ÿ0-9/])(-?)€\s*({_FR_INT_PAT}(?:[,.]\d+)?)"
)
_FR_DOLLAR_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9/])(-?)\$\s*({_FR_INT_PAT}(?:[,.]\d+)?)|(?<![A-Za-zÀ-ÿ0-9/])(-?{_FR_INT_PAT}(?:[,.]\d+)?)\s*\$"
)
_FR_ORDINAL_RE = re.compile(r"\b(\d+)(er|re|ère|ere|e|ème|eme)\b", re.IGNORECASE)
_FR_UNIT_RE = re.compile(r"\b(km/h|m/s)\b", re.IGNORECASE)
_FR_NUM_RE = re.compile(
    rf"(?<![A-Za-zÀ-ÿ0-9/])(-?{_FR_INT_PAT})(?:[,.](\d+))?(?![A-Za-zÀ-ÿ0-9/])"
)

_FR_ABBREVS = (
    (re.compile(r"\bM\.(?=\s+[A-ZÀ-ÖØ-Þ])"), "Monsieur"),
    (re.compile(r"\bMme\.?(?=\s+[A-ZÀ-ÖØ-Þ])"), "Madame"),
    (re.compile(r"\bMlle\.?(?=\s+[A-ZÀ-ÖØ-Þ])"), "Mademoiselle"),
    (re.compile(r"\bDr\.(?=\s+[A-ZÀ-ÖØ-Þ])"), "Docteur"),
    (re.compile(r"\bProf\.(?=\s+[A-ZÀ-ÖØ-Þ])"), "Professeur"),
    (re.compile(r"\bSt\.(?=\s+[A-ZÀ-ÖØ-Þ])"), "Saint"),
    (re.compile(r"\bSte\.(?=\s+[A-ZÀ-ÖØ-Þ])"), "Sainte"),
)


def normalize_fr(text: str) -> str:
    text = _FR_TIME_RE.sub(_fr_replace_time, text)
    text = _FR_NUMERO_RE.sub(lambda m: f"numéro {fr_int_to_words(int(m.group(1)))}", text)
    text = _FR_EURO_RE.sub(
        lambda m: _fr_currency_to_words(
            m.group(1) if m.group(1) is not None else (m.group(2) + m.group(3)),
            "euro",
            "euros",
            "centime",
            "centimes",
        ),
        text,
    )
    text = _FR_DOLLAR_RE.sub(
        lambda m: _fr_currency_to_words(
            (m.group(1) + m.group(2)) if m.group(2) is not None else m.group(3),
            "dollar",
            "dollars",
            "cent",
            "cents",
        ),
        text,
    )
    text = _FR_PERCENT_RE.sub(
        lambda m: f"{fr_decimal_to_words(m.group(1) + (',' + m.group(2) if m.group(2) else ''))} pour cent",
        text,
    )
    text = _FR_ORDINAL_RE.sub(
        lambda m: fr_ordinal_to_words(int(m.group(1)), m.group(2)), text
    )
    text = _FR_UNIT_RE.sub(
        lambda m: "kilomètres par heure" if m.group(1).lower() == "km/h" else "mètres par seconde",
        text,
    )
    for pat, repl in _FR_ABBREVS:
        text = pat.sub(repl, text)
    # Initialisms
    text = re.sub(
        r"\b([A-Z]{2,5})\b",
        lambda m: " ".join(m.group(1)) if m.group(1) in _FR_INITIALISMS else m.group(1),
        text,
    )
    def _fr_num(m: re.Match[str]) -> str:
        ip, fp = m.group(1), m.group(2)
        if fp is not None:
            return fr_decimal_to_words(f"{ip},{fp}")
        clean_ip = ip.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
        n = int(clean_ip)
        if abs(n) >= 10**12:
            return " ".join(_FR_UNITS[int(d)] for d in clean_ip if d.isdigit())
        return fr_int_to_words(n)
    text = _FR_NUM_RE.sub(_fr_num, text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Lightweight conservative normalizers for other major scripts (es, de, it, pt, ru, zh)
# ---------------------------------------------------------------------------

_ZH_DIGITS = "零一二三四五六七八九"


def zh_int_to_words(n: int) -> str:
    if n < 0:
        return "负" + zh_int_to_words(-n)
    if n < 10:
        return _ZH_DIGITS[n]
    if n < 20:
        return "十" if n == 10 else "十" + _ZH_DIGITS[n - 10]
    if n < 100:
        q, r = divmod(n, 10)
        return _ZH_DIGITS[q] + "十" + (_ZH_DIGITS[r] if r else "")
    if n < 1000:
        q, r = divmod(n, 100)
        if r == 0:
            return _ZH_DIGITS[q] + "百"
        if r < 10:
            return _ZH_DIGITS[q] + "百零" + _ZH_DIGITS[r]
        if r < 20:
            return _ZH_DIGITS[q] + "百一十" + (_ZH_DIGITS[r - 10] if r > 10 else "")
        return _ZH_DIGITS[q] + "百" + zh_int_to_words(r)
    if n < 10000:
        q, r = divmod(n, 1000)
        if r == 0:
            return _ZH_DIGITS[q] + "千"
        if r < 100:
            return _ZH_DIGITS[q] + "千零" + zh_int_to_words(r)
        return _ZH_DIGITS[q] + "千" + zh_int_to_words(r)
    if n < 100_000_000:
        q, r = divmod(n, 10000)
        head = zh_int_to_words(q) + "万"
        if r == 0:
            return head
        if r < 1000:
            return head + "零" + zh_int_to_words(r)
        return head + zh_int_to_words(r)
    q, r = divmod(n, 100_000_000)
    head = zh_int_to_words(q) + "亿"
    if r == 0:
        return head
    if r < 10_000_000:
        return head + "零" + zh_int_to_words(r)
    return head + zh_int_to_words(r)


def _zh_decimal(s: str) -> str:
    neg = s.startswith("-")
    s = s.lstrip("+-")
    if "." not in s:
        out = zh_int_to_words(int(s))
    else:
        ip, fp = s.split(".", 1)
        out = zh_int_to_words(int(ip)) + "点" + "".join(_ZH_DIGITS[int(d)] for d in fp)
    return ("负" + out) if neg else out


def normalize_zh(text: str) -> str:
    # Year ranges: 2020-2025年 -> 二零二零到二零二五年
    text = re.sub(
        r"(\d{4})\s*[-–—~]\s*(\d{4})年",
        lambda m: "".join(_ZH_DIGITS[int(d)] for d in m.group(1))
        + "到"
        + "".join(_ZH_DIGITS[int(d)] for d in m.group(2))
        + "年",
        text,
    )
    # Years: 2026年 -> 二零二六年
    text = re.sub(
        r"(\d{4})年",
        lambda m: "".join(_ZH_DIGITS[int(d)] for d in m.group(1)) + "年",
        text,
    )
    # Percentages: 37.5% -> 百分之三十七点五
    text = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*%",
        lambda m: "百分之" + _zh_decimal(m.group(1)),
        text,
    )
    # Standalone integers / decimals: guard against code-switched English like "Taipei 101"
    # by requiring not immediately preceded by a Latin word + space.
    # Leading-zero codes (e.g. 042122, 09) and long digit strings (>9 digits) read digit-by-digit.
    def _zh_num_repl(m: re.Match[str]) -> str:
        raw = m.group(1)
        body = raw.lstrip("-")
        if "." not in raw and ((body.startswith("0") and len(body) >= 2) or len(body) > 9):
            prefix = "负" if raw.startswith("-") else ""
            return prefix + "".join(_ZH_DIGITS[int(d)] for d in body if d.isdigit())
        return _zh_decimal(raw)

    text = re.sub(
        r"(?<![A-Za-z]\s)(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9.])(?!\s[A-Za-z])",
        _zh_num_repl,
        text,
    )
    return " ".join(text.split())


_RU_PERCENT_RE = re.compile(r"(\d+(?:[,.]\d+)?)\s*%")
_ES_PERCENT_RE = re.compile(r"(\d+(?:[,.]\d+)?)\s*%")
_DE_PERCENT_RE = re.compile(r"(\d+(?:[,.]\d+)?)\s*%")
_IT_PERCENT_RE = re.compile(r"(\d+(?:[,.]\d+)?)\s*%")
_PT_PERCENT_RE = re.compile(r"(\d+(?:[,.]\d+)?)\s*%")


def _normalize_conservative_percent_units(text: str, language: str) -> str:
    """Safe unit/percent expansions for transparent languages without mangling case/inflection."""
    if language == "es":
        text = re.sub(r"\bkm/h\b", "kilómetros por hora", text, flags=re.IGNORECASE)
        text = _ES_PERCENT_RE.sub(r"\1 por ciento", text)
    elif language == "de":
        text = re.sub(r"\bkm/h\b", "Kilometer pro Stunde", text, flags=re.IGNORECASE)
        text = _DE_PERCENT_RE.sub(r"\1 Prozent", text)
    elif language == "it":
        text = re.sub(r"\bkm/h\b", "chilometri all'ora", text, flags=re.IGNORECASE)
        text = _IT_PERCENT_RE.sub(r"\1 per cento", text)
    elif language == "pt":
        text = re.sub(r"\bkm/h\b", "quilômetros por hora", text, flags=re.IGNORECASE)
        text = _PT_PERCENT_RE.sub(r"\1 por cento", text)
    elif language == "ru":
        text = re.sub(r"\b(?:km/h|км/ч)\b", "километров в час", text, flags=re.IGNORECASE)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Main public entry point
# ---------------------------------------------------------------------------


def normalize_text(
    text: str,
    language: str,
    *,
    en_known_words: AbstractSet[str] | None = None,
    variety: str | None = None,
    preserve_overrides: bool = False,
) -> str:
    """Clean and normalize text into spoken form for the target language."""
    text = clean_text(text, language)
    if not text:
        return ""

    # Protect inline overrides `[word](/ipa/)` or `字[pin1]` and literal reserved tags during normalization.
    # Use PUA-delimited tags (invisible to ASCII/Unicode regexes) so number/acronym rules never touch them.
    saved: list[tuple[str, str]] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(saved)
        tag = "\ue000" + "".join(chr(0xE010 + int(h, 16)) for h in f"{idx:04x}") + "\ue001"
        saved.append((tag, m.group(0)))
        return tag

    if "<" in text:
        text = _RESERVED_TAG_RE.sub(_stash, text)
    if preserve_overrides:
        pat = _EN_FR_OVERRIDE_RE if language in ("en", "fr") else _CJK_OVERRIDE_RE
        text = pat.sub(_stash, text)

    if language == "en":
        text = normalize_en(text, known_words=en_known_words, variety=variety)
    elif language == "fr":
        text = normalize_fr(text)
    elif language == "zh":
        text = normalize_zh(text)
    elif language in ("es", "de", "it", "pt", "ru"):
        text = _normalize_conservative_percent_units(text, language)

    if saved:
        for tag, orig in saved:
            text = text.replace(tag, orig)

    return text
