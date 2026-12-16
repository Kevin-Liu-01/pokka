"""Pinned v5 identities shared by the CPU preflight and opt-in sampler."""

import hashlib
import json
from pathlib import Path

ORIGINAL = "534096993c5d29ccdcc566972b015980682ef555569d3b67a82551146030cf74"
CONSOLIDATED = "580a94c5ca9453fe78380180f3532e0143e9208a0988f9b72d29f0e057407160"
TOKENS = "17cf3c9f8bf17f9921e09f32f15907e9ca2d80ae42cf01da2512858b0e701624"
V52_INDEX = "e996e279d5dd15a17a1280413495169013967fa281bc37380154b69ed76b306d"
V52_TOKENS = "7df169714717726336470b6c0b626ac7bfd7c9e68abfe6de19d714ae41f22b1d"
V52_GLOBE_INDEX = "08170372ee8fad1621e88d1610cffb0e4a6aadf6fee679e3db000397272d5a7a"
V52_GLOBE_TOKENS = "6178bb22e6b98972bb0b0ca25885f9de48fdcf40be007c1f4a9aa6f56bd665e0"
TARGETS = "cb4e3ae3e85ccddbcb572a730d34ef2a601c6d996b03b4583e270e23674f4117"

VALID_ROOT_PAIRS = frozenset(
    {
        (ORIGINAL, TOKENS),
        (CONSOLIDATED, TOKENS),
        (V52_INDEX, V52_TOKENS),
        (V52_GLOBE_INDEX, V52_GLOBE_TOKENS),
    }
)


def digest(path: Path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check_root(root):
    index = digest(root / "index.npz")
    valid_tokens = {t for idx, t in VALID_ROOT_PAIRS if idx == index}
    if not valid_tokens or digest(root / "v5_tokens.safetensors") not in valid_tokens:
        raise ValueError("Unrecognized v5 index or token file")
    return index


def target_ids(path, a, languages):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TARGETS:
        raise ValueError("Target manifest hash mismatch")
    rows = json.loads(data)
    ids = frozenset(row[0] for row in rows)
    if len(rows) != 154 or len(ids) != 154:
        raise ValueError("Expected 154 distinct targets")
    for i, key, lang, frames, tokens, _reason in rows:
        if not (
            0 <= i < len(a["split"])
            and a["split"][i] == 0
            and a["db_id"][i] == key
            and languages[a["language"][i]] == lang
            and a["frames"][i] == frames
            and a["token_length"][i] == tokens + 1 + int(a["variety"][i] > 0)
        ):
            raise ValueError(f"Target identity mismatch at row {i}")
    return ids


def check_voice(row, a):
    i = row["i"]
    if not (
        0 <= i < len(a["split"])
        and a["split"][i] == 0
        and a["db_id"][i] == row["db_id"]
        and a["voice_frames"][i] == len(row["mask"])
        and set(row["mask"]) <= set("012")
    ):
        raise ValueError(f"Voice identity or mask mismatch at row {i}")


def voice_rows(path, expected, a):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Voice manifest hash mismatch")
    data = json.loads(raw)
    if data["version"] != "v51-rms-50-40" or data["index"] != ORIGINAL:
        raise ValueError("Unknown voice manifest")
    masks = {}
    for row in data["voices"]:
        check_voice(row, a)
        if row["i"] in masks:
            raise ValueError("Duplicate voice row")
        masks[row["i"]] = row["mask"]
    return masks
