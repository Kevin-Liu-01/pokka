"""Extend Pokka v4's 12,000-ID tokenizer to v5's 12,160-ID tokenizer and pin assets.

Run via:
  python -m rc.multilingual_v5.build_v5_tokenizer

Preserves all 12,000 existing v4 token IDs (0..11999) unchanged and appends:
  - 50 <en:*> IPA tokens (incl. <en:ˈ>, <en:ˌ>, <en:ɒ>)
  - 39 <fr:*> IPA tokens (isolated from <en:*>, atomic nasal vowels)
  - 3 English variety tags (<|var:en-US|>, <|var:en-GB|>, <|var:en-AU|>)
  - 18 atomic stressed Russian Cyrillic vowel tokens (а́..я́, А́..Я́)
  - 50 reserved alignment tokens (<|reserved_v5_00|>..<|reserved_v5_49|>)
Total: 12,160 IDs (190 * 64, Tensor Core aligned).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer

from pokka import constants as C
from pokka.frontend.frontend import (
    CONTROLS,
    INVENTORY_VERSION,
    NORMALIZER_VERSION,
    RU_STRESSED_VOWELS,
    PokkaV5Frontend,
    all_phonetic_tokens,
    phonetic_token_inventory,
    v5_added_phonetic_tokens,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v5_tokenizer(
    *,
    base_tokenizer_path: Path = C.V4_TOKENIZER_PATH,
    assets_dir: Path = C.V5_ASSETS_DIR,
    output_dir: Path = C.V5_DIR,
) -> dict:
    base_path = Path(base_tokenizer_path)
    assets = Path(assets_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(base_path))
    base_size = tok.get_vocab_size()
    if base_size != C.V4_VOCAB_SIZE:
        raise ValueError(f"Expected {C.V4_VOCAB_SIZE}-ID v4 base tokenizer, got {base_size}")

    en_fr_tokens = v5_added_phonetic_tokens()
    new_var_tokens = [f"<|var:{v}|>" for v in C.EN_VARIETIES]
    ru_tokens = list(RU_STRESSED_VOWELS)

    special_additions = en_fr_tokens + new_var_tokens
    n_needed_reserved = C.V5_VOCAB_SIZE - base_size - len(special_additions) - len(ru_tokens)
    if n_needed_reserved < 0:
        raise ValueError(
            f"V5 additions exceed {C.V5_VOCAB_SIZE} budget by {-n_needed_reserved}"
        )
    reserved_tokens = [f"<|reserved_v5_{i:02d}|>" for i in range(n_needed_reserved)]

    # Verify zero collisions with base v4 vocabulary.
    base_vocab = tok.get_vocab()
    for t in special_additions + ru_tokens + reserved_tokens:
        if t in base_vocab:
            raise ValueError(f"Token collision with v4 base vocab: {t!r}")

    added_special = tok.add_special_tokens(special_additions)
    if added_special != len(special_additions):
        raise ValueError(
            f"Expected {len(special_additions)} special tokens added, got {added_special}"
        )

    # Add Russian stressed vowels as non-special atomic tokens so decode() roundtrips cleanly.
    added_ru = tok.add_tokens(
        [AddedToken(s, normalized=False, special=False) for s in ru_tokens]
    )
    if added_ru != len(ru_tokens):
        raise ValueError(f"Expected {len(ru_tokens)} RU stressed vowels added, got {added_ru}")

    added_res = tok.add_special_tokens(reserved_tokens)
    if added_res != len(reserved_tokens):
        raise ValueError(
            f"Expected {len(reserved_tokens)} reserved tokens added, got {added_res}"
        )

    final_size = tok.get_vocab_size()
    if final_size != C.V5_VOCAB_SIZE or final_size % 64 != 0:
        raise ValueError(f"Expected vocab_size={C.V5_VOCAB_SIZE}, got {final_size}")

    # Verify all asset files exist and compute deterministic SHA-256 digests.
    asset_sha256: dict[str, str] = {}
    asset_bytes: dict[str, int] = {}
    for key, fname in C.ASSET_FILES.items():
        apath = assets / fname
        if not apath.is_file():
            raise FileNotFoundError(
                f"Missing Stage 1 dictionary asset {apath}. Run build_assets.py first."
            )
        asset_sha256[key] = _sha256(apath)
        asset_bytes[key] = apath.stat().st_size

    tok_out = out_dir / C.V5_TOKENIZER_PATH.name
    pin_out = out_dir / C.V5_FRONTEND_PIN_PATH.name
    tok.save(str(tok_out))
    tok_sha = _sha256(tok_out)

    # Verify roundtrip with PokkaV5Frontend (with verify_pin=False before writing pin).
    fe = PokkaV5Frontend(tok_out, assets_dir=assets, verify_pin=False)
    for t in ru_tokens:
        enc = tok.encode(t, add_special_tokens=False)
        if len(enc.ids) != 1 or tok.decode(enc.ids) != t:
            raise ValueError(f"Russian stressed vowel roundtrip failed for {t!r}")

    inv = phonetic_token_inventory()
    pin = {
        "tokenizer_sha256": tok_sha,
        "base_v4_tokenizer_sha256": _sha256(base_path),
        "vocab_size": final_size,
        "normalizer_version": NORMALIZER_VERSION,
        "phonetic_inventory_version": INVENTORY_VERSION,
        "asset_files": dict(C.ASSET_FILES),
        "asset_sha256": asset_sha256,
        "asset_bytes": asset_bytes,
        "inventory_counts": {k: len(v) for k, v in inv.items()},
        "lang_token_ids": fe.lang_token_ids,
        "variety_token_ids": fe.variety_token_ids,
        "phonetic_token_ids": fe.units,
        "ru_stressed_vowel_ids": {t: tok.token_to_id(t) for t in ru_tokens},
        "control_token_ids": {t: tok.token_to_id(t) for t in CONTROLS},
        "reserved_token_ids": {t: tok.token_to_id(t) for t in reserved_tokens},
    }
    pin_out.write_text(json.dumps(pin, ensure_ascii=False, indent=2) + "\n")

    # Re-load with verify_pin=True to guarantee strict verification passes.
    PokkaV5Frontend(tok_out, pin_path=pin_out, assets_dir=assets, verify_pin=True)
    return pin


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-tokenizer", type=Path, default=C.V4_TOKENIZER_PATH)
    p.add_argument("--assets-dir", type=Path, default=C.V5_ASSETS_DIR)
    p.add_argument("--output-dir", type=Path, default=C.V5_DIR)
    args = p.parse_args()
    pin = build_v5_tokenizer(
        base_tokenizer_path=args.base_tokenizer,
        assets_dir=args.assets_dir,
        output_dir=args.output_dir,
    )
    print(
        f"Built v5 tokenizer: {pin['vocab_size']} IDs | "
        f"SHA-256={pin['tokenizer_sha256'][:16]}... | "
        f"inventory={pin['inventory_counts']}"
    )


if __name__ == "__main__":
    main()
