"""Paths, languages and prompts shared by the multilingual benchmark."""

from functools import lru_cache
import json
import os
from pathlib import Path

ROOT = Path(os.getenv("POKKA_MULTILINGUAL_ROOT", "outputs/multilingual"))
LANGS = {
    "ar": "arabic", "cs": "czech", "de": "german", "en": "english", "es": "spanish",
    "fr": "french", "hi": "hindi", "id": "indonesian", "it": "italian", "ja": "japanese",
    "ko": "korean", "nl": "dutch", "pl": "polish", "pt": "portuguese", "ru": "russian",
    "th": "thai", "tr": "turkish", "uk": "ukrainian", "vi": "vietnamese", "yue": "cantonese",
    "zh": "chinese",
}  # fmt: skip
SHARED = "ar cs de en es fr hi it ja ko pt ru uk zh".split()
SUPPORTED = {
    "pokka": list(LANGS),
    "mini": SHARED,
    "qwen": "zh en ja ko de fr ru pt es it".split(),
    "pocket": "en fr de pt it es nl".split(),
    "kokoro": "en es fr hi it ja pt zh".split(),
}
CER = {"zh", "ja", "ko", "th", "vi", "yue", "hi", "ar"}
SEEDS = (470, 1470, 2470)


@lru_cache(maxsize=1)
def dataset():
    from huggingface_hub import snapshot_download

    cache_dir = os.getenv("POKKA_DATASET_CACHE")
    try:
        return Path(
            snapshot_download(
                "MiniMaxAI/TTS-Multilingual-Test-Set",
                repo_type="dataset",
                cache_dir=cache_dir,
                local_files_only=True,
            )
        )
    except Exception:
        return Path(
            snapshot_download(
                "MiniMaxAI/TTS-Multilingual-Test-Set",
                repo_type="dataset",
                cache_dir=cache_dir,
            )
        )


def prompts(lang, count=50):
    data = dataset()
    name = LANGS[lang]
    transcripts = dict(
        line.split("|", 1)
        for line in (data / "speaker/prompt_text.txt").read_text(encoding="utf-8").splitlines()
        if "|" in line
    )
    lines = (data / "text" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines[:count]):
        speaker, text = line.split("|", 1)
        [ref] = sorted((data / "speaker" / name / speaker).glob("*.mp3"))
        yield dict(
            id=f"{lang}:{i:03}",
            language=lang,
            speaker=speaker,
            text=text.strip(),
            ref_wav=str(ref),
            ref_transcript=transcripts[ref.name].strip(),
        )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    """Replace the file in one step so an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
