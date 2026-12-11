"""Assemble the unified HuggingFace release directory `outputs/hf-release-pokka/` for `bgub/pokka`.

Single source of truth:
  - Copies `LICENSE` and `docs/{architecture,benchmarks,training,voices,voice-attribution}.md`
    directly from the repository root so GitHub and HuggingFace never drift.
  - Builds `outputs/hf-release-pokka/README.md` by prepending the HuggingFace YAML model-card
    frontmatter to the repository's `README.md`.

Directory layout:
  outputs/hf-release-pokka/
  ├── README.md                     # HF frontmatter + approachable repo README
  ├── LICENSE                       # Apache-2.0
  ├── docs/                         # Copied verbatim from repo docs/
  ├── frontend/                     # Unified v5 tokenizer, pin, and permissive dictionary assets
  ├── voices/                       # All 40 studio voice presets (330 KB) + voices.json + ATTRIBUTION.md
  ├── vocos-v2/                     # Standalone Causal Vocos v2 Mimi vocoder (109 MB FP32 + config.json)
  ├── pokka-v5-421m-pytorch/        # Flagship 421M B=1 PyTorch FP32 (1.6 GB) + model.yaml
  ├── pokka-mini-v5-12l-pytorch/    # Pokka-Mini 12L B=1 PyTorch FP32 (423 MB) + model_mini_12l.yaml
  ├── pokka-v5-421m-mlx-q4/         # Self-contained MLX Q4 Flagship bundle (376 MB, 40 voices)
  └── pokka-mini-v5-12l-mlx-q4/     # Self-contained MLX Q4 Mini 12L bundle (196 MB, 30 voices)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.inference.mlx_vocos import load_vocos_from_torch_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = REPO_ROOT / "outputs" / "hf-release-pokka"
VOCOS_V2_SRC = REPO_ROOT / "outputs" / "pokka-v5-vocoder-v2" / "vocos-v2-best.safetensors"
VOICES_SRC = REPO_ROOT / "outputs" / "pokka-v5-voices"
MLX_FLAG_SRC = REPO_ROOT / "outputs" / "pokka-v5-421m-b1-mlx-q4"
MLX_MINI_SRC = REPO_ROOT / "outputs" / "pokka-mini-v5-12l-mlx-q4"

HF_FRONTMATTER = """---
license: apache-2.0
pipeline_tag: text-to-speech
library_name: mlx
language:
  - en
  - es
  - fr
  - de
  - it
  - pt
  - ru
  - ar
  - zh
  - ja
  - ko
  - hi
  - cs
  - uk
  - fa
  - tr
  - id
  - pl
  - nl
  - vi
  - yue
  - sv
  - ur
  - th
  - bn
tags:
  - text-to-speech
  - tts
  - multilingual
  - mlx
  - apple-silicon
  - voice-cloning
  - mimi
  - vocos
  - flow-matching
---

"""


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def stage_release() -> None:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Shared frontend/
    fe_dst = RELEASE_DIR / "frontend"
    if fe_dst.exists():
        shutil.rmtree(fe_dst)
    fe_dst.mkdir(parents=True)
    shutil.copy2(V5_TOKENIZER_PATH, fe_dst / "tokenizer-v5.json")
    shutil.copy2(V5_FRONTEND_PIN_PATH, fe_dst / "frontend-pin.json")
    shutil.copytree(V5_ASSETS_DIR, fe_dst / "assets")

    # 2. Shared voices/ (40 presets, voices.json without local preview paths, ATTRIBUTION.md)
    v_dst = RELEASE_DIR / "voices"
    if v_dst.exists():
        shutil.rmtree(v_dst)
    (v_dst / "presets").mkdir(parents=True)
    reg = json.loads((VOICES_SRC / "voices.json").read_text())
    cleaned_voices = []
    for entry in reg["voices"]:
        st_src = VOICES_SRC / entry["preset_file"]
        shutil.copy2(st_src, v_dst / "presets" / st_src.name)
        ec = {k: v for k, v in entry.items() if k != "previews"}
        cleaned_voices.append(ec)
    reg_clean = {**reg, "voices": cleaned_voices}
    (v_dst / "voices.json").write_text(json.dumps(reg_clean, indent=2, ensure_ascii=False))
    shutil.copy2(VOICES_SRC / "ATTRIBUTION.md", v_dst / "ATTRIBUTION.md")

    # 3. Standalone vocos-v2/
    voc_dst = RELEASE_DIR / "vocos-v2"
    voc_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(VOCOS_V2_SRC, voc_dst / "vocos-v2.safetensors")
    v_obj = load_vocos_from_torch_safetensors(VOCOS_V2_SRC, q8=False, fp16=False)
    voc_cfg = {
        "arch": "causal_vocos_v2",
        "stage": "stage2_studio_polish_10k_ema",
        "config": dict(v_obj.config),
        "recommended_mlx_quantization": {"mode": "q8", "group_size": 64},
    }
    (voc_dst / "config.json").write_text(json.dumps(voc_cfg, indent=2))

    # 4. PyTorch model configs (weights already staged in pokka-*-pytorch/model.safetensors)
    pt_flag_dir = RELEASE_DIR / "pokka-v5-421m-pytorch"
    pt_mini_dir = RELEASE_DIR / "pokka-mini-v5-12l-pytorch"
    pt_flag_dir.mkdir(parents=True, exist_ok=True)
    pt_mini_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "training" / "configs" / "model_421m.yaml", pt_flag_dir / "model.yaml")
    shutil.copy2(
        REPO_ROOT / "training" / "configs" / "model_mini_12l.yaml",
        pt_mini_dir / "model_mini_12l.yaml",
    )

    # 5. Self-contained MLX Q4 bundles
    _copy_tree_clean(MLX_FLAG_SRC, RELEASE_DIR / "pokka-v5-421m-mlx-q4")
    _copy_tree_clean(MLX_MINI_SRC, RELEASE_DIR / "pokka-mini-v5-12l-mlx-q4")

    # 6. Single-source-of-truth README.md, LICENSE, and docs/ copied from repo root
    shutil.copy2(REPO_ROOT / "LICENSE", RELEASE_DIR / "LICENSE")
    docs_dst = RELEASE_DIR / "docs"
    _copy_tree_clean(REPO_ROOT / "docs", docs_dst)
    repo_readme = (REPO_ROOT / "README.md").read_text()
    (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + repo_readme)

    # Print inventory
    total_bytes = 0
    print(f"\n=== Staged HuggingFace Release: {RELEASE_DIR} ===")
    for sub in sorted(RELEASE_DIR.iterdir()):
        if sub.is_file():
            sz = sub.stat().st_size
            total_bytes += sz
            print(f"  {sub.name:32s} {sz/1e6:8.2f} MB")
        else:
            sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
            n_files = sum(1 for f in sub.rglob("*") if f.is_file())
            total_bytes += sz
            print(f"  {sub.name + '/':32s} {sz/1e6:8.2f} MB  ({n_files} files)")
    print(f"  {'TOTAL':32s} {total_bytes/1e6:8.2f} MB ({total_bytes/1e9:.2f} GB)")


if __name__ == "__main__":
    stage_release()
