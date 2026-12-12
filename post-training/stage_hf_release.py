"""Assemble the unified HuggingFace release directory `outputs/hf-release-pokka/` for `bgub/pokka` (Pokka 1.0).

Single source of truth:
  - Copies `LICENSE` and `docs/{architecture,benchmarks,training,voices,voice-attribution}.md`
    directly from the repository root so GitHub and HuggingFace never drift.
  - Builds `outputs/hf-release-pokka/README.md` by prepending the HuggingFace YAML model-card
    frontmatter to the repository's `README.md`.

Directory layout:
  outputs/hf-release-pokka/
  ├── README.md                 # HF frontmatter + approachable repo README
  ├── LICENSE                   # Apache-2.0
  ├── docs/                     # Copied verbatim from repo docs/
  ├── frontend/                 # Shared tokenizer, pin, and permissive dictionary assets
  ├── voices/                   # All 40 studio voice presets (330 KB) + voices.json + ATTRIBUTION.md
  ├── pokka-vocos/              # Standalone streaming Pokka Vocos Mimi vocoder (109 MB FP32 + config.json)
  ├── pokka-pytorch/            # Pokka 1.0 (421M) PyTorch FP32 (1.6 GB) + model.yaml
  ├── pokka-mini-pytorch/       # Pokka Mini 1.0 (91M backbone) PyTorch FP32 (423 MB) + model_mini.yaml
  ├── pokka-mlx-q4/             # Self-contained MLX Q4 Pokka bundle (376 MB, 25 langs, 40 voices)
  ├── pokka-mini-mlx-q4/        # Self-contained MLX Q4 Pokka Mini bundle (196 MB, 15 langs, 30 voices)
  └── pokka-mini-web/           # Slim Pokka Mini bundle for Rust CPU & browser WASM (103 MB, optional)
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
VOCOS_SRC = REPO_ROOT / "outputs" / "pokka-v5-vocoder-v2" / "vocos-v2-best.safetensors"
VOICES_SRC = REPO_ROOT / "outputs" / "pokka-v5-voices"
MLX_FLAG_SRC = REPO_ROOT / "outputs" / "pokka-v5-421m-b1-mlx-q4"
MLX_MINI_SRC = REPO_ROOT / "outputs" / "pokka-mini-v5-12l-mlx-q4"
WEB_MINI_SRC = REPO_ROOT / "outputs" / "pokka-mini-v5-12l-web"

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
        if "models" in ec:
            ec["models"] = ["pokka" if "421m" in m else "pokka-mini" if "mini" in m else m for m in ec["models"]]
        cleaned_voices.append(ec)
    reg_clean = {**reg, "version": "pokka-1.0-studio-cast", "voices": cleaned_voices}
    (v_dst / "voices.json").write_text(json.dumps(reg_clean, indent=2, ensure_ascii=False))
    shutil.copy2(REPO_ROOT / "docs" / "voice-attribution.md", v_dst / "ATTRIBUTION.md")

    # 3. Standalone pokka-vocos/
    voc_dst = RELEASE_DIR / "pokka-vocos"
    if voc_dst.exists():
        shutil.rmtree(voc_dst)
    voc_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(VOCOS_SRC, voc_dst / "pokka-vocos.safetensors")
    v_obj = load_vocos_from_torch_safetensors(VOCOS_SRC, q8=False, fp16=False)
    voc_cfg = {
        "name": "pokka-vocos",
        "version": "1.0.0",
        "arch": "causal_vocos_v2",
        "config": dict(v_obj.config),
        "recommended_mlx_quantization": {"mode": "q8", "group_size": 64},
    }
    (voc_dst / "config.json").write_text(json.dumps(voc_cfg, indent=2))

    # 4. PyTorch model configs (weights already staged in pokka*-pytorch/model.safetensors)
    pt_flag_dir = RELEASE_DIR / "pokka-pytorch"
    pt_mini_dir = RELEASE_DIR / "pokka-mini-pytorch"
    pt_flag_dir.mkdir(parents=True, exist_ok=True)
    pt_mini_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "training" / "configs" / "model_421m.yaml", pt_flag_dir / "model.yaml")
    shutil.copy2(
        REPO_ROOT / "training" / "configs" / "model_mini_12l.yaml",
        pt_mini_dir / "model_mini.yaml",
    )

    # 5. Self-contained MLX Q4 bundles (+ optional slim web/Rust bundle)
    _copy_tree_clean(MLX_FLAG_SRC, RELEASE_DIR / "pokka-mlx-q4")
    _copy_tree_clean(MLX_MINI_SRC, RELEASE_DIR / "pokka-mini-mlx-q4")
    if WEB_MINI_SRC.is_dir():
        _copy_tree_clean(WEB_MINI_SRC, RELEASE_DIR / "pokka-mini-web")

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
