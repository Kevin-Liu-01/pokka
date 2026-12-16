"""Tests for the pure-NumPy/PyTorch Q4/Q6/Q8 bundle exporter and Rust CPU/Metal roundtrip."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch
from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.models.mimi import build_mimi
from pocket_tts.utils.config import load_config
from safetensors.numpy import load_file as load_np
from safetensors.numpy import save_file as save_np
from training.modules.utils import stamp_state_names

from pokka import PokkaTTS, split_text_for_tts
from pokka._native import PokkaEngine
from pokka.constants import V5_ASSETS_DIR, V5_FRONTEND_PIN_PATH, V5_TOKENIZER_PATH
from pokka.inference.export import dequantize_affine, export_bundle, quantize_affine
from pokka.inference.synthesis import _trim_chunk_silence
from pokka.vocoder.models import LookaheadVocosDecoder


def _build_and_save_toy_ckpt(
    path: Path,
    *,
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    num_layers: int,
    dim_ff: int,
    z_dim: int | None,
    n_bins: int,
    rotary_dim_fraction: float,
    four_norm: bool,
    prefix_lm: bool,
    seed: int = 123,
) -> FlowLMModel:
    cfg = load_config(Path("training/configs/model_421m.yaml"))
    cfg.flow_lm.z_dim = z_dim
    cfg.flow_lm.transformer.d_model = d_model
    cfg.flow_lm.transformer.dim_feedforward = dim_ff
    cfg.flow_lm.transformer.num_heads = num_heads
    cfg.flow_lm.transformer.num_kv_heads = num_kv_heads
    cfg.flow_lm.transformer.num_layers = num_layers
    cfg.flow_lm.transformer.rotary_dim_fraction = rotary_dim_fraction
    cfg.flow_lm.transformer.four_norm = four_norm
    cfg.flow_lm.transformer.prefix_lm = prefix_lm
    cfg.flow_lm.lookup_table.dim = d_model
    cfg.flow_lm.lookup_table.n_bins = n_bins
    cfg.flow_lm.flow.dim = 64
    cfg.flow_lm.flow.depth = 2

    torch.manual_seed(seed)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(d_model, 32) * 0.1)
    with torch.no_grad():
        for layer in fl.transformer.layers:
            if layer.norm1_post is not None:
                layer.norm1_post.weight.uniform_(0.7, 1.3)
                layer.norm2_post.weight.uniform_(0.7, 1.3)
    mimi = build_mimi(cfg.mimi)

    sd = {f"flow_lm.{k}": v.detach().cpu().contiguous() for k, v in fl.state_dict().items()}
    sd.update({f"mimi.{k}": v.detach().cpu().contiguous() for k, v in mimi.state_dict().items()})
    safetensors.torch.save_file(sd, str(path))
    fl.eval()
    stamp_state_names(fl)
    return fl


def _save_toy_vocos(path: Path) -> Path:
    torch.manual_seed(17)
    vocos = LookaheadVocosDecoder(dim=64, num_layers=2, mult=2).eval()
    vocos_cfg = {
        "arch": "vocos",
        "in_dim": 32,
        "dim": 64,
        "num_layers": 2,
        "mult": 2,
        "pre_kernel_size": 3,
        "pre_right_pad": vocos.pre_right_pad,
        "kernel_size": 7,
        "block_right_pads": vocos.block_right_pads,
        "upsample_factor": 8,
        "n_fft": 960,
        "hop_length": 240,
        "istft_lookahead_hops": vocos.istft_lookahead_hops,
        "log_mag_min": -12.0,
        "log_mag_max": 6.0,
    }
    safetensors.torch.save_file(
        {k: v.detach().cpu().contiguous() for k, v in vocos.state_dict().items()},
        str(path),
        metadata={"config_json": json.dumps(vocos_cfg)},
    )
    return path


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_quantize_dequantize_affine_roundtrip(bits: int, dtype) -> None:
    rng = np.random.default_rng(100 + bits)
    w = (rng.standard_normal((16, 128)) * 0.25).astype(dtype)
    w[0, :64] = 0.0  # all-zero group
    w[1, :64] = 0.5  # constant non-zero group

    packed, scales, biases = quantize_affine(w, group_size=64, bits=bits)
    assert packed.dtype == np.uint32
    assert scales.dtype == dtype and biases.dtype == dtype
    assert scales.shape == (16, 2) and biases.shape == (16, 2)
    assert packed.shape == (16, (128 * bits) // 32)

    deq = dequantize_affine(packed, scales, biases, group_size=64, bits=bits)
    assert deq.shape == w.shape
    assert np.isfinite(deq).all()
    # Constant groups reconstruct accurately
    np.testing.assert_allclose(deq[0, :64], 0.0, atol=1e-6)
    np.testing.assert_allclose(deq[1, :64], 0.5, atol=1e-3)
    # Relative quantization error shrinks rapidly with bit width
    rel_err = np.linalg.norm(deq - w.astype(np.float32)) / np.linalg.norm(w.astype(np.float32))
    tol = {4: 0.10, 6: 0.03, 8: 0.01}[bits]
    assert rel_err < tol


@pytest.mark.parametrize(
    "label,mode,rope_frac,z_dim",
    [
        ("flagship_partial_q4", "q4", 0.5, None),
        ("flagship_full_q4", "q4", 1.0, None),
        ("native_mini_full_q8", "q8", 1.0, None),
        ("distilled_mini_q4", "q4", 0.5, 256),
    ],
)
def test_export_bundle_and_rust_cpu_roundtrip(
    tmp_path: Path, label: str, mode: str, rope_frac: float, z_dim: int | None
) -> None:
    ckpt = tmp_path / f"{label}.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=2,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=z_dim,
        n_bins=12160,
        rotary_dim_fraction=rope_frac,
        four_norm=True,
        prefix_lm=True,
        seed=42,
    )
    voc_st = _save_toy_vocos(tmp_path / f"{label}_vocos.safetensors")
    voices_dir = tmp_path / "voices_empty"
    voices_dir.mkdir(exist_ok=True)

    pkg = export_bundle(
        tmp_path / f"pkg_{label}",
        checkpoint=ckpt,
        mode=mode,
        mimi_fp16=True,
        flow_fp16=False,
        rotary_dim_fraction=rope_frac,
        tokenizer_path=V5_TOKENIZER_PATH,
        default_cfg=1.0,
        vocos_path=voc_st,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=voices_dir,
        version="pokka-1.1-test",
    )

    cfg = json.loads((pkg / "config.json").read_text())
    assert cfg["arch"]["rotary_dim_fraction"] == pytest.approx(rope_frac)
    assert cfg["arch"]["z_dim"] == z_dim
    assert cfg["quantization"]["bits"] == (4 if mode == "q4" else 8)
    assert cfg["flow_quantization"] == {"bits": 8, "group_size": 64, "fused_adaln": True}
    assert cfg["mimi_encoder_only"] is True
    assert (pkg / "tokenizer-v5.json").is_file()
    assert (pkg / "frontend-pin.json").is_file()
    assert (pkg / "assets").is_dir()
    assert (pkg / "assets/en_pos.bin.gz").is_file()

    saved_keys = set(load_np(str(pkg / "model.safetensors")).keys())
    assert not any(k.startswith(("mimi.decoder.", "mimi.upsample.", "mimi.quantizer.")) for k in saved_keys)
    assert any(k.startswith("mimi.encoder.") for k in saved_keys)
    assert any(k.startswith("vocos.") for k in saved_keys)
    assert "flow_lm.flow_net.t_const" in saved_keys
    assert "flow_lm.flow_net.fused_adaln.weight" in saved_keys
    assert "flow_lm.flow_net.fused_adaln.scales" in saved_keys

    eng = PokkaEngine(str(pkg), q8_flow=True, load_frontend=False, backend="cpu")
    rng = np.random.default_rng(7)
    v_lat = eng.encode_voice((rng.standard_normal(24000) * 0.1).astype(np.float32))
    assert v_lat.ndim == 2 and v_lat.shape[1] == 32 and np.isfinite(v_lat).all()

    pcm, stats = eng.synthesize_with_latents(
        [10, 20, 30, 12100], v_lat, seed=470, max_steps=6, eos_threshold=100.0, chunk_frames=4
    )
    assert len(pcm) == 6 * 1920
    assert np.isfinite(pcm).all()
    assert stats["steps"] == 6


def test_export_bundle_from_bundle_and_voices(tmp_path: Path) -> None:
    vdir = tmp_path / "voices_src"
    (vdir / "presets").mkdir(parents=True)
    save_np({"voice_latents": np.ones((12, 32), dtype=np.float32)}, str(vdir / "presets/en-us-f.safetensors"))
    save_np({"voice_latents": np.full((12, 32), 2.0, dtype=np.float32)}, str(vdir / "presets/en-gb-m.safetensors"))
    save_np({"voice_latents": np.full((12, 32), 3.0, dtype=np.float32)}, str(vdir / "presets/fr.safetensors"))
    (vdir / "ATTRIBUTION.md").write_text("# Attribution\n")
    (vdir / "voices.json").write_text(
        json.dumps(
            {
                "version": "test-v1",
                "default_by_lang": {"en": "en-us-f", "fr": "fr"},
                "default_by_variety": {"en-US": "en-us-f", "en-GB": "en-gb-m"},
                "voices": [
                    {"id": "en-us-f", "lang": "en", "variety": "en-US", "preset_file": "presets/en-us-f.safetensors"},
                    {"id": "en-gb-m", "lang": "en", "variety": "en-GB", "preset_file": "presets/en-gb-m.safetensors"},
                    {"id": "fr", "lang": "fr", "variety": "", "preset_file": "presets/fr.safetensors"},
                ],
            }
        )
    )

    ckpt = tmp_path / "mini_toy.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=2,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=None,
        n_bins=12160,
        rotary_dim_fraction=1.0,
        four_norm=True,
        prefix_lm=True,
        seed=99,
    )
    voc_st = _save_toy_vocos(tmp_path / "vocos.safetensors")

    pkg1 = export_bundle(
        tmp_path / "pkg1",
        checkpoint=ckpt,
        mode="q8",
        vocos_path=voc_st,
        vocos_mode="q8",
        tokenizer_path=V5_TOKENIZER_PATH,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=vdir,
        voices_filter=["en-us-f", "en-gb-m"],
        version="pokka-1.1",
    )

    # Re-export using --from-bundle preserving exact transformer weights
    pkg2 = export_bundle(
        tmp_path / "pkg2",
        from_bundle=pkg1,
        vocos_path=voc_st,
        vocos_mode="q8",
        tokenizer_path=V5_TOKENIZER_PATH,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=vdir,
        voices_filter=["en-us-f", "en-gb-m"],
        version="pokka-1.1-repacked",
    )
    w1 = load_np(str(pkg1 / "model.safetensors"))
    w2 = load_np(str(pkg2 / "model.safetensors"))
    assert w1.keys() == w2.keys()
    for k in w1:
        np.testing.assert_array_equal(w1[k], w2[k])

    tts = PokkaTTS.from_pretrained(pkg2, backend="cpu")
    assert tts.list_voices() == ["en-us-f", "en-gb-m"]
    assert tts.voice_info("en-gb-m")["variety"] == "en-GB"
    assert float(tts.load_voice("en-us-f").mean()) == pytest.approx(1.0)
    assert float(tts.load_voice("en", variety="en-GB").mean()) == pytest.approx(2.0)
    assert float(tts.load_voice("en-GB").mean()) == pytest.approx(2.0)
    assert float(tts.load_voice(vdir / "presets/fr.safetensors").mean()) == pytest.approx(3.0)
    with pytest.raises(KeyError):
        tts.load_voice("fr")


def test_split_text_for_tts_and_silence_trimming() -> None:
    def enc(s: str) -> list[int]:
        return [1] * (len(s.split()) * 4 + 2)

    chunks = split_text_for_tts(
        "Welcome to Pokka multilingual voice synthesis. This is a second sentence with plenty of room.",
        enc,
        max_tokens=280,
    )
    assert [c for c, _ in chunks] == [
        "Welcome to Pokka multilingual voice synthesis.",
        "This is a second sentence with plenty of room.",
    ]

    merged = split_text_for_tts("Hi. Welcome to Pokka multilingual synthesis.", enc, max_tokens=280)
    assert [c for c, _ in merged] == ["Hi. Welcome to Pokka multilingual synthesis."]

    merged_tail = split_text_for_tts("He looked up quickly across the empty hallway. No.", enc, max_tokens=280)
    assert [c for c, _ in merged_tail] == ["He looked up quickly across the empty hallway. No."]

    packed = split_text_for_tts(
        "Welcome to Pokka. This is a second sentence.",
        enc,
        max_tokens=280,
        split_by_sentence=False,
    )
    assert len(packed) == 1

    sr = 24000
    lead = np.zeros(int(0.45 * sr), dtype=np.float32)
    tone1 = (0.2 * np.sin(np.linspace(0, 40 * np.pi, int(0.30 * sr)))).astype(np.float32)
    mid_pause = np.zeros(int(0.25 * sr), dtype=np.float32)
    tone2 = (0.2 * np.sin(np.linspace(0, 40 * np.pi, int(0.30 * sr)))).astype(np.float32)
    trail = np.zeros(int(0.55 * sr), dtype=np.float32)
    raw = np.concatenate([lead, tone1, mid_pause, tone2, trail])
    trimmed = _trim_chunk_silence(raw)
    assert 0.90 * sr <= len(trimmed) <= 0.96 * sr

    silent = np.zeros(2400, dtype=np.float32)
    assert len(_trim_chunk_silence(silent)) == len(silent)


def test_export_reproduces_shipped_mini_1_0_bit_exact(tmp_path: Path) -> None:
    pt_path = Path("outputs/hf-release-pokka-1.0/pokka-mini-pytorch/model.safetensors")
    voc_path = Path("outputs/hf-release-pokka-1.0/pokka-vocos/pokka-vocos.safetensors")
    shipped = Path("outputs/hf-release-pokka-1.0/pokka-mini-q8")
    if not (pt_path.is_file() and voc_path.is_file() and (shipped / "model.safetensors").is_file()):
        pytest.skip("Local Pokka 1.0 release checkpoints not present")

    voices_dir = tmp_path / "voices_empty"
    voices_dir.mkdir()
    rebuilt = export_bundle(
        tmp_path / "rebuilt_mini",
        checkpoint=pt_path,
        mode="q8",
        mimi_fp16=True,
        flow_fp16=False,
        vocos_path=voc_path,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        tokenizer_path=V5_TOKENIZER_PATH,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=voices_dir,
        version="pokka-mini-1.0-q8",
    )

    w_ship = load_np(str(shipped / "model.safetensors"))
    w_new = load_np(str(rebuilt / "model.safetensors"))
    assert set(w_ship.keys()) == set(w_new.keys())
    for k in w_ship:
        np.testing.assert_array_equal(w_ship[k], w_new[k])

    # Confirm Rust CPU (and Metal on Apple Silicon) produce bit-identical audio
    toks = [10, 42, 120, 250]
    voice = np.zeros((6, 32), dtype=np.float32)
    backends = ["cpu", "metal"] if (sys.platform == "darwin" and platform.machine() == "arm64") else ["cpu"]
    for backend in backends:
        e1 = PokkaEngine(str(shipped), load_frontend=False, backend=backend, q8_flow=(backend == "cpu"))
        e2 = PokkaEngine(str(rebuilt), load_frontend=False, backend=backend, q8_flow=(backend == "cpu"))
        p1, _ = e1.synthesize_with_latents(toks, voice, seed=470, max_steps=6, eos_threshold=100.0)
        p2, _ = e2.synthesize_with_latents(toks, voice, seed=470, max_steps=6, eos_threshold=100.0)
        np.testing.assert_array_equal(p1, p2)


@pytest.mark.parametrize(
    "label,mode,rope_frac,z_dim",
    [
        ("native_mini_1_1_q8", "q8", 1.0, None),
        ("pokka_1_0_mini_q4", "q4", 0.5, 128),
    ],
)
def test_export_web_bundle_native_mini_1_1_and_1_0_compat(
    tmp_path: Path, label: str, mode: str, rope_frac: float, z_dim: int | None
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_web_bundle", Path("post-training/export_web_bundle.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ckpt = tmp_path / f"{label}.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=2,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=z_dim,
        n_bins=12160,
        rotary_dim_fraction=rope_frac,
        four_norm=True,
        prefix_lm=True,
        seed=55,
    )
    voc_st = _save_toy_vocos(tmp_path / f"{label}_vocos.safetensors")
    vdir = tmp_path / f"voices_{label}"
    (vdir / "presets").mkdir(parents=True)
    save_np({"voice_latents": np.full((6, 32), 0.1, dtype=np.float32)}, str(vdir / "presets/en-us-m.safetensors"))

    src_pkg = export_bundle(
        tmp_path / f"src_{label}",
        checkpoint=ckpt,
        mode=mode,
        mimi_fp16=True,
        flow_fp16=False,
        rotary_dim_fraction=rope_frac,
        tokenizer_path=V5_TOKENIZER_PATH,
        default_cfg=1.0,
        vocos_path=voc_st,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=vdir,
        version=f"test-{label}",
    )

    web_dir = tmp_path / f"web_{label}"
    mod.export_web_bundle(src_pkg, web_dir, keep_all_dicts=False)

    cfg = json.loads((web_dir / "config.json").read_text())
    assert cfg["web_bundle"] is True
    assert cfg["has_mimi"] is False
    assert "mimi_encoder_only" not in cfg
    assert cfg["arch"]["z_dim"] == z_dim
    assert cfg["arch"]["rotary_dim_fraction"] == pytest.approx(rope_frac)
    assert (web_dir / "frontend-pin.json").is_file()
    assert (web_dir / "tokenizer-v5.json").is_file()
    assert (web_dir / "assets/en_pos.bin.gz").is_file()
    assert (web_dir / "voices/presets/en-us-m.safetensors").is_file()

    web_keys = set(load_np(str(web_dir / "model.safetensors")).keys())
    assert not any(k.startswith("mimi.") for k in web_keys)
    assert "flow_lm.flow_net.t_const" in web_keys
    assert "flow_lm.flow_net.fused_adaln.weight" in web_keys
    assert "flow_lm.flow_net.fused_adaln.scales" in web_keys
    assert ("flow_lm.z_proj.weight" in web_keys) == (z_dim is not None)

    eng = PokkaEngine(str(web_dir), q8_flow=False, load_frontend=False, backend="cpu")
    pcm, stats = eng.synthesize_tokens(
        [10, 20, 30, 12100], voice="en-us-m", seed=470, max_steps=6, eos_threshold=100.0, chunk_frames=4
    )
    assert len(pcm) == 6 * 1920
    assert np.isfinite(pcm).all()
    assert stats["steps"] == 6


def test_export_bundle_flow_mode_fp32_opt_in_and_upgrade(tmp_path: Path) -> None:
    ckpt = tmp_path / "toy_flow.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=2,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=None,
        n_bins=12160,
        rotary_dim_fraction=1.0,
        four_norm=True,
        prefix_lm=True,
        seed=31,
    )
    voc_st = _save_toy_vocos(tmp_path / "vocos.safetensors")

    pkg_fp32 = export_bundle(
        tmp_path / "pkg_flow_fp32",
        checkpoint=ckpt,
        mode="q8",
        flow_mode="fp32",
        vocos_path=voc_st,
        vocos_mode="q8",
        tokenizer_path=V5_TOKENIZER_PATH,
    )
    cfg_fp32 = json.loads((pkg_fp32 / "config.json").read_text())
    w_fp32 = load_np(str(pkg_fp32 / "model.safetensors"))
    assert "flow_quantization" not in cfg_fp32
    assert "flow_lm.flow_net.time_embed.0.freqs" in w_fp32
    assert "flow_lm.flow_net.fused_adaln.weight" not in w_fp32

    # Upgrade an existing FP32-flow bundle to Q8_64 in-place via from_bundle + flow_mode="q8"
    pkg_upgraded = export_bundle(
        tmp_path / "pkg_flow_q8_upgraded",
        from_bundle=pkg_fp32,
        flow_mode="q8",
        tokenizer_path=V5_TOKENIZER_PATH,
    )
    # Direct checkpoint export with default flow_mode="q8" must match the upgraded bundle bit-for-bit
    pkg_direct = export_bundle(
        tmp_path / "pkg_flow_q8_direct",
        checkpoint=ckpt,
        mode="q8",
        vocos_path=voc_st,
        vocos_mode="q8",
        tokenizer_path=V5_TOKENIZER_PATH,
    )
    w_up = load_np(str(pkg_upgraded / "model.safetensors"))
    w_dir = load_np(str(pkg_direct / "model.safetensors"))
    assert set(w_up.keys()) == set(w_dir.keys())
    for k in w_dir:
        np.testing.assert_array_equal(w_up[k], w_dir[k])
