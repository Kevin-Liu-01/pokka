"""Unit tests for MLX Pokka v5 runtime (Partial RoPE, 4-norm, Prefix-LM, self-contained Vocos bundle) & v4 compat."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
import safetensors.torch
import torch
from mlx.utils import tree_flatten
from pocket_tts.models.flow_lm import FlowLMModel, lsd_decode
from pocket_tts.models.mimi import build_mimi
from pocket_tts.modules.stateful_module import increment_steps, init_states
from pocket_tts.utils.config import load_config
from training.modules.utils import stamp_state_names

from pokka.mlx_mini import (
    load_mini_from_torch_safetensors,
    load_mini_mlx_package,
    save_mini_mlx_package,
    split_text_for_tts,
)
from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)

VOCOS_BEST = Path(__file__).resolve().parent.parent / "outputs" / "pokka-v5-vocoder" / "vocos-v5-best.safetensors"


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


def _pt_decode_eos(
    fl: FlowLMModel,
    token_ids: list[int],
    voice_np: np.ndarray,
    noises_np: np.ndarray,
    *,
    cfg_coef: float,
    prefix_lm: bool,
) -> np.ndarray:
    n_steps = noises_np.shape[0]
    with torch.no_grad():
        t_emb = fl.conditioner(torch.tensor(token_ids, dtype=torch.long)[None])[0]
        v_emb = torch.nn.functional.linear(torch.from_numpy(voice_np)[None], fl.speaker_proj_weight)[0]
        prefix_c = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)[None]
        st_c = init_states(fl, 1, prefix_c.shape[1] + n_steps + 2)
        st_u = init_states(fl, 1, 1 + n_steps + 2) if cfg_coef != 1.0 else None

        if prefix_lm:
            _ = fl.transformer(prefix_c, st_c, is_prefix=True)
            increment_steps(fl, st_c, increment=prefix_c.shape[1])
            if st_u is not None:
                _ = fl.transformer(fl.bos_before_voice, st_u, is_prefix=True)
                increment_steps(fl, st_u, increment=1)

        eos_out = []
        x_in = fl.bos_emb.view(1, 1, -1)
        for s in range(n_steps):
            inp = fl.input_linear(x_in)
            if not prefix_lm and s == 0:
                inp_c = torch.cat([prefix_c, inp], dim=1)
                inp_u = torch.cat([fl.bos_before_voice, inp], dim=1)
            else:
                inp_c = inp
                inp_u = inp
            hc = fl.out_norm(fl.transformer(inp_c, st_c))
            if fl.z_proj is not None:
                hc = fl.z_proj(hc)
            zc = hc[:, -1].float()
            increment_steps(fl, st_c, increment=inp_c.shape[1])

            if st_u is not None:
                hu = fl.out_norm(fl.transformer(inp_u, st_u))
                if fl.z_proj is not None:
                    hu = fl.z_proj(hu)
                zu = hu[:, -1].float()
                increment_steps(fl, st_u, increment=inp_u.shape[1])
                z = zu + cfg_coef * (zc - zu)
            else:
                z = zc
            eos_out.append(float(fl.out_eos(z)[0, 0].item()))
            nxt = lsd_decode(partial(fl.flow_net, z), torch.from_numpy(noises_np[s : s + 1]), 1)
            x_in = nxt[:, None, :]
    return np.array(eos_out)


def test_mlx_v5_pytorch_parity_flagship_and_mini_z_proj(tmp_path: Path):
    rng = np.random.default_rng(7)
    token_ids = [10, 42, 12050, 99, 12155, 7, 13, 88, 250]
    voice_np = (rng.standard_normal((10, 32)) * 0.4).astype(np.float32)
    noises_np = (rng.standard_normal((5, 32)) * 0.5).astype(np.float32)

    for name, d_m, nh, nkv, nl, ff, z_dim in [
        ("v5_flagship_toy", 128, 4, 2, 3, 384, None),
        ("v5_mini_toy", 128, 4, 2, 2, 384, 256),
    ]:
        ckpt = tmp_path / f"{name}.safetensors"
        fl_pt = _build_and_save_toy_ckpt(
            ckpt,
            d_model=d_m,
            num_heads=nh,
            num_kv_heads=nkv,
            num_layers=nl,
            dim_ff=ff,
            z_dim=z_dim,
            n_bins=12160,
            rotary_dim_fraction=0.5,
            four_norm=True,
            prefix_lm=True,
            seed=100 if z_dim is None else 200,
        )
        m_mlx = load_mini_from_torch_safetensors(ckpt, mode="fp32")
        assert m_mlx.arch["n_bins"] == 12160
        assert m_mlx.arch["four_norm"] is True
        assert m_mlx.arch["rotary_dim_fraction"] == 0.5
        assert m_mlx.arch["prefix_lm"] is True
        assert m_mlx.arch["z_dim"] == z_dim

        for cfg_val in (2.0, 1.0):
            pt_eos = _pt_decode_eos(
                fl_pt, token_ids, voice_np, noises_np, cfg_coef=cfg_val, prefix_lm=True
            )
            mlx_eos = np.array(
                [
                    logit
                    for _, logit in m_mlx.stream_audio(
                        token_ids,
                        mx.array(voice_np),
                        cfg_coef=cfg_val,
                        max_steps=5,
                        eos_threshold=100.0,
                        noise_override=noises_np,
                    )
                ]
            )
            diff = float(np.abs(pt_eos - mlx_eos).max())
            assert diff < 5e-4, f"{name} cfg={cfg_val}: PT={pt_eos} MLX={mlx_eos} diff={diff}"

        # Confirm bidirectional prefix actually differs from causal prefix!
        m_causal = load_mini_from_torch_safetensors(ckpt, mode="fp32", prefix_lm=False)
        causal_eos = np.array(
            [
                logit
                for _, logit in m_causal.stream_audio(
                    token_ids,
                    mx.array(voice_np),
                    cfg_coef=1.0,
                    max_steps=3,
                    eos_threshold=100.0,
                    noise_override=noises_np[:3],
                )
            ]
        )
        pt_pref = _pt_decode_eos(fl_pt, token_ids, voice_np, noises_np[:3], cfg_coef=1.0, prefix_lm=True)
        assert float(np.abs(causal_eos - pt_pref).max()) > 1e-3


def test_mlx_v5_self_contained_bundle_with_vocos_q8_and_encoder_only_mimi(tmp_path: Path):
    ckpt = tmp_path / "mini_v5_toy.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=256,
        n_bins=12160,
        rotary_dim_fraction=0.5,
        four_norm=True,
        prefix_lm=True,
        seed=33,
    )
    pkg_dir = tmp_path / "pokka-mini-v5-bundle"

    m = load_mini_from_torch_safetensors(
        ckpt, mode="q4", mimi_fp16=True, flow_fp16=False, drop_mimi_decoder=True
    )
    assert VOCOS_BEST.exists(), f"Missing canonical vocoder at {VOCOS_BEST}"
    save_mini_mlx_package(
        m,
        pkg_dir,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        tokenizer_path=V5_TOKENIZER_PATH,
        default_cfg=1.0,
        vocos_path=VOCOS_BEST,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        version="mini-v5-test",
    )

    assert (pkg_dir / "tokenizer-v5.json").exists()
    assert (pkg_dir / "frontend-pin.json").exists()
    assert (pkg_dir / "assets").is_dir()

    saved_keys = set(mx.load(str(pkg_dir / "model.safetensors")).keys())
    assert not any(k.startswith("mimi.decoder") for k in saved_keys)
    assert not any(k.startswith("mimi.upsample") for k in saved_keys)
    assert not any(k.startswith("mimi.quantizer") for k in saved_keys)
    assert any(k.startswith("mimi.encoder.") for k in saved_keys)
    assert any(k.startswith("vocos.") for k in saved_keys)

    reloaded = load_mini_mlx_package(pkg_dir)
    assert reloaded.vocos is not None
    assert reloaded.mimi_encoder_only is True
    assert reloaded.arch["prefix_lm"] is True

    rng = np.random.default_rng(1)
    v_lat = reloaded.encode_voice(rng.standard_normal(24000).astype(np.float32) * 0.1)
    assert v_lat.ndim == 2 and v_lat.shape[1] == 32

    for cfg_val in (1.0, 2.0):
        wav, info = reloaded.generate(
            [10, 20, 30, 12100],
            v_lat,
            cfg_coef=cfg_val,
            max_steps=6,
            eos_threshold=100.0,
            mimi_chunk_frames=4,
        )
        assert len(wav) == 6 * 1920
        assert np.isfinite(wav).all()


def test_mlx_v4_backwards_compatibility(tmp_path: Path):
    ckpt = tmp_path / "v4_toy.safetensors"
    fl_pt = _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=None,
        n_bins=12160,
        rotary_dim_fraction=1.0,
        four_norm=False,
        prefix_lm=False,
        seed=55,
    )
    m_v4 = load_mini_from_torch_safetensors(ckpt, mode="fp32")
    assert m_v4.arch["n_bins"] == 12160
    assert m_v4.arch["four_norm"] is False
    assert m_v4.arch["rotary_dim_fraction"] == 1.0
    assert m_v4.arch["prefix_lm"] is False
    assert not any("norm1_post" in k for k, _ in tree_flatten(m_v4.parameters()))

    rng = np.random.default_rng(9)
    toks = [10, 25, 100, 500, 11999]
    voice_np = (rng.standard_normal((8, 32)) * 0.3).astype(np.float32)
    noises_np = (rng.standard_normal((4, 32)) * 0.5).astype(np.float32)

    pt_eos = _pt_decode_eos(fl_pt, toks, voice_np, noises_np, cfg_coef=2.0, prefix_lm=False)
    mlx_eos = np.array(
        [
            logit
            for _, logit in m_v4.stream_audio(
                toks,
                mx.array(voice_np),
                cfg_coef=2.0,
                max_steps=4,
                eos_threshold=100.0,
                noise_override=noises_np,
            )
        ]
    )
    assert float(np.abs(pt_eos - mlx_eos).max()) < 5e-4

    # Round-trip v4 package (full Mimi, no Vocos)
    pkg = tmp_path / "v4_pkg"
    save_mini_mlx_package(m_v4, pkg, mode="fp32", default_cfg=2.0)
    reloaded = load_mini_mlx_package(pkg)
    assert reloaded.vocos is None and reloaded.mimi_encoder_only is False
    wav, _ = reloaded.generate(toks, mx.array(voice_np), cfg_coef=2.0, max_steps=3, eos_threshold=100.0)
    assert len(wav) == 3 * 1920 and np.isfinite(wav).all()


def test_split_text_for_tts_and_generate_text(tmp_path: Path):
    # Fake token counter: 5 tokens per word (mirrors EN phoneme expansion)
    def enc(s: str) -> list[int]:
        return [1] * (len(s.split()) * 5 + len(s) // 4)

    text = (
        "Dr. Smith paid $1,482.50 on the 19th of October in Worcestershire. "
        "He checked the Q3 budget twice, then walked outside into the cold wind.\n\n"
        "銀行行長走過人行道。看見兩行整齊的自行車！"
    )
    chunks = split_text_for_tts(text, enc, max_tokens=60)
    assert len(chunks) >= 3
    # Never split inside "Dr. Smith" or "$1,482.50"
    assert any("Dr. Smith" in c and "$1,482.50" in c for c, _ in chunks)
    # Every chunk obeys max_tokens
    for c_text, _ in chunks:
        assert len(enc(c_text)) <= 60, (c_text, len(enc(c_text)))
    # Paragraph boundary flagged cleanly before the Chinese paragraph
    assert any(is_para for _, is_para in chunks[:-1])

    # Run generate_text & stream_text end-to-end on a tiny v5 model
    ckpt = tmp_path / "chunk_toy.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=None,
        n_bins=12160,
        rotary_dim_fraction=0.5,
        four_norm=True,
        prefix_lm=True,
        seed=88,
    )
    m = load_mini_from_torch_safetensors(ckpt, mode="fp32")

    class _StubFE:
        def __init__(self):
            self.calls = []

        def encode(self, language: str, s: str, variety=None):
            self.calls.append(s)
            return [10 + (i % 100) for i in range(max(2, len(s.split()) * 5))]

    v_lat = mx.zeros((6, 32), dtype=mx.float32)
    wav, info = m.generate_text(
        "Dr. Smith arrived early. Then everyone walked outside to watch the stars.",
        "en",
        v_lat,
        frontend=_StubFE(),
        max_tokens_per_chunk=45,
        cfg_coef=1.0,
        max_steps=3,
        eos_threshold=100.0,
    )
    assert info["num_chunks"] == 2
    assert len(wav) > 6 * 1920 and np.isfinite(wav).all()

    frontend = _StubFE()
    streamed = list(
        m.stream_text(
            "First sentence here. Second sentence here.",
            "en",
            v_lat,
            frontend=frontend,
            max_tokens_per_chunk=20,
            cfg_coef=1.0,
            max_steps=2,
            eos_threshold=100.0,
        )
    )
    assert len(frontend.calls) == len(set(frontend.calls))
    assert "First sentence here." in frontend.calls and "Second sentence here." in frontend.calls
    assert len(streamed) >= 3 and all(np.isfinite(x).all() for x in streamed)


def test_per_sentence_splitting_and_silence_trimming():
    from pokka.inference.mlx_model import _trim_chunk_silence

    def enc(s: str) -> list[int]:
        return [1] * (len(s.split()) * 4 + 2)

    # Normal sentences (>=25 tokens) stay separate even well under max_tokens=280
    chunks = split_text_for_tts(
        "Welcome to Pokka multilingual voice synthesis. This is a second sentence with plenty of room.",
        enc,
        max_tokens=280,
    )
    assert [c for c, _ in chunks] == [
        "Welcome to Pokka multilingual voice synthesis.",
        "This is a second sentence with plenty of room.",
    ]

    # Short fragment/interjection (<25 tokens) merges cleanly into neighbor
    merged = split_text_for_tts("Hi. Welcome to Pokka multilingual synthesis.", enc, max_tokens=280)
    assert [c for c, _ in merged] == ["Hi. Welcome to Pokka multilingual synthesis."]

    # Trailing short fragment merges into previous sentence
    merged_tail = split_text_for_tts("He looked up quickly across the empty hallway. No.", enc, max_tokens=280)
    assert [c for c, _ in merged_tail] == ["He looked up quickly across the empty hallway. No."]

    # Opt-out split_by_sentence=False preserves greedy multi-sentence packing
    packed = split_text_for_tts(
        "Welcome to Pokka. This is a second sentence.",
        enc,
        max_tokens=280,
        split_by_sentence=False,
    )
    assert len(packed) == 1

    # _trim_chunk_silence strips dead lead/trail while preserving internal pauses and cushions
    sr = 24000
    lead = np.zeros(int(0.45 * sr), dtype=np.float32)
    tone1 = (0.2 * np.sin(np.linspace(0, 40 * np.pi, int(0.30 * sr)))).astype(np.float32)
    mid_pause = np.zeros(int(0.25 * sr), dtype=np.float32)
    tone2 = (0.2 * np.sin(np.linspace(0, 40 * np.pi, int(0.30 * sr)))).astype(np.float32)
    trail = np.zeros(int(0.55 * sr), dtype=np.float32)
    raw = np.concatenate([lead, tone1, mid_pause, tone2, trail])
    trimmed = _trim_chunk_silence(raw)
    # Expected: 30ms lead pad + 300ms + 250ms internal pause + 300ms + 50ms trail pad = 930ms
    assert 0.90 * sr <= len(trimmed) <= 0.96 * sr

    # All-silent input is never emptied
    silent = np.zeros(2400, dtype=np.float32)
    assert len(_trim_chunk_silence(silent)) == len(silent)


def test_mlx_v5_bundle_voices_and_vocos_v2(tmp_path: Path):
    import json
    import pytest

    vocos_v2 = Path("outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors")
    assert vocos_v2.exists(), f"Missing Vocos v2 checkpoint at {vocos_v2}"

    # Create a tiny voices_dir fixture with 2 safetensors presets
    vdir = tmp_path / "voices_src"
    (vdir / "presets").mkdir(parents=True)
    mx.save_safetensors(str(vdir / "presets/en-us-f.safetensors"), {"voice_latents": mx.ones((62, 32), dtype=mx.float32)})
    mx.save_safetensors(str(vdir / "presets/en-gb-m.safetensors"), {"voice_latents": mx.full((62, 32), 2.0, dtype=mx.float32)})
    mx.save_safetensors(str(vdir / "presets/fr.safetensors"), {"voice_latents": mx.full((62, 32), 3.0, dtype=mx.float32)})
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

    ckpt = tmp_path / "mini_v5_v2_toy.safetensors"
    _build_and_save_toy_ckpt(
        ckpt,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        num_layers=2,
        dim_ff=384,
        z_dim=256,
        n_bins=12160,
        rotary_dim_fraction=0.5,
        four_norm=True,
        prefix_lm=True,
        seed=99,
    )
    pkg_dir = tmp_path / "bundle_v2"
    m = load_mini_from_torch_safetensors(ckpt, mode="q4", mimi_fp16=True, flow_fp16=False, drop_mimi_decoder=True)
    save_mini_mlx_package(
        m,
        pkg_dir,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        tokenizer_path=V5_TOKENIZER_PATH,
        default_cfg=1.0,
        vocos_path=vocos_v2,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=vdir,
        voices_filter=["en-us-f", "en-gb-m"],
        version="mini-v5-v2-test",
    )

    reloaded = load_mini_mlx_package(pkg_dir)
    assert reloaded.vocos is not None
    assert reloaded.vocos.lookahead_frames == 2
    assert reloaded.list_voices() == ["en-us-f", "en-gb-m"]
    assert reloaded.voice_info("en-gb-m")["variety"] == "en-GB"
    assert float(reloaded.load_voice("en-us-f").mean().item()) == pytest.approx(1.0)
    assert float(reloaded.load_voice("en", variety="en-GB").mean().item()) == pytest.approx(2.0)
    assert float(reloaded.load_voice("en-GB").mean().item()) == pytest.approx(2.0)
    assert float(reloaded.load_voice(vdir / "presets/fr.safetensors").mean().item()) == pytest.approx(3.0)
    with pytest.raises(KeyError):
        reloaded.load_voice("fr")

    wav, info = reloaded.generate(
        [10, 20, 30, 12100],
        reloaded.load_voice("en", variety="en-US"),
        cfg_coef=1.0,
        max_steps=8,
        eos_threshold=100.0,
        mimi_chunk_frames=4,
    )
    assert len(wav) == 8 * 1920
    assert np.isfinite(wav).all()

    # Trigger at step 3 and keep steps 3 and 4. The noise ends exactly at
    # the stop position, so an unnecessary sixth decode would read past it.
    noise = np.random.default_rng(12).standard_normal((5, 32)).astype(np.float32)
    tokens = [10, 20, 30, 12100]
    voice = reloaded.load_voice("en-us-f")
    stopped = list(
        reloaded.stream_audio(
            tokens, voice, noise_override=noise, max_steps=8, mimi_chunk_frames=4,
            min_steps_before_eos=3, eos_threshold=-np.inf, steps_after_eos=2,
        )
    )
    limited = list(
        reloaded.stream_audio(
            tokens, voice, noise_override=noise, max_steps=5, mimi_chunk_frames=4,
            eos_threshold=np.inf,
        )
    )
    assert [len(x) for x, _ in stopped] == [len(x) for x, _ in limited]
    assert sum(len(x) for x, _ in stopped) == 5 * 1920
    for (audio, logit), (expected, expected_logit) in zip(stopped, limited):
        np.testing.assert_array_equal(audio, expected)
        assert logit == expected_logit
