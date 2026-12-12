"""Comprehensive unit tests for Pokka v5 Vocos v2 (PyTorch + MLX streaming parity, lookahead bounds, losses, disc)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import safetensors
import safetensors.torch
import torch

from training.checkpointing import EMA

from pokka.train_lib.vocoder_train import (
    apply_calibrated_latent_jitter,
    export_vocoder_v2_safetensors,
    slice_aligned_batch,
    swap_ema,
)
from pokka.vocoder.dataset import CROP_END, CROP_MID, CROP_START
from pokka.vocoder.models import (
    AntiWrappingPhaseLoss,
    LookaheadVocosDecoder,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    VocosV2Discriminator,
    build_vocoder_v2,
    compute_hop_ripple,
    default_block_right_pads,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)


def test_production_config_and_param_count() -> None:
    model = LookaheadVocosDecoder(
        dim=640,
        num_layers=10,
        mult=3,
        pre_kernel_size=3,
        pre_right_pad=1,
        kernel_size=7,
        block_right_pads=default_block_right_pads(10, 6),
        istft_lookahead_hops=2,
    )
    assert model.lookahead_frames == 2
    n_params = sum(p.numel() for p in model.parameters())
    assert 28.0e6 <= n_params <= 29.2e6, f"Unexpected param count: {n_params}"


def test_v1_zero_lookahead_exact_equivalence() -> None:
    torch.manual_seed(11)
    v2 = LookaheadVocosDecoder(
        dim=64,
        num_layers=3,
        mult=2,
        pre_right_pad=0,
        block_right_pads=[0, 0, 0],
        istft_lookahead_hops=0,
    ).eval()
    assert v2.lookahead_frames == 0

    z = torch.randn(2, 7, 32)
    with torch.no_grad():
        y2 = v2(z)

        try:
            from rc.pokka_v5_vocoder.models import CausalVocosDecoder

            v1 = CausalVocosDecoder(dim=64, num_layers=3, mult=2).eval()
            v2.load_state_dict(v1.state_dict(), strict=True)
            y1 = v1(z)
            y2 = v2(z)
            assert (y1 - y2).abs().max().item() == 0.0
        except ImportError:
            pass

        st = v2.init_state()
        parts = []
        for t in range(z.shape[1]):
            c, st = v2.decode_step(z[:, t : t + 1, :], st)
            parts.append(c)
        tail, st = v2.flush(st)
        assert tail.shape[-1] == 0
        y2_s = torch.cat(parts, dim=-1)
        assert (y2 - y2_s).abs().max().item() < 1e-5


def test_pytorch_offline_streaming_parity_and_lookahead_bound() -> None:
    torch.manual_seed(42)
    model = LookaheadVocosDecoder(
        dim=64,
        num_layers=10,
        mult=2,
        pre_kernel_size=3,
        pre_right_pad=1,
        kernel_size=7,
        block_right_pads=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        istft_lookahead_hops=2,
    ).eval()
    assert model.lookahead_frames == 2

    B = 2
    with torch.no_grad():
        # Test short and normal utterance lengths including T <= lookahead_frames
        for T in (1, 2, 3, 4, 13):
            z = torch.randn(B, T, 32)
            y_off = model(z)
            assert y_off.shape == (B, 1, T * 1920)

            # 1) Chunk = 1 streaming + EOS flush
            st = model.init_state()
            chunks = []
            for t in range(T):
                c, st = model.decode_step(z[:, t : t + 1, :], st)
                chunks.append(c)
            tail, st = model.flush(st)
            chunks.append(tail)
            y_s1 = torch.cat(chunks, dim=-1)
            assert y_s1.shape == y_off.shape
            diff1 = (y_off - y_s1).abs().max().item()
            assert diff1 < 1e-5, f"T={T} chunk=1 mismatch: {diff1}"

            # 2) Prime=3 + chunk=4 steady-state streaming (exact MLX runtime pattern) + EOS flush
            st4 = model.init_state()
            chunks4 = []
            pos = 0
            first_sz = min(3, T)
            c0, st4 = model.decode_step(z[:, :first_sz, :], st4)
            chunks4.append(c0)
            pos += first_sz
            while pos < T:
                c, st4 = model.decode_step(z[:, pos : pos + 4, :], st4)
                chunks4.append(c)
                pos += 4
            tail4, st4 = model.flush(st4)
            chunks4.append(tail4)
            y_s4 = torch.cat(chunks4, dim=-1)
            assert y_s4.shape == y_off.shape
            diff4 = (y_off - y_s4).abs().max().item()
            assert diff4 < 1e-5, f"T={T} prime3+chunk4 mismatch: {diff4}"

        # 3) Exact lookahead causality bound:
        # Perturbing frame >= 7 must have ZERO effect on frames < 5 (samples < 5 * 1920),
        # while perturbing frame 6 MUST affect frame 4 (proving lookahead is active).
        z = torch.randn(B, 11, 32)
        y_base = model(z)
        z_pert = z.clone()
        z_pert[:, 7:, :] += 5.0
        y_pert = model(z_pert)
        leak = (y_base[:, :, : 5 * 1920] - y_pert[:, :, : 5 * 1920]).abs().max().item()
        assert leak == 0.0, f"Lookahead leaked past 2 frames: {leak}"
        used = (y_base[:, :, 5 * 1920 : 6 * 1920] - y_pert[:, :, 5 * 1920 : 6 * 1920]).abs().max().item()
        assert used > 1e-4, f"Lookahead did not use frame t+2 context: {used}"


def test_phase_loss_and_complex_discriminator_gradients_and_silence_safety() -> None:
    torch.manual_seed(7)
    phase_fn = AntiWrappingPhaseLoss()
    mel_fn = MultiScaleMelLoss(sample_rate=24000)
    stft_fn = MultiResolutionSTFTLoss()
    disc = VocosV2Discriminator(stft_channels=16)

    # Identical waveforms -> ~0 phase loss
    y = torch.randn(2, 1, 8 * 1920) * 0.2
    assert phase_fn(y, y).item() < 1e-6

    # Pure silence must NEVER produce NaN gradients
    y_zero = torch.zeros(2, 1, 4 * 1920, requires_grad=True)
    y_ref_zero = torch.zeros(2, 1, 4 * 1920)
    l_sil = phase_fn(y_zero, y_ref_zero)
    assert torch.isfinite(l_sil)
    l_sil.backward()
    assert torch.isfinite(y_zero.grad).all()

    # Full training step with mixed mid / start / EOS-end crops + AR(1) jitter + EMA + export
    gen = LookaheadVocosDecoder(
        dim=64,
        num_layers=4,
        mult=2,
        pre_right_pad=1,
        block_right_pads=[1, 1, 0, 0],
        istft_lookahead_hops=2,
    )
    ema = EMA(gen, decay=0.99)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-4)

    B, train_f, warm_f, tail_f = 3, 6, 2, 2
    total_f = train_f + warm_f + tail_f
    z_clean = torch.randn(B, total_f, 32)
    z_jit = apply_calibrated_latent_jitter(z_clean, std=0.12, prob=1.0, ar_rho=0.5)
    assert torch.isfinite(z_jit).all() and not torch.equal(z_clean, z_jit)

    y_full = torch.randn(B, 1, total_f * 1920) * 0.15
    crop_modes = torch.tensor([CROP_MID, CROP_START, CROP_END])

    y_hat_full = gen(z_jit)
    y_ref, y_hat = slice_aligned_batch(
        y_full,
        y_hat_full,
        crop_modes,
        train_samples=train_f * 1920,
        warmup_samples=warm_f * 1920,
        tail_samples=tail_f * 1920,
    )
    assert y_ref.shape == (B, 1, train_f * 1920)
    assert torch.equal(y_ref[0], y_full[0, :, warm_f * 1920 : (warm_f + train_f) * 1920])
    assert torch.equal(y_ref[1], y_full[1, :, : train_f * 1920])
    assert torch.equal(y_ref[2], y_full[2, :, (warm_f + tail_f) * 1920 :])

    # D step
    opt_d.zero_grad()
    y_rs, y_gs, _, _ = disc(y_ref, y_hat.detach())
    assert len(y_rs) == 5 + 4  # 5 MPD + 4 Complex MB-STFT scales
    loss_d = hinge_disc_loss(y_rs, y_gs)
    loss_d.backward()
    for p in disc.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    opt_d.step()

    # G step
    opt_g.zero_grad()
    for p in disc.parameters():
        p.requires_grad_(False)
    _, y_gs_g, fmap_rs, fmap_gs = disc(y_ref, y_hat)
    loss_g = (
        25.0 * mel_fn(y_hat, y_ref)
        + 3.0 * stft_fn(y_hat, y_ref)
        + 2.0 * phase_fn(y_hat, y_ref)
        + 1.5 * hinge_gen_loss(y_gs_g)
        + 12.0 * feature_matching_loss(fmap_rs, fmap_gs)
    )
    assert torch.isfinite(loss_g)
    loss_g.backward()
    for p in gen.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    for p in disc.parameters():
        p.requires_grad_(True)
    opt_g.step()
    ema.update(gen)

    # EMA swap + export/reload roundtrip
    orig_w = gen.head.weight.detach().clone()
    with swap_ema(gen, ema):
        assert not torch.equal(gen.head.weight, orig_w)
    assert torch.equal(gen.head.weight, orig_w)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "vocos-v2.safetensors"
        export_vocoder_v2_safetensors(gen, p, ema=ema, step=10, val_mel=0.35, val_phase=1.2)
        with safetensors.safe_open(str(p), framework="pt") as f:
            meta = f.metadata()
            assert meta["version"] == "vocos_v2"
            assert meta["lookahead_frames"] == str(gen.lookahead_frames)
            assert meta["delay_samples"] == "0"
        sd = safetensors.torch.load_file(str(p))
        gen2 = build_vocoder_v2(**gen.config_dict())
        gen2.load_state_dict({k.removeprefix("vocos."): v for k, v in sd.items()}, strict=True)


def test_mlx_vocos_v2_parity_and_mini_runtime(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from pokka.mlx_vocos import load_vocos_from_torch_safetensors
    from pokka.mlx_mini import (
        load_mini_from_torch_safetensors,
        load_mini_mlx_package,
        save_mini_mlx_package,
    )
    from tests.test_mlx_v5 import _build_and_save_toy_ckpt

    torch.manual_seed(99)
    pt_model = LookaheadVocosDecoder(
        dim=64,
        num_layers=10,
        mult=2,
        pre_kernel_size=3,
        pre_right_pad=1,
        kernel_size=7,
        block_right_pads=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        istft_lookahead_hops=2,
    ).eval()

    st_path = tmp_path / "vocos-v2-toy.safetensors"
    export_vocoder_v2_safetensors(pt_model, st_path, ema=None, step=1)

    mlx_v2 = load_vocos_from_torch_safetensors(st_path, fp16=False, q8=False)
    assert mlx_v2.lookahead_frames == 2
    assert mlx_v2.has_lookahead is True

    for T in (1, 2, 3, 4, 13):
        z_np = np.random.default_rng(100 + T).standard_normal((1, T, 32)).astype(np.float32)
        with torch.no_grad():
            y_pt = pt_model(torch.from_numpy(z_np)).numpy()

        # 1) MLX offline
        y_mlx_off = np.array(mlx_v2.decode_offline(mx.array(z_np)))
        assert y_mlx_off.shape == y_pt.shape
        assert float(np.abs(y_pt - y_mlx_off).max()) < 1e-4

        # 2) MLX chunk=1 streaming + EOS flush
        mlx_v2.reset_state(1)
        parts = [np.array(mlx_v2.decode_step(mx.array(z_np[:, t : t + 1, :]))) for t in range(T)]
        parts.append(np.array(mlx_v2.flush()))
        y_mlx_s1 = np.concatenate(parts, axis=-1)
        assert y_mlx_s1.shape == y_pt.shape
        assert float(np.abs(y_pt - y_mlx_s1).max()) < 1e-4

        # 3) MLX prime=3 + chunk=4 compiled steady-state streaming + EOS flush
        mlx_v2.reset_state(1)
        parts4 = []
        first_sz = min(3, T)
        parts4.append(np.array(mlx_v2.decode_step(mx.array(z_np[:, :first_sz, :]))))
        if T >= 3:
            assert mlx_v2._is_primed is True, "Expected steady-state promotion after 3 frames!"
        pos = first_sz
        while pos < T:
            parts4.append(np.array(mlx_v2.decode_step(mx.array(z_np[:, pos : pos + 4, :]))))
            pos += 4
        parts4.append(np.array(mlx_v2.flush()))
        y_mlx_s4 = np.concatenate(parts4, axis=-1)
        assert y_mlx_s4.shape == y_pt.shape
        assert float(np.abs(y_pt - y_mlx_s4).max()) < 1e-4

    # 4) End-to-end PokkaMiniMLX integration + bundle save/reload with Q8 Vocos v2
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
        seed=77,
    )
    m = load_mini_from_torch_safetensors(
        ckpt, mode="q4", mimi_fp16=True, flow_fp16=False, drop_mimi_decoder=True
    )
    pkg_dir = tmp_path / "pokka-mini-v5-vocos-v2-bundle"
    save_mini_mlx_package(
        m,
        pkg_dir,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        default_cfg=1.0,
        vocos_path=st_path,
        vocos_mode="q8",
        drop_mimi_decoder=True,
    )
    reloaded = load_mini_mlx_package(pkg_dir)
    assert reloaded.vocos is not None
    assert reloaded.vocos.lookahead_frames == 2
    assert reloaded.vocos.has_lookahead is True

    v_lat = mx.zeros((6, 32), dtype=mx.float32)
    for cfg_val in (1.0, 2.0):
        for steps in (2, 3, 8):
            wav, info = reloaded.generate(
                [10, 20, 30, 12100],
                v_lat,
                cfg_coef=cfg_val,
                max_steps=steps,
                eos_threshold=100.0,
                mimi_chunk_frames=4,
            )
            assert len(wav) == steps * 1920, f"cfg={cfg_val} steps={steps}: got {len(wav)}"
            assert np.isfinite(wav).all()
            assert info["profile"]["ttfa_ms"] > 0.0

    # 5) Backwards compatibility with existing v1 canonical checkpoint
    v1_path = Path(__file__).resolve().parent.parent / "outputs" / "pokka-v5-vocoder" / "vocos-v5-best.safetensors"
    if v1_path.exists():
        v1_mlx = load_vocos_from_torch_safetensors(v1_path, q8=True)
        assert v1_mlx.lookahead_frames == 0
        assert v1_mlx.has_lookahead is False
        z_test = mx.zeros((1, 4, 32), dtype=mx.float32)
        y_v1 = np.array(v1_mlx.decode_offline(z_test))
        assert y_v1.shape == (1, 1, 4 * 1920) and np.isfinite(y_v1).all()
