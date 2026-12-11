"""Unit tests for Pokka v5 421M architecture: Prefix-LM flex_attention, Partial RoPE, 4-norm, v4 regression."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.modules.attention import (
    _build_prefix_lm_dense_mask,
    make_prefix_lm_block_mask,
)
from pocket_tts.modules.rope import RotaryEmbedding, apply_rope
from pocket_tts.modules.stateful_module import increment_steps, init_states
from pocket_tts.utils.config import load_config
from training.args import TrainArgs
from training.modules.conditioner import build_sequences_with_conditions
from training.modules.model import TrainableTTS
from training.modules.samplers import build_flow
from training.modules.utils import set_state_padding, stamp_state_names
from training.train_utils import build_optimizer


def _make_mini_v5_model(
    *,
    prefix_lm: bool = True,
    four_norm: bool = True,
    rotary_dim_fraction: float = 0.5,
    d_model: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 3,
) -> TrainableTTS:
    cfg = load_config(Path("training/configs/model_421m.yaml"))
    cfg.flow_lm.transformer.d_model = d_model
    cfg.flow_lm.transformer.dim_feedforward = d_model * 3
    cfg.flow_lm.transformer.num_heads = num_heads
    cfg.flow_lm.transformer.num_kv_heads = num_kv_heads
    cfg.flow_lm.transformer.num_layers = num_layers
    cfg.flow_lm.transformer.prefix_lm = prefix_lm
    cfg.flow_lm.transformer.four_norm = four_norm
    cfg.flow_lm.transformer.rotary_dim_fraction = rotary_dim_fraction
    cfg.flow_lm.lookup_table.dim = d_model
    cfg.flow_lm.flow.dim = 64
    cfg.flow_lm.flow.depth = 2

    torch.manual_seed(42)
    fl = FlowLMModel.from_pydantic_config(
        cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True
    )
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(d_model, 32) * 0.1)
    # Give norm1_post / norm2_post non-trivial weights so 4-norm is actively exercised.
    for layer in fl.transformer.layers:
        if layer.norm1_post is not None:
            with torch.no_grad():
                layer.norm1_post.weight.uniform_(0.8, 1.2)
                layer.norm2_post.weight.uniform_(0.8, 1.2)
    args = TrainArgs(
        model_config="training/configs/model_421m.yaml",
        text_dropout=0.0,
        voice_dropout=0.0,
        input_latent_noise_std=0.0,
    )
    flow = build_flow("lsd")
    model = TrainableTTS(fl, flow, args)
    model.eval()
    return model


def test_partial_rope_50_percent_and_long_seq():
    torch.manual_seed(0)
    B, T, H, H_kv, D = 2, 2048, 16, 4, 64
    q = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H_kv, D)
    rope = RotaryEmbedding(max_period=10000.0, rotary_dim_fraction=0.5)

    q0, k0 = rope(q, k, offset=0)
    q1, k1 = rope(q, k, offset=137)

    # Last 32 dims must be strictly position-invariant (untouched)
    assert torch.equal(q0[..., 32:], q[..., 32:])
    assert torch.equal(k0[..., 32:], k[..., 32:])
    assert torch.equal(q1[..., 32:], q[..., 32:])
    assert torch.equal(k1[..., 32:], k[..., 32:])

    # First 32 dims must actually rotate and differ across offsets
    assert (q0[..., :32] - q[..., :32]).abs().max() > 0.1
    assert (q0[..., :32] - q1[..., :32]).abs().max() > 0.1
    assert (k0[..., :32] - k1[..., :32]).abs().max() > 0.1

    # Relative dot-product invariance: shifting both q and k by +137 preserves Q·K^T
    dot0 = torch.einsum("bthd,bshd->bhts", q0[:, :16, :4], k0[:, :16])
    dot1 = torch.einsum("bthd,bshd->bhts", q1[:, :16, :4], k1[:, :16])
    assert (dot0 - dot1).abs().max().item() < 1e-4

    # Full RoPE (default 1.0) still rotates all 64 dims
    qf, kf = apply_rope(q[:, :32], k[:, :32], offset=5, rotary_dim_fraction=1.0)
    assert (qf[..., 32:] - q[:, :32, :, 32:]).abs().max() > 0.05


def test_prefix_lm_bit_exact_equivalence():
    """Verify flex_attention training forward matches BOTH:
    (a) naive dense boolean Prefix-LM mask, AND
    (b) inference-style bidirectional prefill (mask=None for B=1, left-padded for B>1)
        followed by step-by-step causal KV-cache decode of [x_bos, audio...].
    """
    model = _make_mini_v5_model(prefix_lm=True, four_norm=True, rotary_dim_fraction=0.5)
    fl = model.flow_lm
    stamp_state_names(fl)

    torch.manual_seed(123)
    B, T_audio, Tv = 3, 12, 10
    norm_latents = torch.randn(B, T_audio, 32)
    voice_latents = torch.randn(B, Tv, 32)
    # Row 0: voice=7, text=9 -> prefix=17
    # Row 1: voice=0, text=5 -> prefix=6
    # Row 2: voice=10, text=14 -> prefix=25 (tests variable prefix lengths + right padding)
    num_voice = torch.tensor([7, 0, 10], dtype=torch.long)
    text_tokens = [
        torch.randint(10, 500, (9,)),
        torch.randint(10, 500, (5,)),
        torch.randint(10, 500, (14,)),
    ]

    with torch.no_grad():
        # 1) Training path via flex_attention (CPU no_grad uses flex_attention + make_prefix_lm_block_mask!)
        x, prefix_lengths = build_sequences_with_conditions(
            model.args,
            norm_latents,
            text_tokens,
            voice_latents,
            cfg_dropout=False,
            fl=fl,
            num_voice_prompt_frames=num_voice,
        )
        assert prefix_lengths.tolist() == [17, 6, 25]
        z_flex = model.backbone_z(
            fl, norm_latents, text_tokens, voice_latents, num_voice, cfg_dropout=False
        )

        # 2) Naive dense boolean Prefix-LM mask through all layers
        dense_mask = _build_prefix_lm_dense_mask(prefix_lengths, x.shape[1])
        h = x
        h, v0 = fl.transformer.layers[0](h, None, attn_mask=dense_mask)
        for layer in fl.transformer.layers[1:]:
            h = layer(h, None, attn_mask=dense_mask, v0=v0)
        h = fl.out_norm(h)
        idx = prefix_lengths[:, None] + torch.arange(T_audio)[None, :]
        z_dense = h.gather(1, idx[:, :, None].expand(-1, -1, h.shape[-1]))

        diff_dense = (z_flex - z_dense).abs().max().item()
        assert diff_dense < 1e-4, f"flex_attention vs dense Prefix-LM diff={diff_dense}"

        # 3) Single-utterance (B=1) inference-style prefill (mask=None on [BOS_v, voice, text])
        #    + step-by-step causal KV-cache decode of [x_bos, audio[0], ..., audio[T-2]]
        for b in range(B):
            v_b = voice_latents[b, : int(num_voice[b])]
            t_b = text_tokens[b]
            v_emb = F.linear(v_b[None], fl.speaker_proj_weight)[0]
            t_emb = fl.conditioner(t_b[None])[0]
            prefix_b = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)[None]  # [1, P, D]
            assert prefix_b.shape[1] == int(prefix_lengths[b])

            st = init_states(fl, 1, prefix_b.shape[1] + T_audio + 2)
            # Bidirectional prefill with mask=None (since B=1, pad=0)
            _ = fl.transformer(prefix_b, st, is_prefix=True)
            increment_steps(fl, st, increment=prefix_b.shape[1])

            # Step-by-step causal decode starting with x_bos
            z_steps = []
            x_in = fl.bos_emb.view(1, 1, -1)
            for t in range(T_audio):
                out_t = fl.out_norm(fl.transformer(fl.input_linear(x_in), st))
                increment_steps(fl, st, increment=1)
                z_steps.append(out_t[:, -1])
                x_in = norm_latents[b : b + 1, t : t + 1]
            z_infer_b = torch.stack(z_steps, dim=1)[0]
            diff_b = (z_flex[b] - z_infer_b).abs().max().item()
            assert diff_b < 1e-4, f"row {b}: flex vs B=1 KV-cache diff={diff_b}"

        # 4) Batched left-padded KV-cache inference (exactly as TrainableTTS.generate does!)
        rows = []
        for b in range(B):
            v_emb = F.linear(voice_latents[b, : int(num_voice[b])][None], fl.speaker_proj_weight)[0]
            t_emb = fl.conditioner(text_tokens[b][None])[0]
            rows.append(torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0))
        width = max(r.shape[0] for r in rows)
        cond = torch.zeros(B, width, rows[0].shape[-1])
        for b, r in enumerate(rows):
            cond[b, width - r.shape[0] :] = r
        pad_cond = torch.tensor([width - r.shape[0] for r in rows], dtype=torch.long)

        st_batch = init_states(fl, B, width + T_audio + 2)
        set_state_padding(st_batch, pad_cond)
        _ = fl.transformer(cond, st_batch, is_prefix=True)
        increment_steps(fl, st_batch, increment=width)

        z_batch_steps = []
        x_in = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
        for t in range(T_audio):
            out_t = fl.out_norm(fl.transformer(fl.input_linear(x_in), st_batch))
            increment_steps(fl, st_batch, increment=1)
            z_batch_steps.append(out_t[:, -1])
            x_in = norm_latents[:, t : t + 1]
        z_batch = torch.stack(z_batch_steps, dim=1)
        diff_batch = (z_flex - z_batch).abs().max().item()
        assert diff_batch < 1e-4, f"flex vs batched left-padded KV-cache diff={diff_batch}"


def test_prefix_lm_causality_and_bidirectionality():
    """Verify: (1) audio region is strictly causal (x_bos does not see audio[0], audio[t] doesn't see audio[t+1]),
    (2) prefix region is genuinely bidirectional (mutating last text token affects earlier prefix positions),
    (3) right-padding does not leak into valid tokens."""
    model = _make_mini_v5_model(prefix_lm=True, four_norm=True, rotary_dim_fraction=0.5)
    fl = model.flow_lm
    torch.manual_seed(7)
    B, T_audio, Tv = 2, 8, 6
    lat1 = torch.randn(B, T_audio, 32)
    lat2 = lat1.clone()
    lat2[:, 3:] += 5.0  # mutate audio frames >= 3
    voice = torch.randn(B, Tv, 32)
    num_voice = torch.tensor([6, 4])
    texts = [torch.randint(10, 500, (10,)), torch.randint(10, 500, (5,))]

    with torch.no_grad():
        z1 = model.backbone_z(fl, lat1, texts, voice, num_voice, cfg_dropout=False)
        z2 = model.backbone_z(fl, lat2, texts, voice, num_voice, cfg_dropout=False)
        # Note: audio_in[:, 0] = x_bos, audio_in[:, t] = lat[:, t-1] -> mutating lat[:, 3:] affects audio_in[:, 4:]
        # So z[:, :4] MUST be identical (zero future audio leakage)!
        assert (z1[:, :4] - z2[:, :4]).abs().max().item() < 1e-6
        assert (z1[:, 4:] - z2[:, 4:]).abs().max().item() > 1e-3

        # Bidirectional prefix check: mutate last text token and verify position 0 (BOS_v) output changes!
        x_a, p_len = build_sequences_with_conditions(
            model.args, lat1, texts, voice, False, fl, num_voice
        )
        texts_b = [texts[0].clone(), texts[1].clone()]
        texts_b[0][-1] = (texts_b[0][-1] + 100) % 500
        x_b, _ = build_sequences_with_conditions(
            model.args, lat1, texts_b, voice, False, fl, num_voice
        )
        out_a = fl.transformer(x_a, None, prefix_lengths=p_len)
        out_b = fl.transformer(x_b, None, prefix_lengths=p_len)
        # Row 0 position 0 MUST change because it attends bidirectionally to the mutated last text token
        assert (out_a[0, 0] - out_b[0, 0]).abs().max().item() > 1e-4
        # Row 1 was untouched -> MUST be identical
        assert (out_a[1, : p_len[1] + T_audio] - out_b[1, : p_len[1] + T_audio]).abs().max().item() < 1e-6

        # Padding isolation check: fill right-padding slots with huge garbage and verify valid outputs are unchanged
        x_pad = x_a.clone()
        for b in range(B):
            x_pad[b, int(p_len[b]) + T_audio :] = 1e4
        out_pad = fl.transformer(x_pad, None, prefix_lengths=p_len)
        for b in range(B):
            valid_end = int(p_len[b]) + T_audio
            assert (out_a[b, :valid_end] - out_pad[b, :valid_end]).abs().max().item() < 1e-5


def test_four_norm_gradients_and_421m_param_count():
    """Verify full v5 model.yaml param count (~421M), 4-norm gradients flow cleanly with zero NaNs,
    and Muon optimizer routes 2D weights to Muon and norm1_post/norm2_post to AdamW."""
    cfg = load_config(Path("training/configs/model_421m.yaml"))
    assert cfg.flow_lm.lookup_table.n_bins == 12160
    assert cfg.flow_lm.transformer.num_layers == 28
    assert cfg.flow_lm.transformer.rotary_dim_fraction == 0.5
    assert cfg.flow_lm.transformer.four_norm is True
    assert cfg.flow_lm.transformer.prefix_lm is True

    # Instantiate full 28L model + Mimi on meta device for instant exact param count check
    from pocket_tts.models.mimi import build_mimi

    with torch.device("meta"):
        fl_full = FlowLMModel.from_pydantic_config(
            cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True
        )
        fl_full.speaker_proj_weight = torch.nn.Parameter(torch.empty(1024, 32))
        mimi_full = build_mimi(cfg.mimi)
    n_flow = sum(p.numel() for p in fl_full.parameters())
    n_total = n_flow + sum(p.numel() for p in mimi_full.parameters())
    assert 399_000_000 <= n_flow <= 403_000_000, f"Unexpected v5 FlowLM param count: {n_flow:,}"
    assert 418_000_000 <= n_total <= 426_000_000, f"Unexpected v5 total param count: {n_total:,}"
    assert len(fl_full.transformer.layers) == 28
    for layer in fl_full.transformer.layers:
        assert layer.norm1_post is not None
        assert layer.norm2_post is not None

    # Gradient flow + optimizer test on mini v5 model
    model = _make_mini_v5_model(prefix_lm=True, four_norm=True, rotary_dim_fraction=0.5)
    model.train()
    opt = build_optimizer(model, model.args, torch.device("cpu"), rank=0)
    # Verify norm1_post / norm2_post are in AdamW (not Muon)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    for layer in model.flow_lm.transformer.layers:
        assert id(layer.norm1_post.weight) not in muon_ids
        assert id(layer.norm2_post.weight) not in muon_ids

    torch.manual_seed(9)
    lat = torch.randn(2, 16, 32)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, 12:] = False
    mask[1, 10:] = False
    voice = torch.randn(2, 8, 32)
    counts = torch.tensor([8, 5])
    texts = [torch.randint(10, 500, (12,)), torch.randint(10, 500, (7,))]

    loss, metrics = model(lat, mask, texts, voice, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    loss.backward()

    for idx, layer in enumerate(model.flow_lm.transformer.layers):
        g1 = layer.norm1_post.weight.grad
        g2 = layer.norm2_post.weight.grad
        assert g1 is not None and torch.isfinite(g1).all() and g1.abs().sum() > 0, f"layer {idx} norm1_post grad"
        assert g2 is not None and torch.isfinite(g2).all() and g2.abs().sum() > 0, f"layer {idx} norm2_post grad"

    # Also test generate() end-to-end with cfg_coef=2.0
    outs = model.generate(
        texts,
        [voice[0, :8], voice[1, :5]],
        max_frames=6,
        temp=0.3,
        cfg_coef=2.0,
        eos_threshold=100.0,  # force full 6 frames
    )
    assert len(outs) == 2
    assert outs[0].shape == (6, 32) and torch.isfinite(outs[0]).all()
    assert outs[1].shape == (6, 32) and torch.isfinite(outs[1]).all()


def test_v4_regression_defaults_untouched():
    """Verify non-v5 config flags (rotary=1.0, four_norm=False, prefix_lm=False) add no extra state_dict keys."""
    cfg_v4 = load_config(Path("training/configs/model_421m.yaml"))
    cfg_v4.flow_lm.transformer.rotary_dim_fraction = 1.0
    cfg_v4.flow_lm.transformer.four_norm = False
    cfg_v4.flow_lm.transformer.prefix_lm = False

    cfg_v4.flow_lm.transformer.d_model = 64
    cfg_v4.flow_lm.transformer.dim_feedforward = 192
    cfg_v4.flow_lm.transformer.num_heads = 4
    cfg_v4.flow_lm.transformer.num_kv_heads = 2
    cfg_v4.flow_lm.transformer.num_layers = 2
    cfg_v4.flow_lm.lookup_table.dim = 64
    cfg_v4.flow_lm.flow.dim = 32
    cfg_v4.flow_lm.flow.depth = 1

    fl_v4 = FlowLMModel.from_pydantic_config(
        cfg_v4.flow_lm, latent_dim=32, insert_bos_before_voice=True
    )
    fl_v4.speaker_proj_weight = torch.nn.Parameter(torch.randn(64, 32) * 0.1)
    for layer in fl_v4.transformer.layers:
        assert layer.norm1_post is None
        assert layer.norm2_post is None
    assert not any("norm1_post" in k or "norm2_post" in k for k in fl_v4.state_dict())

    model_v4 = TrainableTTS(
        fl_v4, build_flow("lsd"), TrainArgs(model_config="training/configs/model_421m.yaml")
    )
    model_v4.eval()
    lat = torch.randn(2, 8, 32)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[:, -1] = False
    voice = torch.randn(2, 6, 32)
    texts = [torch.randint(10, 500, (5,)), torch.randint(10, 500, (7,))]
    with torch.no_grad():
        loss, _ = model_v4(lat, mask, texts, voice, num_voice_prompt_frames=torch.tensor([6, 4]))
        assert torch.isfinite(loss)
        outs = model_v4.generate(texts, [voice[0], voice[1, :4]], max_frames=4, cfg_coef=2.0, eos_threshold=100.0)
        assert len(outs) == 2 and outs[0].shape == (4, 32)


def test_block_mask_edge_lengths():
    """Verify analytical make_prefix_lm_block_mask matches dense mask across block-size edge lengths."""
    for S in (32, 127, 128, 129, 255, 256, 300):
        B = 3
        q = torch.randn(B, 8, S, 32)
        k = torch.randn(B, 2, S, 32)
        v = torch.randn(B, 2, S, 32)
        p = torch.tensor([1, min(128, S), max(1, S - 3)])
        bm = make_prefix_lm_block_mask(p, S, block_size=128)
        from torch.nn.attention.flex_attention import flex_attention

        with torch.no_grad():
            out_flex = flex_attention(q, k, v, block_mask=bm, enable_gqa=True)
            out_ref = F.scaled_dot_product_attention(
                q, k, v, attn_mask=_build_prefix_lm_dense_mask(p, S), enable_gqa=True
            )
            assert (out_flex - out_ref).abs().max().item() < 1e-4
