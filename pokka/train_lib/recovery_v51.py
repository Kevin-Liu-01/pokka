"""Causal, single-GPU replay objectives. Nothing is installed in shared trainers."""

from functools import partial

import torch
from torch.nn import functional as F

from pokka.train_lib.reliability_v51 import EOS_WEIGHT

ARMS = ("stop-single", "stop-window", "mid-clean", "mid-generated")
K = 3
REENTRY = 2


def normalized(model, raw):
    return (raw - model.flow_lm.emb_mean) / model.flow_lm.emb_std


@torch.no_grad()
def rollout(model, prefix, conditions, seed, steps=K):
    """One normalized, unpadded prefix [1,T,32]. Never accept a future target."""
    fl = model.flow_lm
    if model.training or fl.training or any(p.requires_grad for p in fl.parameters()):
        raise ValueError("Rollouts require a frozen evaluation model")
    if prefix.shape[0] != 1 or prefix.ndim != 3 or not 1 <= steps <= K:
        raise ValueError("Expected one prefix and 1-3 steps")
    rng = torch.Generator(device=prefix.device).manual_seed(seed)
    frames, logits = [], []
    history = prefix.detach()
    # Conditioner draws CPU keep masks even at zero dropout. Isolate these
    # from the caller's RNG. All Gaussian samples use the private generator.
    with torch.random.fork_rng(devices=[]):
        for _ in range(steps):
            # Slot t is unused by the conditioner. It shifts history once.
            slots = F.pad(history, (0, 0, 0, 1))
            z = model.backbone_z(fl, slots, *conditions, cfg_dropout=False)[:, -1].float()
            logits.append(fl.out_eos(z).squeeze(-1))
            noise = torch.randn((1, fl.ldim), generator=rng, device=z.device) * 0.5
            frame = model.flow.decode(partial(fl.flow_net, z), noise, 1)
            frames.append(frame)
            history = torch.cat((history, frame[:, None]), dim=1)
    frames, logits = torch.stack(frames, 1), torch.stack(logits, 1)
    if not (torch.isfinite(frames).all() and torch.isfinite(logits).all()):
        raise ValueError("Nonfinite rollout")
    return frames, logits


def stop_terms(logits, lengths, generated, window):
    """Unreduced row-positive and frame-negative sums for a whole optimizer step."""
    t = torch.arange(logits.size(1), device=logits.device)
    lengths = lengths[:, None]
    last = lengths + generated[:, None] if window else lengths
    positive = (lengths <= t) & (t <= last)
    negative = t < lengths
    pos = F.softplus(-logits.float().masked_fill(~positive, 0)).masked_fill(~positive, 0)
    neg = F.softplus(logits.float().masked_fill(~negative, 0)).masked_fill(~negative, 0)
    return (pos.sum(1) / positive.sum(1).clamp_min(1)).sum(), neg.sum()


def replay_slots(clean, generated, start, arm):
    """Return normalized slots and the first scored prediction index."""
    if arm not in ARMS or clean.ndim != 3 or clean.size(0) != 1:
        raise ValueError("Invalid arm or replay shape")
    if generated.shape != (1, K, clean.size(-1)) or not torch.isfinite(generated).all():
        raise ValueError("Missing or invalid generated history")
    if arm.startswith("stop-"):
        if start != clean.size(1):
            raise ValueError("Stop recovery requires the entire complete prefix")
        history = torch.cat((clean, generated.detach()), dim=1)
        first = start
    else:
        first = start + K
        if start < 6 or first + REENTRY > clean.size(1):
            raise ValueError("Interior rollout crosses the utterance boundary")
        # Score t=first using g2, then t=first+1 using x[first]. Do not
        # expose x[first+1], even in the unused final input slot.
        history = clean[:, :first + REENTRY - 1].clone()
        if arm == "mid-generated":
            history[:, start:first] = generated.detach()
    return F.pad(history, (0, 0, 0, 1)), first


def batch_objective(model, batch, arm, total_frames, total_rows, replay=None, *,
                    weight=EOS_WEIGHT, replay_mass=1, diagnostics=None):
    """Return a microbatch contribution. Call backward once per contribution.

    total_frames is the number of original real frames across all microbatches.
    Only the singleton reviewed microbatch carries (normalized_generated, start).
    """
    if arm not in ARMS or total_frames <= 0 or total_rows <= 0:
        raise ValueError("Invalid experiment or denominator")
    raw, mask, texts, voice, counts = batch
    fl = model.flow_lm
    conditions = texts, voice, counts
    clean = normalized(model, raw)
    sigma = torch.rand((len(raw), 1, 1), device=raw.device) * model.args.input_latent_noise_std
    noisy = clean + sigma * torch.randn_like(clean)
    z = model.backbone_z(fl, noisy, *conditions, cfg_dropout=False)
    with torch.no_grad():
        target = model.teacher_z(clean, *conditions)
        teacher_logits = model.distill_teacher.out_eos(target).squeeze(-1)
    logits = fl.out_eos(z).squeeze(-1)
    # The original cache has one spare slot. No generated frame enters MSE.
    lengths = mask.sum(1)
    valid = torch.arange(mask.size(1), device=mask.device) <= lengths[:, None]
    mse = (z - target).square().mean(-1)
    mse = mse + model.eos_distill_weight * (logits - teacher_logits).square()
    if diagnostics is not None:
        diagnostics["mse"] = (model.eos_distill_weight * (logits - teacher_logits).float().square()
                              .masked_fill(~valid, 0).sum() / (total_frames + total_rows))
    base = mse.masked_fill(~valid, 0).sum() / (total_frames + total_rows)

    generated_counts = torch.zeros_like(lengths)
    aux = base.new_zeros(())
    if replay is not None:
        generated, start = replay
        slots, first = replay_slots(clean[:, :int(lengths.item())], generated, start, arm)
        replay_z = model.backbone_z(fl, slots, *conditions, cfg_dropout=False)
        if arm.startswith("mid-"):
            # Equal-budget clean-target anchor on the two aligned re-entry
            # predictions. No score on the replaced span or EOS slot.
            section = slice(first, first + REENTRY)
            aux = F.mse_loss(replay_z[:, section].float(), target[:, section].float()) / total_rows
        else:
            logits = fl.out_eos(replay_z).squeeze(-1)
            generated_counts.fill_(K)
    if arm.startswith("stop-"):
        pos, neg = stop_terms(logits, lengths, generated_counts, arm == "stop-window")
        factor = replay_mass if replay is not None else 1
        scale = .5 * weight * factor / (total_rows + replay_mass - 1)
        aux = scale * pos + .5 * weight * neg / total_frames
        if diagnostics is not None:
            diagnostics["positive"] = scale * pos
            if replay is not None and arm == "stop-window":
                diagnostics["persistent"] = scale * F.softplus(-logits[:, -K:].float()).sum() / (K + 1)
    return base, aux
