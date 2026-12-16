"""Opt-in Stage 2C continuation objectives for the released 421M student."""

import torch
from torch.nn import functional as F
from safetensors import safe_open

from pokka.train_lib.distill_b1 import V5DistillModel, build_v5_b1_distill_models

ARMS = ("control", "eos", "lead")
MAX_LEAD = 12
EOS_WEIGHT = 0.002


def balanced_end_loss(logits, mask):
    """Cache rows contain L real frames and at least one spare slot.

    At t=L the shifted causal input is the last real frame. Later positions
    would see padding, so never teach the model to recognize those.
    """
    positive = F.pad(mask[:, :-1], (1, 0)) & ~mask
    logits = logits.float()
    pos = F.softplus(-logits).masked_fill(~positive, 0).sum() / positive.sum().clamp_min(1)
    neg = F.softplus(logits).masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
    return (pos + neg) / 2


def add_lead(voice, counts, silence, widths):
    """Shift within the crop, preserving lengths, padding and >=20 real frames."""
    widths = torch.minimum(widths, (counts - 20).clamp_min(0)).to(voice.device)
    t = torch.arange(voice.size(1), device=voice.device)
    source = t - widths[:, None]
    shifted = voice.gather(1, source.clamp_min(0).unsqueeze(-1).expand_as(voice))
    quiet = silence[t.clamp_max(len(silence) - 1)]
    result = torch.where((source < 0).unsqueeze(-1), quiet, shifted)
    return torch.where((t < counts.to(voice.device)[:, None]).unsqueeze(-1), result, voice)


class Continuation(V5DistillModel):
    def __init__(self, base, arm, silence=None, seed=47002):
        super().__init__(base.flow_lm, base.flow, base.args,
                         eos_distill_weight=base.eos_distill_weight)
        self.__dict__["distill_teacher"] = base.distill_teacher
        self.arm = arm
        if arm == "eos":
            self.flow_lm.out_eos.requires_grad_(True)
        elif arm == "lead":
            self.register_buffer("silence", silence, persistent=False)
            self.lead_rng = torch.Generator().manual_seed(seed)
        else:
            raise ValueError(arm)

    def backbone_z(self, module, normalized_latents, text_tokens, voice_latents,
                   num_voice_prompt_frames, cfg_dropout, force_null=False):
        if self.training and self.arm == "lead" and module is self.flow_lm:
            # 25% of rows, independent of sampler, CFG and input-noise RNGs.
            draw = torch.randint(4 * MAX_LEAD, (len(voice_latents),), generator=self.lead_rng)
            widths = (MAX_LEAD - draw).clamp_min(0)
            voice_latents = add_lead(voice_latents, num_voice_prompt_frames, self.silence, widths)
        return super().backbone_z(module, normalized_latents, text_tokens, voice_latents,
                                  num_voice_prompt_frames, cfg_dropout, force_null)

    def forward(self, latents, mask, text_tokens, voice_latents, update_stats=False,
                num_voice_prompt_frames=None, z_target=None):
        if self.arm == "lead":
            return super().forward(latents, mask, text_tokens, voice_latents, update_stats,
                                   num_voice_prompt_frames, z_target)

        # Mirror Stage 2C noise and reduction. The stock logit target uses the
        # student's frozen head, which would drift once that head is unfrozen.
        fl = self.flow_lm
        clean = (latents - fl.emb_mean) / fl.emb_std
        noisy = clean
        if self.training and self.args.input_latent_noise_std > 0:
            sigma = torch.rand((len(clean), 1, 1), device=clean.device, dtype=clean.dtype)
            noisy = clean + sigma * self.args.input_latent_noise_std * torch.randn_like(clean)
        conditions = text_tokens, voice_latents, num_voice_prompt_frames
        z = self.backbone_z(fl, noisy, *conditions, cfg_dropout=False)
        with torch.no_grad():
            target = self.teacher_z(clean, *conditions) if z_target is None else z_target.detach()
            teacher_logits = self.distill_teacher.out_eos(target).squeeze(-1)
        logits = fl.out_eos(z).squeeze(-1)
        valid = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
        denom = valid.sum().clamp_min(1)
        z_mse = ((z - target).square().mean(-1) * valid).sum() / denom
        eos_mse = ((logits - teacher_logits).square() * valid).sum() / denom
        loss = z_mse + self.eos_distill_weight * eos_mse
        # Validation always reports the common distillation objective.
        if self.training:
            loss = loss + EOS_WEIGHT * balanced_end_loss(logits, mask)
        return loss, dict(distill_mse=z_mse.detach(), eos_mse=eos_mse.detach(),
                          flow_mse=z_mse.new_zeros(()), loss=loss.detach())


def build_pilot(*args, student, arm, rank=0, **kwargs):
    base, mimi, cfg = build_v5_b1_distill_models(*args, **kwargs)
    with safe_open(str(student), framework="pt") as f:
        state = {k.removeprefix("flow_lm."): f.get_tensor(k)
                 for k in f.keys() if k.startswith("flow_lm.")}
        base.flow_lm.load_state_dict(state, strict=True)
    if arm == "control":
        return base, mimi, cfg
    silence = None
    if arm == "lead":
        with torch.no_grad():
            silence = mimi.encode_to_latent(torch.zeros(1, 1, MAX_LEAD * mimi.frame_size))[0]
        if silence.shape != (MAX_LEAD, 32) or not torch.isfinite(silence).all():
            raise ValueError("Invalid Mimi silence encoding")
    return Continuation(base, arm, silence, base.args.seed + rank), mimi, cfg
