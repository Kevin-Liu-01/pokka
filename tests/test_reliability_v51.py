from copy import deepcopy

import torch
from training.modules.samplers import build_flow

from pokka.train_lib.distill_b1 import V5DistillModel
from pokka.train_lib.pretrain import load_args
from pokka.train_lib.reliability_v51 import Continuation, add_lead, balanced_end_loss
from tests.test_distill_v5 import _make_fl


def test_balanced_single_post_end():
    mask = torch.arange(6) < torch.tensor([1, 5, 2])[:, None]
    logits = torch.zeros_like(mask, dtype=torch.float, requires_grad=True)
    balanced_end_loss(logits, mask).backward()
    expected = mask.float() * (0.25 / 8)
    expected[range(3), [1, 5, 2]] = -0.25 / 3
    torch.testing.assert_close(logits.grad, expected)


def test_fixed_duration_random_lead():
    v = torch.arange(4 * 32).reshape(4, 32, 1)
    silence = -torch.arange(1, 13)[:, None]
    out = add_lead(v, torch.tensor([0, 18, 25, 32]), silence, torch.tensor([9, 4, 8, 0]))
    assert torch.equal(out[[0, 1, 3]], v[[0, 1, 3]])
    assert torch.equal(out[2], torch.cat([silence[:5], v[2, :20], v[2, 25:]]))


def tiny():
    fl = _make_fl(d_model=64, num_heads=2, num_kv_heads=1, num_layers=1, dim_ff=192)
    fl.flow_net.requires_grad_(False)
    fl.out_eos.requires_grad_(False)
    args = load_args("training/configs/anneal.yaml")
    args.distill_cfg_coef = 1.9
    base = V5DistillModel(fl, build_flow("lsd"), args, eos_distill_weight=0.02)
    base.__dict__["distill_teacher"] = deepcopy(fl).requires_grad_(False).eval()
    batch = (torch.randn(2, 8, 32), torch.arange(8) < torch.tensor([[4], [7]]),
             [torch.arange(5), torch.arange(3)], torch.randn(2, 32, 32))
    return base, batch, torch.tensor([28, 32])


def test_eos_causal_and_frozen_target():
    base, batch, counts = tiny()
    model = Continuation(deepcopy(base), "eos")
    assert not base.flow_lm.out_eos.weight.requires_grad
    assert model.state_dict().keys() == base.state_dict().keys()
    model.eval()
    assert torch.equal(model(*batch, num_voice_prompt_frames=counts)[0],
                       base.eval()(*batch, num_voice_prompt_frames=counts)[0])
    lat, mask, texts, voice = batch
    perturbed = lat.clone()
    perturbed[~mask] += 100
    assert torch.equal(model(*batch, num_voice_prompt_frames=counts)[0],
                       model(perturbed, mask, texts, voice, num_voice_prompt_frames=counts)[0])
    model.train()
    model.args.input_latent_noise_std = 0
    z = model.backbone_z(model.flow_lm, (lat - model.flow_lm.emb_mean) / model.flow_lm.emb_std,
                         texts, voice, counts, False).detach().requires_grad_()
    with torch.no_grad():
        model.flow_lm.out_eos.bias.add_(1)
    loss, metrics = model(*batch, num_voice_prompt_frames=counts, z_target=z)
    torch.testing.assert_close(metrics["eos_mse"], torch.tensor(1.0))
    loss.backward()
    assert z.grad is None
    assert model.flow_lm.out_eos.weight.grad.norm() > 0
    assert model.flow_lm.input_linear.weight.grad.norm() > 0
    assert all(p.grad is None for p in model.distill_teacher.parameters())
    assert all(p.grad is None for p in model.flow_lm.flow_net.parameters())


def test_lead_clean_teacher_eval_and_rng():
    base, batch, counts = tiny()
    model = Continuation(deepcopy(base), "lead", torch.randn(12, 32), seed=1)
    assert model.state_dict().keys() == base.state_dict().keys()
    assert torch.equal(model.eval()(*batch, num_voice_prompt_frames=counts)[0],
                       base.eval()(*batch, num_voice_prompt_frames=counts)[0])
    model.train()
    lat, _, texts, voice = batch
    assert torch.equal(model.teacher_z(lat, texts, voice, counts),
                       base.teacher_z(lat, texts, voice, counts))
    torch.manual_seed(7)
    original = base.train()(*batch, num_voice_prompt_frames=counts)[0]
    rng = torch.get_rng_state()
    torch.manual_seed(7)
    loss = model(*batch, num_voice_prompt_frames=counts)[0]
    assert torch.equal(rng, torch.get_rng_state())
    assert not torch.equal(loss, original)
    loss.backward()
    assert model.flow_lm.speaker_proj_weight.grad.norm() > 0
    assert model.flow_lm.out_eos.weight.grad is None
