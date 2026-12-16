from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pokka.train_lib.recovery_v51 import (
    ARMS, batch_objective, normalized, replay_slots, rollout, stop_terms,
)
from pokka.train_lib.recovery_v51_bank import (
    checked_row, materialize, open_bank, prepare,
)
from pokka.train_lib.reliability_v51 import Continuation
from tests.test_reliability_v51 import tiny


def example():
    model, (_, _, texts, voice), counts = tiny()
    model.args.input_latent_noise_std = 0.1
    with torch.no_grad():
        model.flow_lm.emb_mean.fill_(0.6)
        model.flow_lm.emb_std.fill_(1.8)
    batch = (torch.randn(1, 16, 32), torch.arange(16)[None] < 13,
             texts[:1], voice[:1], counts[:1])
    return model, batch


def test_stop_mask_weight_and_gradients():
    lengths = torch.tensor([1, 4, 3])
    k = torch.tensor([0, 1, 3])
    logit = torch.zeros(3, 7, requires_grad=True)
    pos, neg = stop_terms(logit, lengths, k, True)
    (pos / 3 + neg / 8).backward()
    for row, (length, count) in enumerate(zip(lengths.tolist(), k.tolist())):
        expected = [0.5 / 8] * length + [-0.5 / (3 * (1 + count))] * (count + 1)
        torch.testing.assert_close(logit.grad[row], torch.tensor(expected + [0.] * (7-len(expected))))
    for window in (False, True):
        terms = stop_terms(logit, lengths, k * 0, window)
        grad = torch.autograd.grad(sum(terms), logit)[0]
        if not window:
            reference = grad
        else:
            assert torch.equal(reference, grad)
    empty = stop_terms(logit[:0], lengths[:0], k[:0], True)
    assert sum(empty).item() == 0
    parts = [stop_terms(logit[i:i+1], lengths[i:i+1], k[i:i+1], True) for i in range(3)]
    torch.testing.assert_close(sum(p for p, _ in parts), pos)
    torch.testing.assert_close(sum(n for _, n in parts), neg)


def test_rollout_replays_causally_with_private_noise():
    model, batch = example()
    x = normalized(model, batch[0][:, :13]).requires_grad_()
    cond = batch[2:]
    with pytest.raises(ValueError):
        rollout(model, x, cond, 19)
    model.eval().requires_grad_(False)
    state = torch.get_rng_state()
    frames, logits = rollout(model, x, cond, 19)
    assert torch.equal(state, torch.get_rng_state())
    assert not frames.requires_grad and not logits.requires_grad
    again = rollout(model, x, cond, 19, steps=1)
    assert torch.equal(frames[:, :1], again[0])
    assert not torch.equal(frames, rollout(model, x, cond, 20)[0])
    fl = model.flow_lm
    slots, first = replay_slots(x, frames, 13, "stop-window")
    z = model.backbone_z(fl, slots, *cond, False)
    torch.testing.assert_close(fl.out_eos(z[:, first:first+3]).squeeze(-1), logits)
    noise = torch.randn(1, 32, generator=torch.Generator().manual_seed(19)) * 0.5
    expected = noise + fl.flow_net(z[:, first], torch.zeros(1, 1), torch.ones(1, 1), noise)
    torch.testing.assert_close(expected, frames[:, 0])
    for t in range(first, first + 4):
        changed = slots.clone()
        changed[:, t:] += 99
        observed = model.backbone_z(fl, changed, *cond, False)
        torch.testing.assert_close(z[:, :t+1], observed[:, :t+1])
    with torch.no_grad():
        fl.out_eos.bias.fill_(100)
    assert torch.equal(rollout(model, x, cond, 19)[0], frames)


def test_mid_has_no_future_input_or_off_by_one():
    clean = torch.arange(13.)[None, :, None]
    generated = torch.tensor([[[-1.], [-2.], [-3.]]], requires_grad=True)
    slots, first = replay_slots(clean, generated, 6, "mid-generated")
    assert first == 9
    assert slots.flatten().tolist() == [0, 1, 2, 3, 4, 5, -1, -2, -3, 9, 0]
    assert not slots.requires_grad
    orig, _ = replay_slots(clean, generated, 6, "mid-clean")
    assert orig.flatten().tolist() == list(range(10)) + [0]
    with pytest.raises(ValueError):
        replay_slots(clean, generated, 9, "mid-generated")
    with pytest.raises(ValueError):
        replay_slots(clean, generated, 6, "stop-window")
    with pytest.raises(ValueError):
        replay_slots(clean, generated * torch.nan, 13, "stop-single")


@pytest.mark.parametrize("arm", ARMS)
def test_objective_gradients_and_padding(arm):
    model, batch = example()
    stop = arm.startswith("stop")
    if stop:
        model = Continuation(model, "eos")
    start = 13 if stop else 6
    generator = deepcopy(model).eval().requires_grad_(False)
    g, _ = rollout(generator, normalized(generator, batch[0][:, :start]), batch[2:], 123)
    g.requires_grad_()
    torch.manual_seed(77)
    base, aux = batch_objective(model, batch, arm, 13, 1, (g, start))
    torch.manual_seed(77)
    changed = batch[0].clone()
    changed[:, 13:] += 200
    b, a = batch_objective(model, (changed, *batch[1:]), arm, 13, 1, (g, start))
    torch.testing.assert_close(base, b)
    torch.testing.assert_close(aux, a)
    torch.manual_seed(77)
    other_base, other_aux = batch_objective(model, batch, arm, 13, 1, (g + 2, start))
    assert torch.equal(base, other_base)
    assert torch.equal(aux, other_aux) == (arm in ("mid-clean", "stop-single"))
    assert torch.isfinite(base + aux)
    aux.backward()
    assert model.flow_lm.input_linear.weight.grad.norm() > 0
    assert (model.flow_lm.out_eos.weight.grad is not None) == stop
    assert g.grad is None
    for module in (generator, model.distill_teacher, model.flow_lm.flow_net):
        assert all(p.grad is None for p in module.parameters())


def fake_cache():
    a = dict(split=[0, 0], frames=np.array([13, 13]), voice_key=[4, 4],
             origin=[2, 3], language=[0, 0], voice_frames=[25, 25],
             start=[0., 0.], duration=[1., 1.])
    return SimpleNamespace(a=a, audio=lambda i, field: np.ones((13 if field == "latent" else 25, 32),
                                                              dtype="float32"),
                           text=lambda i: np.arange(4))


@pytest.mark.parametrize("family", ["stop", "mid"])
def test_bank_integrity_and_review(tmp_path, family):
    model, _ = example()
    model.eval().requires_grad_(False)
    cache = fake_cache()
    row = dict(target=0, reference=1, start=13 if family == "stop" else 6)
    with pytest.raises(ValueError):
        checked_row(cache, row, family)
    row["verified_complete" if family == "stop" else "verified_interior"] = True
    cache.a["split"][0] = 1
    with pytest.raises(ValueError):
        checked_row(cache, row, family)
    cache.a["split"][0] = 0
    cache.a["origin"][1] = 2
    with pytest.raises(ValueError):
        checked_row(cache, row, family)
    cache.a["origin"][1] = 3
    manifest = tmp_path / "rows"
    manifest.write_text(json.dumps(row))

    class Decoder(torch.nn.Module):
        def decode_from_latent(self, audio, state):
            return audio[:, :, :1].transpose(1, 2)

    prepare(cache, model, Decoder(), family, manifest, tmp_path, "hash", 7)
    review = None
    if family == "mid":
        review = tmp_path / "review-template.json"
        for path in (None, review):
            with pytest.raises(ValueError):
                open_bank(tmp_path, family, "hash", 7, path)
        decisions = json.loads(review.read_text())
        decisions["aligned"]["0"] = True
        review.write_text(json.dumps(decisions))
    records, tensors = open_bank(tmp_path, family, "hash", 7, review)
    assert tensors["0"].shape == (1, 3, 32)
    materialize(cache, records[0], family)
    cache.text = lambda i: np.arange(5)
    with pytest.raises(ValueError):
        materialize(cache, records[0], family)
    with pytest.raises(ValueError):
        open_bank(tmp_path, family, "other", 7, review)
    (tmp_path / "frames.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        open_bank(tmp_path, family, "hash", 7, review)


def test_variable_prefixes_and_padding_match_singletons():
    model, (_, _, texts, voice), counts = tiny()
    model.eval().requires_grad_(False)
    clean = torch.randn(2, 16, 32)
    clean[0, 10:] = 123
    clean[1, 14:] = -123
    z = model.backbone_z(model.flow_lm, clean, texts, voice, counts, False)
    for i, length in enumerate((10, 14)):
        cond = [texts[i]], voice[i:i+1], counts[i:i+1]
        _, logits = rollout(model, clean[i:i+1, :length], cond, 3, steps=1)
        torch.testing.assert_close(model.flow_lm.out_eos(z[i:i+1, length]), logits,
                                   atol=1e-5, rtol=1e-5)


def test_matched_language_selection_without_replacement():
    from pokka.train_lib.recovery_v51_bank import stratified_order

    records = [dict(language=i % 3, id=i) for i in range(11)]
    order = list(stratified_order(records, 47002))
    assert order == list(stratified_order(records, 47002))
    assert sorted(r["id"] for r in order) == list(range(11))
    for i in range(0, 9, 3):
        assert {r["language"] for r in order[i:i+3]} == {0, 1, 2}


def test_batched_bank_generation_matches_single_prefix():
    from pokka.train_lib.recovery_v51_audit import generate_group
    model, batch = tiny()[:2]
    model.eval().requires_grad_(False)
    rows = [(batch[0][i:i+1], batch[1][i:i+1], [batch[2][i]], batch[3][i:i+1],
             torch.tensor([28+i])) for i in range(2)]
    generated, logits = generate_group(model, rows, [23, 24])
    for i, b in enumerate(rows):
        prefix = normalized(model, b[0][:, :int(b[1].sum())])
        g, l = rollout(model, prefix, b[2:], 23+i)
        torch.testing.assert_close(g[0], generated[i], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(l[0], logits[i], atol=1e-5, rtol=1e-5)


def test_acoustic_gate():
    from pokka.train_lib.recovery_v51_audit import endpoint
    wav = np.full(480*150, .05)
    assert endpoint(wav)[0] != "accepted"
    assert endpoint(wav*0)[0] == "quiet"
    wav[-480*6:] = 0
    assert endpoint(wav)[1]["tail_ms"] == 120
    wav[-480*60:] = 0
    assert endpoint(wav)[0] != "accepted"


def test_teacher_anchor_does_not_touch_replay():
    base, batch = example()
    model = Continuation(base, "eos")
    captured = []
    handle = model.flow_lm.out_eos.register_forward_hook(lambda m, x, y: captured.append(y))
    d = {}
    anchor, aux = batch_objective(model, batch, "stop-window", 13, 1,
                                  (torch.randn(1, 3, 32), 13), diagnostics=d)
    handle.remove()
    original, replay = captured
    for loss in (anchor, d["mse"]):
        g, unused = torch.autograd.grad(loss, captured, allow_unused=True, retain_graph=True)
        assert unused is None and torch.count_nonzero(g[:, 14:]) == 0
    assert (torch.autograd.grad(aux, replay)[0][:, 14:17] < 0).all()


def test_matched_reweighting_keeps_total_positive_mass():
    base, batch = example()
    model = Continuation(base, "eos")
    for arm in ("stop-single", "stop-window"):
        d = {}
        g = torch.randn(1, 3, 32)
        captured = []
        hook = model.flow_lm.out_eos.register_forward_hook(lambda m, x, y: captured.append(y))
        batch_objective(model, batch, arm, 13*32, 32, (g, 13),
                        diagnostics=d, weight=.004, replay_mass=8)
        hook.remove()
        logits = captured[-1]
        grad = torch.autograd.grad(d["positive"], logits)[0]
        count = 4 if arm == "stop-window" else 1
        expected = -.002 * (8/39) / count * torch.sigmoid(-logits[:, 13:13+count])
        torch.testing.assert_close(grad[:, 13:13+count], expected)
        assert not grad[:, :13].any() and not grad[:, 13+count:].any()
