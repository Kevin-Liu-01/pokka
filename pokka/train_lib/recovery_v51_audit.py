"""Independent decoded endpoint audit and batched causal generation for stop banks."""

from collections import Counter
from functools import partial
import json

import numpy as np
import torch
from pocket_tts.modules.stateful_module import init_states
from safetensors.torch import save_file

from pokka.constants import LANGUAGES
from pokka.data.shards import reference_disjoint
from pokka.train_lib.recovery_v51 import K, normalized
from pokka.train_lib.recovery_v51_bank import checked_row, condition_hash, digest


def endpoint(wav):
    """20 ms RMS on original decoded audio only. No synthetic tail or logits."""
    if not np.isfinite(wav).all() or np.mean(np.abs(wav) >= .999) > .001:
        return "invalid", {}
    rms = np.sqrt(np.mean(wav.reshape(-1, 480) ** 2, axis=1))
    level = float(np.quantile(rms, .90))
    active = np.flatnonzero(rms > max(.006, level * .12))
    if level < .012 or len(active) < .35 * len(rms):
        return "quiet", {}
    gap = len(rms) - 1 - int(active[-1])
    if not 3 <= gap <= 32 or rms[-3:].max() > min(.008, .15 * level):
        return "unsettled_or_stalled", {}
    if np.diff(active).max(initial=0) > 60 or active[0] > 40:
        return "long_gap", {}
    return "accepted", dict(tail_ms=gap * 20, level=level, final_rms=float(rms[-3:].max()),
                            active_fraction=len(active) / len(rms))


@torch.no_grad()
def generate_group(model, batches, seeds):
    """Full precision, row-local noise. Scatter into the first unused input per row."""
    fl = model.flow_lm
    if model.training or any(p.requires_grad for p in fl.parameters()):
        raise ValueError("Frozen evaluation model required")
    device = fl.emb_mean.device
    lengths = torch.tensor([int(b[1].sum()) for b in batches])
    counts = torch.cat([b[4] for b in batches])
    voice = torch.zeros(len(batches), int(counts.max()), 32)
    slots = torch.zeros(len(batches), int(lengths.max()) + K, 32)
    for j, batch in enumerate(batches):
        slots[j, :lengths[j]] = batch[0][0, :lengths[j]]
        voice[j, :counts[j]] = batch[3][0, :counts[j]]
    history = normalized(model, slots.to(device))
    conditions = [b[2][0] for b in batches], voice.to(device), counts
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    rows = torch.arange(len(batches), device=device)
    lengths = lengths.to(device)
    frames, logits = [], []
    with torch.random.fork_rng(devices=[]):
        for k in range(K):
            z = model.backbone_z(fl, history, *conditions, cfg_dropout=False)[rows, lengths+k]
            noise = torch.cat([torch.randn(1, 32, generator=rng, device=device) for rng in rngs]) * .5
            g = model.flow.decode(partial(fl.flow_net, z.float()), noise, 1)
            history[rows, lengths+k] = g
            frames.append(g)
            logits.append(fl.out_eos(z).squeeze(-1))
    g, logits = torch.stack(frames, 1).cpu(), torch.stack(logits, 1).cpu()
    if not torch.isfinite(g).all() or not torch.isfinite(logits).all():
        raise ValueError("Invalid forced continuation")
    return g, logits


def candidates(cache, lang, seed, counts):
    a = cache.a
    rng = np.random.default_rng(seed + lang)
    eligible = ((a["language"] == lang) & (a["split"] == 0) & (a["voice_key"] != 0)
                & (a["frames"] >= 40) & (a["frames"] <= 140) & (a["token_length"] >= 6))
    ids = np.flatnonzero(eligible)
    counts["eligible"] = len(ids)
    rate = a["token_length"][ids] / a["frames"][ids]
    low, high = np.quantile(rate, [.10, .90])
    ids = ids[(rate >= low) & (rate <= high)]
    counts["rate_trimmed"] = counts["eligible"] - len(ids)
    rng.shuffle(ids)
    for index in ids:
        i = int(index)
        counts["drawn"] += 1
        key = int(a["voice_key"][i]) & 0xffffffff
        pool = cache.voices.get((0, key), ())
        if len(pool) > 1:
            for _ in range(32):
                ref = int(pool[rng.integers(len(pool))])
                if ref != i and a["voice_frames"][ref] >= 25 and reference_disjoint(a, i, ref):
                    yield i, ref, int(a["frames"][i])
                    break
            else:
                counts["no_reference"] += 1
        else:
            counts["no_reference"] += 1


@torch.no_grad()
def build_bank(cache, model, mimi, output, student_sha, seed, quota=80):
    device = model.flow_lm.emb_mean.device
    mimi.to(device).eval()
    records, tensors, report = [], {}, {}
    for lang, name in enumerate(LANGUAGES):
        counts = Counter()
        accepted = []
        stream = candidates(cache, lang, seed, counts)
        while len(accepted) < quota:
            group = [next(stream, None) for _ in range(8)]
            group = [r for r in group if r is not None]
            if not group:
                raise ValueError(f"Exhausted {name} {counts}")
            audio = torch.zeros(len(group), max(row[2] for row in group), 32)
            for j, (i, _, length) in enumerate(group):
                audio[j, :length] = torch.tensor(np.array(cache.audio(i, "latent"), copy=True))
            state = init_states(mimi, batch_size=len(group), sequence_length=4096)
            waves = mimi.decode_from_latent(audio.to(device), state)[:, 0].float().cpu().numpy()
            for wav, (i, ref, length) in zip(waves, group, strict=True):
                if len(accepted) == quota:
                    counts["quota_extra"] += 1
                    continue
                if len(wav) < length * 1920:
                    raise ValueError("Short decode")
                reason, audit = endpoint(wav[:length * 1920])
                counts[reason] += 1
                if reason == "accepted":
                    accepted.append(dict(target=i, reference=ref, start=length,
                                         acoustic_endpoint=audit, source=int(cache.a["source"][i])))
            if counts["drawn"] > 10000:
                raise ValueError(f"Endpoint attrition {name} {counts}")
        misses = 0
        for off in range(0, quota, 8):
            rows = accepted[off:off+8]
            batches = [checked_row(cache, r, "stop") for r in rows]
            seeds = [seed + r["target"] for r in rows]
            g, logits = generate_group(model, batches, seeds)
            for j, row in enumerate(rows):
                tensors[str(row["target"])] = g[j:j+1].clone()
                misses += int(logits[j, 0] < -4)
                records.append(dict(row=row, language=lang, condition=condition_hash(batches[j]),
                                    seed=seeds[j], logits=logits[j].tolist()))
        report[name] = dict(counts, misses=misses, miss_rate=misses / quota)
        print("AUDIT", name, report[name], flush=True)
        (output / "audit.json").write_text(json.dumps(report, indent=2))
    path = output / "frames.safetensors"
    save_file(tensors, str(path))
    index = dict(family="stop", student=student_sha, seed=seed, frames_sha=digest(path),
                 records=records, verification="decoded-rms-v1")
    (output / "index.json").write_text(json.dumps(index))
    print("BANK", len(records), "miss_rate", sum(r["misses"] for r in report.values()) / len(records))


def calibrate(cache, model, bank, student_sha, seed, steps=16):
    """Head-only gradient measurements. No optimization or weight edits."""
    from pokka.train_lib import distill_b1 as b1
    from pokka.train_lib.recovery_v51 import batch_objective
    from pokka.train_lib.recovery_v51_bank import materialize, open_bank, stratified_order
    from pokka.train_lib.reliability_v51 import EOS_WEIGHT

    records, generated = open_bank(bank, "stop", student_sha, seed)
    b1.apply_clean_anneal_weights(cache, min_vf_frames=40, min_vf_penalty=.25)
    sampler = b1.Sampler(cache, seed)
    model.train()
    device = model.flow_lm.emb_mean.device
    model.distill_teacher.to(device).eval()
    head = model.flow_lm.out_eos.requires_grad_(True)
    torch.manual_seed(seed)
    measurements = []
    for _, record in zip(range(steps), stratified_order(records, seed)):
        special = materialize(cache, record, "stop")
        row = record["row"]
        replay = generated[str(row["target"])].to(device), row["start"]
        plan = sampler.prepare(31, 4096)
        frames = plan["frames"] + int(special[1].sum())
        grads = Counter()
        for batch in [*plan["batches"], special]:
            d = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch_objective(model, b1.to_device(batch, device), "stop-window", frames, 32,
                                replay if batch is special else None, diagnostics=d)
            for key, term in d.items():
                grad = torch.autograd.grad(term, tuple(head.parameters()), retain_graph=True)
                name = "reviewed" if key == "positive" and batch is special else key
                grads[name] += torch.cat([x.flatten() for x in grad])
        mse = grads["mse"]
        pos = grads["positive"] + grads["reviewed"]
        # Give the one reviewed row 8/39 of the positive mass in BOTH arms.
        boosted = (grads["positive"] + 8 * grads["reviewed"]) * (32/39)
        persistent = grads["persistent"] * (8*32/39)
        measurements.append(dict(mse=mse.norm().item(), positive=pos.norm().item(),
                                 persistent=grads["persistent"].norm().item(),
                                 boosted=boosted.norm().item(), boosted_tail=persistent.norm().item(),
                                 cosine=torch.cosine_similarity(mse, persistent, dim=0).item()))
    med = {k: float(np.median([r[k] for r in measurements])) for k in measurements[0]}
    if not all(np.isfinite(list(med.values()))) or med["boosted_tail"] <= 0:
        raise ValueError(f"Invalid calibration {med}")
    # Aim for at least half the anchor norm overall and 10% from L+1..L+3.
    factor = max(1., .5 * med["mse"] / med["boosted"], .10 * med["mse"] / med["boosted_tail"])
    result = dict(baseline=EOS_WEIGHT, weight=EOS_WEIGHT * min(factor, 6.), replay_mass=8,
                  median=med, measurements=measurements, student=student_sha,
                  index_sha=digest(bank / "index.json"))
    (bank / "calibration.json").write_text(json.dumps(result, indent=2))
    print("CALIBRATION", med, "weight", result["weight"], flush=True)
