"""Mini v5.2 continuation with optional CFG teacher flow-field supervision."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from training.checkpointing import EMA, export_pocket_safetensors
from training.train_utils import lr_at

from pokka.data.cache import Cache, Sampler, to_device
from pokka.train_lib.distill_mini import (
    MINI_V5_LANGUAGES,
    apply_mini_v5_language_filter,
    mini_validation_plans,
    prune_zero_weight_groups,
)
from pokka.train_lib.mini_v51 import build, optimizer_for
from pokka.train_lib.pretrain import _CACHE_DROP_FIELDS

KEYS = ("z", "eos", "flow_1step", "flow_st")


def field_losses(model, z, target, real):
    """Same inputs at both heads. Real frames only locate the off-corner query."""

    def mse(s, t, x):
        with torch.no_grad():
            v = model.distill_teacher.flow_net(target, s, t, x)
        return (model.flow_lm.flow_net(z, s, t, x) - v).square().mean()

    # Without replacement within each microbatch. Randomly assign the odd frame.
    n = len(real)
    idx = torch.randperm(n, device=real.device)
    half = n // 2
    scale = torch.where(idx < half, 0.5, 1.0)
    if n % 2:
        scale = torch.where(
            idx == half,
            torch.where(torch.rand((), device=real.device) < 0.5, 0.5, 1.0),
            scale,
        )
    zero = torch.zeros_like(real[:, :1])
    corner = mse(zero, zero + 1, torch.randn_like(real) * scale[:, None])
    s, t = model.flow.sample_s_t(real)
    general = mse(s, t, s * real + (1 - s) * torch.randn_like(real))
    return corner, general


def losses(model, batch, train_flow):
    latents, mask, text, voice, counts = batch
    fl = model.flow_lm
    clean = (latents - fl.emb_mean) / fl.emb_std
    inputs = clean
    if model.training:
        sigma = torch.rand_like(clean[:, :1, :1]) * model.args.input_latent_noise_std
        inputs = clean + sigma * torch.randn_like(clean)
    z = model.backbone_z(fl, inputs, text, voice, counts, cfg_dropout=False)
    target = model.teacher_z(clean, text, voice, counts)
    shifted = torch.cat((mask[:, :1], mask[:, :-1]), dim=1)
    zs, zt = z[shifted], target[shifted]
    z_mse = (zs - zt).square().mean()
    eos = (fl.out_eos(zs) - model.distill_teacher.out_eos(zt)).square().mean()
    # Control logs identical probes and consumes the same RNG stream without a flow gradient.
    with torch.set_grad_enabled(torch.is_grad_enabled() and train_flow):
        corner, st = field_losses(model, z[mask], target[mask], clean[mask])
    return torch.stack((z_mse, eos, corner, st))


def objective(terms, cfg, train_flow):
    loss = terms[0] + cfg["eos_weight"] * terms[1]
    if train_flow:
        loss = loss + cfg["flow_weight"] * 0.5 * (terms[2] + terms[3])
    return loss


def aggregate(model, batches, device, cfg, train_flow, *, backward=False):
    frames = [int(b[1].sum()) for b in batches]
    stops = [n + len(b[2]) for n, b in zip(frames, batches)]
    total = torch.zeros(4, device=device)
    for b, n, m in zip(batches, frames, stops):
        terms = losses(model, to_device(b, device), train_flow)
        weighted = terms * terms.new_tensor(
            [m / sum(stops)] * 2 + [n / sum(frames)] * 2
        )
        if backward:
            objective(weighted, cfg, train_flow).backward()
        total += weighted.detach()
    metrics = dict(zip(KEYS, total.tolist()))
    metrics["loss"] = objective(total, cfg, train_flow).item()
    return metrics


@torch.no_grad()
def validate(model, plans, device, cfg, train_flow):
    model.eval()
    scores = {}
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for lang, (seed, batches) in plans.items():
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                scores[lang] = aggregate(model, batches, device, cfg, train_flow)
    finally:
        model.train()
    return scores


def sample_hash(plan):
    h = hashlib.sha256()
    for key in ("ids", "refs", "stitch_ids"):
        h.update(plan[key].tobytes())
    return h.hexdigest()


def synthetic_plan(step):
    rng = np.random.default_rng(52012 + step)

    def tensor(shape):
        return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))

    batch = (
        tensor((2, 6, 32)),
        torch.arange(6)[None, :] < torch.tensor([[3], [5]]),
        [torch.tensor([11968, 12089, 2634]), torch.tensor([11968, 12089, 224, 12015])],
        tensor((2, 4, 32)),
        torch.tensor([2, 4]),
    )
    return {
        "batches": [batch],
        "ids": rng.integers(0, 10000, 2),
        "refs": rng.integers(0, 10000, 2),
        "stitch_ids": np.full(2, -1),
    }


def data(args, cfg, root, device):
    pin = device.type == "cuda"
    cache = Cache(
        root,
        prewarm_page_cache=False,
        temp_alpha=0.6,
        **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
    )
    apply_mini_v5_language_filter(cache)
    sampler = Sampler(
        cache,
        args.seed,
        text_dropout=0.0,
        voice_dropout=0.0,
        voice_crop_min_frames=args.voice_crop_min_frames,
        voice_crop_max_frames=args.voice_crop_max_frames,
        stitch_prob=args.stitch_prob,
    )
    prune_zero_weight_groups(sampler)
    raw = mini_validation_plans(cache, cfg["validation_batches"], 0, 1, pin=pin)
    plans = {}
    for lang in MINI_V5_LANGUAGES:
        seed, rows = raw[lang]
        if not rows:
            raise ValueError(f"Missing validation split for {lang}")
        plans[lang] = (seed, [row[0] for row in rows])
    return sampler, plans


def train_step(model, optimizer, ema, plan, device, cfg, train_flow, step):
    optimizer.zero_grad(set_to_none=True)
    metrics = aggregate(model, plan["batches"], device, cfg, train_flow, backward=True)
    for group in optimizer.param_groups:
        name = group["name"]
        group["lr"] = lr_at(step, model.args) * (
            cfg["flow_lr"] / cfg["lr"] if name == "flow" else 1.0
        )
        norm = torch.nn.utils.clip_grad_norm_(
            group["params"], model.args.optim.max_norm, error_if_nonfinite=True
        )
        metrics[name + "_norm"] = norm.item()
        metrics[name + "_lr"] = group["lr"]
        if step == 0 and norm.item() <= 0:
            raise RuntimeError(f"No {name} gradient")
    optimizer.step()
    ema.update(model)
    metrics["sample_hash"] = sample_hash(plan)
    return metrics


@torch.no_grad()
def export_checked(path, model, mimi, ema):
    """Strictly load into independent modules without replacing live training weights."""
    export_pocket_safetensors(path, model.flow_lm, mimi, ema)
    state = load_file(path)
    for prefix, module in (("flow_lm.", model.flow_lm), ("mimi.", mimi)):
        loaded = {
            k.removeprefix(prefix): state.pop(k)
            for k in list(state)
            if k.startswith(prefix)
        }
        clone = copy.deepcopy(module).cpu()
        clone.load_state_dict(loaded, strict=True)
        for k, value in module.state_dict().items():
            expected = ema.shadow.get(prefix + k, value).cpu()
            if not torch.isfinite(loaded[k]).all() or not torch.equal(
                loaded[k], expected
            ):
                raise ValueError(f"Invalid EMA tensor {prefix}{k}")
        del clone
    if state:
        raise ValueError(f"Unexpected export keys: {list(state)}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["control", "flowfield"], required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument(
        "--config",
        type=Path,
        default=Path("post-training/mini_v52_flowfield/pilot.json"),
    )
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Two synthetic CPU updates with the real checkpoints",
    )
    opts = p.parse_args()
    cfg = json.loads(opts.config.read_text())
    if cfg["arms"] != {"control": False, "flowfield": True}:
        p.error("Invalid arm definitions")
    train_flow = cfg["arms"][opts.arm]
    if opts.dry_run:
        cfg.update(validation_steps=[0, 2], export_steps=[2], dry_run=True)
    device = torch.device("cpu" if opts.dry_run else "cuda")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    run = opts.output_root / opts.arm
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(
        json.dumps(
            {
                **cfg,
                "arm": opts.arm,
                "torch": torch.__version__,
                "data_root": str(opts.data_root.resolve()),
            },
            indent=2,
        )
    )
    model, mimi = build(cfg, opts.arm, opts.student, opts.teacher)
    model.to(device).train()
    model.distill_teacher.to(device).eval()
    optimizer = optimizer_for(model)
    ema = EMA(model, cfg["ema_decay"])
    if opts.dry_run:
        plans = {"synthetic": (9000, synthetic_plan(42)["batches"])}
    else:
        sampler, plans = data(model.args, cfg, opts.data_root, device)
    steps = 2 if opts.dry_run else cfg["steps"]
    with (run / "progress.jsonl").open("x", buffering=1) as log:

        def record(**row):
            print(json.dumps(row, allow_nan=False), file=log)

        for step in range(steps + 1):
            if step in cfg["validation_steps"]:
                scores = validate(model, plans, device, cfg, train_flow)
                record(step=step, validation_raw=scores)
                print(
                    "validation",
                    step,
                    {
                        k: float(np.mean([s[k] for s in scores.values()]))
                        for k in (*KEYS, "loss")
                    },
                    flush=True,
                )
            if step in cfg["export_steps"]:
                path = run / f"ema_{step:05d}.safetensors"
                digest = export_checked(path, model, mimi, ema)
                record(step=step, export=path.name, sha256=digest)
                print("verified", path, digest, flush=True)
            if step == steps:
                break
            plan = (
                synthetic_plan(step)
                if opts.dry_run
                else sampler.prepare(cfg["batch_size"], cfg["frame_budget"])
            )
            metrics = train_step(
                model, optimizer, ema, plan, device, cfg, train_flow, step
            )
            record(step=step + 1, train=metrics)


if __name__ == "__main__":
    main()
