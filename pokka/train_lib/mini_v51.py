"""Opt-in paired Mini continuation. Run one process per experiment."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from training.checkpointing import EMA, export_pocket_safetensors
from training.train_utils import lr_at

from pokka.constants import LANGUAGES
from pokka.data.cache import Cache, Sampler, to_device
from pokka.train_lib.distill_mini import (
    MINI_V5_LANGUAGES,
    apply_mini_v5_language_filter,
    build_v5_mini_distill_models,
    mini_validation_plans,
    prune_zero_weight_groups,
)
from pokka.train_lib.pretrain import _CACHE_DROP_FIELDS, load_args


def build(cfg, arm, student, teacher):
    for name, path in (("student", student), ("teacher", teacher)):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != cfg[name + "_sha256"]:
                raise ValueError(f"Unexpected {name} checkpoint: {path}")

    args = load_args("training/configs/anneal.yaml")
    args.model_config = "training/configs/model_mini_12l.yaml"
    args.flow_batch_multiplier = 1
    args.flow.kwargs = {"distill_prob": 1.0}
    args.optim.type = "adamw"
    args.optim.lr = cfg["lr"]
    args.optim.warmup_steps = cfg["warmup_steps"]
    args.max_steps = cfg["steps"]
    args.batch_size = cfg["batch_size"]
    args.seed = cfg["seed"]
    model, mimi, _ = build_v5_mini_distill_models(
        args.model_config,
        "training/configs/model_421m.yaml",
        teacher,
        args,
        init_student_weights=student,
        cfg_coef=cfg["cfg"],
        eos_distill_weight=cfg["eos_weight"],
    )
    model.flow_lm.flow_net.requires_grad_(cfg["arms"][arm])
    return model, mimi


def losses(model, batch):
    latents, mask, text, voice, counts = batch
    fl = model.flow_lm
    clean = (latents - fl.emb_mean) / fl.emb_std
    inputs = clean
    if model.training:
        sigma = torch.rand_like(clean[:, :1, :1]) * model.args.input_latent_noise_std
        inputs = clean + sigma * torch.randn_like(clean)
    z = model.backbone_z(fl, inputs, text, voice, counts, cfg_dropout=False)
    target = model.teacher_z(clean, text, voice, counts)

    # Include the first stop position only in teacher supervision.
    shifted = torch.cat((mask[:, :1], mask[:, :-1]), dim=1)
    student_z, teacher_z = z[shifted].float(), target[shifted].float()
    z_mse = (student_z - teacher_z).square().mean()
    eos = (fl.out_eos(student_z) - fl.out_eos(teacher_z)).square().mean()

    real = clean[mask].float()
    lsd, _, _ = model.flow.loss(
        partial(fl.flow_net, z[mask].float()), torch.randn_like(real), real
    )
    return torch.stack((z_mse, eos, lsd.mean()))


def objective(terms, model, cfg):
    return terms[0] + model.eos_distill_weight * terms[1] + cfg["lsd_weight"] * terms[2]


def aggregate(model, batches, device, cfg, *, backward):
    # Each loss has a different denominator. Keep gradients invariant to packing.
    frames = [int(b[1].sum()) for b in batches]
    stops = [n + len(b[2]) for n, b in zip(frames, batches)]
    total_frames, total_stops = sum(frames), sum(stops)
    total = torch.zeros(3, device=device)
    for batch, n, m in zip(batches, frames, stops):
        terms = losses(model, to_device(batch, device))
        weighted = terms * terms.new_tensor(
            [m / total_stops, m / total_stops, n / total_frames]
        )
        if backward:
            objective(weighted, model, cfg).backward()
        total += weighted.detach()
    return dict(
        zip(
            ("z", "eos", "lsd", "loss"),
            [*total.tolist(), objective(total, model, cfg).item()],
        )
    )


@torch.no_grad()
def validate(model, plans, device, cfg):
    model.eval()
    scores = {}
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for lang, (seed, rows) in plans.items():
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                scores[lang] = aggregate(
                    model, [r[0] for r in rows], device, cfg, backward=False
                )
    finally:
        model.train()
    return scores


def optimizer_for(model):
    groups = {"backbone": [], "flow": []}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups[
                "flow" if name.startswith("flow_lm.flow_net.") else "backbone"
            ].append(p)
    opt = model.args.optim
    return torch.optim.AdamW(
        [{"params": params, "name": name} for name, params in groups.items() if params],
        lr=opt.lr,
        betas=tuple(opt.betas),
        weight_decay=opt.weight_decay,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("control", "trainable"))
    parser.add_argument(
        "--config", type=Path, default=Path("post-training/mini_v51/pilot.json")
    )
    parser.add_argument("--student", default="outputs/v5-mini-12l/model.safetensors")
    parser.add_argument("--teacher", default="outputs/v5-anneal/model.safetensors")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    cfg = json.loads(opts.config.read_text())
    if cfg["arms"] != {"control": False, "trainable": True}:
        parser.error("Expected frozen control and trainable pilot")
    if opts.smoke:
        cfg.update(
            steps=2,
            interval=2,
            batch_size=2,
            frame_budget=2048,
            validation_batches=1,
            warmup_steps=1,
            smoke=True,
        )
    device = torch.device(opts.device)
    cuda = device.type == "cuda"
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model, mimi = build(cfg, opts.arm, opts.student, opts.teacher)
    model.to(device).train()
    model.distill_teacher.to(device).eval()
    args = model.args
    optimizer = optimizer_for(model)
    ema = EMA(model, cfg["ema_decay"])
    run = opts.output_root / opts.arm
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(
        json.dumps(
            {
                **cfg,
                "arm": opts.arm,
                "data_root": str(opts.data_root.resolve()),
                "torch": torch.__version__,
            },
            indent=2,
        )
    )
    cache = Cache(
        opts.data_root,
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
    if opts.smoke:
        valid = Sampler(
            cache, 9000, split=1, language=LANGUAGES.index("en"), stitch_prob=0.0
        )
        rows = valid.prepare(2, cfg["frame_budget"], pin=cuda)["batches"]
        plans = {"en": (9000, [(b, None, None) for b in rows])}
    else:
        all_plans = mini_validation_plans(
            cache, cfg["validation_batches"], 0, 1, pin=cuda
        )
        plans = {lang: all_plans[lang] for lang in MINI_V5_LANGUAGES}
    for lang in plans:
        if not plans[lang][1]:
            raise ValueError(f"Missing validation split for {lang}")

    with (run / "progress.jsonl").open("x", buffering=1) as log:
        for step in range(args.max_steps + 1):
            if step % cfg["interval"] == 0 or step == args.max_steps:
                scores = validate(model, plans, device, cfg)
                print(json.dumps({"step": step, "validation_raw": scores}), file=log)
                if step:
                    export_pocket_safetensors(
                        run / f"ema_{step:05d}.safetensors", model.flow_lm, mimi, ema
                    )
            if step == args.max_steps and opts.smoke:
                state = load_file(run / f"ema_{step:05d}.safetensors")
                for prefix, module in (("flow_lm.", model.flow_lm), ("mimi.", mimi)):
                    module.load_state_dict(
                        {
                            k.removeprefix(prefix): v
                            for k, v in state.items()
                            if k.startswith(prefix)
                        },
                        strict=True,
                    )
                scores = validate(model, plans, device, cfg)
                print(
                    json.dumps({"step": step, "reloaded_ema": scores}, allow_nan=False),
                    file=log,
                )
                print(opts.arm, "EMA reload", scores, flush=True)
            if step == args.max_steps:
                break
            plan = sampler.prepare(args.batch_size, cfg["frame_budget"], pin=cuda)
            optimizer.zero_grad(set_to_none=True)
            metrics = aggregate(model, plan["batches"], device, cfg, backward=True)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, args)
                norm = torch.nn.utils.clip_grad_norm_(
                    group["params"], args.optim.max_norm, error_if_nonfinite=True
                )
                metrics[group["name"] + "_norm"] = norm.item()
            if opts.smoke and any(
                v <= 0 for k, v in metrics.items() if k.endswith("_norm")
            ):
                raise RuntimeError(f"Missing gradient: {metrics}")
            metrics["sample_hash"] = hashlib.sha256(
                plan["ids"].tobytes() + plan["refs"].tobytes()
            ).hexdigest()
            optimizer.step()
            ema.update(model)
            print(json.dumps({"step": step + 1, "train": metrics}), file=log)


if __name__ == "__main__":
    main()
