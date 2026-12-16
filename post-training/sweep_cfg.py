"""Stage 2B CFG sweep generator & offline scorer (`cfg in {1.5, 1.7, 1.9, 2.1}`) for Pokka.

Generates matched audio grids across validation prompts (up to 25 languages + EN/FR/RU/AR stress
probes) using a PyTorch Pokka checkpoint (Flagship 421M or Native Mini 12L, Partial or Full RoPE,
with or without `z_proj`) + `vocos-v2` (CUDA/MPS/CPU) with zero MLX or `pokka._native` dependency.

When `--score` is enabled, scores each CFG candidate offline using cached UTMOS22, WavLM speaker
similarity (`microsoft/wavlm-base-plus-sv`), Whisper Large-v3 CER (`openai/whisper-large-v3`),
and EOS reliability (`hit_cap_rate`, `empty_rate`), writing `best_cfg.json`:
    {"best_cfg": <float>, "scores": {"1.5": {...}, ...}}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import unicodedata
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import safetensors
import safetensors.torch
import soundfile as sf
import torch

from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.frontend import PokkaV5Frontend
from pokka.train_lib.samples import PROMPTS
from pokka.vocoder.models import build_vocoder_v2

DEFAULT_CFGS = (1.5, 1.7, 1.9, 2.1)

STRESS_PROBES: list[tuple[str, str, str | None, str]] = [
    (
        "en_hard_traps",
        "en",
        "en-US",
        "In Worcestershire, the ophthalmologist paid $1,482.50 for quinoa, hors d'oeuvres, and 37.5% interest by Q3.",
    ),
    (
        "en_heteronyms",
        "en",
        "en-US",
        "I read the book yesterday, and today I will read the lead article about lead pipes in the wind.",
    ),
    (
        "en_gb_variety",
        "en",
        "en-GB",
        "On the 19th of October, the temperature dropped to -5°C near the Thames.",
    ),
    (
        "fr_hard",
        "fr",
        None,
        "A-t-il vraiment payé 30 000 € à 10h15 chez Monsieur Dupont?",
    ),
    (
        "ru_stress",
        "ru",
        None,
        "На столе стоял замок, а на горе возвышался старинный замок.",
    ),
    (
        "ar_msa",
        "ar",
        "ar-MSA",
        "فَتَحْتُ النَّافِذَةَ فِي الصَّبَاحِ وَسَمِعْتُ صَوْتَ الْعَصَافِيرِ.",
    ),
]

# Whisper language code overrides where Pokka lang code differs from Whisper's ISO code.
_WHISPER_LANG_MAP: dict[str, str] = {
    "yue": "yue",
    "zh": "zh",
}


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_vocos_config_pt(path: str | Path) -> dict[str, Any]:
    """Read embedded Vocos v2 config JSON from safetensors metadata without `pokka.inference`."""
    with safetensors.safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    raw = meta.get("config_json") or meta.get("vocos_config")
    return json.loads(raw) if raw else {}


def load_sweep_models(
    checkpoint: str | Path,
    model_config: str | Path,
    vocos_path: str | Path,
    device: torch.device,
):
    """Load PyTorch FlowLM (respecting Full RoPE / `z_proj=None` / `speaker_proj_weight`), Mimi, and Vocos."""
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config
    from training.modules.utils import stamp_state_names

    cfg = load_config(Path(model_config))
    raw = safetensors.torch.load_file(str(checkpoint))
    fl = FlowLMModel.from_pydantic_config(
        cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True
    )
    fl.speaker_proj_weight = torch.nn.Parameter(
        torch.zeros((cfg.flow_lm.transformer.d_model, 32), dtype=torch.float32)
    )
    fl_state = {
        k[len("flow_lm.") :]: v for k, v in raw.items() if k.startswith("flow_lm.")
    }
    fl.load_state_dict(fl_state, strict=True)
    fl.eval().to(device)
    stamp_state_names(fl)

    mimi = build_mimi(cfg.mimi)
    mimi_state = {k[len("mimi.") :]: v for k, v in raw.items() if k.startswith("mimi.")}
    if mimi_state:
        mimi.load_state_dict(mimi_state, strict=True)
    mimi.eval().to(device)
    del raw

    vocos_cfg = load_vocos_config_pt(vocos_path)
    vocos = build_vocoder_v2(**vocos_cfg)
    vsd = safetensors.torch.load_file(str(vocos_path))
    vocos.load_state_dict({k.removeprefix("vocos."): v for k, v in vsd.items()}, strict=True)
    vocos.eval().to(device)
    del vsd

    return fl, mimi, vocos, cfg


@torch.no_grad()
def _generate_pt(
    fl,
    vocos,
    token_ids: list[int],
    voice_lat: torch.Tensor,
    *,
    cfg_coef: float,
    temp: float,
    eos_threshold: float,
    max_steps: int,
    seed: int,
    prefix_lm: bool,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    from pocket_tts.models.flow_lm import lsd_decode
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    gen = torch.Generator(device=device).manual_seed(seed)
    std = temp**0.5

    t_emb = fl.conditioner(torch.tensor(token_ids, dtype=torch.long, device=device)[None])[0]
    v_emb = torch.nn.functional.linear(voice_lat[None], fl.speaker_proj_weight)[0]
    prefix_c = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)[None]
    st_c = init_states(fl, 1, prefix_c.shape[1] + max_steps + 2)
    st_u = init_states(fl, 1, 1 + max_steps + 2) if cfg_coef != 1.0 else None

    if prefix_lm:
        _ = fl.transformer(prefix_c, st_c, is_prefix=True)
        increment_steps(fl, st_c, increment=prefix_c.shape[1])
        if st_u is not None:
            _ = fl.transformer(fl.bos_before_voice, st_u, is_prefix=True)
            increment_steps(fl, st_u, increment=1)

    def _step_backbone(inp_seq: torch.Tensor, state) -> torch.Tensor:
        h = fl.out_norm(fl.transformer(inp_seq, state))
        if fl.z_proj is not None:
            h = fl.z_proj(h)
        increment_steps(fl, state, increment=inp_seq.shape[1])
        return h[:, -1].float()

    latents = []
    x_in = fl.bos_emb.view(1, 1, -1)
    eos_trigger: int | None = None
    for s in range(max_steps):
        inp = fl.input_linear(x_in)
        inp_c = torch.cat([prefix_c, inp], dim=1) if (not prefix_lm and s == 0) else inp
        zc = _step_backbone(inp_c, st_c)

        if st_u is not None:
            inp_u = torch.cat([fl.bos_before_voice, inp], dim=1) if (not prefix_lm and s == 0) else inp
            zu = _step_backbone(inp_u, st_u)
            z = zu + cfg_coef * (zc - zu)
        else:
            z = zc
        eos_logit = float(fl.out_eos(z)[0, 0].item())
        if eos_trigger is None and s >= 6 and eos_logit > eos_threshold:
            eos_trigger = s
        elif eos_trigger is not None and s >= eos_trigger + 2:
            break
        noise = (
            torch.randn((1, fl.ldim), generator=gen, device=device, dtype=torch.float32) * std
        )
        nxt = lsd_decode(partial(fl.flow_net, z), noise, 1)
        x_in = nxt[:, None, :]
        latents.append(x_in)

    if not latents:
        return np.empty(0, dtype=np.float32), {"frames": 0, "seconds": 0.0, "hit_cap": False}
    seq = torch.cat(latents, dim=1)
    denorm = seq * fl.emb_std.view(1, 1, -1) + fl.emb_mean.view(1, 1, -1)
    wav = vocos(denorm.reshape(1, -1, 32))[0, 0].detach().cpu().numpy().astype(np.float32)
    frames = seq.shape[1]
    return wav, {"frames": frames, "seconds": len(wav) / 24000.0, "hit_cap": frames >= max_steps}


def _resample_24k_to_16k(wav: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly

    if len(wav) == 0:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(resample_poly(wav, 2, 3), dtype=np.float32)


def _normalize_for_cer(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).lower()
    # Strip combining diacritics (e.g. Arabic harakat) and punctuation for fair cross-script CER.
    s = "".join(
        ch
        for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) not in ("Mn", "Mc", "Me")
    )
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _char_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_for_cer(ref).replace(" ", "")
    h = _normalize_for_cer(hyp).replace(" ", "")
    if not r:
        return 0.0 if not h else 1.0
    # Standard Levenshtein distance (fast enough for single-sentence prompts).
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        curr = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return min(1.5, prev[-1] / len(r))


def _resolve_hf_snapshot(hf_home: Path, repo_id: str) -> Path | None:
    model_dir = hf_home / "hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not model_dir.is_dir():
        return None
    snaps = sorted([p for p in model_dir.iterdir() if p.is_dir()])
    return snaps[-1] if snaps else None


@torch.inference_mode()
def score_manifest_entries(
    entries: list[dict[str, Any]],
    ref_wav_24k: np.ndarray,
    *,
    device: torch.device,
    torch_home: str | Path | None = None,
    hf_home: str | Path | None = None,
    use_utmos: bool = True,
    use_wavlm: bool = True,
    use_whisper: bool = True,
) -> dict[str, bool]:
    """Attach offline UTMOS22, WavLM speaker cosine, and Whisper CER to manifest entries in-place."""
    wavs_16k: list[np.ndarray] = []
    for e in entries:
        w, sr = sf.read(e["wav"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=-1)
        if sr != 24000:
            from scipy.signal import resample_poly

            g = math.gcd(sr, 24000)
            w = resample_poly(w, 24000 // g, sr // g).astype(np.float32)
        wavs_16k.append(_resample_24k_to_16k(w))
    ref_16k = _resample_24k_to_16k(ref_wav_24k)

    scorers_used = {"utmos": False, "wavlm": False, "whisper": False}

    # 1. Offline UTMOS22 (TORCH_HOME/hub/tarepan_SpeechMOS_v1.2.0)
    if use_utmos:
        th = Path(torch_home or os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
        speechmos_dir = th / "hub" / "tarepan_SpeechMOS_v1.2.0"
        if speechmos_dir.is_dir():
            os.environ["TORCH_HOME"] = str(th)
            torch.hub.set_dir(str(th / "hub"))
            mos = torch.hub.load(
                str(speechmos_dir), "utmos22_strong", source="local", trust_repo=True
            )
            mos.eval().to(device)
            for e, w16 in zip(entries, wavs_16k):
                if len(w16) >= 1600:
                    x = torch.from_numpy(w16[: 16000 * 10][None].copy()).to(device)
                    e["utmos"] = round(float(mos(x, sr=16000).item()), 4)
            del mos
            if device.type == "cuda":
                torch.cuda.empty_cache()
            scorers_used["utmos"] = True
            print("SCORER_UTMOS_OK", flush=True)
        else:
            print(f"SCORER_UTMOS_SKIPPED (missing {speechmos_dir})", flush=True)

    hf_root = Path(
        hf_home
        or os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    )

    # 2. Offline WavLM Speaker Similarity (microsoft/wavlm-base-plus-sv)
    if use_wavlm:
        snap = _resolve_hf_snapshot(hf_root, "microsoft/wavlm-base-plus-sv")
        if snap is not None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

            feat = AutoFeatureExtractor.from_pretrained(str(snap), local_files_only=True)
            wavlm = AutoModelForAudioXVector.from_pretrained(
                str(snap), local_files_only=True
            ).eval().to(device)

            def _embed(w16: np.ndarray) -> torch.Tensor:
                inp = feat(w16, sampling_rate=16000, return_tensors="pt")
                emb = wavlm(**{k: v.to(device) for k, v in inp.items()}).embeddings[0]
                return torch.nn.functional.normalize(emb.float(), dim=-1)

            ref_emb = _embed(ref_16k)
            for e, w16 in zip(entries, wavs_16k):
                if len(w16) >= 8000:
                    e["spk_cos"] = round(float(torch.dot(ref_emb, _embed(w16)).item()), 4)
            del wavlm, feat
            if device.type == "cuda":
                torch.cuda.empty_cache()
            scorers_used["wavlm"] = True
            print("SCORER_WAVLM_OK", flush=True)
        else:
            print(f"SCORER_WAVLM_SKIPPED (missing snapshot under {hf_root})", flush=True)

    # 3. Offline Whisper Large-v3 CER (openai/whisper-large-v3)
    if use_whisper:
        snap = _resolve_hf_snapshot(hf_root, "openai/whisper-large-v3")
        if snap is not None:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            dtype = torch.float16 if device.type == "cuda" else torch.float32
            proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
            asr = AutoModelForSpeechSeq2Seq.from_pretrained(
                str(snap), torch_dtype=dtype, local_files_only=True
            ).eval().to(device)

            for e, w16 in zip(entries, wavs_16k):
                if len(w16) < 4000:
                    e["transcript"] = ""
                    e["cer"] = 1.0
                    continue
                inputs = proc(w16, sampling_rate=16000, return_tensors="pt")
                feats = inputs.input_features.to(device=device, dtype=dtype)
                w_lang = _WHISPER_LANG_MAP.get(e["language"], e["language"])
                gen_kwargs: dict[str, Any] = {"task": "transcribe", "max_new_tokens": 128}
                try:
                    gen_ids = asr.generate(feats, language=w_lang, **gen_kwargs)
                except Exception:
                    gen_ids = asr.generate(feats, **gen_kwargs)
                hyp = proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                e["transcript"] = hyp
                e["cer"] = round(float(_char_error_rate(e["text"], hyp)), 4)

            del asr, proc
            if device.type == "cuda":
                torch.cuda.empty_cache()
            scorers_used["whisper"] = True
            print("SCORER_WHISPER_OK", flush=True)
        else:
            print(f"SCORER_WHISPER_SKIPPED (missing snapshot under {hf_root})", flush=True)

    return scorers_used


def select_best_cfg(
    entries: list[dict[str, Any]],
    cfgs: list[float],
    *,
    fallback_cfg: float = 1.9,
) -> dict[str, Any]:
    """Aggregate per-CFG metrics and pick the highest-composite CFG deterministically."""
    scores: dict[str, dict[str, Any]] = {}
    best_cfg: float | None = None
    best_score = -float("inf")

    for cfg_val in cfgs:
        sub = [e for e in entries if abs(float(e["cfg"]) - float(cfg_val)) < 1e-6]
        n = len(sub)
        if n == 0:
            continue
        hit_cap_rate = float(np.mean([1.0 if e.get("hit_cap") else 0.0 for e in sub]))
        empty_rate = float(np.mean([1.0 if float(e.get("seconds", 0.0)) < 0.25 else 0.0 for e in sub]))
        utmos_vals = [float(e["utmos"]) for e in sub if "utmos" in e and np.isfinite(e["utmos"])]
        spk_vals = [float(e["spk_cos"]) for e in sub if "spk_cos" in e and np.isfinite(e["spk_cos"])]
        cer_vals = [float(e["cer"]) for e in sub if "cer" in e and np.isfinite(e["cer"])]

        mean_utmos = float(np.mean(utmos_vals)) if utmos_vals else None
        mean_spk = float(np.mean(spk_vals)) if spk_vals else None
        mean_cer = float(np.mean(cer_vals)) if cer_vals else None

        composite = -2.0 * hit_cap_rate - 3.0 * empty_rate
        if mean_utmos is not None:
            composite += mean_utmos
        if mean_spk is not None:
            composite += 2.0 * mean_spk
        if mean_cer is not None:
            composite -= 3.0 * mean_cer

        key = f"{float(cfg_val):g}"
        scores[key] = {
            "cfg": float(cfg_val),
            "n_clips": n,
            "composite": round(composite, 4),
            "mean_utmos": round(mean_utmos, 4) if mean_utmos is not None else None,
            "mean_spk_cos": round(mean_spk, 4) if mean_spk is not None else None,
            "mean_cer": round(mean_cer, 4) if mean_cer is not None else None,
            "hit_cap_rate": round(hit_cap_rate, 4),
            "empty_rate": round(empty_rate, 4),
            "mean_seconds": round(float(np.mean([float(e.get("seconds", 0.0)) for e in sub])), 3),
        }
        # Tie-break toward lower CFG (less over-sharpening / metallic artifacts).
        if composite > best_score + 1e-9 or (
            abs(composite - best_score) <= 1e-9
            and (best_cfg is None or float(cfg_val) < best_cfg)
        ):
            best_score = composite
            best_cfg = float(cfg_val)

    return {
        "best_cfg": float(best_cfg if best_cfg is not None else fallback_cfg),
        "scores": scores,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep CFG values on Pokka via PyTorch + Vocos")
    p.add_argument("--checkpoint", required=True, help="Stage 2B anneal model.safetensors")
    p.add_argument("--model-config", default="training/configs/model_421m.yaml")
    p.add_argument(
        "--vocos",
        default="outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors",
        help="Causal/Lookahead Vocos checkpoint path",
    )
    p.add_argument("--voice-wav", required=True, help="Reference 24kHz speaker WAV")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--best-cfg-out",
        default=None,
        help="Output JSON path for best_cfg selection (default: <out-dir>/best_cfg.json)",
    )
    p.add_argument("--cfgs", type=float, nargs="+", default=list(DEFAULT_CFGS))
    p.add_argument("--device", default="auto")
    p.add_argument("--langs", nargs="+", default=list(PROMPTS.keys()))
    p.add_argument("--temp", type=float, default=0.3)
    p.add_argument("--eos-threshold", type=float, default=-4.0)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=470)
    p.add_argument(
        "--score",
        action="store_true",
        help="Score generated WAVs offline (UTMOS22 + WavLM SpkCos + Whisper CER) and write best_cfg.json",
    )
    p.add_argument("--torch-home", default=None, help="TORCH_HOME containing hub/tarepan_SpeechMOS_v1.2.0")
    p.add_argument("--hf-home", default=None, help="HF_HOME containing offline Whisper & WavLM snapshots")
    p.add_argument("--skip-utmos", action="store_true")
    p.add_argument("--skip-wavlm", action="store_true")
    p.add_argument("--skip-whisper", action="store_true")
    return p


def main():
    p = build_arg_parser()
    args = p.parse_args()

    device = _pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fe = PokkaV5Frontend(
        tokenizer_path=V5_TOKENIZER_PATH,
        assets_dir=V5_ASSETS_DIR,
        pin_path=V5_FRONTEND_PIN_PATH,
    )

    fl, mimi, vocos, cfg = load_sweep_models(
        args.checkpoint, args.model_config, args.vocos, device
    )
    print(
        f"SWEEP_MODEL_READY model_config={args.model_config} d_model={cfg.flow_lm.transformer.d_model} "
        f"z_proj={fl.z_proj is not None} rotary_frac={cfg.flow_lm.transformer.rotary_dim_fraction} "
        f"prefix_lm={cfg.flow_lm.transformer.prefix_lm} device={device}",
        flush=True,
    )

    ref_wav, sr = sf.read(args.voice_wav, dtype="float32")
    if ref_wav.ndim > 1:
        ref_wav = ref_wav.mean(axis=-1)
    if sr != 24000:
        raise ValueError(f"Expected 24000 Hz reference audio, got {sr} Hz")
    ref_wav = ref_wav[: round(5.0 * 24000)]
    with torch.no_grad():
        voice_lat = mimi.encode_to_latent(
            torch.from_numpy(ref_wav)[None, None].to(device)
        )[0]
        if voice_lat.shape[-1] != 32 and voice_lat.shape[0] == 32:
            voice_lat = voice_lat.transpose(0, 1)
        assert voice_lat.ndim == 2 and voice_lat.shape[-1] == 32, (
            f"Expected [T, 32] voice latent, got {tuple(voice_lat.shape)}"
        )

    active_langs = set(args.langs)
    items: list[tuple[str, str, str | None, str]] = [
        (f"lang_{lang}", lang, None, PROMPTS[lang]) for lang in args.langs if lang in PROMPTS
    ] + [probe for probe in STRESS_PROBES if probe[1] in active_langs]

    manifest: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "model_config": str(args.model_config),
        "vocos": str(args.vocos),
        "device": str(device),
        "eos_threshold": float(args.eos_threshold),
        "cfgs": [float(c) for c in args.cfgs],
        "entries": [],
    }
    prefix_lm = bool(cfg.flow_lm.transformer.prefix_lm)

    for cfg_val in args.cfgs:
        cfg_dir = out_dir / f"cfg_{cfg_val:.2f}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for item_id, lang, variety, text in items:
            tok_ids = fe.encode(lang, text, variety=variety)
            t0 = time.perf_counter()
            wav, info = _generate_pt(
                fl,
                vocos,
                tok_ids,
                voice_lat,
                cfg_coef=cfg_val,
                temp=args.temp,
                eos_threshold=args.eos_threshold,
                max_steps=args.max_steps,
                seed=args.seed,
                prefix_lm=prefix_lm,
                device=device,
            )
            dt = time.perf_counter() - t0
            wav_path = cfg_dir / f"{item_id}.wav"
            sf.write(str(wav_path), wav, 24000)
            entry = {
                "cfg": float(cfg_val),
                "id": item_id,
                "language": lang,
                "variety": variety,
                "text": text,
                "wav": str(wav_path),
                "seconds": round(info["seconds"], 3),
                "frames": int(info["frames"]),
                "hit_cap": bool(info["hit_cap"]),
                "elapsed_s": round(dt, 3),
            }
            manifest["entries"].append(entry)
            print(
                f"cfg={cfg_val:.2f} {item_id:16s} {info['seconds']:.2f}s "
                f"({info['frames']}f, cap={info['hit_cap']}) in {dt*1000:.0f}ms",
                flush=True,
            )

    # Free synthesis models before loading offline scorers onto GPU.
    del fl, mimi, vocos
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scorers_used = {"utmos": False, "wavlm": False, "whisper": False}
    if args.score:
        scorers_used = score_manifest_entries(
            manifest["entries"],
            ref_wav,
            device=device,
            torch_home=args.torch_home,
            hf_home=args.hf_home,
            use_utmos=not args.skip_utmos,
            use_wavlm=not args.skip_wavlm,
            use_whisper=not args.skip_whisper,
        )

    manifest["scorers_used"] = scorers_used
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )

    best_payload = select_best_cfg(manifest["entries"], manifest["cfgs"])
    best_payload["checkpoint"] = str(args.checkpoint)
    best_payload["model_config"] = str(args.model_config)
    best_payload["eos_threshold"] = float(args.eos_threshold)
    best_payload["scorers_used"] = scorers_used
    best_out = Path(args.best_cfg_out) if args.best_cfg_out else (out_dir / "best_cfg.json")
    best_out.parent.mkdir(parents=True, exist_ok=True)
    best_out.write_text(json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n")
    print(f"SWEEP_BEST_CFG {json.dumps(best_payload)}", flush=True)
    print(f"SWEEP_DONE -> {out_dir / 'manifest.json'} & {best_out}", flush=True)


if __name__ == "__main__":
    main()
