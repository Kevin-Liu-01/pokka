"""Comprehensive local M4 Pro MLX shootout for Pokka v5 Vocos v2 vs Vocos v1.

Evaluates:
1. GT round-trip UTMOS22 on Kokoro's 3 studio English clips, the 40-clip studio val panel
   (16 HiFiTTS-2 EN + 24 studio multilingual), and the 48-clip multilingual val panel.
2. Real TTS predicted-latent UTMOS22 + real end-to-end TTFA & xRT speed on both
   Flagship 421M B=1 MLX Q4 and Pokka-Mini 12L B=1 MLX Q4 (EN + CS prompts).
3. Offline vs primed-streaming parity (max_abs_err) & Q8 vs FP32 fidelity.
4. Saves A/B listening clips and full JSON report.
"""

from __future__ import annotations

import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from pokka.mlx_mini import load_mini_mlx_package
from pokka.mlx_vocos import load_vocos_from_torch_safetensors
from pokka.frontend import PokkaV5Frontend

EN_PROMPTS = {
    "en_01": "In 2026, lightweight speech models can finally run on a regular laptop at real-time speed, while still sounding natural enough for everyday reading and conversation.",
    "en_02": "Wait. Are you seriously telling me you finished the whole hike before sunrise? That's honestly impressive. I barely managed to get out of bed before eight.",
    "en_03": "In Worcestershire, the ophthalmologist paid $1,482.50 for quinoa hors d'oeuvres and 37.5% interest by Q3.",
    "en_04": "The morning sunlight filled the room as I opened the window. A gentle breeze moved quietly through the garden, carrying the smell of pine and damp earth.",
}

CS_PROMPTS = {
    "cs_01": "Dobrý den, dnes ráno jsem otevřel okno a poslouchal zpěv ptáků. Pak jsem si uvařil horkou kávu a vydal se na krátkou procházku do klidné zahrady.",
    "cs_02": "Praha je hlavní a zároveň největší město České republiky. Protéká jí řeka Vltava a každoročně ji navštíví miliony lidí z celého světa.",
}


def _load_utmos22(device: str):
    if "torchaudio" not in sys.modules:
        ta = types.ModuleType("torchaudio")
        ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", loader=None)
        taf = types.ModuleType("torchaudio.functional")
        taf.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", loader=None)
        taf.resample = lambda w, orig_freq, new_freq: w
        ta.functional = taf
        sys.modules["torchaudio"] = ta
        sys.modules["torchaudio.functional"] = taf
    return (
        torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        .to(device)
        .eval()
    )


def score_utmos(pred, device: str, wav_24k: np.ndarray) -> float:
    w16 = resample_poly(np.asarray(wav_24k, dtype=np.float32), 2, 3).astype(np.float32)
    with torch.no_grad():
        return float(pred(torch.from_numpy(w16[None]).to(device), 16000).item())


def load_panel(npz_path: Path, mimi_model) -> list[tuple[str, np.ndarray, mx.array]]:
    d = np.load(npz_path, allow_pickle=True)
    items = []
    if "wavs" in d.files:
        wavs = d["wavs"]
        lengths = d["lengths"] if "lengths" in d.files else [wavs.shape[1]] * wavs.shape[0]
        langs = d["langs"] if "langs" in d.files else ["unk"] * wavs.shape[0]
        for i in range(wavs.shape[0]):
            w = wavs[i, : int(lengths[i])].astype(np.float32)
            lat = mimi_model.encode_voice(w, max_seconds=None)
            items.append((str(langs[i]), w, lat))
    else:
        n = int(d["n_clips"]) if "n_clips" in d.files else sum(1 for k in d.files if k.startswith("wav_"))
        for i in range(n):
            w = d[f"wav_{i}"].astype(np.float32)
            lang = str(d[f"lang_{i}"]) if f"lang_{i}" in d.files else "unk"
            lat = mimi_model.encode_voice(w, max_seconds=None)
            items.append((lang, w, lat))
    return items


def check_streaming_parity(ckpt_path: Path) -> float:
    v_fp32 = load_vocos_from_torch_safetensors(ckpt_path, q8=False, fp16=False)
    rng = np.random.default_rng(42)
    z = mx.array(rng.standard_normal((1, 45, 32)).astype(np.float32))
    off = np.asarray(v_fp32.decode_offline(z).reshape(-1), dtype=np.float32)
    v_fp32.reset_state(1)
    la = int(getattr(v_fp32, "lookahead_frames", 0))
    prime = la + 1
    chunks = []
    chunks.append(np.asarray(v_fp32.decode_step(z[:, :prime, :]).reshape(-1), dtype=np.float32))
    pos = prime
    while pos < 45:
        nxt = min(45, pos + 4)
        chunks.append(np.asarray(v_fp32.decode_step(z[:, pos:nxt, :]).reshape(-1), dtype=np.float32))
        pos = nxt
    tail = np.asarray(v_fp32.flush().reshape(-1), dtype=np.float32)
    if tail.size:
        chunks.append(tail)
    stream = np.concatenate(chunks)
    assert len(stream) == len(off), f"len mismatch {len(stream)} vs {len(off)}"
    return float(np.max(np.abs(off - stream)))


def main():
    out_dir = Path("outputs/pokka-v5-vocoder-v2")
    ab_dir = out_dir / "ab_clips"
    ab_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.perf_counter()
    print(f"Loading UTMOS22 ({device}), Flagship 421M Q4, Mini 12L Q4 ...", flush=True)
    pred = _load_utmos22(device)
    fe = PokkaV5Frontend()
    m_flag = load_mini_mlx_package("outputs/pokka-v5-421m-b1-mlx-q4")
    m_mini = load_mini_mlx_package("outputs/pokka-mini-v5-12l-mlx-q4")

    candidates = [
        ("v1_q8", Path("outputs/pokka-v5-vocoder/vocos-v5-best.safetensors"), True),
        ("v2_s1_80k_q8", out_dir / "vocos-v2-stage1-80k.safetensors", True),
        ("v2_s2_2k_q8", out_dir / "vocos-v2-stage2-2k.safetensors", True),
        ("v2_s2_5k_q8", out_dir / "vocos-v2-stage2-5k.safetensors", True),
        ("v2_s2_10k_q8", out_dir / "vocos-v2-stage2-10k.safetensors", True),
        ("v2_s2_20k_q8", out_dir / "vocos-v2-stage2-20k.safetensors", True),
        ("v2_s2_20k_fp32", out_dir / "vocos-v2-stage2-20k.safetensors", False),
    ]
    vocoders = {}
    for name, path, is_q8 in candidates:
        vocoders[name] = load_vocos_from_torch_safetensors(path, q8=is_q8, fp16=False)
    print(f"Loaded {len(vocoders)} vocoder variants in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Kokoro 3 studio clips round-trip
    print("\n=== 1. Kokoro Studio GT Round-Trip (3 clips) ===", flush=True)
    kokoro_clips = []
    for fname in ["kokoro_05_studio_human.wav", "kokoro_01_conv_female.wav", "kokoro_02_story_male.wav"]:
        w, sr = sf.read(f"outputs/v3-vs-kokoro/{fname}", dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=-1)
        if sr != 24000:
            g = int(np.gcd(sr, 24000))
            w = resample_poly(w, 24000 // g, sr // g).astype(np.float32)
        lat = m_mini.encode_voice(w, max_seconds=None)
        kokoro_clips.append((fname, w, lat))

    kokoro_res: dict[str, dict] = {}
    gt_kok = [score_utmos(pred, device, w) for _, w, _ in kokoro_clips]
    kokoro_res["GT"] = {"mean": round(float(np.mean(gt_kok)), 3), "per_clip": [round(x, 3) for x in gt_kok]}
    print(f"  {'GT':16s}: mean={kokoro_res['GT']['mean']:.3f} {kokoro_res['GT']['per_clip']}", flush=True)
    for name, voc in vocoders.items():
        sc = []
        for fname, _, lat in kokoro_clips:
            wav = np.asarray(voc.decode_offline(lat[None]).reshape(-1), dtype=np.float32)
            sc.append(score_utmos(pred, device, wav))
        kokoro_res[name] = {"mean": round(float(np.mean(sc)), 3), "per_clip": [round(x, 3) for x in sc]}
        print(f"  {name:16s}: mean={kokoro_res[name]['mean']:.3f} {kokoro_res[name]['per_clip']}", flush=True)

    # 2. Studio 40-clip & Multilingual 48-clip panels
    print("\n=== 2. Studio (40-clip) & Multilingual (48-clip) Val Panels ===", flush=True)
    studio_items = load_panel(out_dir / "studio_val_panel.npz", m_mini)
    multi_items = load_panel(Path("outputs/pokka-v5-vocoder/val_panel.npz"), m_mini)
    panel_res: dict[str, dict] = {}

    for pname, items in [("studio40", studio_items), ("multi48", multi_items)]:
        gt_all = [score_utmos(pred, device, w) for _, w, _ in items]
        en_idx = [i for i, (l, _, _) in enumerate(items) if l == "en"]
        panel_res[pname] = {
            "GT": {
                "all": round(float(np.mean(gt_all)), 3),
                "en": round(float(np.mean([gt_all[i] for i in en_idx])), 3) if en_idx else None,
            }
        }
        print(f"  [{pname}] {'GT':16s}: all={panel_res[pname]['GT']['all']:.3f} en={panel_res[pname]['GT']['en']}", flush=True)
        for name, voc in vocoders.items():
            if name == "v2_s2_20k_fp32":
                continue
            sc = []
            for _, _, lat in items:
                wav = np.asarray(voc.decode_offline(lat[None]).reshape(-1), dtype=np.float32)
                sc.append(score_utmos(pred, device, wav))
            en_m = round(float(np.mean([sc[i] for i in en_idx])), 3) if en_idx else None
            panel_res[pname][name] = {"all": round(float(np.mean(sc)), 3), "en": en_m}
            print(f"  [{pname}] {name:16s}: all={panel_res[pname][name]['all']:.3f} en={en_m}", flush=True)

    # 3. Real TTS Predicted-Latent Benchmark (Flagship 421M B=1 & Mini 12L B=1)
    print("\n=== 3. Real TTS Predicted Latents (Flagship 421M & Mini 12L, EN + CS) ===", flush=True)
    v_en = mx.array(np.load("outputs/voice-presets-25/clips/en_kyutai3973_cc0.npz")["voice_init"].astype(np.float32))
    v_cs = mx.array(np.load("outputs/voice-presets-25/clips/cs_honza_cc0.npz")["voice_init"].astype(np.float32))

    tts_eval_names = ["v1_q8", "v2_s1_80k_q8", "v2_s2_2k_q8", "v2_s2_5k_q8", "v2_s2_10k_q8", "v2_s2_20k_q8"]
    tts_res: dict[str, dict] = {}
    saved_wavs: dict[str, np.ndarray] = {}

    for mlabel, model in [("flagship421m", m_flag), ("mini12l", m_mini)]:
        tts_res[mlabel] = {}
        for vname in tts_eval_names:
            model.attach_vocos(vocoders[vname])
            en_scores, cs_scores, ttfas, xrts = [], [], [], []
            for pid, text in EN_PROMPTS.items():
                t_g = time.perf_counter()
                wav, info = model.generate_text(
                    text, "en", v_en, frontend=fe, variety="en-US", seed=470, temp=0.25, mimi_chunk_frames=4
                )
                wall_s = time.perf_counter() - t_g
                en_scores.append(score_utmos(pred, device, wav))
                ttfas.append(float(info.get("ttfa_ms", 0.0)))
                xrts.append((len(wav) / 24000.0) / max(1e-6, wall_s))
                if pid in ("en_01", "en_04"):
                    saved_wavs[f"{mlabel}_{pid}_{vname}"] = wav
            for pid, text in CS_PROMPTS.items():
                wav, info = model.generate_text(
                    text, "cs", v_cs, frontend=fe, seed=470, temp=0.30, mimi_chunk_frames=4
                )
                cs_scores.append(score_utmos(pred, device, wav))
                if pid == "cs_01":
                    saved_wavs[f"{mlabel}_{pid}_{vname}"] = wav
            tts_res[mlabel][vname] = {
                "en_mean": round(float(np.mean(en_scores)), 3),
                "en_per_prompt": [round(x, 3) for x in en_scores],
                "cs_mean": round(float(np.mean(cs_scores)), 3),
                "ttfa_ms_med": round(float(np.median(ttfas)), 1),
                "xrt_med": round(float(np.median(xrts)), 1),
            }
            r = tts_res[mlabel][vname]
            print(
                f"  [{mlabel:12s}] {vname:14s} | EN={r['en_mean']:.3f} {r['en_per_prompt']} | "
                f"CS={r['cs_mean']:.3f} | TTFA={r['ttfa_ms_med']:.1f}ms | {r['xrt_med']:.1f}x RT",
                flush=True,
            )

    # Pick overall winner among v2 Q8 candidates by composite score (50% TTS EN avg across 421M+Mini + 30% studio40 EN + 20% multi48 all)
    v2_names = ["v2_s1_80k_q8", "v2_s2_2k_q8", "v2_s2_5k_q8", "v2_s2_10k_q8", "v2_s2_20k_q8"]
    def composite(vn: str) -> float:
        tts_en = 0.5 * (tts_res["flagship421m"][vn]["en_mean"] + tts_res["mini12l"][vn]["en_mean"])
        st_en = panel_res["studio40"][vn]["en"]
        ml_all = panel_res["multi48"][vn]["all"]
        return 0.50 * tts_en + 0.30 * st_en + 0.20 * ml_all

    winner = max(v2_names, key=composite)
    winner_path = dict((n, p) for n, p, _ in candidates)[winner]
    parity_err = check_streaming_parity(winner_path)
    print(f"\n=== WINNER: {winner} (composite={composite(winner):.4f}, offline==streaming FP32 max_abs_err={parity_err:.2e}) ===", flush=True)

    # Save A/B listening clips (v1 vs winner)
    for mlabel in ("flagship421m", "mini12l"):
        for pid in ("en_01", "en_04", "cs_01"):
            sf.write(str(ab_dir / f"{mlabel}_{pid}_v1.wav"), saved_wavs[f"{mlabel}_{pid}_v1_q8"], 24000)
            sf.write(str(ab_dir / f"{mlabel}_{pid}_{winner}.wav"), saved_wavs[f"{mlabel}_{pid}_{winner}"], 24000)
    # Also Kokoro studio human clip A/B
    _, w0, lat0 = kokoro_clips[0]
    sf.write(str(ab_dir / "kokoro05_gt.wav"), w0, 24000)
    sf.write(str(ab_dir / "kokoro05_v1.wav"), np.asarray(vocoders["v1_q8"].decode_offline(lat0[None]).reshape(-1), dtype=np.float32), 24000)
    sf.write(str(ab_dir / f"kokoro05_{winner}.wav"), np.asarray(vocoders[winner].decode_offline(lat0[None]).reshape(-1), dtype=np.float32), 24000)

    summary = {
        "winner": winner,
        "winner_ckpt": str(winner_path),
        "parity_fp32_max_abs_err": parity_err,
        "composite_scores": {vn: round(composite(vn), 4) for vn in ["v1_q8"] + v2_names},
        "kokoro_studio_roundtrip": kokoro_res,
        "val_panels": panel_res,
        "tts_predicted_latents": tts_res,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "shootout_results.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_dir / 'shootout_results.json'} and A/B clips in {ab_dir} in {summary['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
