"""Assemble the canonical Pokka v5 Final Studio Voice Cast (29 presets across all 25 languages
+ en-US M/F, en-GB M/F, en-AU M).

Outputs into outputs/pokka-v5-voices/:
  - presets/<id>.safetensors  : (62, 32) float32 `voice_latents` with embedded metadata (~8.4 KB each)
  - presets/<id>.json         : sidecar metadata
  - previews/<id>_*.wav       : studio ref + Flagship 421M + Mini 12L (Vocos v2 Q8) listening previews
  - voices.json               : full cast registry & language/variety default map
  - ATTRIBUTION.md            : release-ready CC0 / CC-BY-4.0 / Apache-2.0 attribution table
  - index.html                : Final Cast review page served on https://pokka.test/pokka-v5-voices/
"""

from __future__ import annotations

import html
import json
import shutil
import time
from pathlib import Path

import numpy as np

from pokka.train_lib.optimize_voice import save_voice_preset

OUT_DIR = Path("outputs/pokka-v5-voices")
PRESETS_DIR = OUT_DIR / "presets"
PREVIEWS_DIR = OUT_DIR / "previews"

SHARED_15 = {
    "en", "es", "fr", "de", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi", "cs", "uk", "fa",
}

# Canonical Final Studio Cast (Ben's exact starred picks across Rounds 2–4):
# (preset_id, display_name, lang, variety, gender, round_dir, source_id, is_lang_default)
FINAL_CAST = [
    # English varieties (11 studio voices: Ben's starred EN-US, EN-GB, EN-AU, & CC0 picks)
    ("en-us-f", "English (US) — Female (Kyutai 3973)", "en", "en-US", "F", "outputs/voice-presets-studio", "vd_3973", True),
    ("en-us-f2", "English (US) — Female 2 (VCTK p339)", "en", "en-US", "F", "outputs/voice-presets-studio", "vctk_p339", False),
    ("en-us-m", "English (US) — Male (LibriSpeech 5105)", "en", "en-US", "M", "outputs/voice-presets-round3", "librienh_5105", False),
    ("en-us-m2", "English (US/CA) — Male 2 (VCTK p363)", "en", "en-US", "M", "outputs/voice-presets-round3", "vctk_p363", False),
    ("en-gb-m", "English (UK) — Male (VCTK p226)", "en", "en-GB", "M", "outputs/voice-presets-studio", "vctk_p226", False),
    ("en-gb-f", "English (UK) — Female (VCTK p229)", "en", "en-GB", "F", "outputs/voice-presets-studio", "vctk_p229", False),
    ("en-gb-m2", "English (UK) — Male 2 (Stuart Bell)", "en", "en-GB", "M", "outputs/voice-presets-studio", "vz_stuart_bell", False),
    ("en-gb-m3", "English (UK) — Male 3 (Hi-Fi TTS 9017)", "en", "en-GB", "M", "outputs/voice-presets-studio", "hifitts_9017", False),
    ("en-au-m", "English (AU) — Male (VCTK p374)", "en", "en-AU", "M", "outputs/voice-presets-studio", "vctk_p374", False),
    ("en-intl-f", "English (Intl) — Female (Kyutai 4b70)", "en", "en-US", "F", "outputs/voice-presets-studio", "vd_4b70", False),
    ("en-intl-m", "English (Intl) — Male (Kyutai Jeffrey)", "en", "en-US", "M", "outputs/voice-presets-studio", "vd_Jeffrey", False),

    # Shared-15 non-English languages (19 voices across 14 languages — Flagship 421M + Mini 12L)
    ("fr", "French — Female (SIWIS)", "fr", None, "F", "outputs/voice-presets-studio", "fr_siwis", True),
    ("de", "German — Male (Thorsten)", "de", None, "M", "outputs/voice-presets-studio", "de_thorsten", True),
    ("es", "Spanish — Female (FLEURS-R 1540)", "es", None, "F", "outputs/voice-presets-round3", "es_fleursr_f2_1540", True),
    ("es-m", "Spanish — Male (FLEURS-R 1551)", "es", None, "M", "outputs/voice-presets-round3", "es_fleursr_m2_1551", False),
    ("it", "Italian — Female (FLEURS-R 1587)", "it", None, "F", "outputs/voice-presets-round3", "it_fleursr_f1_1587", True),
    ("pt", "Portuguese — Male (FLEURS-R 1516)", "pt", None, "M", "outputs/voice-presets-round3", "pt_fleursr_m2_1516", True),
    ("ru", "Russian — Male (FLEURS-R 1564)", "ru", None, "M", "outputs/voice-presets-round3", "ru_fleursr_m2_1564", True),
    ("ru-f", "Russian — Female (FLEURS-R 1597)", "ru", None, "F", "outputs/voice-presets-round3", "ru_fleursr_f2_1597", False),
    ("ar", "Arabic — Female (FLEURS-R 1555)", "ar", "ar-MSA", "F", "outputs/voice-presets-round3", "ar_fleursr_f1_1555", True),
    ("zh", "Mandarin — Female (AISHELL-3)", "zh", None, "F", "outputs/voice-presets-studio", "zh_aishell3_SSB0288", True),
    ("ja", "Japanese — Male (FLEURS-R 1615)", "ja", None, "M", "outputs/voice-presets-round3", "ja_fleursr_m1_1615", True),
    ("ja-f", "Japanese — Female (Lux 96kHz Studio)", "ja", None, "F", "outputs/voice-presets-round3", "ja_lux_studio", False),
    ("ko", "Korean — Male (FLEURS-R 1574)", "ko", None, "M", "outputs/voice-presets-round3", "ko_fleursr_m2_1574", True),
    ("ko-f", "Korean — Female (FLEURS-R 1572)", "ko", None, "F", "outputs/voice-presets-round3", "ko_fleursr_f1_1572", False),
    ("hi", "Hindi — Female (SYSPIN)", "hi", None, "F", "outputs/voice-presets-studio", "hi_f_syspin-hindi-female_vk218731", True),
    ("hi-m", "Hindi — Male (SYSPIN)", "hi", None, "M", "outputs/voice-presets-studio", "hi_syspin-hindi-male_vk218732", False),
    ("cs", "Czech — Female (Audiobooks)", "cs", None, "F", "outputs/voice-presets-round3", "cs_audiobooks_f", True),
    ("uk", "Ukrainian — Female (OpenTTS)", "uk", None, "F", "outputs/voice-presets-studio", "uk_opentts_tetiana", True),
    ("fa", "Persian — Female (Mana-TTS)", "fa", None, "F", "outputs/voice-presets-studio", "fa_manatts_cc0", True),

    # Flagship-only 10 languages (Flagship 421M)
    ("tr", "Turkish — Male (FLEURS-R 1571)", "tr", None, "M", "outputs/voice-presets-round4", "tr_fleursr_m1_1571", True),
    ("id", "Indonesian — Male (FLEURS-R 1792)", "id", None, "M", "outputs/voice-presets-round4", "id_fleursr_m1_1792", True),
    ("pl", "Polish — Male (FLEURS-R 1634)", "pl", None, "M", "outputs/voice-presets-round4", "pl_fleursr_m2_1634", True),
    ("nl", "Dutch — Male (FLEURS-R 1597)", "nl", None, "M", "outputs/voice-presets-round4", "nl_fleursr_m1_1597", True),
    ("vi", "Vietnamese — Male (FLEURS-R 1559)", "vi", None, "M", "outputs/voice-presets-round4", "vi_fleursr_m1_1559", True),
    ("yue", "Cantonese — Male (FLEURS-R 1608)", "yue", None, "M", "outputs/voice-presets-round4", "yue_fleursr_m1_1608", True),
    ("sv", "Swedish — Male (FLEURS-R 1597)", "sv", None, "M", "outputs/voice-presets-round4", "sv_fleursr_m2_1597", True),
    ("ur", "Urdu — Female (FLEURS-R 1594)", "ur", None, "F", "outputs/voice-presets-round4", "ur_fleursr_f1_1594", True),
    ("th", "Thai — Female (FLEURS-R 1522)", "th", None, "F", "outputs/voice-presets-round4", "th_fleursr_f1_1522", True),
    ("bn", "Bengali — Female (Rasa)", "bn", None, "F", "outputs/voice-presets-round4", "bn_rasa-bn_vk22517", True),
]


def _load_manifests() -> dict[str, dict[str, dict]]:
    out = {}
    for d in ("outputs/voice-presets-studio", "outputs/voice-presets-round3", "outputs/voice-presets-round4"):
        m = json.loads((Path(d) / "manifest.json").read_text())
        out[d] = {v["id"]: v for v in m["voices"]}
    return out


def main():
    if PRESETS_DIR.exists():
        shutil.rmtree(PRESETS_DIR)
    if PREVIEWS_DIR.exists():
        shutil.rmtree(PREVIEWS_DIR)
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    manifests = _load_manifests()
    registry_entries = []
    default_by_lang: dict[str, str] = {}
    default_by_variety: dict[str, str] = {
        "en-US": "en-us-f",
        "en-GB": "en-gb-m",
        "en-AU": "en-au-m",
    }

    for preset_id, display_name, lang, variety, gender, rdir, src_id, is_default in FINAL_CAST:
        rpath = Path(rdir)
        info = manifests[rdir][src_id]
        npy_p = rpath / "voices" / f"{src_id}.npy"
        lat = np.load(npy_p).astype(np.float32)
        assert lat.ndim == 2 and lat.shape[1] == 32, f"Bad shape {lat.shape} for {preset_id}"
        assert np.isfinite(lat).all(), f"Non-finite values in {preset_id}"

        models = ["pokka-v5-421m-b1", "pokka-mini-v5-12l"] if lang in SHARED_15 else ["pokka-v5-421m-b1"]
        meta = {
            "id": preset_id,
            "name": display_name,
            "lang": lang,
            "variety": variety or "",
            "gender": gender,
            "models": models,
            "source_id": src_id,
            "source": info["source"],
            "license": info["license"],
            "multi_clip_available": bool(info.get("multi_clip", False)),
            "optimized": False,
            "voice_frames": int(lat.shape[0]),
            "utmos_ref": info["utmos_ref"],
            "utmos_flagship_v2": info["utmos_flag"],
            "utmos_mini_v2": info.get("utmos_mini"),
            "vocoder": "vocos-v2-stage2-10k-q8",
        }
        st_path = save_voice_preset(PRESETS_DIR / f"{preset_id}.safetensors", lat, meta)

        # Copy listening previews
        clips_src = info["clips"]
        prev_rel = {}
        for k, rel_src in clips_src.items():
            if not rel_src:
                continue
            src_f = rpath / rel_src
            if src_f.exists():
                dst_name = f"{preset_id}_{k}.wav"
                shutil.copy2(src_f, PREVIEWS_DIR / dst_name)
                prev_rel[k] = f"previews/{dst_name}"

        entry = {
            **meta,
            "preset_file": f"presets/{st_path.name}",
            "size_bytes": st_path.stat().st_size,
            "previews": prev_rel,
        }
        registry_entries.append(entry)
        if is_default:
            default_by_lang[lang] = preset_id

    # Verify all 25 languages are covered and zero NC/SA licenses exist
    assert len(default_by_lang) == 25, f"Expected 25 languages, got {len(default_by_lang)}"
    for e in registry_entries:
        lic = e["license"].lower()
        assert "nc" not in lic and "sa" not in lic, f"Disallowed license {e['license']} on {e['id']}"

    total_kb = sum(e["size_bytes"] for e in registry_entries) / 1024.0
    voices_json = {
        "version": "pokka-v5-studio-cast-v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vocoder": "outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors",
        "n_presets": len(registry_entries),
        "n_languages": len(default_by_lang),
        "total_presets_kb": round(total_kb, 1),
        "default_by_lang": default_by_lang,
        "default_by_variety": default_by_variety,
        "shared_15_presets": [e["id"] for e in registry_entries if e["lang"] in SHARED_15],
        "flagship_25_presets": [e["id"] for e in registry_entries],
        "voices": registry_entries,
    }
    (OUT_DIR / "voices.json").write_text(json.dumps(voices_json, indent=2, ensure_ascii=False))
    build_attribution(OUT_DIR / "ATTRIBUTION.md", registry_entries)
    build_html(OUT_DIR / "index.html", registry_entries)

    print(
        f"Assembled {len(registry_entries)} studio voice presets ({len(default_by_lang)} languages, "
        f"{total_kb:.1f} KB total) -> {OUT_DIR}",
        flush=True,
    )
    en_avg = np.mean([e["utmos_flagship_v2"] for e in registry_entries if e["lang"] == "en"])
    s15_avg = np.mean([e["utmos_flagship_v2"] for e in registry_entries if e["lang"] in SHARED_15])
    all_avg = np.mean([e["utmos_flagship_v2"] for e in registry_entries])
    print(f"Mean Flagship 421M + Vocos v2 Q8 UTMOS22: EN={en_avg:.3f} | Shared-15={s15_avg:.3f} | All-29={all_avg:.3f}")


def build_attribution(out_path: Path, entries: list[dict]):
    lines = [
        "# Pokka v5 Studio Voice Presets — License & Attribution",
        "",
        f"All {len(entries)} built-in voice presets are derived strictly from **real human studio/restored recordings** under **commercial-safe permissive licenses** (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0`). Zero `CC-BY-NC`, zero `CC-BY-SA`, and zero synthetic reference voices are included.",
        "",
        "| Preset ID | Name | Lang | Gender | License | Upstream Source | Frames | Size |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for e in entries:
        lang_disp = e["variety"] if e["variety"] else e["lang"]
        lines.append(
            f"| `{e['id']}` | {e['name']} | `{lang_disp}` | {e['gender']} | **{e['license']}** | `{e['source']}` | {e['voice_frames']} | {e['size_bytes']/1024:.1f} KB |"
        )
    lines.extend([
        "",
        "## Required Attributions (`CC-BY-4.0` / `Apache-2.0`)",
        "- **CSTR VCTK Corpus (`CC-BY-4.0`):** Christophe Veaux, Junichi Yamagishi, Kirsten MacDonald, *CSTR VCTK Corpus*, University of Edinburgh (enhanced copies via `kyutai/tts-voices`).",
        "- **LibriSpeech / Kyutai Enhanced Prompts (`CC-BY-4.0`):** Vassil Panayotov et al., *LibriSpeech ASR Corpus*, speech-enhanced by Kyutai (`kyutai/librispeech-enhanced-voice-prompts`).",
        "- **Hi-Fi Multi-Speaker English TTS (`CC-BY-4.0`):** Evelina Bakhturina et al., NVIDIA (`MikhailT/hifi-tts`).",
        "- **Google FLEURS-R (`CC-BY-4.0`):** Yuma Koizumi et al., *FLEURS-R: A Restored Multilingual Speech Corpus for Generation Tasks*, Google (`google/fleurs-r`).",
        "- **Lux Japanese Speech Corpus (`CC-BY-4.0`):** Lami (`Lami/Lux-Japanese-Speech-Corpus`).",
        "- **Czech Speech Combined (`CC-BY-4.0`):** `chosenek/czech-speech-combined` (`audiobooks` split).",
        "- **SIWIS French Speech Synthesis Database (`CC-BY-4.0`):** Idiap Research Institute / Honnet et al. (`Rcarvalo/siwis-fr-24k`).",
        "- **Thorsten-Voice (`CC-BY-4.0` / `CC0-1.0`):** Thorsten Müller (`Thorsten-Voice/TV-24kHz-Neutral`).",
        "- **AISHELL-3 (`Apache-2.0`):** Yao Shi et al., Beijing Shell Shell Technology Co., Ltd. (`AISHELL/AISHELL-3`).",
        "- **OpenTTS Ukrainian (`Apache-2.0`):** Yehor Smoliakov (`Yehor/opentts-uk`, speaker `tetiana`).",
        "- **IISc SYSPIN Hindi (`CC-BY-4.0`):** SPIRE Lab, IISc Bangalore (`SYSPIN Hindi Female & Male`).",
        "- **AI4Bharat Rasa (`CC-BY-4.0`):** AI4Bharat (`ai4bharat/Rasa`, Bengali).",
        "- **CC0-1.0 Sources (no attribution required, credited with thanks):** Kyutai Unmute Voice Donation (`kyutai/tts-voices`: `3973`, `4b70`, `Jeffrey`), Voice-Zero (`stuart_bell`), Mahta Fetrat (`MahtaFetrat/Mana-TTS`).",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def build_html(out_path: Path, entries: list[dict]):
    groups = [
        ("en", "English Studio Cast (en-US, en-GB, en-AU)", [e for e in entries if e["lang"] == "en"]),
        ("shared", "Shared-15 Multilingual Studio Cast (Flagship 421M + Mini 12L)", [e for e in entries if e["lang"] in SHARED_15 and e["lang"] != "en"]),
        ("flagship", "Flagship-Only 10 Languages (Flagship 421M)", [e for e in entries if e["lang"] not in SHARED_15]),
    ]
    secs = []
    for gk, gtitle, items in groups:
        cards = []
        for e in items:
            lic_cls = "lic-cc0" if "CC0" in e["license"] else ("lic-ap2" if "Apache" in e["license"] else "lic-ccby")
            p = e["previews"]
            auds = []
            if "ref" in p:
                auds.append(f'<div class="aud-row"><div class="aud-lbl">Studio Ref <span class="sc">{e["utmos_ref"]:.2f}</span></div><audio controls preload="none" src="{p["ref"]}"></audio></div>')
            flag_key = "flag_conv" if "flag_conv" in p else "flag"
            if flag_key in p:
                auds.append(f'<div class="aud-row"><div class="aud-lbl">Flagship 421M + Vocos v2 Q8 <span class="sc hi">{e["utmos_flagship_v2"]:.2f}</span></div><audio controls preload="none" src="{p[flag_key]}"></audio></div>')
            if "mini" in p and e.get("utmos_mini_v2") is not None:
                auds.append(f'<div class="aud-row"><div class="aud-lbl">Mini 12L + Vocos v2 Q8 <span class="sc">{e["utmos_mini_v2"]:.2f}</span></div><audio controls preload="none" src="{p["mini"]}"></audio></div>')
            cards.append(
                f'<div class="card">'
                f'  <div class="card-top"><div><div class="title"><code>{html.escape(e["id"])}</code> — {html.escape(e["name"])}</div>'
                f'  <div class="src">{html.escape(e["source"])}</div></div></div>'
                f'  <div class="badges">'
                f'    <span class="badge {lic_cls}">{html.escape(e["license"])}</span>'
                f'    <span class="badge b-acc">{html.escape(e["gender"])} · {e["size_bytes"]/1024:.1f} KB</span>'
                f'    <span class="badge {"b-mc" if e["multi_clip_available"] else "b-sc"}">{"Multi-clip" if e["multi_clip_available"] else "Single 5s"}</span>'
                f'  </div>'
                f'  <div class="auds">{"".join(auds)}</div>'
                f'</div>'
            )
        secs.append(f'<section class="sec"><h2>{html.escape(gtitle)} <span class="cnt">({len(items)})</span></h2><div class="grid">{"".join(cards)}</div></section>')

    total_kb = sum(e["size_bytes"] for e in entries) / 1024.0
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Pokka v5 — Final Studio Voice Cast ({len(entries)} Presets / 25 Languages)</title>
<style>
  :root {{ --bg:#0d1017; --card:#151a24; --border:#242c3c; --text:#e8edf5; --muted:#8e9bb0; --accent:#58a6ff; --good:#3fb950; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px 28px 64px; background:var(--bg); color:var(--text); font:14px/1.45 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif; }}
  header {{ max-width:1440px; margin:0 auto 22px; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:14px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ margin:0 0 4px; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  main {{ max-width:1440px; margin:0 auto; }}
  .sec {{ margin-bottom:34px; }}
  h2 {{ margin:0 0 12px; font-size:18px; }}
  .cnt {{ color:var(--muted); font-weight:400; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(380px, 1fr)); gap:13px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:13px; display:flex; flex-direction:column; gap:9px; }}
  .title {{ font-weight:650; font-size:14px; }}
  .title code {{ color:var(--accent); font-size:13px; }}
  .src {{ color:var(--muted); font-size:11.5px; margin-top:2px; word-break:break-word; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; font-weight:600; }}
  .lic-cc0 {{ background:#163020; color:#7ee787; }}
  .lic-ccby {{ background:#162840; color:#79c0ff; }}
  .lic-ap2 {{ background:#2b1f3d; color:#d2a8ff; }}
  .b-acc {{ background:#222836; color:#c9d1d9; }}
  .b-mc {{ background:#2a2515; color:#e3b341; }}
  .b-sc {{ background:#1c212b; color:#8b949e; }}
  .auds {{ display:flex; flex-direction:column; gap:6px; }}
  .aud-row {{ display:flex; flex-direction:column; gap:2px; }}
  .aud-lbl {{ font-size:11.5px; color:var(--muted); display:flex; justify-content:space-between; }}
  .sc {{ font-variant-numeric:tabular-nums; color:#c9d1d9; font-weight:600; }}
  .sc.hi {{ color:var(--good); }}
  audio {{ width:100%; height:30px; }}
  a.back {{ color:var(--accent); text-decoration:none; font-size:13px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Pokka v5 — Final Studio Voice Cast ({len(entries)} Presets · 25 Languages)</h1>
    <div class="sub">100% commercial-safe (<code>CC0-1.0</code> / <code>CC-BY-4.0</code> / <code>Apache-2.0</code>) · Total preset footprint: <strong>{total_kb:.1f} KB</strong> · All rendered with <strong>Vocos v2 Q8</strong></div>
  </div>
  <a class="back" href="/">← All Pokka Auditions</a>
</header>
<main>{"".join(secs)}</main>
<script>
document.addEventListener('play', e => {{
  document.querySelectorAll('audio').forEach(a => {{ if (a !== e.target) a.pause(); }});
}}, true);
</script>
</body>
</html>
"""
    out_path.write_text(page)


if __name__ == "__main__":
    main()
