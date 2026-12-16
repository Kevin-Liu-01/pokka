"""Build a 20-clip random ear-check listening page for MushanW/GLOBE_V2 (CC0-1.0).

Samples 10 en-AU (`Australian English`), 6 en-GB (`England English`), and
4 en-NZ (`New Zealand English`) clips (`duration >= 2.0s`, 20 distinct speakers,
fixed seed 470, zero cherry-picking), saves native WAVs under
`outputs/dataset-ingest-v52/globe-v2-clips/`, computes local CPU UTMOS22 scores,
and writes a self-contained interactive rating HTML page at
`outputs/dataset-ingest-v52/globe-v2-earcheck.html`.
"""

from __future__ import annotations

import html
import io
import json
import math
import sys
import types
import importlib.machinery
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

DATASET = "MushanW/GLOBE_V2"
SPEC_QUOTAS = [
    ("en-AU", "Australian English", 10),
    ("en-GB", "England English", 6),
    ("en-NZ", "New Zealand English", 4),
]
SEED = 470
MIN_DUR_S = 2.0


def _load_utmos():
    import torch

    torch.set_num_threads(3)

    def identity(w, orig_freq, new_freq):
        assert orig_freq == new_freq == 16000
        return w

    for name in ["torchaudio", "torchaudio.functional"]:
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        sys.modules[name] = m
    sys.modules["torchaudio"].functional = m
    m.resample = identity

    cache_dir = Path.home() / ".cache/torch/hub/tarepan_SpeechMOS_v1.2.0"
    if not cache_dir.exists():
        return None, None
    net = torch.hub.load(
        str(cache_dir),
        "utmos22_strong",
        source="local",
        trust_repo=True,
    ).eval()
    return torch, net


def _score_utmos(torch_mod, net, samples: np.ndarray, sr: int) -> float | None:
    if net is None or torch_mod is None:
        return None
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    g = math.gcd(sr, 16000)
    x16 = resample_poly(x[: sr * 10], 16000 // g, sr // g).astype(np.float32)
    with torch_mod.inference_mode():
        return round(
            float(net(torch_mod.from_numpy(x16[None]), sr=16000).item()), 3
        )


def _fetch_filtered_pool(accent_label: str, rng: np.random.Generator, n_needed: int) -> list[dict[str, Any]]:
    """Fetch random candidate rows (distinct speakers, duration_meta >= 2.3s buffer)
    across HF datasets-server /filter index for `accent_label`."""
    base_url = "https://datasets-server.huggingface.co/filter"
    where = f"\"accent\"='{accent_label}'"
    picked: list[dict[str, Any]] = []
    seen_speakers: set[str] = set()
    # Fetch up to 2x buffer so decoded duration >= 2.0s always hits exact quota
    target_buf = n_needed + 4

    for split in ("train", "val", "test"):
        if len(picked) >= target_buf:
            break
        r0 = requests.get(
            base_url,
            params={
                "dataset": DATASET,
                "config": "default",
                "split": split,
                "where": where,
                "offset": 0,
                "length": 1,
            },
            timeout=25,
        )
        if r0.status_code != 200:
            continue
        total = int(r0.json()["num_rows_total"])
        if total == 0:
            continue
        page_size = 50
        n_pages = max(1, (total + page_size - 1) // page_size)
        page_order = rng.permutation(n_pages).tolist()

        for p_idx in page_order:
            if len(picked) >= target_buf:
                break
            offset = p_idx * page_size
            r = requests.get(
                base_url,
                params={
                    "dataset": DATASET,
                    "config": "default",
                    "split": split,
                    "where": where,
                    "offset": offset,
                    "length": min(page_size, total - offset),
                },
                timeout=30,
            )
            r.raise_for_status()
            rows = r.json().get("rows", [])
            perm = rng.permutation(len(rows)).tolist()
            for j in perm:
                if len(picked) >= target_buf:
                    break
                row = rows[j]["row"]
                dur = float(row.get("duration") or 0.0)
                spk = str(row.get("speaker_id") or "")
                audio_list = row.get("audio") or []
                if dur < MIN_DUR_S or not spk or spk in seen_speakers or not audio_list:
                    continue
                seen_speakers.add(spk)
                picked.append(
                    {
                        "split": split,
                        "row_idx": int(rows[j]["row_idx"]),
                        "speaker_id": spk,
                        "accent_raw": str(row.get("accent") or ""),
                        "gender": str(row.get("gender") or ""),
                        "age": str(row.get("age") or ""),
                        "duration_meta": dur,
                        "transcript": str(row.get("transcript") or "").strip(),
                        "audio_url": audio_list[0]["src"],
                    }
                )
    if len(picked) < n_needed:
        raise RuntimeError(
            f"Only found {len(picked)}/{n_needed} distinct speakers for {accent_label}"
        )
    return picked


def build_page(out_dir: Path) -> dict[str, Any]:
    clips_dir = out_dir / "globe-v2-clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old_wav in clips_dir.glob("*.wav"):
        old_wav.unlink()
    rng = np.random.default_rng(SEED)
    torch_mod, utmos_net = _load_utmos()

    clips: list[dict[str, Any]] = []
    idx = 0
    for tag, accent_label, quota in SPEC_QUOTAS:
        pool = _fetch_filtered_pool(accent_label, rng, quota)
        got = 0
        for item in pool:
            if got >= quota:
                break
            raw = requests.get(item["audio_url"], timeout=30).content
            samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if samples.ndim == 2:
                samples = samples.mean(axis=1)
            dur_s = float(len(samples)) / float(sr)
            if dur_s < MIN_DUR_S:
                continue
            idx += 1
            got += 1
            utmos = _score_utmos(torch_mod, utmos_net, samples, sr)

            fname = f"{idx:02d}_{tag}_{item['speaker_id']}.wav"
            wav_path = clips_dir / fname
            sf.write(wav_path, samples, sr, subtype="PCM_16")

            clips.append(
                {
                    "idx": idx,
                    "clip_id": f"{tag}-{idx:02d}",
                    "variety": tag,
                    "accent_raw": item["accent_raw"],
                    "speaker_id": item["speaker_id"],
                    "split": item["split"],
                    "gender": item["gender"],
                    "age": item["age"],
                    "row_idx": item["row_idx"],
                    "sr": int(sr),
                    "duration_s": round(dur_s, 2),
                    "utmos22": utmos,
                    "transcript": item["transcript"],
                    "rel_wav": f"globe-v2-clips/{fname}",
                    "abs_wav": str(wav_path.resolve()),
                }
            )
            print(
                f"[globe-v2] {idx:02d}/20 {tag} ({item['split']}) {item['speaker_id']} "
                f"dur={dur_s:.2f}s sr={sr} utmos={utmos} | {item['transcript'][:55]}",
                flush=True,
            )
        if got < quota:
            raise RuntimeError(f"Only got {got}/{quota} clips >= {MIN_DUR_S}s for {tag}")

    # Save JSON metadata
    meta_path = out_dir / "globe-v2-earcheck.json"
    scores_all = [c["utmos22"] for c in clips if c["utmos22"] is not None]
    by_var = {}
    for tag, _, _ in SPEC_QUOTAS:
        vs = [c["utmos22"] for c in clips if c["variety"] == tag and c["utmos22"] is not None]
        by_var[tag] = {
            "count": sum(1 for c in clips if c["variety"] == tag),
            "utmos_mean": round(float(np.mean(vs)), 3) if vs else None,
            "utmos_median": round(float(np.median(vs)), 3) if vs else None,
            "utmos_min": round(float(np.min(vs)), 3) if vs else None,
            "utmos_max": round(float(np.max(vs)), 3) if vs else None,
        }

    summary = {
        "dataset": DATASET,
        "license": "CC0-1.0",
        "seed": SEED,
        "min_duration_s": MIN_DUR_S,
        "total_clips": len(clips),
        "distinct_speakers": len({c["speaker_id"] for c in clips}),
        "utmos_mean": round(float(np.mean(scores_all)), 3) if scores_all else None,
        "utmos_median": round(float(np.median(scores_all)), 3) if scores_all else None,
        "by_variety": by_var,
        "clips": clips,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build clean, self-contained HTML ear-check page
    cards_html = []
    for c in clips:
        utmos_str = f"{c['utmos22']:.3f}" if c["utmos22"] is not None else "n/a"
        utmos_cls = (
            "hi"
            if (c["utmos22"] or 0) >= 3.8
            else ("mid" if (c["utmos22"] or 0) >= 3.3 else "lo")
        )
        badge_cls = c["variety"].lower().replace("-", "")
        cards_html.append(
            f"""
      <article class="card" data-id="{html.escape(c['clip_id'])}" data-variety="{html.escape(c['variety'])}">
        <div class="card-head">
          <div class="left-meta">
            <span class="num">#{c['idx']:02d}</span>
            <span class="badge {badge_cls}">{html.escape(c['variety'])}</span>
            <span class="spk">{html.escape(c['speaker_id'])}</span>
            <span class="sub">{html.escape(c['gender'] or '?')}{(' · ' + html.escape(c['age'])) if c['age'] else ''} · {c['duration_s']:.2f}s · {c['sr']//1000}.{ (c['sr']%1000)//100 }kHz</span>
          </div>
          <div class="score {utmos_cls}" title="UTMOS22 (16 kHz, first 10s)">UTMOS {utmos_str}</div>
        </div>
        <p class="transcript">{html.escape(c['transcript'])}</p>
        <div class="controls-row">
          <audio controls preload="metadata" src="{html.escape(c['rel_wav'])}"></audio>
          <div class="ratings" role="group" aria-label="Quality rating for {html.escape(c['clip_id'])}">
            <button type="button" class="rate-btn" data-val="Clean">Clean</button>
            <button type="button" class="rate-btn" data-val="Usable">Usable</button>
            <button type="button" class="rate-btn" data-val="Artifact">Artifact</button>
          </div>
        </div>
        <input type="text" class="note-input" placeholder="Optional note (e.g., metallic highs, background hum, great prosody)..." />
      </article>"""
        )

    var_pills = " · ".join(
        f"<strong>{tag}</strong>: {info['count']} clips (UTMOS μ={info['utmos_mean']})"
        for tag, info in by_var.items()
    )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GLOBE_V2 (CC0-1.0) — 20-Clip Ear-Check (en-AU / en-GB / en-NZ)</title>
  <style>
    :root {{
      --bg: #0f1115;
      --surface: #171a21;
      --surface-2: #1f242e;
      --border: #2c3342;
      --text: #eef1f6;
      --muted: #98a2b3;
      --clean: #16a34a;
      --usable: #d97706;
      --artifact: #dc2626;
      --accent: #3b82f6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      padding: 24px 16px 64px;
    }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    header {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      margin-bottom: 18px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.35rem; font-weight: 650; }}
    .meta-line {{ color: var(--muted); font-size: 0.9rem; margin: 4px 0; }}
    .toolbar {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(15, 17, 21, 0.94);
      backdrop-filter: blur(8px);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
    }}
    .filters, .actions {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    button {{
      font: inherit;
      cursor: pointer;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      padding: 6px 11px;
      font-size: 0.85rem;
      transition: background 0.12s, border-color 0.12s;
    }}
    button:hover {{ border-color: #4b5563; }}
    .filter-btn.active {{ background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }}
    .export-btn {{ background: #2563eb; border-color: #2563eb; color: #fff; font-weight: 600; }}
    .clear-btn {{ color: var(--muted); }}
    .tally {{ font-size: 0.85rem; color: var(--muted); }}
    .tally strong {{ color: var(--text); }}
    .grid {{ display: flex; flex-direction: column; gap: 12px; }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .card.rated-Clean {{ border-left: 4px solid var(--clean); }}
    .card.rated-Usable {{ border-left: 4px solid var(--usable); }}
    .card.rated-Artifact {{ border-left: 4px solid var(--artifact); }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 8px;
    }}
    .left-meta {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .num {{ color: var(--muted); font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.85rem; }}
    .spk {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.85rem; color: #cbd5e1; }}
    .sub {{ color: var(--muted); font-size: 0.82rem; }}
    .badge {{
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 650;
      letter-spacing: 0.02em;
    }}
    .badge.enau {{ background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.35); }}
    .badge.engb {{ background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid rgba(96, 165, 250, 0.35); }}
    .badge.ennz {{ background: rgba(168, 85, 247, 0.18); color: #c084fc; border: 1px solid rgba(192, 132, 252, 0.35); }}
    .score {{
      font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 0.82rem;
      padding: 2px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
    }}
    .score.hi {{ color: #4ade80; border-color: rgba(74, 222, 128, 0.35); }}
    .score.mid {{ color: #fbbf24; border-color: rgba(251, 191, 36, 0.35); }}
    .score.lo {{ color: #f87171; border-color: rgba(248, 113, 113, 0.35); }}
    .transcript {{ margin: 0 0 10px; font-size: 0.98rem; color: #f8fafc; }}
    .controls-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-bottom: 8px;
    }}
    audio {{ flex: 1 1 320px; height: 38px; }}
    .ratings {{ display: flex; gap: 6px; }}
    .rate-btn.active[data-val="Clean"] {{ background: var(--clean); border-color: var(--clean); color: #fff; font-weight: 600; }}
    .rate-btn.active[data-val="Usable"] {{ background: var(--usable); border-color: var(--usable); color: #fff; font-weight: 600; }}
    .rate-btn.active[data-val="Artifact"] {{ background: var(--artifact); border-color: var(--artifact); color: #fff; font-weight: 600; }}
    .note-input {{
      width: 100%;
      background: #11141b;
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text);
      padding: 6px 10px;
      font-size: 0.84rem;
    }}
    .note-input:focus {{ outline: none; border-color: var(--accent); }}
    .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>MushanW/GLOBE_V2 (CC0-1.0) — 20-Clip Random Ear-Check</h1>
      <div class="meta-line">
        <strong>Sampling:</strong> Seed {SEED}, duration &ge; {MIN_DUR_S:.1f}s, 20 distinct speakers, zero cherry-picking. Listen for neural bandwidth-extension / supersampling artifacts (metallic sibilants, robotic harmonics, background hiss).
      </div>
      <div class="meta-line">
        <strong>Overall UTMOS22:</strong> mean {summary['utmos_mean']} · median {summary['utmos_median']} &nbsp;|&nbsp; {var_pills}
      </div>
    </header>

    <div class="toolbar">
      <div class="filters">
        <button type="button" class="filter-btn active" data-filter="ALL">All (20)</button>
        <button type="button" class="filter-btn" data-filter="en-AU">en-AU (10)</button>
        <button type="button" class="filter-btn" data-filter="en-GB">en-GB (6)</button>
        <button type="button" class="filter-btn" data-filter="en-NZ">en-NZ (4)</button>
        <button type="button" class="filter-btn" data-filter="UNRATED">Unrated</button>
      </div>
      <div class="tally" id="tally">Rated <strong>0/20</strong> · Clean 0 · Usable 0 · Artifact 0</div>
      <div class="actions">
        <button type="button" class="export-btn" id="exportCsv">Download CSV</button>
        <button type="button" class="clear-btn" id="clearAll">Reset</button>
      </div>
    </div>

    <section class="grid" id="cards">
      {"".join(cards_html)}
    </section>
  </div>

  <script>
    const CLIPS = {json.dumps(clips, ensure_ascii=False)};
    const STORAGE_KEY = "pokka_globe_v2_earcheck_v1";
    let state = {{}};
    try {{ state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }} catch {{ state = {{}}; }}

    const save = () => localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    let activeFilter = "ALL";

    function renderState() {{
      let clean = 0, usable = 0, artifact = 0, rated = 0;
      document.querySelectorAll(".card").forEach(card => {{
        const id = card.dataset.id;
        const entry = state[id] || {{}};
        const r = entry.rating || "";
        card.classList.remove("rated-Clean", "rated-Usable", "rated-Artifact");
        if (r) {{
          card.classList.add("rated-" + r);
          rated++;
          if (r === "Clean") clean++;
          if (r === "Usable") usable++;
          if (r === "Artifact") artifact++;
        }}
        card.querySelectorAll(".rate-btn").forEach(btn => {{
          btn.classList.toggle("active", btn.dataset.val === r);
        }});
        const inp = card.querySelector(".note-input");
        if (document.activeElement !== inp) inp.value = entry.note || "";

        const show =
          activeFilter === "ALL" ||
          (activeFilter === "UNRATED" ? !r : card.dataset.variety === activeFilter);
        card.classList.toggle("hidden", !show);
      }});
      document.getElementById("tally").innerHTML =
        `Rated <strong>${{rated}}/${{CLIPS.length}}</strong> · Clean ${{clean}} · Usable ${{usable}} · Artifact ${{artifact}}`;
    }}

    document.querySelectorAll(".card").forEach(card => {{
      const id = card.dataset.id;
      card.querySelectorAll(".rate-btn").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state[id] = state[id] || {{}};
          state[id].rating = state[id].rating === btn.dataset.val ? "" : btn.dataset.val;
          save();
          renderState();
        }});
      }});
      card.querySelector(".note-input").addEventListener("input", e => {{
        state[id] = state[id] || {{}};
        state[id].note = e.target.value;
        save();
      }});
    }});

    document.querySelectorAll(".filter-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        activeFilter = btn.dataset.filter;
        document.querySelectorAll(".filter-btn").forEach(b => b.classList.toggle("active", b === btn));
        renderState();
      }});
    }});

    document.getElementById("clearAll").addEventListener("click", () => {{
      if (!confirm("Clear all local ratings and notes?")) return;
      state = {{}};
      save();
      renderState();
    }});

    document.getElementById("exportCsv").addEventListener("click", () => {{
      const cols = ["idx", "clip_id", "variety", "accent_raw", "speaker_id", "gender", "age", "duration_s", "sr", "utmos22", "rating", "note", "transcript", "rel_wav"];
      const esc = v => `"${{String(v ?? "").replace(/"/g, '""')}}"`;
      const lines = [cols.join(",")];
      CLIPS.forEach(c => {{
        const s = state[c.clip_id] || {{}};
        lines.push([
          c.idx, c.clip_id, c.variety, c.accent_raw, c.speaker_id, c.gender, c.age,
          c.duration_s, c.sr, c.utmos22, s.rating || "", s.note || "", c.transcript, c.rel_wav
        ].map(esc).join(","));
      }});
      const blob = new Blob([lines.join("\\n") + "\\n"], {{ type: "text/csv;charset=utf-8;" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "globe-v2-earcheck-ratings.csv";
      a.click();
      URL.revokeObjectURL(url);
    }});

    // Pause other audio players when one starts
    document.querySelectorAll("audio").forEach(el => {{
      el.addEventListener("play", () => {{
        document.querySelectorAll("audio").forEach(o => {{ if (o !== el) o.pause(); }});
      }});
    }});

    renderState();
  </script>
</body>
</html>
"""
    html_path = out_dir / "globe-v2-earcheck.html"
    html_path.write_text(page_html, encoding="utf-8")
    print(f"[globe-v2] Wrote {html_path} and {len(clips)} WAVs in {clips_dir}", flush=True)
    return summary


if __name__ == "__main__":
    build_page(Path("outputs/dataset-ingest-v52"))
