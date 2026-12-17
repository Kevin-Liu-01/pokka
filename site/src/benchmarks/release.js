// Pokka 1.0 Benchmarks — Measured Apple M4 Pro + Published SOTA OSS & Frontier API comparisons

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");

// 1. Measured on identical Apple M4 Pro (16-core GPU, 48 GB) — isolated subprocesses
const LOCAL_SPEED = [
  {
    name: "Pokka Mini (Rust Metal)",
    sub: "91M native · Q8 + Vocos Q8",
    kind: "pokka-mini",
    ttfa: 15.1,
    para_ttfa: 8.7,
    xrt: 75.4,
    size: 162.0,
    stream: true,
    clone: true,
  },
  {
    name: "Pokka Mini Web (Rust Metal)",
    sub: "Slim Q8 · no Mimi encoder",
    kind: "pokka-mini",
    ttfa: 14.0,
    para_ttfa: 8.3,
    xrt: 72.4,
    size: 142.5,
    stream: true,
    clone: false,
  },
  {
    name: "Pokka Mini Web (Rust CPU)",
    sub: "SIMD NEON · zero GPU",
    kind: "pokka-mini",
    ttfa: 27.5,
    para_ttfa: 18.6,
    xrt: 40.2,
    size: 142.5,
    stream: true,
    clone: false,
  },
  {
    name: "Pokka Mini (Rust CPU)",
    sub: "SIMD NEON · zero GPU",
    kind: "pokka-mini",
    ttfa: 27.5,
    para_ttfa: 18.7,
    xrt: 39.7,
    size: 162.0,
    stream: true,
    clone: true,
  },
  {
    name: "Kokoro-82M (MLX BF16)",
    sub: "82M · 355 MB ckpt + ~84–436 MB frontends",
    kind: "oss",
    ttfa: 222.9,
    para_ttfa: 532.8,
    xrt: 32.5,
    size: 355.3,
    stream: false,
    clone: false,
  },
  {
    name: "Pokka (Rust Metal)",
    sub: "421M · 25 langs · Q8 + Vocos Q8",
    kind: "pokka",
    ttfa: 35.5,
    para_ttfa: 37.0,
    xrt: 24.6,
    size: 497.2,
    stream: true,
    clone: true,
  },
  {
    name: "Pokka Mini Web (WebGPU)",
    sub: "Portable wgpu backend",
    kind: "pokka-mini",
    ttfa: 64.5,
    para_ttfa: 37.8,
    xrt: 17.6,
    size: 142.5,
    stream: true,
    clone: false,
  },
  {
    name: "Kyutai Pocket-TTS (PyTorch CPU)",
    sub: "100M · 4 threads",
    kind: "oss",
    ttfa: 22.8,
    para_ttfa: null,
    xrt: 13.6,
    size: 236.0,
    stream: true,
    clone: true,
  },
  {
    name: "Kokoro-82M (PyTorch CPU)",
    sub: "82M · 355 MB ckpt + frontends & PyTorch",
    kind: "oss",
    ttfa: 493.0,
    para_ttfa: null,
    xrt: 13.6,
    size: 355.4,
    stream: false,
    clone: false,
  },
  {
    name: "Pokka (Rust CPU)",
    sub: "421M · SIMD NEON · zero GPU",
    kind: "pokka",
    ttfa: 122.8,
    para_ttfa: 114.7,
    xrt: 9.7,
    size: 497.2,
    stream: true,
    clone: true,
  },
  {
    name: "Qwen3-TTS 1.7B (MLX BF16)",
    sub: "1.7B · local Apple Silicon",
    kind: "oss",
    ttfa: 1446.5,
    para_ttfa: null,
    xrt: 1.9,
    size: 4544.2,
    stream: false,
    clone: true,
  },
  {
    name: "VoxCPM2 2B (MLX BF16)",
    sub: "2B · local Apple Silicon",
    kind: "oss",
    ttfa: 1993.5,
    para_ttfa: null,
    xrt: 1.7,
    size: 4959.0,
    stream: false,
    clone: true,
  },
  {
    name: "OmniVoice 0.6B (MLX BF16)",
    sub: "0.6B · local Apple Silicon",
    kind: "oss",
    ttfa: 2491.2,
    para_ttfa: null,
    xrt: 1.4,
    size: 2042.3,
    stream: false,
    clone: true,
  },
];

// 2. Full Landscape Matrix — Pokka vs SOTA OSS vs Frontier APIs
const LANDSCAPE = [
  {
    name: "Pokka 1.0 (pokka-q8)",
    sub: "421M · Rust Metal / CPU / WebGPU",
    tier: "pokka",
    source: "measured",
    license: "Apache-2.0",
    langs: "25",
    footprint: "497 MB",
    ttfa: "35.5 ms",
    seedEn: "1.40%",
    seedZh: "2.65%",
    streamClone: "Stream + 5s clone",
    cost: "$0 local",
  },
  {
    name: "Pokka Mini 1.0 (pokka-mini-q8)",
    sub: "91M native · Rust Metal / CPU / WASM",
    tier: "pokka",
    source: "measured",
    license: "Apache-2.0",
    langs: "15",
    footprint: "162 MB (143 web)",
    ttfa: "15.1 ms",
    seedEn: "1.49%",
    seedZh: "2.22%",
    streamClone: "Stream + 5s clone",
    cost: "$0 local",
  },
  {
    name: "Kokoro-82M",
    sub: "82M · MLX BF16 / ONNX",
    tier: "oss",
    source: "measured",
    license: "Apache-2.0*",
    langs: "8",
    footprint: "355 MB + frontends*",
    ttfa: "222.9 ms",
    seedEn: "1.91%†",
    seedZh: "1.70%†",
    streamClone: "Utterance · fixed",
    cost: "$0 local",
  },
  {
    name: "Kyutai Pocket-TTS",
    sub: "100M · PyTorch CPU",
    tier: "oss",
    source: "mixed",
    license: "MIT",
    langs: "7",
    footprint: "236 MB",
    ttfa: "22.8 ms",
    seedEn: "~1.8%‡",
    seedZh: "—",
    streamClone: "Stream + 5s clone",
    cost: "$0 local",
  },
  {
    name: "Qwen3-TTS 1.7B (12Hz)",
    sub: "Alibaba · 1.7B LLM + tokenizer",
    tier: "oss",
    source: "mixed",
    license: "Apache-2.0",
    langs: "10+",
    footprint: "4,544 MB",
    ttfa: "1,447 ms (M4)",
    seedEn: "1.24%",
    seedZh: "0.77%",
    streamClone: "Stream + 3s clone",
    cost: "$0 local",
  },
  {
    name: "Fun-CosyVoice 3 (0.5B RL)",
    sub: "Alibaba Tongyi · LLM + DiT",
    tier: "oss",
    source: "published",
    license: "Apache-2.0",
    langs: "9+",
    footprint: "~1.1 GB",
    ttfa: "GPU ~150 ms",
    seedEn: "1.68%",
    seedZh: "0.81%",
    streamClone: "Stream + clone",
    cost: "$0 local",
  },
  {
    name: "VoxCPM2",
    sub: "OpenBMB · 2B tokenizer-free",
    tier: "oss",
    source: "mixed",
    license: "Apache-2.0",
    langs: "30",
    footprint: "4,959 MB",
    ttfa: "1,994 ms (M4)",
    seedEn: "1.84%",
    seedZh: "0.97%",
    streamClone: "Batch + clone",
    cost: "$0 local",
  },
  {
    name: "F5-TTS",
    sub: "336M · flow-matching DiT",
    tier: "oss",
    source: "published",
    license: "MIT",
    langs: "2 (EN/ZH)",
    footprint: "~1.3 GB",
    ttfa: "Non-streaming",
    seedEn: "1.83–2.00%",
    seedZh: "1.52–1.56%",
    streamClone: "Batch + clone",
    cost: "$0 local",
  },
  {
    name: "Chatterbox",
    sub: "Resemble AI · 0.5B",
    tier: "oss",
    source: "published",
    license: "MIT (watermarked)",
    langs: "23",
    footprint: "~1.0 GB",
    ttfa: "GPU ~200 ms",
    seedEn: "1.96–2.18%",
    seedZh: "—",
    streamClone: "Stream + clone",
    cost: "$0 local",
  },
  {
    name: "OmniVoice",
    sub: "k2-fsa · 0.6B diffusion LM",
    tier: "oss",
    source: "measured",
    license: "CC-BY-NC weights",
    langs: "600+",
    footprint: "2,042 MB",
    ttfa: "2,491 ms (M4)",
    seedEn: "—",
    seedZh: "—",
    streamClone: "Batch + clone",
    cost: "$0 local",
  },
  {
    name: "ElevenLabs Flash v2.5 / v3",
    sub: "Cloud API · flagship commercial",
    tier: "api",
    source: "published",
    license: "Proprietary",
    langs: "32–90+",
    footprint: "Cloud API",
    ttfa: "~207 ms E2E (~75 model)",
    seedEn: "~3.15%",
    seedZh: "~2.89%",
    streamClone: "Stream + clone",
    cost: "~$40–80 / 1M ch",
  },
  {
    name: "Cartesia Sonic-3",
    sub: "Cloud API · state-space model",
    tier: "api",
    source: "published",
    license: "Proprietary",
    langs: "44",
    footprint: "Cloud API",
    ttfa: "~280 ms E2E (<90 model)",
    seedEn: "—",
    seedZh: "—",
    streamClone: "Stream + clone",
    cost: "~$37–50 / 1M ch",
  },
  {
    name: "MiniMax Speech-02",
    sub: "Cloud API · multilingual studio",
    tier: "api",
    source: "published",
    license: "Proprietary",
    langs: "30+",
    footprint: "Cloud API",
    ttfa: "Cloud stream",
    seedEn: "1.65%",
    seedZh: "0.83%",
    streamClone: "Stream + clone",
    cost: "Paid API",
  },
  {
    name: "OpenAI tts-1 / gpt-4o-mini-tts",
    sub: "Cloud API · pay-as-you-go",
    tier: "api",
    source: "published",
    license: "Proprietary",
    langs: "Multilingual",
    footprint: "Cloud API",
    ttfa: "Cloud stream",
    seedEn: "—",
    seedZh: "—",
    streamClone: "Stream · fixed",
    cost: "$15–30 / 1M ch",
  },
];

// 3. Seed-TTS-Eval test-en WER comparison (lower is better)
const SEED_EN_CHART = [
  { name: "Qwen3-TTS 1.7B (12Hz)", sub: "Published · 1.7B (4.5 GB)", kind: "oss", val: 1.24 },
  { name: "Pokka 1.0 (pokka-q8)", sub: "Measured · 421M (497 MB) · 0 caps", kind: "pokka", val: 1.4 },
  {
    name: "Pokka Mini 1.0 (pokka-mini-q8)",
    sub: "Measured · 91M (162 MB) · 0 caps",
    kind: "pokka-mini",
    val: 1.49,
  },
  { name: "MiniMax Speech-02", sub: "Published · Frontier API", kind: "frontier", val: 1.65 },
  { name: "Fun-CosyVoice 3 (0.5B RL)", sub: "Published · 0.5B", kind: "oss", val: 1.68 },
  { name: "F5-TTS (336M)", sub: "Published · Non-streaming", kind: "oss", val: 1.83 },
  { name: "VoxCPM2 (2B)", sub: "Published · 2B (5.0 GB)", kind: "oss", val: 1.84 },
  { name: "Kokoro-82M (no clone)", sub: "Measured · Fixed voice", kind: "oss", val: 1.91 },
  { name: "Chatterbox (0.5B)", sub: "Published · 0.5B", kind: "oss", val: 1.96 },
  { name: "Seed-TTS (ByteDance)", sub: "Published · Frontier baseline", kind: "frontier", val: 2.25 },
  { name: "ElevenLabs Multilingual", sub: "Published · Frontier API", kind: "frontier", val: 3.15 },
];

// 4. MiniMax 21-language per-language results (N=50/lang = 1,050 clips)
const MINIMAX_LANGS = [
  {
    code: "ar",
    name: "Arabic",
    tier: "shared-14",
    kokoro8: false,
    metric: "CER",
    pErr: 0.46,
    pUtmos: 2.715,
    pSim: 0.9592,
    mErr: 0.42,
    mUtmos: 2.497,
    mSim: 0.9539,
    gt: 2.441,
  },
  {
    code: "uk",
    name: "Ukrainian",
    tier: "shared-14",
    kokoro8: false,
    metric: "WER",
    pErr: 0.75,
    pUtmos: 2.984,
    pSim: 0.9519,
    mErr: 0.75,
    mUtmos: 2.973,
    mSim: 0.9467,
    gt: 2.078,
  },
  {
    code: "en",
    name: "English",
    tier: "shared-14",
    kokoro8: true,
    metric: "WER",
    pErr: 1.03,
    pUtmos: 4.272,
    pSim: 0.9626,
    mErr: 0.68,
    mUtmos: 3.946,
    mSim: 0.9561,
    gt: 3.518,
  },
  {
    code: "es",
    name: "Spanish",
    tier: "shared-14",
    kokoro8: true,
    metric: "WER",
    pErr: 3.17,
    pUtmos: 3.222,
    pSim: 0.9451,
    mErr: 1.27,
    mUtmos: 3.14,
    mSim: 0.9622,
    gt: 3.098,
  },
  {
    code: "it",
    name: "Italian",
    tier: "shared-14",
    kokoro8: true,
    metric: "WER",
    pErr: 1.49,
    pUtmos: 3.132,
    pSim: 0.9781,
    mErr: 1.89,
    mUtmos: 2.763,
    mSim: 0.9796,
    gt: 2.247,
  },
  {
    code: "de",
    name: "German",
    tier: "shared-14",
    kokoro8: false,
    metric: "WER",
    pErr: 1.68,
    pUtmos: 3.101,
    pSim: 0.9461,
    mErr: 0.48,
    mUtmos: 2.841,
    mSim: 0.9467,
    gt: 2.126,
  },
  {
    code: "pt",
    name: "Portuguese",
    tier: "shared-14",
    kokoro8: true,
    metric: "WER",
    pErr: 3.91,
    pUtmos: 3.256,
    pSim: 0.974,
    mErr: 2.24,
    mUtmos: 3.068,
    mSim: 0.9687,
    gt: 2.558,
  },
  {
    code: "cs",
    name: "Czech",
    tier: "shared-14",
    kokoro8: false,
    metric: "WER",
    pErr: 4.6,
    pUtmos: 3.117,
    pSim: 0.9819,
    mErr: 5.04,
    mUtmos: 2.914,
    mSim: 0.9759,
    gt: 2.849,
  },
  {
    code: "hi",
    name: "Hindi",
    tier: "shared-14",
    kokoro8: true,
    metric: "CER",
    pErr: 5.44,
    pUtmos: 3.268,
    pSim: 0.9746,
    mErr: 4.92,
    mUtmos: 2.745,
    mSim: 0.9605,
    gt: 3.171,
  },
  {
    code: "fr",
    name: "French",
    tier: "shared-14",
    kokoro8: true,
    metric: "WER",
    pErr: 4.71,
    pUtmos: 3.225,
    pSim: 0.9428,
    mErr: 4.26,
    mUtmos: 2.876,
    mSim: 0.9402,
    gt: 2.198,
  },
  {
    code: "ru",
    name: "Russian",
    tier: "shared-14",
    kokoro8: false,
    metric: "WER",
    pErr: 5.35,
    pUtmos: 2.972,
    pSim: 0.9122,
    mErr: 5.35,
    mUtmos: 2.72,
    mSim: 0.9072,
    gt: 2.333,
  },
  {
    code: "zh",
    name: "Mandarin*",
    tier: "shared-14",
    kokoro8: true,
    metric: "CER",
    pErr: 1.42,
    pUtmos: 3.173,
    pSim: 0.9348,
    mErr: 0.75,
    mUtmos: 2.837,
    mSim: 0.9296,
    gt: 2.709,
  },
  {
    code: "ko",
    name: "Korean",
    tier: "shared-14",
    kokoro8: false,
    metric: "CER",
    pErr: 3.55,
    pUtmos: 3.256,
    pSim: 0.9745,
    mErr: 2.91,
    mUtmos: 2.811,
    mSim: 0.9751,
    gt: 2.429,
  },
  {
    code: "ja",
    name: "Japanese",
    tier: "shared-14",
    kokoro8: true,
    metric: "CER",
    pErr: 6.65,
    pUtmos: 3.309,
    pSim: 0.9535,
    mErr: 5.72,
    mUtmos: 2.871,
    mSim: 0.9473,
    gt: 2.937,
  },
  {
    code: "vi",
    name: "Vietnamese",
    tier: "flagship-7",
    kokoro8: false,
    metric: "CER",
    pErr: 0.37,
    pUtmos: 3.03,
    pSim: 0.9128,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.063,
  },
  {
    code: "id",
    name: "Indonesian",
    tier: "flagship-7",
    kokoro8: false,
    metric: "WER",
    pErr: 0.62,
    pUtmos: 2.891,
    pSim: 0.9583,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.321,
  },
  {
    code: "nl",
    name: "Dutch",
    tier: "flagship-7",
    kokoro8: false,
    metric: "WER",
    pErr: 1.21,
    pUtmos: 3.552,
    pSim: 0.9627,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.964,
  },
  {
    code: "tr",
    name: "Turkish",
    tier: "flagship-7",
    kokoro8: false,
    metric: "WER",
    pErr: 1.26,
    pUtmos: 3.415,
    pSim: 0.9428,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.871,
  },
  {
    code: "th",
    name: "Thai",
    tier: "flagship-7",
    kokoro8: false,
    metric: "CER",
    pErr: 5.03,
    pUtmos: 3.026,
    pSim: 0.961,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 3.146,
  },
  {
    code: "pl",
    name: "Polish",
    tier: "flagship-7",
    kokoro8: false,
    metric: "WER",
    pErr: 5.25,
    pUtmos: 2.485,
    pSim: 0.9461,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.363,
  },
  {
    code: "yue",
    name: "Cantonese*",
    tier: "flagship-7",
    kokoro8: false,
    metric: "CER",
    pErr: 2.06,
    pUtmos: 3.205,
    pSim: 0.9579,
    mErr: null,
    mUtmos: null,
    mSim: null,
    gt: 2.605,
  },
];

function renderSpeedChart(metric = "xrt") {
  const buttons = [
    ["xrt", "Speed (× RT ↑)"],
    ["ttfa", "First audio (ms ↓)"],
    ["size", "Disk size (MB ↓)"],
  ];
  $("speedSwitch").innerHTML = buttons
    .map(
      ([id, label]) => `<button data-metric="${id}" aria-pressed="${id === metric}">${label}</button>`,
    )
    .join("");

  const items = [...LOCAL_SPEED].sort((a, b) =>
    metric === "xrt" ? b.xrt - a.xrt : a[metric] - b[metric],
  );

  const vals = items.map((x) => x[metric]);
  const maxVal = Math.max(...vals);
  const useLog = metric !== "xrt"; // TTFA (14ms..2491ms) & Size (143..4959MB) span 30-180x

  $("speedChart").innerHTML = items
    .map((item) => {
      const v = item[metric];
      const pct = useLog ? (Math.log10(Math.max(v, 1)) / Math.log10(maxVal)) * 100 : (v / maxVal) * 100;
      const fmt =
        metric === "xrt"
          ? `${v.toFixed(1)}× RT`
          : metric === "ttfa"
            ? `${v >= 100 ? Math.round(v) : v.toFixed(1)} ms`
            : v >= 1000
              ? `${(v / 1000).toFixed(2)} GB`
              : `${Math.round(v)} MB`;
      const cls = item.kind === "pokka" ? "is-pokka" : item.kind === "pokka-mini" ? "is-pokka-mini" : "";
      return `<div class="bar-row ${cls}">
      <div class="bar-name"><span>${esc(item.name)}</span><small>${esc(item.sub)}</small></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, pct).toFixed(1)}%"></div></div>
      <div class="bar-val">${fmt}</div>
    </div>`;
    })
    .join("");

  $("speedCaption").textContent = {
    xrt: "Speed is measured in seconds of audio generated per second.",
    ttfa: "Log scale. Single-buffer models return audio when the sentence is complete.",
    size: "Log scale. Pokka includes its frontends and voices. Kokoro includes voices and needs additional language packages.",
  }[metric];
}

function renderLandscape(tierFilter = "all") {
  document
    .querySelectorAll("#landscapeTabs button")
    .forEach((btn) => btn.setAttribute("aria-pressed", String(btn.dataset.tier === tierFilter)));
  const rows = LANDSCAPE.filter(
    (r) => tierFilter === "all" || r.tier === tierFilter || (tierFilter !== "all" && r.tier === "pokka"),
  );
  $("landscapeBody").innerHTML = rows
    .map((r) => {
      const category = { pokka: "Pokka", api: "Hosted API", oss: "Open model" }[r.tier];
      const source = { measured: "M4 Pro", mixed: "Local speed, published WER", published: "Published" }[
        r.source
      ];
      return `<tr class="${r.tier === "pokka" ? "row-pokka" : ""}">
      <td>${esc(r.name)}<span class="model-sub">${esc(r.sub)}</span></td>
      <td>${category}</td>
      <td>${source}</td>
      <td>${esc(r.langs)}</td>
      <td class="num">${esc(r.footprint)}</td>
      <td class="num">${esc(r.ttfa)}</td>
      <td class="num">${esc(r.seedEn)}</td>
      <td class="num">${esc(r.seedZh)}</td>
      <td>${esc(r.streamClone)}</td>
      <td>${esc(r.license)}</td>
      <td class="num">${esc(r.cost)}</td>
    </tr>`;
    })
    .join("");
}

function renderSeedEnChart() {
  const maxVal = Math.max(...SEED_EN_CHART.map((x) => x.val));
  $("seedEnChart").innerHTML = SEED_EN_CHART.map((item) => {
    const pct = (item.val / maxVal) * 100;
    const cls =
      item.kind === "pokka"
        ? "is-pokka"
        : item.kind === "pokka-mini"
          ? "is-pokka-mini"
          : item.kind === "frontier"
            ? "is-frontier"
            : "";
    return `<div class="bar-row ${cls}">
      <div class="bar-name"><span>${esc(item.name)}</span><small>${esc(item.sub)}</small></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, pct).toFixed(1)}%"></div></div>
      <div class="bar-val">${item.val.toFixed(2)}%</div>
    </div>`;
  }).join("");
}

function renderMiniMax(filter = "all") {
  document
    .querySelectorAll("#mmTabs button")
    .forEach((btn) => btn.setAttribute("aria-pressed", String(btn.dataset.mm === filter)));
  const rows = MINIMAX_LANGS.filter((l) => {
    if (filter === "all") return true;
    if (filter === "shared-14") return l.tier === "shared-14";
    if (filter === "kokoro-8") return l.kokoro8;
    return l.tier === "flagship-7";
  });
  $("minimaxBody").innerHTML = rows
    .map(
      (l) => `<tr>
    <td><strong>${esc(l.name)}</strong> <span class="model-sub">${esc(l.code)} · ${esc(l.metric)}</span></td>
    <td class="num ${l.pErr <= 2.0 ? "best" : ""}">${l.pErr.toFixed(2)}%</td>
    <td class="num">${l.pUtmos.toFixed(3)}</td>
    <td class="num">${l.pSim.toFixed(4)}</td>
    <td class="num ${l.mErr !== null && l.mErr <= 2.0 ? "best" : ""}">${l.mErr === null ? "—" : l.mErr.toFixed(2) + "%"}</td>
    <td class="num">${l.mUtmos === null ? "—" : l.mUtmos.toFixed(3)}</td>
    <td class="num">${l.mSim === null ? "—" : l.mSim.toFixed(4)}</td>
    <td class="num">${l.gt.toFixed(3)}</td>
  </tr>`,
    )
    .join("");
}

/** @returns {undefined} */
export function bindReleaseCharts() {
  renderSpeedChart("xrt");
  $("speedSwitch").onclick = (e) => {
    const btn = e.target.closest("[data-metric]");
    if (btn) renderSpeedChart(btn.dataset.metric);
  };
  renderLandscape("all");
  $("landscapeTabs").onclick = (e) => {
    const btn = e.target.closest("[data-tier]");
    if (btn) renderLandscape(btn.dataset.tier);
  };
  renderSeedEnChart();
  renderMiniMax("all");
  $("mmTabs").onclick = (e) => {
    const btn = e.target.closest("[data-mm]");
    if (btn) renderMiniMax(btn.dataset.mm);
  };
}
