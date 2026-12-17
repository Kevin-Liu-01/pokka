import { useCallback, useStableEvent, useState } from "@bgub/fig";
import { on } from "@bgub/fig-dom";
import { Select } from "../components/Select";
import { LANGUAGES } from "../languages";
import { createFileRoute } from "@tanstack/solid-router";
import { Link } from "@bgub/fig-tanstack-router";
import { bindSynthesizer } from "../synthesizer.js";
import styles from "../demo.css?url";

export const Route = createFileRoute("/demo")({
  component: Demo,
  head: () => ({
    meta: [
      { title: "Live Browser Demo — Pokka Mini 1.0 (WebGPU + WASM)" },
      {
        name: "description",
        content:
          "Try Pokka Mini 1.0 directly in your browser. 100% on-device multilingual text to speech powered by pure Rust WebGPU and WebAssembly SIMD128 — zero servers, works on desktop and mobile.",
      },
    ],
    links: [{ rel: "stylesheet", href: styles, precedence: "page" }],
  }),
});
const languages = Object.fromEntries(LANGUAGES.map((l) => [l.code, l.label]));
const engines = { webgpu: "WebGPU (GPU · fastest)", cpu: "WASM SIMD128 (CPU)" };

function Demo() {
  const [language, setLanguage] = useState(LANGUAGES[0]);
  const [voiceIndex, setVoiceIndex] = useState("0");
  const [backend, setBackend] = useState("webgpu");
  const [text, setText] = useState(language.samples[0].text);
  // Portuguese shares a voice ID between two varieties, so ID alone is ambiguous.
  const voice = language.voices[Number(voiceIndex)];
  const voices = Object.fromEntries(language.voices.map((v, i) => [String(i), v.label]));
  function chooseLanguage(code: string) {
    const next = LANGUAGES.find((l) => l.code === code)!;
    setLanguage(next);
    setVoiceIndex("0");
    setText(next.samples[0].text);
  }

  const getSettings = useStableEvent(() => ({
    lang: language.code,
    voice: voice.id,
    variety: "variety" in voice ? voice.variety : "",
    backend,
  }));
  const mount = useCallback(
    (node: HTMLElement, signal: AbortSignal): undefined => {
      bindSynthesizer(node, signal, getSettings, () => setBackend("cpu"));
    },
    [getSettings],
  );

  return (
    <>
      <main bind={mount}>
        <section class="wrap demo-hero">
          <h1>
            Try Pokka Mini
            <br />
            in your browser
          </h1>
          <p>
            Type any text in 14 languages and hear it stream directly on your device — powered by pure
            Rust WebGPU and WebAssembly SIMD128. Nothing is sent to a server.
          </p>
          <div class="runtime-strip">
            <span id="badgeGpu" class="badge">
              <span class="dot"></span>Checking WebGPU…
            </span>
            <span id="badgeSimd" class="badge">
              <span class="dot"></span>Checking WebAssembly…
            </span>
            <span class="badge accent">
              <span class="dot"></span>132 MB weights · cached locally
            </span>
          </div>
        </section>

        <section class="wrap demo-section">
          <div class="demo-studio">
            <div class="load-banner">
              <div class="load-copy">
                <strong id="loadTitle">One-time 132 MB download from Hugging Face</strong>
                <small id="loadSub">
                  Cached in your browser for instant offline reuse. Or just press Speak below to load and
                  play automatically.
                </small>
                <div id="progressWrap" class="progress-track" hidden>
                  <div id="progressFill" class="progress-fill"></div>
                </div>
              </div>
              <div class="load-actions">
                <button id="btnLoad" type="button" class="btn-secondary">
                  Load Pokka Mini (132 MB)
                </button>
                <button id="btnClearCache" type="button" class="btn-ghost" hidden>
                  Clear cache
                </button>
              </div>
            </div>

            <div class="composer-controls">
              <div class="field">
                <label for="langSelect-field-trigger">Language</label>
                <div class="select" id="langSelect">
                  <Select
                    id="langSelect"
                    label="Language"
                    items={languages}
                    value={language.code}
                    onChange={chooseLanguage}
                  />
                </div>
              </div>
              <div class="field">
                <label for="voiceSelect-field-trigger">Studio voice</label>
                <div class="select" id="voiceSelect">
                  <Select
                    id="voiceSelect"
                    label="Studio voice"
                    items={voices}
                    value={voiceIndex}
                    onChange={setVoiceIndex}
                  />
                </div>
              </div>
              <div class="field">
                <label for="backendSelect-field-trigger">Engine</label>
                <div class="select" id="backendSelect">
                  <Select
                    id="backendSelect"
                    label="Engine"
                    items={engines}
                    value={backend}
                    onChange={setBackend}
                  />
                </div>
              </div>
              <div class="field">
                <label for="tempInput">Temperature</label>
                <input id="tempInput" type="number" value="0.25" step="0.05" min="0" max="1" />
              </div>
            </div>

            <div id="presetBar" class="preset-bar">
              <span class="preset-label">Try a prompt:</span>
              {language.samples.map((sample) => (
                <button
                  type="button"
                  key={sample.label}
                  class={sample.text === text ? "chip active" : "chip"}
                  mix={on("click", () => setText(sample.text))}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <textarea
              id="textInput"
              value={text}
              mix={on("input", (e) => setText((e.currentTarget as HTMLTextAreaElement).value))}
              class="text-input"
              rows={4}
              aria-label="Text to speak"
              placeholder="Type anything you want Pokka Mini to say…"
            ></textarea>

            <div class="action-bar">
              <div class="btn-group">
                <button id="btnSpeak" type="button" class="btn-primary">
                  <svg viewBox="0 0 20 20" aria-hidden="true">
                    <path fill="currentColor" stroke="none" d="M6 4.5 16 10 6 15.5z" />
                  </svg>
                  Speak
                </button>
                <button id="btnStop" type="button" class="btn-secondary" disabled>
                  Stop
                </button>
              </div>
              <small>
                Tip: press <kbd>⌘</kbd>/<kbd>Ctrl</kbd> + <kbd>Enter</kbd> to speak · 24 kHz streaming
                PCM
              </small>
            </div>

            <div class="monitor">
              <div class="monitor-top">
                <span id="monitorStatus" class="monitor-status">
                  Ready — press Speak to load Pokka Mini and stream audio.
                </span>
              </div>
              <canvas id="waveCanvas" aria-hidden="true"></canvas>
              <div id="replayBar" class="replay-bar" hidden>
                <audio id="replayAudio" controls></audio>
                <a
                  id="downloadWav"
                  class="btn-secondary"
                  download="pokka-mini-browser.wav"
                  style={{ minHeight: "38px", fontSize: ".85rem" }}
                >
                  Download WAV
                </a>
              </div>
              <div class="metrics-grid">
                <div class="metric">
                  <div class="metric-k">First audio (TTFA)</div>
                  <div id="statTtfa" class="metric-v hi">
                    —
                  </div>
                </div>
                <div class="metric">
                  <div class="metric-k">Speed</div>
                  <div id="statSpeed" class="metric-v">
                    —
                  </div>
                </div>
                <div class="metric">
                  <div class="metric-k">Audio length</div>
                  <div id="statDur" class="metric-v">
                    —
                  </div>
                </div>
                <div class="metric">
                  <div class="metric-k">Active engine</div>
                  <div id="statBackend" class="metric-v">
                    —
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="compat-grid">
            <article class="compat-card">
              <h3>Desktop &amp; mobile WebGPU</h3>
              <p>
                Runs on GPU in Chrome, Edge, Brave, macOS Safari 26+, and{" "}
                <strong>iPhone / iPad Safari on iOS 26+</strong> using WGSL compute shaders compiled from
                the same Rust core as native Metal.
              </p>
            </article>
            <article class="compat-card">
              <h3>Universal WASM fallback</h3>
              <p>
                On older iPhones (iOS 16.4–18), Firefox, or devices without WebGPU, Pokka Mini
                automatically runs on WebAssembly SIMD128 inside a background Web Worker so the page
                stays responsive.
              </p>
            </article>
            <article class="compat-card">
              <h3>Need 25 languages &amp; voice cloning?</h3>
              <p>
                The slim browser bundle omits the Mimi encoder to stay at 132 MB. Install locally with
                Python (<code>pip install pokka-tts</code>) for 75× RT Metal, 40× RT CPU, all 25
                languages, and 5-second voice cloning.
              </p>
            </article>
          </div>
        </section>
      </main>

      <footer class="wrap split">
        <span>Pokka 1.0 by Ben Gubler · Apache-2.0</span>
        <Link to="/">Home</Link>
        <Link to="/benchmarks">Benchmarks</Link>
        <a href="https://github.com/bgub/pokka">GitHub</a>
        <a href="https://huggingface.co/bgub/pokka">Hugging Face</a>
      </footer>
    </>
  );
}
