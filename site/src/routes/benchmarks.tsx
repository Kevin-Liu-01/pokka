import { createFileRoute } from "@tanstack/solid-router";
import { Link } from "@bgub/fig-tanstack-router";
import { bindReleaseCharts } from "../benchmarks/release.js";
import styles from "../benchmarks.css?url";
import {
  Explorer,
  PanelRows,
  StressRows,
  HardwareRows,
  CompactMatrix,
  Mismatches,
} from "../benchmarks/Explorer.jsx";

export const Route = createFileRoute("/benchmarks")({
  component: Benchmarks,
  head: () => ({
    meta: [
      { title: "Benchmarks · Pokka" },
      {
        name: "description",
        content:
          "Compare eight local speech models on English pronunciation, predicted naturalness, latency and memory. See Pokka hardware tests on M2 and M4 Pro.",
      },
    ],
    links: [{ rel: "stylesheet", href: styles, precedence: "page" }],
  }),
});
function Benchmarks() {
  return (
    <>
      <main bind={bindReleaseCharts}>
        <section class="wrap bench-hero" id="panel">
          <h1>Benchmarks</h1>
          <div class="bench-intro">
            <p>
              Eight local speech models, 30 English sentences each. Timed on an Apple M4 Pro with 48 GB
              of memory.
            </p>
          </div>
          <div id="explorer">
            <Explorer />
            <div class="panel-files">
              <details>
                <summary>All results and test method</summary>
                <div class="table-wrap" tabindex={0} role="region" aria-label="English model results">
                  <table class="data-table">
                    <thead>
                      <tr>
                        <th>Model / preset</th>
                        <th>Params</th>
                        <th>Languages</th>
                        <th>UTMOS22</th>
                        <th>WER</th>
                        <th>Pronunciation</th>
                        <th>Speed</th>
                        <th>First audio</th>
                        <th>P95</th>
                        <th>Peak RAM</th>
                        <th>Output</th>
                      </tr>
                    </thead>
                    <tbody id="panelRows">
                      <PanelRows />
                    </tbody>
                  </table>
                </div>
                <ul class="sources-list">
                  <li>
                    A model is on the Pareto frontier if no other visible model matches or beats both of
                    its scores and beats at least one. The steps show the best observed Y value among
                    models meeting each X threshold. A flat stretch means relaxing the threshold buys no
                    improvement. The comparison uses point estimates.
                  </li>
                  <li>
                    Language counts link to the published model or implementation. Pocket TTS counts
                    separate language checkpoints. English accents count once. The pronunciation test
                    uses 24 extra prompts.
                  </li>
                  <li>
                    One preset per model, two warm-ups, then one pass over 30 short English sentences in
                    a fresh process per model. M4 Pro, 48 GB. All runs include text processing. Model
                    loading, disk writes and speaker playback are excluded. The separate release
                    benchmarks below use different prompts and settings.
                  </li>
                  <li>
                    Speed is the median of audio seconds divided by synthesis seconds per sentence. First
                    audio measures time to the first nonempty PCM buffer. Single-buffer engines return
                    the entire sentence. Streaming means multiple buffers in this test. The 95th
                    percentile uses 30 observations.
                  </li>
                  <li>
                    UTMOS22 Strong predicts naturalness on a 1–5 scale. We score each clip at 16 kHz and
                    average across prompts. The 95% intervals resample sentences 10,000 times with
                    replacement. They capture prompt variation for this voice only. No human ratings were
                    collected.
                  </li>
                  <li>
                    Word error rate (WER) counts insertions, substitutions and deletions from Whisper
                    large-v3-turbo against 354 reference words. We ignore punctuation and case and treat
                    “10” and “ten” alike. Recognition errors can affect the score. A single edit changes
                    WER by 0.28 percentage points.
                  </li>
                  <li>
                    Parameter counts use the model families’ nominal sizes. Components counted vary by
                    publisher. Pokka reports the backbone, excluding its vocoder and voice encoder. Peak
                    RSS measures resident process memory, including the runtime. GPU allocations may be
                    missing.
                  </li>
                </ul>
              </details>
              <a href="/benchmarks/panel.zip" download>
                Download CSV &amp; scripts
              </a>
            </div>
          </div>
        </section>

        <section id="pronunciation" class="wrap">
          <h2>Pronunciation stress test</h2>
          <p class="section-lead">
            Each model read 24 extra sentences, including “The final reading was 0.006 volts.” Scores
            count exact transcript matches, with four sentences per category.
          </p>
          <div
            class="table-wrap"
            tabindex={0}
            role="region"
            aria-label="Pronunciation matches by category"
          >
            <table class="data-table results">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Total</th>
                  <th>Numbers</th>
                  <th>Money</th>
                  <th>Time and dates</th>
                  <th>Units</th>
                  <th>Abbreviations</th>
                  <th>Unusual spellings</th>
                </tr>
              </thead>
              <tbody id="stressRows">
                <StressRows />
              </tbody>
            </table>
          </div>
          <p class="note">
            Whisper transcribed each recording. We normalized spelling, dates, units and amounts and
            accepted “key” for “quay.” The recognizer can introduce errors or miss a mispronunciation.
          </p>
          <details>
            <summary>Sentences that differed</summary>
            <div class="table-wrap" tabindex={0} role="region" aria-label="All transcript differences">
              <table class="data-table differences">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Input</th>
                    <th>Whisper transcript</th>
                  </tr>
                </thead>
                <tbody id="mismatches">
                  <Mismatches />
                </tbody>
              </table>
            </div>
          </details>
        </section>

        <section id="hardware" class="wrap">
          <h2>Hardware matrix</h2>
          <p class="section-lead">
            Pokka and Mini used the same Q8 bundles, English voice and 30 sentences on both machines.
            Speed and first audio are medians.
          </p>
          <div class="table-wrap" tabindex={0} role="region" aria-label="Pokka hardware measurements">
            <table class="data-table results">
              <thead>
                <tr>
                  <th colspan={2} scope="colgroup">
                    System
                  </th>
                  <th colspan={3} scope="colgroup">
                    Pokka
                  </th>
                  <th colspan={3} scope="colgroup">
                    Pokka Mini
                  </th>
                </tr>
                <tr>
                  <th>Device</th>
                  <th>Backend</th>
                  <th>Speed</th>
                  <th>First audio</th>
                  <th>Peak RAM</th>
                  <th>Speed</th>
                  <th>First audio</th>
                  <th>Peak RAM</th>
                </tr>
              </thead>
              <tbody id="hardwareRows">
                <HardwareRows />
              </tbody>
            </table>
          </div>
          <table id="smallMatrix" class="data-table" aria-label="Pokka hardware measurements">
            <thead>
              <tr>
                <th>Model</th>
                <th>Speed</th>
                <th>Start (ms)</th>
                <th>RAM (MiB)</th>
              </tr>
            </thead>
            <CompactMatrix />
          </table>
          <p class="note">
            M4 Pro runs macOS with 48 GB. Native wgpu uses Metal under the hood. The M2 Air runs Arch
            Linux with 24 GB. Its second run pins four workers to the performance cores. Peak RAM
            measures process RSS and can omit GPU allocations.
          </p>
        </section>

        <section id="local-speed" class="wrap">
          <h2>Release speed tests</h2>
          <p class="section-lead">
            These earlier M4 Pro runs used five prompts and include the smaller web bundles.
          </p>
          <div class="chart-box">
            <div class="split">
              <div id="speedSwitch" class="switch" role="group" aria-label="Select speed metric"></div>
            </div>
            <div id="speedChart" class="bar-list"></div>
            <p id="speedCaption" class="note"></p>
          </div>

          <details>
            <summary>Metal kernel measurements</summary>
            <p class="note">
              Pokka Q8 decodes a frame in 2,078 µs (189 GB/s) on the 16-core M4 Pro GPU. Voice encoding
              takes 7.6 ms. The optional Q4 bundle is 312 MB and reached 31.2× real time with first audio
              in 34.3 ms.
            </p>
          </details>
        </section>

        <section id="landscape" class="wrap">
          <h2>Local models and hosted APIs</h2>
          <p class="section-lead">
            Local latency measures synthesis. Hosted latency includes the network. Published scores use
            different hardware and test sets.
          </p>
          <div id="landscapeTabs" class="tabs" role="group" aria-label="Filter model category">
            <button data-tier="all" aria-pressed="true">
              All models (14)
            </button>
            <button data-tier="oss" aria-pressed="false">
              Open models
            </button>
            <button data-tier="api" aria-pressed="false">
              Pokka and APIs
            </button>
          </div>

          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Category</th>
                  <th>Source</th>
                  <th>Languages</th>
                  <th class="num">Size / Host</th>
                  <th class="num">TTFA</th>
                  <th class="num">Seed EN WER ↓</th>
                  <th class="num">Seed ZH CER ↓</th>
                  <th>Streaming / Cloning</th>
                  <th>License</th>
                  <th class="num">API Cost</th>
                </tr>
              </thead>
              <tbody id="landscapeBody"></tbody>
            </table>
          </div>
          <p class="note">
            *Kokoro needs separate language frontends. †We tested Kokoro with fixed voices. ‡Pocket TTS
            reports a range across evaluations. Our Seed-TTS results use 200 prompts per language.
            Published scores use the authors’ splits.
          </p>
        </section>

        <section id="seed-quality" class="wrap">
          <h2>Voice cloning and studio speech</h2>
          <p class="section-lead">
            Seed-TTS-Eval tests cloning with unseen speakers in English and Mandarin. The studio test
            uses fixed English voices.
          </p>
          <div class="chart-box">
            <div class="split">
              <h3>Seed-TTS-Eval English WER (% ↓)</h3>
              <small>Pokka and Kokoro measured locally, other results from published reports</small>
            </div>
            <div id="seedEnChart" class="bar-list"></div>
          </div>

          <div class="two-col">
            <div>
              <h3>English studio speech · 50 sentences</h3>
              <div class="table-wrap">
                <table class="data-table" style={{ minWidth: "460px" }}>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th class="num">All-50 WER</th>
                      <th class="num">Clean-45</th>
                      <th class="num">UTMOS22</th>
                      <th class="num">HNR</th>
                      <th class="num">Curv ↓</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr class="row-pokka">
                      <td>
                        Pokka (<code>pokka-q8</code>)
                      </td>
                      <td class="num">1.32%</td>
                      <td class="num">0.81%</td>
                      <td class="num best">4.325</td>
                      <td class="num best">11.85 dB</td>
                      <td class="num best">12.25 ¢</td>
                    </tr>
                    <tr class="row-pokka">
                      <td>
                        Pokka Mini (<code>pokka-mini-q8</code>)
                      </td>
                      <td class="num">1.20%</td>
                      <td class="num best">0.54%</td>
                      <td class="num">4.061</td>
                      <td class="num">10.59 dB</td>
                      <td class="num">15.46 ¢</td>
                    </tr>
                    <tr class="row-pokka">
                      <td>
                        Pokka Mini Web (<code>143 MB</code>)
                      </td>
                      <td class="num best">1.08%</td>
                      <td class="num best">0.40%</td>
                      <td class="num">4.027</td>
                      <td class="num">10.55 dB</td>
                      <td class="num">15.61 ¢</td>
                    </tr>
                    <tr>
                      <td>Kokoro-82M (MLX BF16)</td>
                      <td class="num best">0.84%</td>
                      <td class="num">0.67%</td>
                      <td class="num best">4.398</td>
                      <td class="num best">11.96 dB</td>
                      <td class="num">14.45 ¢</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3>Voice cloning · 200 clips per language</h3>
              <div class="table-wrap">
                <table class="data-table" style={{ minWidth: "460px" }}>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th class="num">EN WER</th>
                      <th class="num">EN UTMOS</th>
                      <th class="num">ZH CER</th>
                      <th class="num">Mean SIM</th>
                      <th class="num">Caps</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr class="row-pokka">
                      <td>
                        Pokka (<code>pokka-q8</code>)
                      </td>
                      <td class="num best">1.40%</td>
                      <td class="num best">4.083</td>
                      <td class="num">2.65%</td>
                      <td class="num best">0.9338</td>
                      <td class="num">1 (0 EN)</td>
                    </tr>
                    <tr class="row-pokka">
                      <td>
                        Pokka Mini (<code>pokka-mini-q8</code>)
                      </td>
                      <td class="num best">1.49%</td>
                      <td class="num">3.882</td>
                      <td class="num">2.22%</td>
                      <td class="num">0.9238</td>
                      <td class="num best">0</td>
                    </tr>
                    <tr>
                      <td>Kokoro-82M (fixed voice)</td>
                      <td class="num">1.91%</td>
                      <td class="num">4.502</td>
                      <td class="num best">1.70%</td>
                      <td class="num">N/A</td>
                      <td class="num">N/A</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <p class="note">
                Reference Common Voice EN clips average <code>3.531</code> UTMOS22; Pokka lifts cloned
                speech to <code>4.083</code> (<code>+0.552</code>) while preserving speaker identity (
                <code>0.9305</code> EN / <code>0.9371</code> ZH WavLM SIM). <code>test-zh</code> is
                scored with official Seed-TTS-Eval <code>paraformer-zh</code>.
              </p>
            </div>
          </div>
        </section>

        <section id="multilingual" class="wrap">
          <h2>21-language MiniMax zero-shot benchmark</h2>
          <p class="section-lead">
            Each language uses 50 clips with native reference voices. Pokka covered 21 languages and Mini
            covered 14.
          </p>
          <div id="mmTabs" class="tabs" role="group" aria-label="Filter languages">
            <button data-mm="all" aria-pressed="true">
              All languages (21)
            </button>
            <button data-mm="shared-14" aria-pressed="false">
              Shared with Mini (14)
            </button>
            <button data-mm="kokoro-8" aria-pressed="false">
              Shared with Kokoro (8)
            </button>
            <button data-mm="flagship-7" aria-pressed="false">
              Pokka only (7)
            </button>
          </div>

          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Language</th>
                  <th class="num">Pokka Err ↓</th>
                  <th class="num">Pokka UTMOS</th>
                  <th class="num">Pokka SIM</th>
                  <th class="num">Mini Err ↓</th>
                  <th class="num">Mini UTMOS</th>
                  <th class="num">Mini SIM</th>
                  <th class="num">GT Ref UTMOS</th>
                </tr>
              </thead>
              <tbody id="minimaxBody"></tbody>
            </table>
          </div>
          <p class="note">
            *Mandarin (<code>zh</code>) is scored with official <code>funasr/paraformer-zh</code> (
            <code>1.42%</code> Pokka, <code>0.75%</code> Mini) and Cantonese (<code>yue</code>) with{" "}
            <code>FunAudioLLM/SenseVoiceSmall</code> (<code>language="yue"</code>: <code>2.06%</code> CER
            / <code>1.29%</code> Jyutping PER after adding <code>normalize_yue</code> and the{" "}
            <code>110</code>-token Cantonese chunk budget). On the remaining 4 Pokka languages outside
            MiniMax (<code>N=24</code>, 0 caps): Swedish <code>0.00%</code> WER (<code>3.569</code>{" "}
            UTMOS), Urdu <code>1.23%</code> (<code>3.554</code>), Persian <code>5.95%</code> (
            <code>3.638</code>), Bengali <code>3.301</code> UTMOS / <code>0.9511</code> SIM. Native
            non-English GT references average <code>2.640</code> UTMOS22; Pokka reaches{" "}
            <code>3.172</code> while keeping <code>0.9539</code> speaker similarity.
          </p>
        </section>

        <section id="methodology" class="wrap">
          <h2>Methodology &amp; sources</h2>
          <p class="section-lead">
            Full raw tables and reproduction instructions live in{" "}
            <a href="https://github.com/bgub/pokka/blob/main/docs/benchmarks.md">
              <code>docs/benchmarks.md</code>
            </a>
            .
          </p>
          <ul class="sources-list">
            <li>
              <strong>Local hardware &amp; stack:</strong> Apple M4 Pro (16-core GPU, 48 GB), pure-Rust{" "}
              <code>pokka._native</code> (<code>mimi_chunk_frames=4</code>, <code>temp=0.25</code>),
              isolated subprocess timing. Scoring: <code>mlx-community/whisper-large-v3-turbo</code>{" "}
              (general multilingual), <code>funasr/paraformer-zh</code> (Mandarin <code>zh</code>),{" "}
              <code>FunAudioLLM/SenseVoiceSmall</code> (Cantonese <code>yue</code>),{" "}
              <code>tarepan/SpeechMOS:v1.2.0</code> (UTMOS22-strong), Praat HNR &amp; pitch curvature,{" "}
              <code>microsoft/wavlm-base-plus-sv</code> cosine similarity.
            </li>
            <li>
              <strong>Qwen3-TTS &amp; MiniMax / Seed-TTS / F5-TTS:</strong> Qwen3-TTS Technical Report (
              <a href="https://arxiv.org/abs/2601.15621">arXiv:2601.15621</a>) Seed-TTS test set tables.
            </li>
            <li>
              <strong>Fun-CosyVoice 3 (0.5B RL):</strong> Alibaba Tongyi Lab official ModelScope /
              CosyVoice 3 Seed-TTS evaluation tables.
            </li>
            <li>
              <strong>VoxCPM2 (2B):</strong> OpenBMB VoxCPM2 technical report &amp; release benchmarks
              (Apache-2.0, 30 languages).
            </li>
            <li>
              <strong>Kyutai Pocket-TTS (100M) &amp; Chatterbox (0.5B):</strong> Official model cards and
              MIT-licensed releases; Pocket-TTS CPU speed measured directly on our M4 Pro.
            </li>
            <li>
              <strong>Frontier API latency &amp; pricing:</strong> ElevenLabs, Cartesia, and OpenAI
              public pricing docs and third-party end-to-end streaming TTFA evaluations (Coval /
              Artificial Analysis).
            </li>
          </ul>
        </section>
      </main>

      <footer class="wrap split">
        <span>Pokka 1.0 by Ben Gubler · Apache-2.0</span>
        <Link to="/">Listening Room</Link>
        <Link to="/demo">Live demo</Link>
        <a href="https://github.com/bgub/pokka">GitHub</a>
        <a href="https://huggingface.co/bgub/pokka">Hugging Face</a>
        <a href="#top">Back to top</a>
      </footer>
    </>
  );
}
