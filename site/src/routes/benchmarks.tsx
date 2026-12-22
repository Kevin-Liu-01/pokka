import { createFileRoute } from "@tanstack/solid-router";
import styles from "../benchmarks.css?url";
import { LanguageRows, Languages } from "../benchmarks/Languages";
import {
  Bars,
  CompactMatrix,
  EnglishRows,
  HardwareRows,
  Mismatches,
  PanelRows,
  StressRows,
} from "../benchmarks/Tables.jsx";

export const Route = createFileRoute("/benchmarks")({
  component: Benchmarks,
  head: () => ({
    meta: [
      { title: "Benchmarks · Pokka" },
      {
        name: "description",
        content:
          "Pokka’s accuracy in 24 languages, with samples in all 25, plus speed, latency and English quality against seven other local speech models.",
      },
    ],
    links: [{ rel: "stylesheet", href: styles, precedence: "page" }],
  }),
});

function Benchmarks() {
  return (
    <main>
      <section id="languages" class="wrap bench-hero">
        <h1>
          One model,
          <br />
          25 languages
        </h1>
        <p class="section-lead">
          How clearly each model speaks, and how closely it matches the voice it clones. Pick a language
          to listen.
        </p>
        <Languages />
      </section>

      <section id="speed" class="wrap">
        <h2>Speech starts in 11 milliseconds</h2>
        <p class="section-lead">Eight local models, the same 30 English sentences, one M4 Pro.</p>
        <div class="bar-charts">
          <div>
            <h3>Time to first audio</h3>
            <p>Lower is better</p>
            <Bars metric="ttfa" lowest />
          </div>
          <div>
            <h3>Speed vs. real time</h3>
            <p>Higher is better</p>
            <Bars metric="xrt" />
          </div>
        </div>
        <p class="note">“Full sentence” models return nothing until the whole sentence is ready.</p>
      </section>

      <section id="cloning" class="wrap">
        <h2>Voice cloning</h2>
        <p class="section-lead">
          400 English and Mandarin speakers. A voice match of 1 is identical to the original.
        </p>
        <div class="table-wrap" tabindex={0} role="region" aria-label="Voice cloning results">
          <table class="data-table simple">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Voice match, English</th>
                <th class="num">Voice match, Mandarin</th>
                <th class="num">English word errors</th>
                <th class="num">Mandarin character errors</th>
              </tr>
            </thead>
            <tbody>
              <tr class="row-pokka">
                <th scope="row">Pokka</th>
                <td class="num best">0.931</td>
                <td class="num best">0.937</td>
                <td class="num best">1.40%</td>
                <td class="num">2.65%</td>
              </tr>
              <tr class="row-pokka">
                <th scope="row">Pokka Mini</th>
                <td class="num">0.917</td>
                <td class="num">0.930</td>
                <td class="num">1.49%</td>
                <td class="num">2.22%</td>
              </tr>
              <tr>
                <th scope="row">Kokoro</th>
                <td class="num">Can’t clone</td>
                <td class="num">Can’t clone</td>
                <td class="num">1.91%</td>
                <td class="num best">1.70%</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section id="english" class="wrap">
        <h2>English quality</h2>
        <p class="section-lead">
          Kokoro scores highest for naturalness. Both Pokka models match it on word errors.
        </p>
        <div class="table-wrap" tabindex={0} role="region" aria-label="English quality results">
          <table class="data-table simple">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Naturalness (UTMOS)</th>
                <th class="num">Word errors</th>
                <th class="num">Hard sentences</th>
              </tr>
            </thead>
            <tbody>
              <EnglishRows />
            </tbody>
          </table>
        </div>
        <p class="note">UTMOS predicts how listeners would rate the audio, from 1 to 5.</p>
      </section>

      <section id="full-results" class="wrap">
        <h2>Full results</h2>
        <p class="section-lead">
          See <a href="https://github.com/bgub/pokka/blob/main/docs/benchmarks.md">the benchmark docs</a>{" "}
          or{" "}
          <a href="/benchmarks/panel.zip" download>
            download the English data
          </a>
          .
        </p>
        <div class="disclosures">
          <details>
            <summary>Every language</summary>
            <div class="table-wrap" tabindex={0} role="region" aria-label="Results by language">
              <table class="data-table minimax">
                <thead>
                  <tr>
                    <th rowspan={2}>Language</th>
                    <th colspan={5} scope="colgroup" class="num">
                      Errors
                    </th>
                    <th colspan={4} scope="colgroup" class="num col-start">
                      Voice match
                    </th>
                    <th colspan={6} scope="colgroup" class="num col-start">
                      UTMOS
                    </th>
                  </tr>
                  <tr>
                    <th class="num">Pokka</th>
                    <th class="num">Mini</th>
                    <th class="num">Qwen3</th>
                    <th class="num">Pocket</th>
                    <th class="num">Kokoro</th>
                    <th class="num col-start">Pokka</th>
                    <th class="num">Mini</th>
                    <th class="num">Qwen3</th>
                    <th class="num">Pocket</th>
                    <th class="num col-start">Pokka</th>
                    <th class="num">Mini</th>
                    <th class="num">Qwen3</th>
                    <th class="num">Pocket</th>
                    <th class="num">Kokoro</th>
                    <th class="num">Native</th>
                  </tr>
                </thead>
                <tbody>
                  <LanguageRows />
                </tbody>
              </table>
            </div>
            <p class="note">
              Twenty-one languages use 50 MiniMax prompts and one female reference speaker each. Every
              model reads them three times, except Kokoro, which reads them once. Swedish, Urdu, Persian
              and Bengali use 24 clips. Whisper large-v3-turbo transcribes most languages, with
              paraformer-zh for Mandarin and SenseVoiceSmall for Cantonese. Bengali has no reliable
              transcription baseline, so we don’t score its errors. Persian works in Pokka Mini but was
              only tested in Pokka.
            </p>
            <p class="note">
              A clip that runs into the length limit is scored by how long that limit is, so these
              results leave such clips out. Counting them, Qwen3-TTS averages 11.92% errors across its
              ten languages instead of 3.07%, and Pokka 3.33% instead of 3.20%. Qwen3-TTS 0.6B Base ran
              at BF16 on an NVIDIA A100. The English tests below use its 8-bit CustomVoice version on the
              M4 Pro.
            </p>
          </details>
          <details>
            <summary>All eight models in English</summary>
            <div class="table-wrap" tabindex={0} role="region" aria-label="English model results">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Model / preset</th>
                    <th>Params</th>
                    <th>Languages</th>
                    <th>UTMOS22</th>
                    <th>WER</th>
                    <th>Hard sentences</th>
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
          </details>
          <details>
            <summary>Hard sentences by category</summary>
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
              Four sentences per category, counting exact transcript matches. Whisper can introduce
              errors or miss a mispronunciation. We replaced one sentence after the first run because
              Whisper misheard its ending, then reran all 24 on every model.
            </p>
          </details>
          <details>
            <summary>Hard sentences that differed</summary>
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
          <details>
            <summary>Pokka on other hardware</summary>
            <div
              class="table-wrap hardware"
              tabindex={0}
              role="region"
              aria-label="Pokka hardware measurements"
            >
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
          </details>
          <details>
            <summary>How we tested</summary>
            <ul class="sources-list">
              <li>
                The home page speeds (75× for Mini, 25× for Pokka) come from a separate release test with
                five prompts on the same Mac. Pokka ran Q8 weights and Kokoro ran BF16.
              </li>
              <li>
                Language counts link to the published model or implementation. Pocket TTS counts separate
                language checkpoints. English accents count once. The hard-sentence test uses 24 extra
                prompts.
              </li>
              <li>
                One preset per model, two warm-ups, then one pass over 30 short English sentences in a
                fresh process per model. M4 Pro, 48 GB. All runs include text processing. Model loading,
                disk writes and speaker playback are excluded.
              </li>
              <li>
                Speed is the median of audio seconds divided by synthesis seconds per sentence. First
                audio measures time to the first nonempty PCM buffer. Single-buffer engines return the
                entire sentence. Streaming means multiple buffers in this test. The 95th percentile uses
                30 observations.
              </li>
              <li>
                UTMOS22 Strong predicts naturalness on a 1–5 scale. We score each clip at 16 kHz and
                average across prompts. The 95% intervals resample sentences 10,000 times with
                replacement. They capture prompt variation for this voice only. No human ratings were
                collected.
              </li>
              <li>
                Word error rate (WER) counts insertions, substitutions and deletions from Whisper
                large-v3-turbo against 354 reference words. We ignore punctuation and case and treat “10”
                and “ten” alike. Recognition errors can affect the score. A single edit changes WER by
                0.28 percentage points.
              </li>
              <li>
                Parameter counts use the model families’ nominal sizes. Components counted vary by
                publisher. Pokka reports the backbone, excluding its vocoder and voice encoder. Peak RSS
                measures resident process memory, including the runtime. GPU allocations may be missing.
              </li>
              <li>
                <strong>Local hardware &amp; stack:</strong> Apple M4 Pro (16-core GPU, 48 GB), pure-Rust{" "}
                <code>pokka._native</code> (<code>mimi_chunk_frames=4</code>, <code>temp=0.25</code>),
                isolated subprocess timing. Scoring: <code>mlx-community/whisper-large-v3-turbo</code>{" "}
                (general multilingual), <code>funasr/paraformer-zh</code> (Mandarin <code>zh</code>),{" "}
                <code>FunAudioLLM/SenseVoiceSmall</code> (Cantonese <code>yue</code>),{" "}
                <code>tarepan/SpeechMOS:v1.2.0</code> (UTMOS22-strong), Praat HNR &amp; pitch curvature,{" "}
                <code>microsoft/wavlm-base-plus-sv</code> cosine similarity.
              </li>
            </ul>
          </details>
        </div>
      </section>
    </main>
  );
}
