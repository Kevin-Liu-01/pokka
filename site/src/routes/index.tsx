import { createFileRoute } from "@tanstack/solid-router";
import { Link } from "@bgub/fig-tanstack-router";
import { bindPlayer } from "../player.js";

export const Route = createFileRoute("/")({
  component: ListeningRoom,
  head: () => ({
    meta: [
      { title: "Pokka — Local text to speech in 25 languages" },
      {
        name: "description",
        content:
          "Stream speech in 25 languages on your device. Clone a voice from five seconds of audio or choose from 40 studio voices. Hear Pokka, Pokka Mini and Kokoro-82M side by side.",
      },
    ],
  }),
});
function ListeningRoom() {
  return (
    <>
      <main bind={bindPlayer}>
        <section class="wrap hero">
          <div class="intro">
            <h1>
              Text to speech
              <br />
              in milliseconds
            </h1>
            <p>
              Pokka streams speech in 25 languages, entirely on your device. Clone a voice from five
              seconds of audio or choose from 40 studio voices.
            </p>
            <table class="models" aria-label="Pokka model comparison" aria-describedby="timing">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Languages</th>
                  <th scope="col">First audio</th>
                  <th scope="col">Speed</th>
                  <th scope="col">Bundle</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Pokka</th>
                  <td>25</td>
                  <td>36 ms</td>
                  <td>25×</td>
                  <td>497 MB</td>
                </tr>
                <tr>
                  <th scope="row">Pokka Mini</th>
                  <td>15</td>
                  <td>15 ms</td>
                  <td>75×</td>
                  <td>162 MB</td>
                </tr>
              </tbody>
            </table>
            <small id="timing">Warm medians on M4 Pro · Rust Metal Q8 · Speed vs. real time</small>
            <div class="actions">
              <Link class="button" to="/demo">
                Try in browser
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M4 10h12m-5-5 5 5-5 5" />
                </svg>
              </Link>
              <a class="link" href="#kokoro">
                Compare voices
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M10 3v14m-6-6 6 6 6-6" />
                </svg>
              </a>
              <a class="link" href="https://huggingface.co/bgub/pokka">
                Open weights
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M4 16 16 4M5 4h11v11" />
                </svg>
              </a>
            </div>
            <small>Apache 2.0 · Rust (Metal, WebGPU, CPU, WASM) &amp; PyTorch</small>
          </div>
          <aside id="heroSampler" aria-label="Listen to Pokka">
            Loading samples…
          </aside>
        </section>

        <section id="kokoro" class="wrap">
          <div class="split">
            <h2>Pokka vs. Kokoro-82M</h2>
            <div class="controls">
              <button id="revealBlindBtn" class="link" hidden>
                Reveal models
              </button>
              <label class="blind">
                <input id="blindTestToggle" type="checkbox" />
                Blind test
              </label>
            </div>
          </div>
          <div id="kokoroTabs" class="tabs" role="group" aria-label="Choose a passage"></div>
          <blockquote id="kokoroPromptText" class="quote"></blockquote>
          <div id="kokoroCards"></div>
          <p class="note">
            UTMOS estimates speech quality. WER measures word errors against the passage. Times show the
            delay before the first audio and speed relative to real time.
          </p>
          <div class="bench">
            <div class="split">
              <h3>Streaming performance</h3>
              <Link class="link" to="/benchmarks">
                Full benchmarks
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M4 10h12m-5-5 5 5-5 5" />
                </svg>
              </Link>
            </div>
            <p>Apple M4 Pro, 48 GB · Rust Metal Q8 (Pokka) vs. MLX BF16 (Kokoro-82M)</p>
            <div id="kokoroCharts"></div>
            <p class="note" id="benchNote"></p>
          </div>
          <div class="footprint">
            <h3>What’s in the download?</h3>
            <p>
              Both Pokka models include voice cloning, studio voices, the English POS heteronym tagger
              and the text frontend in one download. Pokka Mini fits all 15 languages in 162 MB (or 143
              MB in the slim browser/WASM bundle).
            </p>
            <p>
              The Kokoro MLX checkpoint we tested uses 327.1 MB for weights and 28.2 MB for all 54
              voices. Its text frontend, Misaki, and language-specific dependencies are separate.
            </p>
            <p class="note">
              Sizes exclude Python and runtime packages. Kokoro voices can also be downloaded
              individually.
            </p>
          </div>
        </section>

        <section id="languages" class="wrap">
          <h2>25 languages</h2>
          <div class="split">
            <div id="langFilters" class="tabs" role="group" aria-label="Model availability">
              <button data-filter="all">All 25</button>
              <button data-filter="shared-15">Both models (15)</button>
              <button data-filter="flagship-only">Pokka only (10)</button>
            </div>
            <input
              id="langSearch"
              type="search"
              aria-label="Search languages"
              placeholder="Search languages"
              autocomplete="off"
            />
          </div>
          <div class="library">
            <div id="langGrid" aria-label="Language samples" role="group"></div>
            <div id="langStage"></div>
          </div>
          <div class="split">
            <h3>English accents</h3>
            <div class="switch" id="accentModelSwitch" role="group" aria-label="Accent model"></div>
          </div>
          <blockquote class="quote" id="accentSentence"></blockquote>
          <div id="accentCards"></div>
        </section>

        <section id="capabilities" class="wrap">
          <h2>Zero-shot voice cloning</h2>
          <div class="tabs" id="capTabs" role="group" aria-label="Cloning examples">
            <button data-tab="cross_lingual">Across languages</button>
            <button data-tab="denoise_ab">Denoising</button>
            <button data-tab="voice_cloning">Studio voices</button>
          </div>
          <div id="capContent"></div>
        </section>

        <section id="audiobooks" class="wrap">
          <h2>Public-domain audiobooks</h2>
          <p>Chapter openings in five languages, narrated one sentence at a time.</p>
          <div class="books">
            <div id="bookList" role="group" aria-label="Choose an excerpt"></div>
            <div id="bookReader"></div>
          </div>
        </section>

        <section id="quickstart" class="wrap">
          <h2>Run Pokka locally</h2>
          <p>
            Install with Python 3.12+ and Cargo on Apple Silicon (Metal), WebGPU or CPU. Speech synthesis
            and voice cloning run offline after the first model download.
          </p>
          <div class="code">
            <div class="split">
              <span>Terminal</span>
              <button data-copy="installCode">Copy</button>
            </div>
            <pre>
              <code id="installCode">pip install git+https://github.com/bgub/pokka.git</code>
            </pre>
          </div>
          <div class="code">
            <div class="split">
              <span>quickstart.py</span>
              <button id="copyCodeBtn" data-copy="quickstartCode">
                Copy
              </button>
            </div>
            <pre>
              <code id="quickstartCode">
                import soundfile as sf from pokka import PokkaTTS # Use variant="mini" for Pokka Mini
                (162 MB, 75x RT Metal / 40x RT CPU). tts = PokkaTTS.from_pretrained("bgub/pokka",
                variant="pokka") wav, info = tts.generate( "At 9:00 a.m., Dr. Vance reviewed the Q3
                invoice from Worcestershire: $1,482.50.", lang="en", voice="en-gb-m2", variety="en-GB",
                temp=0.25, ) sf.write("out.wav", wav, tts.SAMPLE_RATE) # Optional voice cloning with your
                own 5-second recording (~7.6 ms on Metal) # voice = tts.encode_voice("my_voice.wav",
                max_seconds=5.0) # wav_fr, _ = tts.generate("Bonjour ! Ma voix parle maintenant
                français.", lang="fr", voice=voice) # sf.write("out_fr.wav", wav_fr, tts.SAMPLE_RATE)
              </code>
            </pre>
          </div>
          <h3>Q8 bundles</h3>
          <div class="specs">
            <article>
              <h4>Pokka</h4>
              <p>497 MB · 25 languages · 40 studio voices</p>
              <p>
                28 layers, width 1024, 16 query heads and 4 KV heads. Uses full RoPE, bidirectional
                prefix attention and four normalization layers per block.
              </p>
            </article>
            <article>
              <h4>Pokka Mini</h4>
              <p>162 MB · 15 languages · 30 studio voices</p>
              <p>
                12 layers, width 640, 10 query heads and 2 KV heads. Trained natively from scratch with
                full RoPE and direct flow and end-of-speech heads (plus a 143 MB slim web/WASM bundle).
              </p>
            </article>
          </div>
          <p>
            Both bundles include the Q8 transformer, six-layer pre-fused Q8 flow head, Q8 Pokka Vocos
            decoder, Mimi voice encoder, English POS heteronym tagger, tokenizer and pronunciation
            dictionaries.
          </p>
          <p class="note">
            Pokka is designed for reading and narration. It doesn’t support singing, acting cues or
            two-way spoken dialogue.
          </p>
        </section>
      </main>
      <footer class="wrap split">
        <span>Pokka 1.0 by Ben Gubler · Apache-2.0</span>
        <Link to="/demo">Live demo</Link>
        <Link to="/benchmarks">Benchmarks</Link>
        <a href="https://github.com/bgub/pokka">GitHub</a>
        <a href="https://huggingface.co/bgub/pokka">Hugging Face</a>
        <a href="#top">Back to top</a>
      </footer>

      <section id="playerDock" aria-label="Audio player" hidden>
        <div class="wrap dock">
          <button id="dockPlayBtn" class="play-btn"></button>
          <div class="dock-info">
            <strong id="dockTitle"></strong>
            <small id="dockMeta" role="status"></small>
          </div>
          <div class="timeline">
            <span id="dockCurrent"></span>
            <input
              id="dockBar"
              type="range"
              aria-label="Seek current track"
              min="0"
              max="1000"
              step="1"
            />
            <span id="dockDuration"></span>
          </div>
          <button id="dockSpeedBtn" title="Playback speed">
            1×
          </button>
          <a id="dockDownload" aria-label="Download audio" title="Download audio" download>
            <svg viewBox="0 0 20 20" aria-hidden="true">
              <path d="M10 2v11m-5-5 5 5 5-5M3 14v3h14v-3" />
            </svg>
          </a>
          <button id="dockCloseBtn" aria-label="Close player">
            <svg viewBox="0 0 20 20" aria-hidden="true">
              <path d="m4 4 12 12M4 16 16 4" />
            </svg>
          </button>
        </div>
      </section>
    </>
  );
}
