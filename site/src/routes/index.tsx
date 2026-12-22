import { Sponsor } from "../components/Sponsor";
import { createFileRoute } from "@tanstack/solid-router";
import { Link } from "@bgub/fig-tanstack-router";
import { bindPlayer, samplerHTML } from "../player.js";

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
// Keep this a string. JSX collapses the line breaks in literal text.
const QUICKSTART = `import soundfile as sf
from pokka import PokkaTTS

# Use variant="mini" for Pokka Mini
tts = PokkaTTS.from_pretrained("bgub/pokka", variant="pokka")

wav, info = tts.generate(
    "At 9:00 a.m., Dr. Vance reviewed the Q3 invoice from Worcestershire: $1,482.50.",
    lang="en",
    voice="en-gb-m2",
    variety="en-GB",
    temp=0.25,
)
sf.write("out.wav", wav, tts.SAMPLE_RATE)

# Clone a voice from a 5-second recording
# voice = tts.encode_voice("my_voice.wav", max_seconds=5.0)
# wav_fr, _ = tts.generate("Bonjour ! Ma voix parle maintenant français.", lang="fr", voice=voice)
# sf.write("out_fr.wav", wav_fr, tts.SAMPLE_RATE)`;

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
            <small id="timing">Measured on an M4 Pro. Speed is relative to real time.</small>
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
            <small class="hero-sponsor">
              <Sponsor hero />
            </small>
          </div>
          <aside id="heroSampler" aria-label="Listen to Pokka" unsafeHTML={samplerHTML} />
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
          <div class="bench">
            <div class="split">
              <h3>Speed</h3>
              <Link class="link" to="/benchmarks">
                Full benchmarks
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M4 10h12m-5-5 5 5-5 5" />
                </svg>
              </Link>
            </div>
            <div id="kokoroCharts"></div>
            <p class="note">
              M4 Pro medians. Kokoro returns each sentence whole instead of streaming it.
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
          <h2>Voice cloning</h2>
          <div class="tabs" id="capTabs" role="group" aria-label="Cloning examples">
            <button data-tab="cross_lingual">Across languages</button>
            <button data-tab="denoise_ab">Denoising</button>
            <button data-tab="voice_cloning">Studio voices</button>
          </div>
          <div id="capContent"></div>
        </section>

        <section id="audiobooks" class="wrap">
          <h2>Audiobooks</h2>
          <div class="books">
            <div id="bookList" role="group" aria-label="Choose an excerpt"></div>
            <div id="bookReader"></div>
          </div>
        </section>

        <section id="quickstart" class="wrap">
          <h2>Run Pokka locally</h2>
          <p>Python 3.12+ on macOS (Apple Silicon), Linux or Windows. Works offline once downloaded.</p>
          <div class="code">
            <div class="split">
              <span>Terminal</span>
              <button data-copy="installCode">Copy</button>
            </div>
            <pre>
              <code id="installCode">pip install pokka-tts</code>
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
                {QUICKSTART.split(/^(#.*)$/m).map((part, i) =>
                  i % 2 ? (
                    <span key={i} class="comment">
                      {part}
                    </span>
                  ) : (
                    part
                  ),
                )}
              </code>
            </pre>
          </div>
          <p class="note">
            Cloning, studio voices and every language come in one download. Pokka is made for reading and
            narration, not singing or acting.{" "}
            <a href="https://github.com/bgub/pokka/blob/main/docs/architecture.md">How it works</a>
          </p>
        </section>
      </main>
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
