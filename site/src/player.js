// Square-root scaled absolute peaks for equal intervals of each WAV.
import peaks from "./peaks.json";

// Pokka 1.0 listening room
const $ = (id) => document.getElementById(id);
const models = {
  pokka_421m: "Pokka",
  pokka_mini_12l: "Pokka Mini",
  kokoro_82m: "Kokoro-82M",
};
const modelKeys = Object.keys(models);
const pokka = modelKeys.slice(0, 2);
const esc = (text) =>
  String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const time = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
const icon = (playing) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${
    playing ? "M5 4h5v16H5zm9 0h5v16h-5z" : "M6 3.8v16.4L20 12z"
  }"/></svg>`;

// The transport belongs to this route. Never let a late media event update a new visit.
/** @returns {undefined} */
export function bindPlayer(_node, signal) {
  let data;
  const tracks = new Map();
  function track(id, clip, title, meta) {
    const info = { id, clip, title, meta, label: `${title}, ${meta}` };
    tracks.set(id, info);
    return info;
  }

  // Precomputed peaks keep all 109 tracks scrubbable without downloading audio on page load.
  function waveform({ id, label, clip }, large = false) {
    const samples = atob(peaks[clip.wav]);
    const count = large ? samples.length : Math.min(112, samples.length);
    const step = samples.length / count;
    let bars = "";
    for (let i = 0; i < count; i++) {
      const height = Math.max(3, samples.charCodeAt(Math.floor(i * step)) / 2.55);
      bars += `M${i + 0.5} ${50 - height / 2}v${height}`;
    }
    return `<div class="wave" data-wave="${id}">
    <svg viewBox="0 0 ${count} 100" preserveAspectRatio="none" aria-hidden="true">
      <path id="${id}-bars" d="${bars}"/>
      <use href="#${id}-bars"/>
    </svg>
    <input type="range" min="0" max="1000" step="1" value="0" data-seek-id="${id}"
      aria-label="Seek ${esc(label)}" aria-valuetext="0:00 of ${time(Math.round(clip.duration_s))}">
  </div>`;
  }

  function playButton(t) {
    return `<button class="play-btn" data-play-id="${t.id}" aria-label="Play ${esc(t.label)}" aria-pressed="false">${icon(false)}</button>`;
  }

  function player(t) {
    return `<div class="player" data-clip-bar="${t.id}">${playButton(t)}${waveform(t)}
    <span class="time" data-time-id="${t.id}">${time(Math.round(t.clip.duration_s))}</span></div>`;
  }

  function setPlaying(button, playing, title) {
    if (button.getAttribute("aria-pressed") !== String(playing)) {
      button.setAttribute("aria-pressed", playing);
      (button.querySelector(".transport") || button).innerHTML = icon(playing);
    }
    button.setAttribute("aria-label", `${playing ? "Pause" : "Play"} ${title}`);
    button.closest(".track")?.classList.toggle("is-playing", playing);
  }

  // A single owner for the dock, every inline player and every pending media event.
  // Each source gets a distinct element so a late seek/error cannot affect the next one.
  const playback = {
    rate: 1,
    current: null,

    release() {
      if (!this.current) return;
      const { audio, events, t } = this.current;
      this.current = null;
      events.abort();
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      if (!signal.aborted) paintTrack(t, false, 0, t.clip.duration_s);
    },

    close() {
      this.release();
      $("playerDock").hidden = true;
    },

    start(t, position = 0) {
      this.release();
      if (t.id.startsWith("hero_")) selectPreview(t);
      const audio = new Audio();
      const events = new AbortController();
      const session = { audio, events, t, position, failed: false };
      this.current = session;
      const on = (name, fn) => audio.addEventListener(name, fn, { signal: events.signal });
      on("loadedmetadata", () => {
        if (session.position > 0) audio.currentTime = Math.min(session.position, audio.duration);
        this.sync();
      });
      on("error", () => this.fail(session));
      on("ended", () => {
        if (audio.ended) {
          audio.currentTime = 0;
          this.sync();
        }
      });
      for (const event of ["play", "pause", "timeupdate", "seeked", "playing"]) {
        on(event, () => this.sync());
      }
      audio.preload = "metadata";
      audio.src = t.clip.wav;
      audio.defaultPlaybackRate = audio.playbackRate = this.rate;
      $("playerDock").hidden = false;
      const download = $("dockDownload");
      download.href = audio.src;
      download.download = audio.src.split("/").pop();
      this.resume();
    },

    fail(session) {
      if (session !== this.current) return;
      session.failed = true;
      session.audio.pause();
      this.sync();
    },

    resume() {
      const session = this.current;
      session.audio.play().catch((error) => {
        if (error.name !== "AbortError") this.fail(session);
      });
      this.sync();
    },

    toggle(t = this.current?.t) {
      if (!t) return;
      const s = this.current;
      if (s?.t.id !== t.id || s.failed) this.start(t);
      else if (s.audio.paused) this.resume();
      else {
        s.audio.pause();
        this.sync();
      }
    },

    seek(t, fraction) {
      const s = this.current;
      if (s?.t.id !== t.id || s.failed) {
        this.start(t, fraction * t.clip.duration_s);
        return;
      }
      s.position = fraction * (s.audio.duration || t.clip.duration_s);
      if (s.audio.readyState >= 1) s.audio.currentTime = s.position;
      this.sync();
    },

    sync() {
      if (!this.current) return;
      const { t, audio, position, failed } = this.current;
      const elapsed = audio.readyState ? audio.currentTime : position;
      const duration = audio.duration || t.clip.duration_s;
      const playing = !failed && !audio.paused && !audio.ended;
      paintTrack(t, playing, elapsed, duration);
      setPlaying($("dockPlayBtn"), playing, t.label);
      if ($("dockTitle").textContent !== t.title) $("dockTitle").textContent = t.title;
      const status = failed ? "Play to retry" : t.meta;
      if (failed) $("dockTitle").textContent = "Playback failed";
      if ($("dockMeta").textContent !== status) $("dockMeta").textContent = status;
      $("dockCurrent").textContent = time(elapsed);
      $("dockDuration").textContent = time(Math.round(duration));
      updateRange($("dockBar"), elapsed, duration);
      $("dockDownload").hidden = !!t.blind;
    },
  };

  function updateRange(range, elapsed, duration) {
    range.value = Math.round((elapsed / duration) * 1000);
    range.setAttribute("aria-valuetext", `${time(elapsed)} of ${time(Math.round(duration))}`);
    range.parentElement.style.setProperty("--progress", `${range.value / 10}%`);
  }

  function paintTrack(t, playing, elapsed, duration) {
    const button = document.querySelector(`[data-play-id="${t.id}"]`);
    if (!button) return;
    setPlaying(button, playing, t.label);
    const range = document.querySelector(`[data-seek-id="${t.id}"]`);
    if (range) updateRange(range, elapsed, duration);
    const timer = document.querySelector(`[data-time-id="${t.id}"]`);
    if (timer) timer.textContent = time(playing || elapsed ? elapsed : Math.round(duration));
    if (t.id === previewId) $("previewTime").textContent = time(elapsed);
  }

  // A selection change should never leave a hidden clip playing. Unrelated sections keep playing.
  function refresh() {
    const id = playback.current?.t.id;
    if (!id) return;
    if (!document.querySelector(`[data-play-id="${id}"]`)) playback.close();
    else {
      playback.current.t = tracks.get(id);
      playback.sync();
    }
  }

  function setupPlayback() {
    document.addEventListener(
      "click",
      (event) => {
        const button = event.target.closest("[data-play-id]");
        if (button) playback.toggle(tracks.get(button.dataset.playId));
      },
      { signal },
    );
    document.addEventListener(
      "input",
      ({ target }) => {
        if (target.dataset.seekId || target.id === "dockBar") {
          const t = target.dataset.seekId ? tracks.get(target.dataset.seekId) : playback.current?.t;
          if (t) playback.seek(t, target.valueAsNumber / 1000);
        }
      },
      { signal },
    );
    document.addEventListener(
      "keydown",
      (event) => {
        if (event.target.matches("input[type=range]")) {
          if (event.key === " " || event.key === "Enter") {
            event.preventDefault();
            if (!event.repeat) playback.toggle(tracks.get(event.target.dataset.seekId));
          }
        } else if (event.code === "Space" && playback.current && event.target === document.body) {
          event.preventDefault();
          if (!event.repeat) playback.toggle();
        }
      },
      { signal },
    );
    $("dockPlayBtn").onclick = () => playback.toggle();
    $("dockCloseBtn").onclick = () => {
      const button = document.querySelector(`[data-play-id="${playback.current.t.id}"]`);
      playback.close();
      button?.focus({ preventScroll: true });
    };
    $("dockSpeedBtn").onclick = () => {
      const speeds = [1, 1.25, 1.5, 0.85];
      playback.rate = speeds[(speeds.indexOf(playback.rate) + 1) % speeds.length];
      const { audio } = playback.current;
      audio.defaultPlaybackRate = audio.playbackRate = playback.rate;
      $("dockSpeedBtn").textContent = `${playback.rate}×`;
    };
  }

  let previewId;
  function selectPreview(t) {
    if (previewId === t.id) return;
    previewId = t.id;
    $("preview").innerHTML = `${waveform(t, true)}
    <div class="scale"><span id="previewTime">0:00</span><span>${time(Math.round(t.clip.duration_s))}</span></div>`;
    for (const row of document.querySelectorAll(".sampler-row")) {
      row.setAttribute("aria-current", String(row.dataset.playId === t.id));
    }
  }

  function renderSampler() {
    const [us, , uk] = data.kokoro_comparison;
    const { fr, ja } = data.capabilities.cross_lingual[1].clips;
    const picks = [
      track("hero_us", us.clips.pokka_421m, "American English", "Pokka"),
      track("hero_uk", uk.clips.pokka_mini_12l, "British English", "Pokka Mini"),
      track(
        "hero_book",
        data.audiobooks.find((b) => b.id === "en_moby_dick_opening" && b.model === pokka[0]),
        "Moby-Dick",
        "Audiobook",
      ),
      track("hero_fr", fr, "English to French", "Voice clone"),
      track("hero_ja", ja, "English to Japanese", "Voice clone"),
    ];
    $("heroSampler").innerHTML =
      `<div id="preview"></div>` +
      picks
        .map(
          (t) => `
    <button class="track sampler-row" data-play-id="${t.id}" aria-label="Play ${t.title}, ${t.meta}" aria-pressed="false">
      <span class="transport">${icon(false)}</span>
      <span>${t.title}</span><small>${t.meta}</small><span class="time">${time(Math.round(t.clip.duration_s))}</span>
    </button>`,
        )
        .join("");
    selectPreview(picks[0]);
  }

  function choices(id, entries, selected, change) {
    const parent = $(id);
    parent.innerHTML = entries
      .map(
        ([value, label]) =>
          `<button data-choice="${value}" aria-pressed="${value === selected}">${esc(label)}</button>`,
      )
      .join("");
    showSelection(parent);
    parent.onclick = (event) => {
      const btn = event.target.closest("[data-choice]");
      if (!btn) return;
      change(btn.dataset.choice);
      $(id).querySelector(`[data-choice="${btn.dataset.choice}"]`)?.focus({ preventScroll: true });
    };
  }

  // Keep the chosen item visible inside a scrolling list without moving the page.
  function showSelection(list) {
    const button = list.querySelector("[aria-pressed=true]");
    if (!button || list.scrollHeight <= list.clientHeight) return;
    const bounds = list.getBoundingClientRect();
    const item = button.getBoundingClientRect();
    if (item.top < bounds.top) list.scrollTop += item.top - bounds.top - 4;
    if (item.bottom > bounds.bottom) list.scrollTop += item.bottom - bounds.bottom + 4;
  }

  function modelSwitch(id, selected, change) {
    choices(
      id,
      pokka.map((key) => [key, models[key]]),
      selected,
      change,
    );
  }

  const compare = { index: 0, revealed: false, order: [...modelKeys] };
  function resetComparison() {
    compare.revealed = false;
    compare.order = [...modelKeys];
    if ($("blindTestToggle").checked) {
      for (let i = compare.order.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [compare.order[i], compare.order[j]] = [compare.order[j], compare.order[i]];
      }
    }
    if (playback.current?.t.id.startsWith("ab_")) playback.close();
    renderComparison();
  }

  function renderComparison() {
    const blind = $("blindTestToggle").checked;
    const hidden = blind && !compare.revealed;
    $("revealBlindBtn").hidden = !hidden;
    const prompts = data.kokoro_comparison;
    const labels = ["Conversation", "Narration", "UK male", "UK female", "Pronunciation", "Long form"];
    choices(
      "kokoroTabs",
      prompts.map((_, i) => [String(i), labels[i]]),
      String(compare.index),
      (value) => {
        compare.index = Number(value);
        resetComparison();
      },
    );
    const item = prompts[compare.index];
    $("kokoroPromptText").textContent = `“${item.text}”`;
    const metrics = ["UTMOS", "WER", "First audio", "Speed"];
    $("kokoroCards").innerHTML = compare.order
      .map((key, i) => {
        const clip = item.clips[key];
        const letter = "ABC"[i];
        const name = hidden ? `Model ${letter}` : `${blind ? letter + " · " : ""}${models[key]}`;
        const t = track(`ab_${compare.index}_${key}`, clip, name, hidden ? "Blind test" : clip.voice);
        t.blind = hidden;
        const values = [
          clip.utmos.toFixed(3),
          `${clip.wer_pct.toFixed(2)}%`,
          `${clip.ttfa_ms.toFixed(1)} ms`,
          `${clip.speed_xrt.toFixed(1)}×`,
        ];
        return `<article class="track comparison ${hidden ? "blind-row" : ""}">
      <div><h4>${name}</h4><small>${hidden ? "Blind test" : esc(clip.voice)}</small></div>
      ${player(t)}
      ${hidden ? "" : `<dl>${metrics.map((label, n) => `<div><dt>${label}</dt><dd>${values[n]}</dd></div>`).join("")}</dl>`}
    </article>`;
      })
      .join("");
    refresh();
  }

  function renderBenchmarks(mode = "release") {
    // docs/benchmarks.md reports medians. The launch recordings are a separate six-prompt run.
    const release = {
      pokka_421m: [35.5, 24.6],
      pokka_mini_12l: [15.1, 75.4],
      kokoro_82m: [222.9, 32.5],
    };
    const demo = data.summary.kokoro_ab;
    const rows = modelKeys.map((key) =>
      mode === "release" ? release[key] : [demo[key].mean_ttfa_ms, demo[key].mean_speed_xrt],
    );
    $("kokoroCharts").innerHTML =
      `<div id="benchmarkSwitch" class="switch" role="group" aria-label="Benchmark dataset"></div>
    <div class="charts">${["Time to first audio", "Generation speed"]
      .map((title, col) => {
        const max = Math.max(...rows.map((row) => row[col]));
        return `<div><h4>${title}</h4>${rows
          .map(
            (row, i) => `
        <div class="measurement"><span>${models[modelKeys[i]]}</span>
        <div><i style="width:${(100 * row[col]) / max}%"></i></div>
        <span>${row[col].toFixed(1)}${col ? "× RT" : " ms"}</span></div>`,
          )
          .join("")}</div>`;
      })
      .join("")}</div>`;
    choices(
      "benchmarkSwitch",
      [
        ["release", "Release medians"],
        ["demo", "Sample averages"],
      ],
      mode,
      renderBenchmarks,
    );
    $("benchNote").textContent =
      mode === "release"
        ? "Median over five benchmark prompts. Pokka streams audio frame by frame. Kokoro returns a complete utterance at a time."
        : "Mean over the six passages above. Each row in the listening test shows the measurements for that passage alone.";
  }

  function quality(c) {
    return [
      `UTMOS ${c.utmos.toFixed(2)}`,
      c.wer_pct == null ? "" : `WER ${c.wer_pct}%`,
      c.cer_pct == null ? "" : `CER ${c.cer_pct}%`,
    ]
      .filter(Boolean)
      .join(" · ");
  }

  function line(t, heading, info, description = "") {
    return `<article class="track line"><div><h4>${esc(heading)}</h4>
    ${description}<small>${esc(info)}</small></div>${player(t)}</article>`;
  }

  let language = "en";
  let filter = "all";
  const normalize = (s) => s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
  function renderLanguages() {
    const query = normalize($("langSearch").value.trim());
    const languages = data.languages.filter(
      (l) =>
        (filter === "all" || l.tier === filter) &&
        [l.name, l.native_name, l.lang, l.variety || ""].some((s) => normalize(s).includes(query)),
    );
    const selected = languages.find((l) => l.lang === language) || languages[0];
    document
      .querySelectorAll("[data-filter]")
      .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.filter === filter)));
    if (!selected) {
      $("langGrid").innerHTML =
        '<p role="status">No matches in this group.</p><button id="resetSearch">Show all languages</button>';
      $("resetSearch").onclick = () => {
        filter = "all";
        $("langSearch").value = "";
        renderLanguages();
        $("langSearch").focus();
      };
      $("langStage").innerHTML = "";
      refresh();
      return;
    }
    language = selected.lang;
    $("langGrid").innerHTML = languages
      .map(
        (l) => `<button data-lang="${l.lang}" aria-pressed="${l === selected}">
    <span>${esc(l.name)}</span><small lang="${l.lang}" dir="auto">${esc(l.native_name)}</small></button>`,
      )
      .join("");
    showSelection($("langGrid"));
    $("langStage").innerHTML = `<h3>${esc(selected.name)}</h3>
    <blockquote class="quote" lang="${language}" dir="auto">${esc(selected.text)}</blockquote>
    ${selected.text === selected.translation ? "" : `<p>${esc(selected.translation)}</p>`}
    ${pokka
      .filter((key) => selected.clips[key])
      .map((key) => {
        const c = selected.clips[key];
        const t = track(`lang_${language}_${key}`, c, `${selected.name} · ${models[key]}`, c.voice);
        return line(
          t,
          `${models[key]} · ${c.voice}`,
          `${quality(c)} · ${c.ttfa_ms} ms · ${c.speed_xrt}× RT`,
        );
      })
      .join("")}`;
    refresh();
  }

  function renderAccents(key = pokka[0]) {
    modelSwitch("accentModelSwitch", key, renderAccents);
    $("accentSentence").textContent = `“${data.accents[0].text}”`;
    $("accentCards").innerHTML = data.accents
      .map((a) => {
        const c = a.clips[key];
        const label = a.label.split(" (")[0];
        return line(
          track(`accent_${a.id}_${key}`, c, label, models[key]),
          label,
          `${c.voice} · UTMOS ${c.utmos.toFixed(2)} · ${c.speed_xrt}× RT`,
        );
      })
      .join("");
    refresh();
  }

  const cap = { tab: "cross_lingual", speaker: 1, mic: 0, model: pokka[0] };
  function renderCapabilities() {
    document
      .querySelectorAll("[data-tab]")
      .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === cap.tab)));
    const panel = $("capContent");
    const items = data.capabilities[cap.tab];
    if (cap.tab === "cross_lingual") {
      const speaker = items[cap.speaker];
      panel.innerHTML =
        `<div class="split"><p>One English voice in six languages, using Pokka.</p>
      <div class="switch" id="xlSpeakerSwitch" role="group" aria-label="English voice"></div></div>` +
        Object.values(speaker.clips)
          .map((c) => {
            const sim = c.lang === "en" ? "Reference" : `Similarity ${c.spk_sim_vs_en.toFixed(3)}`;
            return line(
              track(`xl_${speaker.speaker_id}_${c.lang}`, c, c.name, speaker.label),
              c.name,
              `${sim} · ${quality(c)}`,
              `<p lang="${c.lang}" dir="auto">${esc(c.text)}</p>`,
            );
          })
          .join("") +
        '<p class="note">WavLM measures speaker similarity to the English recording. UTMOS was trained on English speech.</p>';
      choices(
        "xlSpeakerSwitch",
        items.map((s, i) => [String(i), s.label.split(" —")[0]]),
        String(cap.speaker),
        (value) => {
          cap.speaker = Number(value);
          renderCapabilities();
        },
      );
    } else if (cap.tab === "denoise_ab") {
      const item = items[cap.mic];
      const ref = item.reference;
      const { raw, denoised } = item.clips[cap.model];
      const reference = (prefix) => ({ wav: ref[`${prefix}_wav`], duration_s: ref.duration_s });
      const delta = denoised.utmos - raw.utmos;
      const samples = [
        ["Original microphone", reference("raw"), `UTMOS ${ref.raw_utmos.toFixed(3)}`],
        [
          "Cleaned microphone",
          reference("denoised"),
          `UTMOS ${ref.denoised_utmos.toFixed(3)} · Similarity ${ref.spk_preserve.toFixed(3)}`,
        ],
        [
          "Clone from original",
          raw,
          `UTMOS ${raw.utmos.toFixed(3)} · Similarity ${raw.spk_sim.toFixed(3)} · WER ${raw.wer_pct}%`,
        ],
        [
          "Clone from cleaned audio",
          denoised,
          `UTMOS ${denoised.utmos.toFixed(3)} (${delta >= 0 ? "+" : ""}${delta.toFixed(3)}) · Similarity ${denoised.spk_sim.toFixed(3)} · WER ${denoised.wer_pct}%`,
        ],
      ];
      panel.innerHTML =
        `<div class="split"><p>DeepFilterNet cleans the reference before Pokka encodes the voice.</p>
      <div class="switch" id="denoiseModelSwitch" role="group" aria-label="Denoising model"></div></div>
      <div class="tabs" id="denoiseCaseTabs" role="group" aria-label="Recording conditions"></div>
      <blockquote class="quote">“${esc(item.text)}”</blockquote>` +
        samples
          .map(([name, c, info], i) =>
            line(
              track(
                `mic_${cap.mic}_${i}_${cap.model}`,
                c,
                name,
                i < 2 ? item.source : models[cap.model],
              ),
              name,
              info,
            ),
          )
          .join("") +
        `<p class="note">${esc(item.source)}</p>`;
      modelSwitch("denoiseModelSwitch", cap.model, (key) => {
        cap.model = key;
        renderCapabilities();
      });
      choices(
        "denoiseCaseTabs",
        [
          ["0", "Laptop mic"],
          ["1", "Room reverb"],
          ["2", "Background noise"],
        ],
        String(cap.mic),
        (value) => {
          cap.mic = Number(value);
          renderCapabilities();
        },
      );
    } else {
      panel.innerHTML = items
        .map((item) => {
          const ref = item.reference;
          return `<div class="studio"><h3>${esc(item.variety)} · ${ref.duration_s} seconds</h3>
        <blockquote class="quote">“${esc(item.text)}”</blockquote>
        ${line(track(`ref_${item.id}`, ref, "Human reference", item.variety), "Human reference", `${item.source} · UTMOS ${ref.utmos.toFixed(2)}`)}
        ${pokka
          .map((key) => {
            const c = item.clips[key];
            return line(
              track(`clone_${item.id}_${key}`, c, models[key], item.variety),
              models[key],
              `UTMOS ${c.utmos.toFixed(2)} · Similarity ${c.spk_sim.toFixed(3)} · ${c.speed_xrt}× RT`,
            );
          })
          .join("")}</div>`;
        })
        .join("");
    }
    refresh();
  }

  function renderBooks(id = data.audiobooks[0].id, key = pokka[0]) {
    const versions = data.audiobooks.filter((b) => b.id === id);
    const book = versions.find((b) => b.model === key) || versions[0];
    const multiple = versions.length > 1;
    const list = [...new Map(data.audiobooks.map((b) => [b.id, b])).values()];
    choices(
      "bookList",
      list.map((b) => [
        b.id,
        b.title.split(" —")[0] + (b.id === "en_moby_dick_opening" ? " · Opening A/B" : ""),
      ]),
      id,
      (value) => renderBooks(value),
    );
    const t = track(
      `book_${book.clip_id}`,
      book,
      book.title.split(" —")[0],
      `${models[book.model]} · ${book.voice}`,
    );
    $("bookReader").innerHTML = `
    <h3>${multiple ? "Moby-Dick — Opening paragraph" : esc(book.title)}</h3>
    <p>${esc(book.author)} (${book.year}) · <a href="${esc(book.source_url)}">${esc(book.source)}</a></p>
    ${multiple ? '<div id="mobyAbSwitch" class="switch" role="group" aria-label="Narrator model"></div>' : ""}
    ${line(t, `${models[book.model]} · ${book.voice}`, `${book.word_count} words · ${book.num_chunks} chunks`)}
    <small>${quality(book)} · ${book.ttfa_ms} ms · ${book.speed_xrt}× RT</small>
    <div class="prose" lang="${book.language}" tabindex="0" role="region" aria-label="Excerpt">
      ${book.text
        .split(/\n\n+/)
        .map((p) => `<p>${esc(p)}</p>`)
        .join("")}
    </div>`;
    if (multiple) modelSwitch("mobyAbSwitch", key, (next) => renderBooks(id, next));
    refresh();
  }

  function setupControls() {
    for (const button of document.querySelectorAll("[data-copy]")) {
      let timeout;
      signal.addEventListener("abort", () => clearTimeout(timeout));
      button.setAttribute("aria-live", "polite");
      button.onclick = async () => {
        clearTimeout(timeout);
        const code = $(button.dataset.copy);
        try {
          await navigator.clipboard.writeText(code.textContent);
          if (signal.aborted) return;
          button.textContent = "Copied";
        } catch {
          if (signal.aborted) return;
          const range = document.createRange();
          range.selectNodeContents(code);
          const selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          button.textContent = document.execCommand("copy") ? "Copied" : "Selected for copying";
        }
        timeout = setTimeout(() => {
          button.textContent = "Copy";
        }, 1800);
      };
    }
  }

  async function init() {
    setupControls();
    setupPlayback();
    const response = await fetch("/manifest.json", { signal });
    if (!response.ok) throw new Error(`Sample list returned ${response.status}`);
    data = await response.json();
    if (signal.aborted) return;
    renderSampler();
    $("blindTestToggle").onchange = resetComparison;
    $("revealBlindBtn").onclick = () => {
      compare.revealed = true;
      renderComparison();
      $("blindTestToggle").focus({ preventScroll: true });
    };
    renderComparison();
    renderBenchmarks();
    $("langFilters").onclick = (event) => {
      const btn = event.target.closest("[data-filter]");
      if (!btn) return;
      filter = btn.dataset.filter;
      renderLanguages();
    };
    $("langSearch").oninput = () => {
      renderLanguages();
    };
    $("langGrid").onclick = (event) => {
      const btn = event.target.closest("[data-lang]");
      if (!btn) return;
      language = btn.dataset.lang;
      renderLanguages();
      $("langGrid").querySelector(`[data-lang="${language}"]`).focus({ preventScroll: true });
      playback.toggle(tracks.get(`lang_${language}_${pokka[0]}`));
    };
    renderLanguages();
    renderAccents();
    $("capTabs").onclick = (event) => {
      const button = event.target.closest("[data-tab]");
      if (!button) return;
      cap.tab = button.dataset.tab;
      renderCapabilities();
    };
    renderCapabilities();
    renderBooks();
  }

  signal.addEventListener("abort", () => playback.release());
  init().catch((error) => {
    if (signal.aborted) return;
    console.error(error);
    $("heroSampler").innerHTML =
      '<p role="alert">Samples couldn’t load. <a href="">Reload to try again</a></p>';
  });
}
