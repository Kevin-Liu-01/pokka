import { useCallback, useMemo, useState } from "@bgub/fig";
import { on } from "@bgub/fig-dom";
import manifest from "../manifest.json";
import { icon, makeTrack, time, waveform } from "../player.js";
import scores from "./languages.json";

// `err`, `utmos` and `sim` cover clips that finished. `all` is the error with every clip.
type Score = {
  err: number | null;
  utmos: number;
  sim?: number;
  all?: number;
  clips?: number;
  unfinished?: number;
};
type Row = {
  code: string;
  metric: string | null;
  clips?: number;
  pokka: Score;
  mini?: Score;
  qwen?: Score;
  pocket?: Score;
  kokoro?: Score;
  reference?: number;
};
type Key = "pokka" | "mini" | "qwen" | "pocket" | "kokoro";

const models: Record<Key, string> = {
  pokka: "Pokka",
  mini: "Pokka Mini",
  qwen: "Qwen3-TTS",
  pocket: "Pocket TTS",
  kokoro: "Kokoro",
};
const keys = Object.keys(models) as Key[];
const clipKeys = { pokka: "pokka_421m", mini: "pokka_mini_12l" } as const;
const languages = (scores as Row[]).map((row) => {
  const sample = manifest.languages.find((l) => l.lang === row.code)!;
  return { ...row, sample, name: sample.name.replace(/ \((US|MSA)\)| Chinese/, "") };
});
const percent = (value?: number | null) => (value == null ? "—" : `${value.toFixed(2)}%`);

// What the chart can plot. Languages run best to worst for Pokka, unmeasured ones last.
const views = {
  errors: {
    label: "Errors",
    description: "Error rate by language",
    hint: "Words or characters a speech recognizer got wrong. Lower is better.",
    keys,
    ticks: [0, 2, 4, 6, 8],
    tick: (n: number) => `${n}%`,
    value: (score?: Score) => score?.err ?? undefined,
    format: percent,
    order: 1,
  },
  match: {
    label: "Voice match",
    description: "Voice match by language",
    hint: "Similarity to the cloned speaker, where 1 is identical. Higher is better. The scale starts at 0.85.",
    keys: keys.filter((key) => key !== "kokoro"),
    ticks: [0.85, 0.9, 0.95, 1],
    tick: (n: number) => n.toFixed(2),
    value: (score?: Score) => score?.sim,
    format: (value?: number) => value?.toFixed(3) ?? "—",
    order: -1,
  },
};
type View = keyof typeof views;

function sorted({ value, order }: (typeof views)[View]) {
  const rank = (row: Row) => (value(row.pokka) ?? order * Infinity) * order;
  return [...languages].sort((a, b) => (rank(a) === rank(b) ? 0 : rank(a) - rank(b)));
}

// Only one sample plays at a time.
let current: HTMLAudioElement | undefined;

function Clip({ model, sample }: { model: "pokka" | "mini"; sample: (typeof languages)[0]["sample"] }) {
  const [playing, setPlaying] = useState(false);
  const clip = (sample.clips as any)[clipKeys[model]];
  const box = useMemo(
    () => ({ audio: null as HTMLAudioElement | null, node: null as Element | null }),
    [],
  );
  const track = makeTrack(`sample_${sample.lang}_${model}`, clip, models[model], sample.name);

  function paint(elapsed: number, duration: number) {
    const range = box.node?.querySelector("input");
    if (!range) return;
    range.value = String(Math.round((elapsed / duration) * 1000));
    range.setAttribute("aria-valuetext", `${time(elapsed)} of ${time(Math.round(duration))}`);
    (range.parentElement as HTMLElement).style.setProperty(
      "--progress",
      `${(elapsed / duration) * 100}%`,
    );
  }
  function open() {
    if (box.audio) return box.audio;
    const audio = new Audio("/" + clip.wav);
    const update = () => paint(audio.currentTime, audio.duration || clip.duration_s);
    audio.addEventListener("play", () => setPlaying(true));
    audio.addEventListener("pause", () => setPlaying(false));
    audio.addEventListener("timeupdate", update);
    audio.addEventListener("ended", () => {
      audio.currentTime = 0;
    });
    return (box.audio = audio);
  }
  function play() {
    const audio = open();
    if (current !== audio) current?.pause();
    current = audio;
    audio.play().catch(() => setPlaying(false));
  }
  const bind = useCallback((node: Element, signal: AbortSignal): undefined => {
    box.node = node;
    signal.addEventListener("abort", () => {
      box.audio?.pause();
      box.audio = null;
    });
  }, []);

  return (
    <div class={playing ? "clip track is-playing" : "clip track"} bind={bind}>
      <strong>{models[model]}</strong>
      <div class="player">
        <button
          type="button"
          class="play-btn"
          aria-label={`${playing ? "Pause" : "Play"} ${models[model]}, ${sample.name}`}
          mix={on("click", () => (playing ? box.audio?.pause() : play()))}
          unsafeHTML={icon(playing)}
        />
        <div
          mix={on("input", (event) => {
            const audio = open();
            const seconds = ((event.target as HTMLInputElement).valueAsNumber / 1000) * clip.duration_s;
            audio.currentTime = seconds;
            paint(seconds, clip.duration_s);
          })}
          unsafeHTML={waveform(track)}
        />
        <span class="time">{time(Math.round(clip.duration_s))}</span>
      </div>
    </div>
  );
}

export function Languages() {
  const [code, setCode] = useState("es");
  const [tab, setTab] = useState<View>("errors");
  const view = views[tab];
  const rows = useMemo(() => sorted(view), [view]);
  const position = (value: number) => {
    const [low, high] = [view.ticks[0], view.ticks[view.ticks.length - 1]];
    return `${((value - low) / (high - low)) * 100}%`;
  };
  const active = languages.find((l) => l.code === code)!;
  const { sample } = active;
  const measured = keys.filter((key) => active[key]);
  const unfinished = measured
    .filter((key) => active[key]!.unfinished)
    .map((key) => `${models[key]} ${active[key]!.unfinished} of ${active[key]!.clips}`);

  function choose(next: string) {
    setCode(next);
    // On narrow screens the detail sits above the list, usually out of view.
    if (matchMedia("(max-width: 920px)").matches) {
      document.getElementById("languageDetail")?.scrollIntoView({ block: "start" });
    }
  }

  return (
    <>
      <div class="lang-layout">
        <div class="lang-chart">
          <div class="tabs" role="group" aria-label="Measurement">
            {(Object.keys(views) as View[]).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={key === tab ? "true" : "false"}
                mix={on("click", () => setTab(key))}
              >
                {views[key].label}
              </button>
            ))}
          </div>
          <p class="note">{view.hint}</p>
          <p class="legend" aria-hidden="true">
            {view.keys.map((key) => (
              <span key={key}>
                <i class={`dot ${key}`} />
                {models[key]}
              </span>
            ))}
          </p>
          <div class="lang-row lang-head" aria-hidden="true">
            <span>Language</span>
            <span class="axis-ticks">
              {view.ticks.map((n) => (
                <span key={n} style={{ left: position(n) }}>
                  {view.tick(n)}
                </span>
              ))}
            </span>
            <span>Pokka</span>
            <span>Mini</span>
          </div>
          <div role="group" aria-label={view.description}>
            {rows.map((l) => (
              <button
                key={l.code}
                type="button"
                class="lang-row"
                aria-pressed={l.code === code ? "true" : "false"}
                aria-label={`${l.name}: ${
                  view.keys
                    .filter((key) => view.value(l[key]) != null)
                    .map((key) => `${models[key]} ${view.format(view.value(l[key]))}`)
                    .join(", ") || "not measured"
                }`}
                mix={on("click", () => choose(l.code))}
              >
                <span>{l.name}</span>
                <span class="lane">
                  {view.keys.map(
                    (key) =>
                      view.value(l[key]) != null && (
                        <i
                          key={key}
                          class={`dot ${key}`}
                          style={{ left: position(view.value(l[key])!) }}
                        />
                      ),
                  )}
                </span>
                <span>{view.format(view.value(l.pokka))}</span>
                <span>{view.format(view.value(l.mini))}</span>
              </button>
            ))}
          </div>
        </div>

        <div id="languageDetail" class="lang-detail">
          <div aria-live="polite">
            <h3>{active.name}</h3>
            <table class="data-table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col" class="num">
                    {active.metric === "CER"
                      ? "Character errors"
                      : active.metric === "WER"
                        ? "Word errors"
                        : "Errors"}
                  </th>
                  <th scope="col" class="num">
                    Voice match
                  </th>
                </tr>
              </thead>
              <tbody>
                {measured.map((key) => (
                  <tr key={key}>
                    <th scope="row">{models[key]}</th>
                    <td class="num">{percent(active[key]!.err)}</td>
                    <td class="num">
                      {key === "kokoro" ? "Preset" : (active[key]!.sim?.toFixed(3) ?? "—")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {unfinished.length > 0 && (
              <p class="note">
                Left out because they never stopped:{" "}
                {unfinished.map((text, i) => (
                  <span key={text} class="nowrap">
                    {text}
                    {i < unfinished.length - 1 ? ", " : "."}
                  </span>
                ))}
              </p>
            )}
          </div>
          <blockquote class="quote" lang={sample.lang} dir="auto">
            {sample.text}
          </blockquote>
          {(["pokka", "mini"] as const)
            .filter((key) => clipKeys[key] in sample.clips)
            .map((key) => (
              <Clip key={sample.lang + key} model={key} sample={sample} />
            ))}
        </div>
      </div>
      {tab === "errors" ? (
        <p class="note">
          Across the five languages all five models speak, Kokoro averages 2.01%, Qwen3-TTS 2.32%, Pokka
          Mini 2.39%, Pokka 2.41% and Pocket TTS 4.20%. Kokoro reads in its own preset voices. Clips that
          never stopped are left out: 13 of Qwen3-TTS’s 1,500 and 8 of Pokka’s 3,150.
        </p>
      ) : (
        <p class="note">
          Across the six languages all four cloning models speak, Qwen3-TTS averages 0.970, Pokka Mini
          0.959, Pokka 0.959 and Pocket TTS 0.942. Kokoro can’t clone voices. Each language uses one
          speaker. Swedish, Urdu and Persian weren’t measured.
        </p>
      )}
    </>
  );
}

export function LanguageRows() {
  return languages.map((l) => (
    <tr key={l.code}>
      <th scope="row">
        {l.name}
        <span class="model-sub">
          {l.code}
          {l.metric && ` · ${l.metric}`}
        </span>
      </th>
      {keys.map((key) => (
        <td key={key} class="num">
          {percent(l[key]?.err)}
        </td>
      ))}
      {views.match.keys.map((key, i) => (
        <td key={key + "sim"} class={i ? "num" : "num col-start"}>
          {l[key]?.sim?.toFixed(3) ?? "—"}
        </td>
      ))}
      {keys.map((key, i) => (
        <td key={key + "utmos"} class={i ? "num" : "num col-start"}>
          {l[key]?.utmos.toFixed(3) ?? "—"}
        </td>
      ))}
      <td class="num">{l.reference?.toFixed(3) ?? "—"}</td>
    </tr>
  ));
}
