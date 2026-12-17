/** @jsxImportSource @bgub/fig-dom */
import { useBeforePaint, useCallback, useState } from "@bgub/fig";
import { on } from "@bgub/fig-dom";
import { useNavigate } from "@bgub/fig-tanstack-router";
import { comparisons, changeMetric, presets } from "./presets.js";
import { frontier } from "./frontier.js";
import { mountPlot, markSelected } from "./plot.js";
import { Select } from "../components/Select";
import panel from "./panel.json";
import hardware from "./hardware.json";
import challenges from "./challenges.json";

const metrics = {
  params: {
    label: "Parameters",
    unit: "millions",
    ticks: [10, 20, 50, 100, 200, 500, 1000],
    log: true,
    format: (v) => v + "M",
  },
  langs: { label: "Languages", ticks: [0, 5, 10, 15, 20, 25], max: true, format: String },
  utmos: {
    label: "UTMOS22",
    ticks: [4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6],
    max: true,
    format: (v) => v.toFixed(3),
  },
  wer: {
    label: "Word error rate",
    unit: "%",
    ticks: [0, 0.5, 1, 1.5, 2],
    format: (v) => v.toFixed(2) + "%",
  },
  stress: {
    label: "Pronunciation",
    unit: "of 24",
    ticks: [16, 18, 20, 22, 24],
    max: true,
    format: (v) => v + " / 24",
  },
  xrt: {
    label: "Speed",
    unit: "× real time",
    ticks: [0, 10, 20, 30, 40, 50],
    max: true,
    format: (v) => v.toFixed(1) + "×",
  },
  ttfa: {
    label: "First audio",
    unit: "ms",
    ticks: [10, 20, 50, 100, 200, 500],
    log: true,
    format: (v) =>
      v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " ms",
  },
  p95: {
    label: "P95 first audio",
    unit: "ms",
    ticks: [10, 20, 50, 100, 200, 500],
    log: true,
    format: (v) =>
      v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " ms",
  },
  rss: {
    label: "Peak RAM",
    unit: "MiB RSS",
    ticks: [0, 500, 1000, 1500, 2000, 2500],
    format: (v) => Math.round(v).toLocaleString("en-US") + " MiB",
  },
};
const order = Object.keys(metrics);
const fmt = (m, k) => metrics[k].format(m[k]);
const output = (m) => (m.stream ? "Streaming" : "Full sentence");
function title(m) {
  return [m.label, m.unit, m.log ? "log scale" : "", m.max ? "higher is better" : "lower is better"]
    .filter(Boolean)
    .join(" · ");
}

const labels = Object.fromEntries(order.map((k) => [k, metrics[k].label]));
const tabId = ([x, y, label]) => (label === "Custom" ? "pair-custom" : "pair-" + x + "-" + y);

function fitTabs(list, signal) {
  const prev = list.previousElementSibling,
    next = list.nextElementSibling;
  function update() {
    if (signal.aborted) return;
    const crowded = list.scrollWidth > list.parentElement.clientWidth + 1;
    prev.hidden = next.hidden = !crowded;
    const tab = list.querySelector("[aria-selected=true]");
    if (!tab) return;
    const left = tab.offsetLeft,
      right = left + tab.offsetWidth;
    if (left < list.scrollLeft || right > list.scrollLeft + list.clientWidth) {
      list.scrollLeft = left < list.scrollLeft ? left : right - list.clientWidth;
    }
  }
  const observer = new ResizeObserver(update);
  observer.observe(list.parentElement);
  document.fonts.ready.then(update);
  signal.addEventListener("abort", () => observer.disconnect());
  update();
}
function comparisonState(search) {
  return { ...comparisons(search, metrics), stream: new URLSearchParams(search).get("stream") === "1" };
}

export function Explorer() {
  const navigate = useNavigate();
  const [{ items, index, stream }, setView] = useState(comparisonState(""));
  // The same prerendered page serves every existing comparison URL.
  useBeforePaint(() => {
    setView(comparisonState(location.search));
  }, []);
  const [selected, inspect] = useState("pokka");
  const [x, y] = items[index],
    xm = metrics[x],
    ym = metrics[y];
  const visible = panel.filter((m) => !stream || m.stream);
  const model = visible.find((m) => m.key === selected) ?? visible[0];
  const edge = frontier(visible, x, y, metrics);
  const leader = edge[0];
  const speedBySize = [x, y].includes("xrt") && [x, y].includes("params");
  const names =
    edge.length > 1
      ? edge.map((m) => m.name).join(", ")
      : speedBySize
        ? `${leader.name} reaches ${fmt(leader, "xrt")} real time at ${fmt(leader, "params")} parameters. No larger model is faster.`
        : `${leader.name} leads or ties for first on both metrics.`;
  const hints = {
    langs:
      "Language counts cover each family, including separate checkpoints. Only English was tested here.",
    rss: "Peak RAM is process RSS including the runtime. Some GPU memory may be missing.",
    stress: "Pronunciation counts exact normalized Whisper matches across 24 extra prompts.",
    ttfa: "Full-sentence models return their first buffer after synthesis finishes.",
    p95: "P95 measures the slow end of the 30 starts.",
    utmos:
      "UTMOS22 predicts naturalness for a single voice. Small differences can fall within the confidence intervals.",
    params: "Published sizes count different components. Pokka counts its backbone.",
    wer: "Whisper word error rate uses 354 words. Spelling differences count.",
    xrt: "At 10× speed, one second of synthesis produces ten seconds of speech.",
  };
  const note = speedBySize
    ? x === "params"
      ? "The line shows the fastest measured speed at or below each parameter count."
      : "The line shows the smallest tested model that reaches each speed."
    : hints[y] + " " + hints[x];

  function activate(i, choices = items, filter = stream) {
    const index = (i + choices.length) % choices.length;
    const [x, y] = choices[index];
    setView({ items: choices, index, stream: filter });
    if (filter && !model.stream) inspect(panel.find((m) => m.stream).key);
    void navigate({
      to: "/benchmarks",
      search: (prev) => ({ ...prev, x, y, stream: filter ? 1 : undefined }),
      hash: true,
      replace: true,
      resetScroll: false,
    });
  }
  function choose(axis, key) {
    const choices = items.slice();
    activate(changeMetric(choices, index, axis, key), choices);
  }
  function keydown(event) {
    const targets = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: items.length - 1 };
    if (!Object.hasOwn(targets, event.key) || event.altKey || event.metaKey || event.ctrlKey) return;
    event.preventDefault();
    const next = targets[event.key];
    activate(next);
    event.currentTarget.children[(next + items.length) % items.length].focus({ preventScroll: true });
  }
  const bindTabs = useCallback(
    (el, signal) => {
      fitTabs(el, signal);
    },
    [index, x, y],
  );
  const bindChart = useCallback(
    (plot, signal) => {
      mountPlot(plot, signal, { x, y, visible, edge, metrics, fmt, inspect });
    },
    [x, y, stream],
  );
  useBeforePaint(() => {
    markSelected(document.getElementById("scatter"), model.key);
  }, [model.key, x, y, stream]);
  return (
    <>
      <div class="preset-strip">
        <button
          id="previousPair"
          type="button"
          aria-label="Previous comparison"
          hidden
          mix={on("click", () => activate(index - 1))}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="m12 5-5 5 5 5" />
          </svg>
        </button>
        <div
          id="comparisons"
          role="tablist"
          aria-label="Benchmark comparisons"
          bind={bindTabs}
          mix={on("keydown", keydown)}
        >
          {items.map((pair, i) => (
            <button
              key={tabId(pair)}
              id={tabId(pair)}
              type="button"
              role="tab"
              aria-controls="comparisonPanel"
              aria-selected={i === index ? "true" : "false"}
              tabindex={i === index ? 0 : -1}
              title={i === presets.length ? labels[pair[0]] + " × " + labels[pair[1]] : undefined}
              mix={on("click", () => activate(i))}
            >
              {pair[2]}
            </button>
          ))}
        </div>
        <button
          id="nextPair"
          type="button"
          aria-label="Next comparison"
          hidden
          mix={on("click", () => activate(index + 1))}
        >
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="m8 5 5 5-5 5" />
          </svg>
        </button>
      </div>
      <div class="axis-controls">
        {["x", "y"].map((axis, i) => {
          const id = axis + "Metric",
            label = axis.toUpperCase() + " axis";
          return (
            <div key={axis} class="axis">
              <span>{label}</span>
              <div id={id} class="select">
                <Select
                  id={id}
                  label={label}
                  value={items[index][i]}
                  items={labels}
                  onChange={(key) => choose(axis, key)}
                />
              </div>
            </div>
          );
        })}
        <label class="stream-filter">
          <input
            type="checkbox"
            id="streamOnly"
            checked={stream}
            mix={on("change", (e) => activate(index, items, e.currentTarget.checked))}
          />{" "}
          Streaming only
        </label>
      </div>
      <div
        class="panel-layout"
        id="comparisonPanel"
        role="tabpanel"
        aria-labelledby={tabId(items[index])}
      >
        <div class="graph">
          <div id="yTitle">{title(ym)}</div>
          <div id="scatter" role="group" aria-label="Model comparison" bind={bindChart} />
          <div id="xTitle">{title(xm)}</div>
          <p class="frontier" aria-live="polite">
            <strong>Pareto frontier</strong> <span id="frontierNames">{names}</span>
          </p>
        </div>
        <div class="reading">
          <div id="inspect" class="select">
            <Select
              id="inspect"
              label="Model"
              value={model.key}
              items={Object.fromEntries(visible.map((m) => [m.key, m.name]))}
              onChange={inspect}
            />
          </div>
          <div id="reading" aria-live="polite">
            <p>
              {model.engine}
              <br />
              {model.voice} · {output(model)}
            </p>
            <dl>
              {order.map((k) => (
                <div key={k} class={x === k || y === k ? "of-interest" : ""}>
                  <dt>{metrics[k].label}</dt>
                  <dd>{fmt(model, k)}</dd>
                </div>
              ))}
            </dl>
            <small>
              95% UTMOS interval &nbsp;{model.ci.map((n) => n.toFixed(2)).join("–")}
              <br />
              {model.errors} word edit{model.errors === 1 ? "" : "s"} across {model.words} words
            </small>
          </div>
        </div>
      </div>
      <p class="note" id="metricNote">
        {note}
      </p>
    </>
  );
}

export function PanelRows() {
  return panel.map((m) => (
    <tr key={m.key}>
      <th scope="row">
        <a href={"https://huggingface.co/" + m.repo}>{m.name}</a>
        <span class="model-sub">{m.voice}</span>
      </th>
      {order.map((k) => (
        <td key={k} class="num">
          {k === "langs" ? <a href={m.languageSource}>{m.langs}</a> : fmt(m, k)}
        </td>
      ))}
      <td>{output(m)}</td>
    </tr>
  ));
}
export function HardwareRows() {
  return hardware.map(({ device, backend, results }) => (
    <tr key={device + backend}>
      <th scope="row">{device}</th>
      <td>{backend}</td>
      {results.flatMap((row) =>
        ["xrt", "ttfa", "rss"].map((k) => (
          <td key={row.key + k} class="num">
            {fmt(row, k)}
          </td>
        )),
      )}
    </tr>
  ));
}
export function CompactMatrix() {
  return hardware.map(({ device, backend, results }) => (
    <tbody key={device + backend}>
      <tr>
        <th colspan={4} scope="rowgroup">
          {device} · {backend}
        </th>
      </tr>
      {results.map((m) => (
        <tr key={m.key}>
          <th scope="row">{m.key === "mini" ? "Mini" : "Pokka"}</th>
          <td>{m.xrt.toFixed(1)}×</td>
          <td>{m.ttfa.toFixed(1)}</td>
          <td>{Math.round(m.rss)}</td>
        </tr>
      ))}
    </tbody>
  ));
}
export function StressRows() {
  return [...panel]
    .sort((a, b) => b.stress - a.stress)
    .map((m) => (
      <tr key={m.key}>
        <th scope="row">{m.name}</th>
        <td class="num">
          <strong>{m.stress}/24</strong>
        </td>
        {Object.entries(m.groups).map(([key, n]) => (
          <td key={key} class="num">
            {n}
          </td>
        ))}
      </tr>
    ));
}
export function Mismatches() {
  return challenges.map((row) => (
    <tr key={row.model + row.prompt}>
      <td>{panel.find((m) => m.key === row.model).name}</td>
      <td>{row.prompt}</td>
      <td>{row.transcript}</td>
    </tr>
  ));
}
