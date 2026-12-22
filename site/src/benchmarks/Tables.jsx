/** @jsxImportSource @bgub/fig-dom */
import panel from "./panel.json";
import hardware from "./hardware.json";
import challenges from "./challenges.json";

const ms = (v) =>
  v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " ms";
const columns = {
  params: (v) => v + "M",
  langs: String,
  utmos: (v) => v.toFixed(3),
  wer: (v) => v.toFixed(2) + "%",
  stress: (v) => v + " / 24",
  xrt: (v) => v.toFixed(1) + "×",
  ttfa: ms,
  p95: ms,
  rss: (v) => Math.round(v).toLocaleString("en-US") + " MiB",
};
const fmt = (m, k) => columns[k](m[k]);
const output = (m) => (m.stream ? "Streaming" : "Full sentence");
const isPokka = (m) => m.key === "pokka" || m.key === "mini";

/** One bar per model, best first. */
export function Bars({ metric, lowest = false }) {
  const rows = [...panel].sort((a, b) => (lowest ? 1 : -1) * (a[metric] - b[metric]));
  const max = Math.max(...rows.map((m) => m[metric]));
  return (
    <div class="bar-list">
      {rows.map((m) => (
        <div key={m.key} class={isPokka(m) ? "bar-row is-pokka" : "bar-row"}>
          <span class="bar-name">
            {m.name}
            {!m.stream && <small>Full sentence</small>}
          </span>
          <span class="bar-track">
            <span class="bar-fill" style={{ width: `${(m[metric] / max) * 100}%` }} />
          </span>
          <span class="bar-val">{fmt(m, metric)}</span>
        </div>
      ))}
    </div>
  );
}

export function EnglishRows() {
  const keys = ["utmos", "wer", "stress"];
  const best = { utmos: Math.max, wer: Math.min, stress: Math.max };
  return [...panel]
    .sort((a, b) => b.utmos - a.utmos)
    .map((m) => (
      <tr key={m.key} class={isPokka(m) ? "row-pokka" : ""}>
        <th scope="row">{m.name}</th>
        {keys.map((k) => (
          <td key={k} class={m[k] === best[k](...panel.map((n) => n[k])) ? "num best" : "num"}>
            {fmt(m, k)}
          </td>
        ))}
      </tr>
    ));
}

export function PanelRows() {
  return panel.map((m) => (
    <tr key={m.key}>
      <th scope="row">
        <a href={"https://huggingface.co/" + m.repo}>{m.name}</a>
        <span class="model-sub">{m.voice}</span>
      </th>
      {Object.keys(columns).map((k) => (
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
