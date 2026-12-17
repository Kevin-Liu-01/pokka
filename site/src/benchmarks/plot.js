import { steps } from "./frontier.js";
function scale(metric, from, to) {
  const transform = metric.log ? Math.log : (x) => x;
  const a = transform(metric.ticks[0]),
    b = transform(metric.ticks.at(-1));
  return (v) => from + ((to - from) * (transform(v) - a)) / (b - a);
}
// Geometry and collision handling use the actual rendered font metrics.
export function mountPlot(plot, signal, { x, y, visible, edge, metrics, fmt, inspect }) {
  const xm = metrics[x],
    ym = metrics[y];
  function draw() {
    const w = plot.clientWidth,
      h = plot.clientHeight;
    if (signal.aborted || !w || !h) return;
    const left = 40,
      right = w - 20,
      top = 24,
      bottom = h - 36;
    const sx = scale(xm, left, right),
      sy = scale(ym, bottom - 12, top + 4);
    const segments = steps(edge, x, y, xm.max ? xm.ticks[0] : xm.ticks.at(-1));
    const path = segments
      .map(
        ({ from, to, value }, i) => (i ? `V${sy(value)}` : `M${sx(from)} ${sy(value)}`) + `H${sx(to)}`,
      )
      .join(" ");
    const line = (a, b, c, d, stroke) =>
      `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${stroke}"/>`;
    const grid =
      ym.ticks
        .map(
          (t) =>
            line(left, sy(t), right, sy(t), "var(--line)") +
            `<text x="${left - 9}" y="${sy(t) + 4}" text-anchor="end">${y === "utmos" ? t.toFixed(1) : t}</text>`,
        )
        .join("") +
      xm.ticks
        .filter((t) => w > 430 || !xm.log || (t !== 20 && (t !== 500 || x !== "params")))
        .map(
          (t) =>
            line(sx(t), bottom - 5, sx(t), bottom, "var(--muted)") +
            `<text x="${sx(t)}" y="${bottom + 17}" text-anchor="middle">${t}</text>`,
        )
        .join("");
    plot.innerHTML = `<svg aria-hidden="true">${grid}<path d="${path}" class="pareto-line"/><g></g></svg>`;
    const nodes = visible.map((m) => {
      const a = sx(m[x]),
        b = sy(m[y]);
      function button(style, txt) {
        const btn = document.createElement("button");
        btn.className = style + (edge.includes(m) ? " efficient" : "");
        btn.dataset.key = m.key;
        btn.textContent = txt;
        btn.onclick = () => inspect(m.key);
        btn.style.left = a + "px";
        btn.style.top = b + "px";
        plot.append(btn);
        return btn;
      }
      const dot = button("point", "");
      if (visible.some((n) => n !== m && Math.hypot(sx(n[x]) - a, sy(n[y]) - b) < 13))
        dot.classList.add("crowded");
      dot.setAttribute(
        "aria-label",
        `${m.name}, ${ym.label} ${fmt(m, y)}, ${xm.label} ${fmt(m, x)}${edge.includes(m) ? ", Pareto frontier" : ""}`,
      );
      const label = button("plot-label", m.name);
      label.tabIndex = -1;
      label.setAttribute("aria-label", "Inspect " + m.name);
      return { a, b, label };
    });
    // Place text around exact data coordinates. Reserve markers first, then label dense groups first.
    const reserved = nodes.map(({ a, b }) => [a - 12, b - 12, a + 12, b + 12]);
    const density = ({ a, b }) =>
      nodes.filter((n) => Math.abs(a - n.a) < 110 && Math.abs(b - n.b) < 42).length;
    // Keep long horizontal steps visible behind dense groups of model names.
    const runs = segments.map(({ from, to, value }) => [
      Math.min(sx(from), sx(to)),
      sy(value),
      Math.max(sx(from), sx(to)),
    ]);
    const leaders = [];
    for (const { a, b, label } of nodes.sort((a, b) => density(b) - density(a))) {
      const dx = label.offsetWidth / 2,
        dy = label.offsetHeight / 2;
      const spots = [];
      for (let j = 0; j <= 16; j++) {
        for (const off of j ? [j * 24, -j * 24] : [0]) {
          for (const shift of [dx + 14, -dx - 14, 0]) {
            const u = Math.max(dx + left - 4, Math.min(w - dx - 1, a + shift));
            const v = b + off;
            if (v < dy || v + dy > bottom - 1) continue;
            const box = [u - dx - 2, v - dy - 1, u + dx + 2, v + dy + 1];
            const hits = reserved.filter(
              ([l, t, r, f]) => l < box[2] && r > box[0] && t < box[3] && f > box[1],
            ).length;
            const distance = Math.hypot(
              Math.max(0, Math.abs(u - a) - dx),
              Math.max(0, Math.abs(v - b) - dy),
            );
            spots.push({
              u,
              v,
              box,
              score:
                hits * 1000 +
                (runs.some(([l, t, r]) => l < box[2] && r > box[0] && t > box[1] && t < box[3])
                  ? 26
                  : 0) +
                distance +
                (off ? 6 : 0),
              distance,
            });
          }
        }
      }
      const best = spots.sort((a, b) => a.score - b.score)[0];
      reserved.push(best.box);
      label.style.left = best.u + "px";
      label.style.top = best.v + "px";
      if (best.distance > 17 || Math.abs(best.v - b) > 5)
        leaders.push(
          line(a, b, Math.min(best.u + dx, Math.max(best.u - dx, a)), best.v, "var(--muted)"),
        );
    }
    plot.querySelector("g").innerHTML = leaders.join("");
    markSelected(plot, plot.dataset.current);
  }

  const observer = new ResizeObserver(draw);
  observer.observe(plot);
  signal.addEventListener("abort", () => observer.disconnect());
  document.fonts.ready.then(draw);
  draw();
}
export function markSelected(plot, key) {
  plot.dataset.current = key;
  for (const button of plot.querySelectorAll("button")) {
    const on = button.dataset.key === key;
    button.classList.toggle("selected", on);
    if (button.classList.contains("point")) button.setAttribute("aria-pressed", String(on));
  }
}
