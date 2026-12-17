import assert from "node:assert/strict";
import fs from "node:fs";
import { frontier, steps } from "./frontier.js";
const data = JSON.parse(fs.readFileSync(new URL("panel.json", import.meta.url)));
const max = ["stress", "langs", "utmos", "xrt"];
const keys = max.concat(["ttfa", "p95", "wer", "params", "rss"]);
const metrics = Object.fromEntries(keys.map((k) => [k, { max: max.includes(k) }]));
for (const pool of [data, data.filter((m) => m.stream)]) {
  for (const x of keys)
    for (const y of keys)
      if (x !== y) {
        const actual = frontier(pool, x, y, metrics);
        assert(actual.length);
        for (const a of pool) {
          const better = (k, b) => (max.includes(k) ? b[k] > a[k] : b[k] < a[k]);
          const dominated = pool.some(
            (b) => (better(x, b) && (better(y, b) || a[y] === b[y])) || (better(y, b) && a[x] === b[x]),
          );
          assert.equal(actual.includes(a), !dominated);
        }
      }
}
assert.equal(
  frontier(
    [
      { wer: 0, xrt: 4 },
      { wer: 0, xrt: 4 },
      { wer: 0, xrt: 2 },
      { wer: 3, xrt: 4 },
    ],
    "wer",
    "xrt",
    metrics,
  ).length,
  2,
);
console.log("144 axis/filter pairs + exact ties passed");

// Verify the plotted envelope against a direct budget search, including the
// strict and loose ends, both directions and every gap between observations.
for (const pool of [data, data.filter((m) => m.stream)]) {
  for (const x of keys)
    for (const y of keys)
      if (x !== y) {
        const direction = metrics[x].max ? -1 : 1;
        const values = [...new Set(pool.map((m) => m[x]))].sort((a, b) => direction * (a - b));
        const limit = values.at(-1) + direction;
        const path = steps(frontier(pool, x, y, metrics), x, y, limit);
        const budgets = [
          values[0] - direction,
          ...values,
          ...values.slice(1).map((v, i) => (v + values[i]) / 2),
          limit,
        ];
        for (const budget of budgets) {
          const eligible = pool.filter((m) => (budget - m[x]) * direction >= 0).map((m) => m[y]);
          const hit = path.findLast(
            (s) => (budget - s.from) * direction >= 0 && (s.to - budget) * direction >= 0,
          );
          const best = metrics[y].max ? Math.max : Math.min;
          assert.equal(hit?.value, eligible.length ? best(...eligible) : undefined);
        }
      }
}
console.log("All 144 step lines match direct threshold searches");

import { comparisons, presets } from "./presets.js";
assert.deepEqual(comparisons("", metrics).items[0].slice(0, 2), ["langs", "xrt"]);
assert.equal(comparisons("?x=utmos&y=utmos", metrics).index, 0);
assert.equal(comparisons("?x=constructor&y=wer", metrics).index, 0);
assert.equal(new Set(presets.map((p) => p.slice(0, 2).join("/"))).size, presets.length);
assert.deepEqual(new Set(presets.flatMap((p) => p.slice(0, 2))), new Set(keys));
for (const x of keys)
  for (const y of keys)
    if (x !== y) {
      const { items, index } = comparisons("?x=" + x + "&y=" + y, metrics);
      assert.deepEqual(items[index].slice(0, 2), [x, y]);
    }
console.log("Preset coverage and 72 legacy axis links passed");

import { changeMetric } from "./presets.js";
for (const x of keys)
  for (const y of keys)
    if (x !== y) {
      for (const axis of ["x", "y"])
        for (const key of keys) {
          const { items, index } = comparisons("?x=" + x + "&y=" + y, metrics);
          const next = changeMetric(items, index, axis, key);
          const [a, b] = items[next];
          assert.notEqual(a, b);
          assert.equal(axis === "x" ? a : b, key);
          if (key === (axis === "x" ? y : x)) assert.deepEqual([a, b], [y, x]);
          assert.equal(comparisons("?x=" + a + "&y=" + b, metrics).index, next);
          assert.ok(items.length <= presets.length + 1);
        }
    }
console.log("All 1,296 axis selections and swaps passed");
