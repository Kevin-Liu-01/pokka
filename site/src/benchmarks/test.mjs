// The averages quoted on the page must follow from the per-language scores.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const languages = JSON.parse(read("languages.json"));
const samples = JSON.parse(read("../manifest.json")).languages;
const panel = JSON.parse(read("panel.json"));
const mean = (rows, model, key) => rows.reduce((sum, r) => sum + r[model][key], 0) / rows.length;

assert.deepEqual(languages.map((l) => l.code).sort(), samples.map((l) => l.lang).sort());
const minimax = languages.filter((l) => l.pokka.all != null);
assert.equal(minimax.length, 21);
for (const l of languages) {
  for (const model of ["pokka", "mini", "qwen", "pocket"])
    assert([undefined, 24, 150].includes(l[model]?.clips));
}
const sum = (model, key) => minimax.reduce((n, l) => n + (l[model]?.[key] ?? 0), 0);
assert.deepEqual([sum("qwen", "unfinished"), sum("qwen", "clips")], [13, 1500]);
assert.deepEqual([sum("pokka", "unfinished"), sum("pokka", "clips")], [8, 3150]);
assert.equal(sum("mini", "unfinished") + sum("pocket", "unfinished") + sum("kokoro", "unfinished"), 0);

const close = (rows, key, averages) => {
  for (const [model, average] of Object.entries(averages)) {
    assert(Math.abs(mean(rows, model, key) - average) < 0.0101, `${model} ${key}`);
  }
};
const shared = minimax.filter((l) => l.mini && l.qwen && l.pocket && l.kokoro);
assert.equal(shared.length, 5);
close(shared, "err", { kokoro: 2.01, qwen: 2.32, mini: 2.39, pokka: 2.41, pocket: 4.2 });
const qwen = minimax.filter((l) => l.qwen);
assert.equal(qwen.length, 10);
close(qwen, "err", { qwen: 3.07, pokka: 3.2 });
close(qwen, "all", { qwen: 11.92, pokka: 3.33 });

const cloned = minimax.filter((l) => l.mini && l.qwen && l.pocket);
assert.equal(cloned.length, 6);
for (const [model, average] of Object.entries({
  qwen: 0.97,
  mini: 0.959,
  pokka: 0.959,
  pocket: 0.942,
})) {
  assert.equal(mean(cloned, model, "sim").toFixed(3), average.toFixed(3), model);
}
// Every score fits on its axis.
for (const l of languages) {
  for (const model of ["pokka", "mini", "qwen", "pocket", "kokoro"]) {
    const { err, sim } = l[model] ?? {};
    assert(err == null || err <= 8, l.code);
    assert(sim == null || (sim >= 0.85 && sim <= 1), l.code);
  }
}

// Claims in the page copy.
const mini = panel.find((m) => m.key === "mini");
assert(panel.every((m) => m === mini || m.ttfa > mini.ttfa));
assert(panel.every((m) => m === mini || !m.stream || m.xrt < mini.xrt));
assert.equal(Math.round(mini.ttfa), 11);
console.log("Language averages and headline claims match the data");
