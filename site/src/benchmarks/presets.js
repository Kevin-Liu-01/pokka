// The order is X × Y, matching the original share links.
export const presets = [
  ["langs", "xrt", "Languages × Speed"],
  ["ttfa", "xrt", "First audio × Speed"],
  ["params", "xrt", "Size × Speed"],
  ["params", "utmos", "Size × UTMOS"],
  ["rss", "xrt", "RAM × Speed"],
  ["xrt", "stress", "Speed × Pronunciation"],
  ["ttfa", "wer", "First audio × WER"],
  ["langs", "p95", "Languages × P95"],
];

// Keep at most one custom comparison, available again after browsing presets.
export function selectPair(items, x, y) {
  const index = presets.findIndex(([a, b]) => a === x && b === y);
  if (index >= 0) return index;
  items[presets.length] = [x, y, "Custom"];
  return presets.length;
}

export function changeMetric(items, index, axis, key) {
  const [x, y] = items[index];
  // Choosing the opposite axis swaps the two metrics.
  if (axis === "x") return selectPair(items, key, key === y ? x : y);
  return selectPair(items, key === x ? y : x, key);
}

export function comparisons(search, metrics) {
  const query = new URLSearchParams(search);
  const x = query.get("x") ?? "params",
    y = query.get("y") ?? "utmos";
  const items = presets.slice();
  if (
    (query.has("x") || query.has("y")) &&
    x !== y &&
    Object.hasOwn(metrics, x) &&
    Object.hasOwn(metrics, y)
  ) {
    return { items, index: selectPair(items, x, y) };
  }
  return { items, index: 0 };
}
