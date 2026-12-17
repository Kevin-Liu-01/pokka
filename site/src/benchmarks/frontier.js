// Compare point estimates in their original units, independent of chart scales.
export function frontier(models, x, y, metrics) {
  const dx = metrics[x].max ? 1 : -1;
  const dy = metrics[y].max ? 1 : -1;
  return models
    .filter(
      (a) =>
        !models.some(
          (b) => (b[x] - a[x]) * dx >= 0 && (b[y] - a[y]) * dy >= 0 && (b[x] !== a[x] || b[y] !== a[y]),
        ),
    )
    .sort((a, b) => (b[x] - a[x]) * dx);
}

// The frontier is sorted from strictest to loosest X requirement. Carry each
// observed Y value until a better model becomes feasible, including the tail.
export function steps(edge, x, y, limit) {
  return edge.map((model, i) => ({
    from: model[x],
    to: edge[i + 1]?.[x] ?? limit,
    value: model[y],
  }));
}
