import { defineConfig } from "vite";
import { tanstackStart } from "@bgub/fig-tanstack-start/plugin/vite";

export default defineConfig({
  resolve: { dedupe: ["@bgub/fig", "@bgub/fig-dom", "@tanstack/router-core"] },
  plugins: [
    tanstackStart({
      prerender: { enabled: true, crawlLinks: false },
      pages: ["/", "/demo", "/benchmarks"].map((path) => ({ path })),
    }),
  ],
});
