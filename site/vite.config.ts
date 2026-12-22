import { defineConfig } from "vite";
import { tanstackStart } from "@bgub/fig-tanstack-start/plugin/vite";
import { generate, inputs, paths } from "./scripts/docs.mjs";

generate();

export default defineConfig({
  // pokka.test proxies to this port on the Mini.
  server: { host: "127.0.0.1", port: 4881, strictPort: true, allowedHosts: [".test"] },
  resolve: { dedupe: ["@bgub/fig", "@bgub/fig-dom", "@tanstack/router-core"] },
  plugins: [
    tanstackStart({
      prerender: { enabled: true, crawlLinks: false },
      pages: ["/", "/demo", "/benchmarks", ...paths].map((path) => ({ path })),
    }),
    {
      name: "pokka-docs",
      configureServer(server) {
        server.watcher.add(inputs);
        server.watcher.on("change", (file) => {
          if (inputs.includes(file)) generate();
        });
      },
    },
  ],
});
