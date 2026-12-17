// Static launch recordings and compiled Rust artifacts are shared with the release.
import { createHash } from "node:crypto";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const archive = process.env.POKKA_SITE_ASSETS || join(root, "../outputs/v5-launch-samples");
const files = Object.entries(JSON.parse(await readFile(join(root, "scripts/assets.json"), "utf8")));
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
async function local(path) {
  try {
    return await readFile(path);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
}
async function prepare() {
  while (files.length) {
    const [file, hash] = files.pop();
    const out = join(root, "public", file);
    const cached = await local(out);
    if (cached && digest(cached) === hash) continue;
    let data = await local(join(archive, file));
    if (!data) {
      const response = await fetch(new URL(file, "https://pokka.bgub.dev/"));
      if (!response.ok) throw new Error(file + " HTTP " + response.status);
      data = new Uint8Array(await response.arrayBuffer());
    }
    if (digest(data) !== hash) throw new Error("Release checksum mismatch for " + file);
    await mkdir(dirname(out), { recursive: true });
    await writeFile(out, data);
  }
}
await Promise.all(Array.from({ length: 4 }, prepare));
