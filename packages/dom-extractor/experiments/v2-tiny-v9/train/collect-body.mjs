// Export the actual JS feature vectors before quantized tree evaluation.
// Run in the experiment directory with the frozen body-recovery checkpoint.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { brotliCompressSync, gunzipSync } from "node:zlib";
import { pathToFileURL } from "node:url";

const [root, dest] = process.argv.slice(2, 4).map(p => path.resolve(p));
const crop = process.argv.includes("--crop");
const nm = path.resolve(process.env.V2_MODULES || "node_modules");
const { build } = await import(pathToFileURL(nm + "/esbuild/lib/main.js"));
const nested = nm + "/htmlparser2/node_modules/entities";
const entities = fs.existsSync(nested) ? nested : nm + "/entities";
fs.mkdirSync(dest, { recursive: true });
// The optional classifiers must always learn from the frozen base.
const checkpoint = fs.readFileSync("tiny.bin");
if (checkpoint.length !== 30382) throw Error("Expected the original v9 body checkpoint");
fs.writeFileSync(path.join(dest, "tiny.bin"), checkpoint);
fs.writeFileSync(path.join(dest, "tiny.bin.br"), brotliCompressSync(checkpoint));
await build({
  stdin: {
    resolveDir: process.cwd(),
    contents: `
      export { parseHtml, extractBlocks } from "../v2-tiny-v8/src/html-tree.js";
      export { extractMetadata } from "../v2-tiny-v8/src/metadata.js";
      export { extractBodyFeatures, buildPageContext } from "../v2-tiny-v8/src/candidates.js";
      export { geometry, augment } from "../v2-tiny-v8/src/geometry.js";
      export { buildBodyWindowFeatures } from "../v2-tiny-v8/src/inference.js";
      export { runBodyHybrid, limits } from "./src/compact.js";
      export { trimPage } from "./src/prune.js";
      export { chooseBlocks, bodyTextOf } from "./src/selection.js";
      export { extract } from "./entry.mjs";
    `,
  },
  outfile: path.join(dest, "trace.mjs"),
  bundle: true,
  platform: "node",
  format: "esm",
  alias: {
    htmlparser2: nm + "/htmlparser2/dist/esm/Parser.js",
    entitiesDirect: entities + "/dist/esm/decode.js",
  },
});
const api = await import(pathToFileURL(path.join(dest, "trace.mjs")));
for (const split of ["train", "valid"]) {
  const data = JSON.parse(fs.readFileSync(path.join(root, split + ".json")));
  const base = path.join(dest, split + (crop ? ".short" : ""));
  const masks = crop && JSON.parse(fs.readFileSync(path.join(dest, split + ".crop.json")));
  const bin = fs.openSync(base + ".bin", "w");
  const meta = fs.openSync(base + ".jsonl", "w");
  let pages = 0;
  for (const r of data) {
    if (crop && !Object.hasOwn(masks, r.id)) continue;
    const raw = fs.readFileSync(path.resolve(root, r.path));
    const bytes = r.path.endsWith(".gz") ? gunzipSync(raw) : raw;
    if (createHash("sha256").update(bytes).digest("hex") !== r.sha256)
      throw Error("HTML changed " + r.id);
    const html = bytes.toString();
    const doc = api.parseHtml(api.trimPage(html));
    let blocks = api.extractBlocks(doc);
    const mask = crop ? masks[r.id] : null;
    if (mask) {
      const remove = new Set(mask.remove);
      blocks = blocks.filter((_, i) => !remove.has(i));
      blocks.forEach((b, i) => { b.blockId = i; });
    }
    const metadata = api.extractMetadata(doc);
    const ctx = api.buildPageContext(doc, blocks, metadata, r.url);
    const bi = api.extractBodyFeatures(doc, blocks, metadata, r.url, ctx);
    const { blockFeatures: x, pageFeatures: p } = bi;
    const n = blocks.length;
    const matrix = api.augment(api.buildBodyWindowFeatures(x, n, 69, p, 24), api.geometry(blocks));
    const { blockProbs, span, isArticleProb } = api.runBodyHybrid(null, x, null, p, n, blocks);
    const selected = api.chooseBlocks(blocks, blockProbs, api.limits.body_block, span);
    const prediction = crop
      ? selected.map(i => api.bodyTextOf(blocks[i])).join("\n\n")
      : (await api.extract(html, { url: r.url })).bodyText;
    if (matrix.length !== n * 467) throw Error("Feature count");
    fs.writeSync(bin, Buffer.from(matrix.buffer));
    fs.writeSync(meta, JSON.stringify({
      id: r.id, sha256: r.sha256, isArticleProb, prediction,
      blocks: blocks.map((b, i) => [b.blockId, api.bodyTextOf(b), blockProbs[i]]),
      span: Array.from(span),
    }) + "\n");
    pages++;
  }
  fs.closeSync(bin);
  fs.closeSync(meta);
  console.log("collected", split, pages);
}
