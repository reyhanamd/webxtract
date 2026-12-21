// Warm in-memory HTML. Measure single requests separately from complete batches.
import fs from "node:fs";
import { gunzipSync } from "node:zlib";
import path from "node:path";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { extract as latest } from "../tiny.mjs";
import { extract as baseline } from "../../v2-tiny-v8/index.mjs";
import { extractMany } from "../batch.mjs";
const manifest = path.resolve(process.argv[2]),
  rows = JSON.parse(fs.readFileSync(manifest));
const pages = rows.map((r) => {
  const p = path.resolve(path.dirname(manifest), r.path);
  let b = fs.readFileSync(p);
  if (p.endsWith(".gz")) b = gunzipSync(b);
  assert.equal(createHash("sha256").update(b).digest("hex"), r.sha256);
  return { html: b.toString(), url: r.url };
});
const select = (v) => {
  v.sort((x, y) => x - y);
  return [v[Math.floor(v.length / 2)], v[Math.floor(0.95 * v.length)]];
};
const times = { v8: [], v9: [] },
  predictions = [];
for (const fn of [baseline, latest])
  for (const p of pages.slice(0, 30)) await fn(p.html, { url: p.url });
for (let pass = 0; pass < 4; pass++) {
  for (const k of pass % 2 ? ["v9", "v8"] : ["v8", "v9"]) {
    const fn = k === "v8" ? baseline : latest;
    for (const [i, p] of pages.entries()) {
      const now = performance.now(),
        y = await fn(p.html, { url: p.url });
      times[k].push(performance.now() - now);
      if (k === "v9") predictions[i] = y;
    }
  }
}
for (const [k, v] of Object.entries(times))
  console.log(k, "median and p95 ms", select(v));
for (const workers of [4, 6]) {
  const avg = [];
  for (let trial = 0; trial < 3; trial++) {
    const t = performance.now(),
      results = await extractMany(pages, { workers });
    avg.push((performance.now() - t) / pages.length);
    for (let j = 0; j < pages.length; j++)
      assert.deepEqual(results[j].result, predictions[j]);
  }
  console.log(workers, "workers, ms per document including pool startup", avg);
}
fs.writeFileSync("results/replay.json", JSON.stringify(predictions));
