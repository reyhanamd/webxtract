import fs from "node:fs";
import { gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import path from "node:path";
import { extract } from "../tiny.mjs";
const [root, file, output, rounds] = process.argv.slice(2);
const rows = JSON.parse(fs.readFileSync(path.join(root, file + ".json")));
const input = rows.map((r) => {
  let b = fs.readFileSync(path.resolve(root, r.path));
  if (r.path.endsWith(".gz")) b = gunzipSync(b);
  if (createHash("sha256").update(b).digest("hex") !== r.sha256)
    throw Error("HTML changed");
  return [b.toString(), { url: r.url }];
});
for (const args of input.slice(0, 18)) await extract(...args);
let out = [];
for (let i = 0; i < Number(rounds); i++) {
  out = [];
  let t = [];
  for (const args of input) {
    const start = performance.now();
    out.push(await extract(...args));
    t.push(performance.now() - start);
  }
  t.sort((a, b) => a - b);
  console.log(
    output,
    t[Math.floor(t.length * 0.5)].toFixed(2),
    t[Math.floor(t.length * 0.95)].toFixed(2),
  );
}
fs.writeFileSync(output, JSON.stringify(out));
