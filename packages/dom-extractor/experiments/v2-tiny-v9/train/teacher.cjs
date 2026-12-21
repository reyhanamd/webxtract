// Offline only. Page scripts and subresource loading stay disabled.
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const { gunzipSync } = require("node:zlib");
const { Readability } = require("@mozilla/readability");
const { JSDOM, VirtualConsole } = require("jsdom");

async function run(root, cache) {
  const load = name => JSON.parse(fs.readFileSync(path.join(root, name + ".json")));
  const training = load("train");
  const blocked = new Set(load("valid").map(r => r.sha256));
  const rows = training.filter(r => r.body);
  if (rows.some(r => blocked.has(r.sha256))) throw Error("Overlapping data");
  fs.mkdirSync(cache, { recursive: true });
  const output = path.join(cache, "teacher.jsonl");
  const completed = fs.existsSync(output)
    ? fs.readFileSync(output, "utf8").trim().split("\n").filter(Boolean).map(s => JSON.parse(s))
    : [];
  for (const [i, r] of rows.entries()) {
    if (i < completed.length) {
      if (r.id !== completed[i].id || r.sha256 !== completed[i].sha256)
        throw Error("Stale teacher output");
      continue;
    }
    const data = fs.readFileSync(path.resolve(root, r.path));
    const bytes = r.path.endsWith(".gz") ? gunzipSync(data) : data;
    if (createHash("sha256").update(bytes).digest("hex") !== r.sha256)
      throw Error("HTML changed");
    const record = { id: r.id, sha256: r.sha256 };
    let dom;
    try {
      dom = new JSDOM(bytes.toString(), { url: r.url, virtualConsole: new VirtualConsole() });
      const article = new Readability(dom.window.document).parse();
      record.text = article?.textContent || "";
    } catch (error) {
      record.error = error.name;
    } finally {
      dom?.window.close();
    }
    fs.appendFileSync(output, JSON.stringify(record) + "\n");
    if (i % 20 === 0) await new Promise(setImmediate);
    if ((i + 1) % 200 === 0) console.log(i + 1, "/", rows.length);
  }
  console.log("Processed", rows.length);
}
run(...process.argv.slice(2));
