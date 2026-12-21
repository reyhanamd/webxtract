import { trimPage } from "./src/prune.js";
import { extractWithBundle } from "./src/index.js";
import { limits } from "./src/compact.js";
const model = {
  manifest: {
    gbdt_groups: ["date"],
    author_uses_stage1: true,
    thresholds: limits,
  },
};
export async function extract(html, { url = null } = {}) {
  if (
    typeof html !== "string" ||
    !html.trim() ||
    Buffer.byteLength(html) > 10485760 ||
    !/<[a-zA-Z][^>]*>/u.test(html)
  )
    throw Error("Expected HTML up to 10 MB");
  return {
    modelVersion: "tiny-9-refit",
    ...extractWithBundle(trimPage(html), model, { url }),
  };
}
