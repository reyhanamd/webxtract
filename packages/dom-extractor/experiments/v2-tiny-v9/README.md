# Tiny v9 experiment

This branch tests a compact, learned article span model, revised author labels and a faster HTML preprocessing pass. The stable release stays on main. The code requires private local checkpoints. Neither the training material nor model parameters are distributed here.

## Run

With a compatible tiny.bin here, run `npm install`, `npm run build` and `npm test`. The build checks a standalone runtime and a separate worker adapter. The size test sums gzip level 9 across the two JavaScript files and the weights.

```js
import { extract } from './tiny.mjs'
import { extractMany } from './tiny.batch.mjs'

const article = await extract(html, { url })
const batch = await extractMany([{ html, url }], { workers: 4 })
```

For one page use extract. For ETL, pass many pages in a single call to amortize worker startup. Batch rows preserve input order and contain either result or error. The benchmark times single requests separately from whole batches, including worker startup and shutdown. The time per document in a parallel batch measures throughput.

## Implementation

The archive preprocessing pass skips complete navigation, sidebar and other low-value sections while keeping structured article scripts. It falls back to parsing the full input when it encounters unbalanced sections. Unusual markup can still hide a real paragraph, date or byline in a section that gets skipped. Block IDs refer to the preprocessed page.

The span classifier estimates whether each block falls between the first and last aligned article blocks. It learns from both directions using paragraph scores, neighboring score averages, the fraction of evidence before and after each block and DOM container features. It can recover a borderline paragraph inside the span and discard weak candidates beyond it. The paragraph model still decides whether a block itself looks like article text.

The author rankers and presence model use updated training references. Unknown credits can be marked uncertain and excluded from fitting. Article-level structured credits can disagree with visible credits. The review script applies explicit decisions by ID and HTML hash to a new file while preserving the original. Never train on reviewed evaluation pages.

## Reproduction

Set PYTHONPATH to the repository root and use the same Python and Node dependencies as Tiny v8. Supply its original tiny.bin and feature traces alongside this directory. Reuse the exact manifest order for train.json, augment.json and valid.json. From a clean output directory run `sh train/refit.sh "$DATA"`. All validation and benchmark files stay private.

The new evaluation uses one archived article per previously unused registrable domain. Include prior.json with the domain exclusion list, reviewed.json with the previous evaluation records, challenge.json with the new records and challenge.sha with the original SHA-256 lock. Each new record needs id, site, url, path, sha256, title, body, author, date and src. The reserve group uses unused [WCXB](https://github.com/Murrough-Foley/web-content-extraction-benchmark) articles by Murrough Foley under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The separate mozilla group uses [Readability test fixtures](https://github.com/mozilla/readability/tree/main/test/test-pages). These fixtures reflect Readability's own expected behavior. Keep this diagnostic group separate when comparing extractors. Archived content retains its original rights.

```sh
python3 bench/check.py "$DATA" --freeze
for model in v9 v8 large readability extractus; do
  node bench/run.mjs "$DATA" "$model"
done
"$NEWS_PY" bench/run.py "$DATA" newspaper
"$TRAF_PY" bench/run.py "$DATA" trafilatura
shasum -a 256 -c results/frozen.sha256
python3 bench/report.py "$DATA" v9 v8 large readability extractus trafilatura newspaper
node bench/latency.mjs "$PREVIOUS_MANIFEST"
```

Build the root Node package before testing Large. Use isolated offline environments with Newspaper4k 0.9.6 and Trafilatura 2.2.0. For the local reviewer, run the prior HTML evidence collector with challenge.json linked as blind.json in the private data directory, then run `python3 bench/review.py "$DATA"`. The reviewer embeds article text. Keep it local.

Report title and body as the fraction of pages reaching 0.90 word-multiset F1. Authors require exact normalized sets. Publication dates compare calendar days. Errors and rejected articles fail every field. Preserve the original labels and disclose any later review separately.
