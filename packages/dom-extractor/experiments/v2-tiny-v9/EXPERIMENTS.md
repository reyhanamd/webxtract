# Tiny body experiments

This branch tests a compact, learned article span model, revised author labels and a faster HTML preprocessing pass. The stable release stays on main. The code requires private local checkpoints. Neither the training material nor model parameters are distributed here.

## Readability as an offline teacher

Readability and jsdom are development dependencies. Only the training split supplies teacher labels. The normal package retains the original short-story classifier. Building it needs the private checkpoint.

Generate a baseline cache via the refit instructions below. Keep the output directory private and separate. Use the original data manifest and matching cache.

```sh
node train/teacher.cjs "$DATA" "$OUTPUT"
"$PYTHON" train/distill.py "$DATA" "$CACHE" "$OUTPUT"
```

The teacher runs on full HTML. The trainer aligns its text with the blocks retained in shortened training examples. It ignores teacher predictions below 0.90 word F1 against the original reference. The four checkpoints use identical feature columns, tree limits and seeds.

- `control.bin` must reproduce the original 40-tree short-story model byte for byte.
- `confirmed.bin` increases the weight of missed or extra blocks when the teacher and reference agree.
- `soft.bin` gives the teacher up to 20 percent of the target weight on disagreeing blocks.
- `selective.bin` increases weights only on confirmed blocks from pages where Readability passed and the baseline full-page extractor failed.

To evaluate each variant, use a separate build directory with that checkpoint as tiny.bin. Compare the same validation and evaluation manifests with the frozen control. These experiments do not establish a blind performance estimate. In particular, the full-page baseline has already trained on these training sites, so its in-sample errors understate the opportunities for a teacher on new sites.

## Package budget

The build transforms the binary HTML entity lookup table into four streams and encodes relative branch offsets. A build-time assertion checks the reconstructed table against the original. The runtime restores the table and the Brotli-compressed checkpoint once on import. The original tiny.bin is a private build input. The npm artifact includes tiny.bin.br, which is also a private model artifact.

The package test measures the entire npm archive, including metadata, documentation and third-party notices. The separate runtime test sums gzip level 9 sizes for the two JS modules and the compressed weights. Both limits are 99,000 bytes. The unpacked files and in-memory working set are larger.

## Run

With a compatible tiny.bin here, run `npm install`, `npm run build` and `npm test`. The build checks a standalone runtime and a separate worker adapter. The size test sums gzip level 9 across the two JavaScript files and the weights.

```js
import { extract } from './tiny.mjs'
import { extractMany } from './tiny.batch.mjs'

const article = await extract(html, { url })
const batch = await extractMany([{ html, url }], { workers: 4 })
```

For one page use extract. For ETL, pass many pages in a single call to amortize worker startup. Batch rows preserve input order and contain either result or error. The benchmark times single requests separately from whole batches, including worker startup and shutdown. The time per document in a parallel batch measures throughput.

## Body refit

This experiment retains the original paragraph classifier. A second model considers tables that have strong surrounding article evidence. Another classifier scores blocks in short stories, using the original paragraph and span scores alongside DOM features. On short pages the final score combines 65% of the original estimate with 35% of the new prediction. The article gate and author model still consume the original scores.

The table training labels compare contiguous word triples from rendered cells with the reference text. The short-story training examples remove the later article blocks from the candidate list while keeping other candidates. The underlying DOM remains available. Synthetic results measure robustness to shorter text, with no guarantee that they transfer to real news layouts.

The extractor also uses Unicode word segmentation for long runs of Han or Japanese characters. The word count affects the page classifier before body selection. This can change metadata when the page would previously have been rejected. The original text stays intact.

### Refit the optional classifiers

Use the original v9 body recovery checkpoint in this directory as tiny.bin. The original is 30,382 bytes. Set PYTHONPATH to the repository root and PYTHON to the Python environment with NumPy and scikit-learn. Keep DATA and CACHE private. The input directory must contain train.json and valid.json, including original HTML paths and SHA-256 digests. Use a new cache directory for each run.

```sh
sh train/refit-body.sh "$DATA" "$CACHE"
```

The script writes the selected checkpoint to `$CACHE/short40.bin`. To test it, place a copy as tiny.bin in a separate experiment checkout and run the build and tests there. Keep the base checkpoint for future refits. The optional `train/refine.py` experiment also supports `prepare full deep corrections` after the data and cache arguments. It compares full paragraph replacements and residual trees. Those alternatives are excluded from the selected checkpoint.

## Body recovery

The earlier recovery pass uses the existing checkpoint without retraining. It restores explicitly paired React stream segments before the page classifier runs. A second HTML parse locates the relevant offsets only on pages with recognized placement instructions. It does not execute scripts or emulate a browser. Other rendering protocols and loading placeholders can still cause errors.

The body selector filters comment and related-content blocks when enough independent prose remains. It collapses repeated runs and duplicate cards, retains supported sequences of tables under headings and renders simple tables without repeating column labels. These rules can remove intentional repetition or prose in mislabeled containers. The Node bundle stores the named HTML entity table in Brotli form and inflates it once on import.

Run the following comparison on predictions produced by the benchmark below. Keep the same references and row order across extractors. Use separate output directories for each run.

```sh
python3 bench/body.py "$DATA/challenge.json" results/readability.json results/v9.json
```

The main pass threshold is word F1 of at least 0.90. The additional metric compares contiguous sequences of five words to detect local ordering mistakes. Neither score guarantees entire paragraphs are in order. The original challenge and replay sets have now informed development and should no longer be described as blind tests for this branch.

## Implementation

The archive preprocessing pass skips complete navigation, sidebar and other low-value sections while keeping structured article scripts. It falls back to parsing the full input when it encounters unbalanced sections. Unusual markup can still hide a real paragraph, date or byline in a section that gets skipped. Block IDs refer to the preprocessed page.

The span classifier estimates whether each block falls between the first and last aligned article blocks. It learns from both directions using paragraph scores, neighboring score averages, the fraction of evidence before and after each block and DOM container features. It can recover a borderline paragraph inside the span and discard weak candidates beyond it. The paragraph model still decides whether a block itself looks like article text.

The author rankers and presence model use updated training references. Unknown credits can be marked uncertain and excluded from fitting. Article-level structured credits can disagree with visible credits. The review script applies explicit decisions by ID and HTML hash to a new file while preserving the original. Never train on reviewed evaluation pages.

## Reproducing the original training run

Set PYTHONPATH to the repository root and use the same Python and Node dependencies as Tiny v8. Supply its original tiny.bin and feature traces alongside this directory. Reuse the exact manifest order for train.json, augment.json and valid.json. From a clean output directory run `sh train/refit.sh "$DATA"`. All validation and benchmark files stay private.

The original evaluation used one archived article per previously unused registrable domain. Include prior.json with the domain exclusion list, reviewed.json with the previous evaluation records, challenge.json with the new records and challenge.sha with the original SHA-256 lock. Each new record needs id, site, url, path, sha256, title, body, author, date and src. The reserve group uses unused [WCXB](https://github.com/Murrough-Foley/web-content-extraction-benchmark) articles by Murrough Foley under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The separate mozilla group uses [Readability test fixtures](https://github.com/mozilla/readability/tree/main/test/test-pages). These fixtures reflect Readability's own expected behavior. Keep this diagnostic group separate when comparing extractors. Archived content retains its original rights.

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
