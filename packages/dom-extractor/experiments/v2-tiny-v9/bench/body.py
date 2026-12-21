"""Compare frozen predictions on the same rows, including local word order.

Pass a reference JSON array, then two or more outputs from bench/run.mjs.
Each file must have exactly one row per ID in reference order.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from eng_universe.extraction.v2.candidates import _alnum_tokens, token_f1


def phrases(text):
    words = _alnum_tokens(text or "")
    return Counter(zip(*(words[i:] for i in range(5))))


def measure(row, pred):
    if pred.get("error") or pred.get("rejected"):
        return 0.0, 0.0
    ref, out = row["body"], pred.get("body")
    a, b = phrases(ref), phrases(out)
    total = sum(a.values()) + sum(b.values())
    f1 = token_f1(ref, out)
    return f1, 2 * sum((a & b).values()) / total if total else f1


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("references", type=Path)
    cli.add_argument("predictions", type=Path, nargs="+")
    args = cli.parse_args()
    rows = json.loads(args.references.read_bytes())
    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate references")
    previous = None
    for path in args.predictions:
        predictions = json.loads(path.read_bytes())
        if [p["id"] for p in predictions] != ids:
            raise ValueError(f"misaligned predictions in {path}")
        data = [measure(r, p) for r, p in zip(rows, predictions)]
        for group in sorted({r.get("src", "all") for r in rows}):
            ix = [i for i, r in enumerate(rows) if r.get("src", "all") == group]
            scores, ordered = zip(*(data[i] for i in ix))
            passed = {i for i in ix if data[i][0] >= 0.90}
            print(path.stem, group, f"{len(passed)}/{len(ix)}",
                  f"word F1 {mean(scores):.2%}", f"5-gram F1 {mean(ordered):.2%}",
                  "errors", sum(bool(predictions[i].get("error")) for i in ix))
            if previous is not None:
                base = {i for i in ix if previous[i][0] >= 0.90}
                print("  vs first file", len(passed - base), "gains", len(base - passed), "losses")
        if previous is None:
            previous = data


if __name__ == "__main__":
    main()
