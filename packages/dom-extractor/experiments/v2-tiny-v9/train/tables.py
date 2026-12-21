"""Learn whether a table belongs to the article from the JS score and its context."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from align import tok
from common import fit, pack


def features(root, cache, split):
    matrix = np.memmap(cache / (split + ".bin"), mode="r", dtype="<f4").reshape(-1, 467)
    rows = json.loads((root / (split + ".json")).read_bytes())
    offset = 0
    with (cache / (split + ".jsonl")).open() as stream:
        for r, line in zip(rows, stream, strict=True):
            trace = json.loads(line)
            if (trace["id"], trace["sha256"]) != (r["id"], r["sha256"]):
                raise ValueError("stale trace")
            blocks = trace["blocks"]
            n = len(blocks)
            x = matrix[offset : offset + n]
            offset += n
            if not r["body"] or not x[:, 8].any():
                continue
            tokens = tok(r["body"])
            phrases = set(zip(tokens, tokens[1:], tokens[2:]))
            for i in np.flatnonzero(x[:, 8]):
                _, text, p = blocks[i]
                words = tok(text)
                coverage = sum(
                    gram in phrases for gram in zip(words, words[1:], words[2:])
                ) / max(1, len(words) - 2)
                # Include the page and neighborhood scores used by the live decoder.
                row = np.r_[p, trace["span"][i], x[i]].astype("f")
                yield r["site"], len(words), coverage, row
    if offset != len(matrix):
        raise ValueError("incomplete trace")


def dataset(root, cache, split):
    groups, size, coverage, x = zip(*features(root, cache, split))
    size = np.asarray(size)
    coverage = np.asarray(coverage)
    keep = (size >= 8) & ((coverage <= 0.20) | (coverage >= 0.60))
    return (
        np.vstack(x)[keep],
        coverage[keep] >= 0.60,
        np.asarray(groups)[keep],
        size[keep],
    )


def train(root, cache):
    x, y, group, size = dataset(root, cache, "train")
    print(len(y), "tables on", len(set(group)), "sites", y.sum(), "positive")
    w = np.clip(size / 30, 0.5, 4.0) ** 0.5
    old = x[:, 0] >= 0.49
    print("prior", (old == y).sum(), "FP", sum(old & ~y), "FN", sum(~old & y))
    for it in (14, 30, 50):

        def model(ix):
            return fit(x[ix], y[ix], w[ix], it, 5, 10, 0.14, 0.75)

        pred = np.zeros(len(y))
        for tr, test in GroupKFold(5).split(x, y, group):
            pred[test] = model(tr).predict_proba(x[test])[:, 1]
        new = pred >= 0.5
        print(
            it,
            "grouped validation",
            (new == y).sum(),
            "FP",
            sum(new & ~y),
            "FN",
            sum(~new & y),
            "word error",
            size[new != y].sum(),
            size[old != y].sum(),
        )
        trained = model(slice(None))
        packed = pack(trained)
        (cache / f"table{it}.bin").write_bytes(
            (cache / "tiny.bin").read_bytes() + packed
        )
        val = list(features(root, cache, "valid"))
        prob = trained.predict_proba(np.vstack([r[3] for r in val]))[:, 1]
        for (site, n, match, row), guess in zip(val, prob):
            if n > 100 and (row[0] >= 0.49) != (guess >= 0.5):
                print(
                    site, n, round(match, 2), round(float(row[0]), 2), round(guess, 2)
                )


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:3]))
