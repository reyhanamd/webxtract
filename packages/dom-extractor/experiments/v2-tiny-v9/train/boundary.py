"""Predict membership in the span from first to last reference paragraph.
Use sentence scores on both sides, document position, links and DOM structure.
"""

from common import *
from align import align


def inputs(scores, g):
    n = len(scores)
    i = np.arange(n)
    signals = [
        scores,
        i / n,
        np.maximum.accumulate(scores),
        np.maximum.accumulate(scores[::-1])[::-1],
    ]
    for v in [scores, (scores >= 0.75).astype(float)]:
        c = np.r_[0.0, v.cumsum()]
        for k in (4, 16):
            l = np.maximum(0, i - k)
            r = np.minimum(n, i + k + 1)
            signals.extend(
                [
                    (c[i] - c[l]) / np.maximum(1, i - l),
                    (c[r] - c[i + 1]) / np.maximum(1, r - i - 1),
                ]
            )
        signals.extend(
            [c[i] / max(c[-1], 0.001), (c[-1] - c[i + 1]) / max(c[-1], 0.001)]
        )
    return np.column_stack([*signals, g]).astype("f")


def train(root):
    xx = []
    yy = []
    ww = []
    for r, m, b, _, g, a in rows(root, "train"):
        if not len(b):
            continue
        bl = m["blocks"]
        ids = set(r.get("keep", []))
        target = np.array([t[0] in ids for t in bl]) if ids else align(r["body"], bl)
        if target.sum() < 2:
            continue
        keep = np.flatnonzero(target)
        if token_f1(r["body"], " ".join(bl[i][1] for i in keep)) < 0.75:
            continue
        pos = np.arange(len(b))
        inside = (pos >= keep[0]) & (pos <= keep[-1])
        p = np.array([t[2] for t in bl])
        weights = np.where(p > 0.28, 2.0, 0.25) * np.where(
            (p >= 0.49) != inside, 1.8, 1.0
        )
        weights *= np.where(
            (abs(pos - keep[0]) <= 5) | (abs(pos - keep[-1]) <= 5), 2.0, 1.0
        )
        xx.append(inputs(p, g))
        yy.extend(inside)
        ww.extend(weights / np.sqrt(len(b)))
    print("pages", len(xx), "blocks", len(yy))
    for name, cfg in [
        ("edge", (32, 8, 25, 0.17)),
        ("edgeS", (22, 7, 25, 0.19)),
        ("edgeL", (50, 9, 25, 0.14)),
    ]:
        model = fit(np.vstack(xx), np.asarray(yy), np.asarray(ww), *cfg)
        save(name, model)
        valid = [
            inputs(np.asarray([t[2] for t in m["blocks"]]), g)
            for r, m, b, _, g, a in rows(root, "valid")
        ]
        np.save(D / (name + ".npy"), model.predict_proba(np.vstack(valid))[:, 1])


if __name__ == "__main__":
    train(sys.argv[1])
