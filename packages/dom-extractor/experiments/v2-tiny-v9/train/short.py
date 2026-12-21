"""Fit a short-story classifier using training pages with shortened bodies."""

import json
import sys
from pathlib import Path

import numpy as np

from common import fit, pack, token_f1


def dataset(cache, split):
    masks = json.loads((cache / (split + ".crop.json")).read_bytes())
    x = np.memmap(cache / (split + ".short.bin"), mode="r", dtype="<f4").reshape(
        -1, 467
    )
    offset = 0
    data, labels, weights, meta = [], [], [], []
    for line in (cache / (split + ".short.jsonl")).open():
        r = json.loads(line)
        mask = masks[r["id"]]
        keep = set(mask["keep"])
        b = r["blocks"]
        n = len(b)
        y = np.array([i in keep for i in range(n)])
        p = np.array([t[2] for t in b])
        words = np.array([len(t[1].split()) for t in b])
        text = "\n\n".join(t[1] for t, positive in zip(b, y) if positive)
        if text != mask["body"]:
            raise ValueError("changed block order")
        data.append(np.column_stack((p, r["span"], x[offset : offset + n])).astype("f"))
        offset += n
        labels.extend(y)
        weight = np.clip(words, 2, 40) ** 0.4
        weight *= 1 + 0.4 * (y != (p > 0.49))
        weights.extend(weight / max(1, weight[y].sum()) ** 0.6)
        meta.append((r, mask))
    if offset != len(x):
        raise ValueError("stale crop data")
    return np.vstack(data), np.array(labels), np.array(weights), meta


def train(cache):
    x, y, w, _ = dataset(cache, "train")
    val, _, _, meta = dataset(cache, "valid")
    print("train", len(y), "positive", int(y.sum()))
    for it, leaves in [(24, 12), (40, 12), (48, 11)]:
        model = fit(x, y, w, it, leaves, 22, 0.15, 0.8)
        pred = model.predict_proba(val)[:, 1]
        raw = pack(model)
        (cache / f"short{it}.bin").write_bytes(
            (cache / "table30.bin").read_bytes() + raw
        )
        old = [token_f1(m["body"], r["prediction"]) for r, m in meta]
        print(it, len(raw), "baseline", np.mean(old), sum(v >= 0.9 for v in old))
        for frac in [0.35, 0.65, 1]:
            scores = []
            i = 0
            for r, m in meta:
                n = len(r["blocks"])
                p = val[i : i + n, 0]
                blended = frac * pred[i : i + n] + (1 - frac) * p
                text = " ".join(
                    b[1] for b, prob in zip(r["blocks"], blended) if prob >= 0.49
                )
                scores.append(token_f1(text, m["body"]))
                i += n
            print(frac, np.mean(scores), sum(v >= 0.9 for v in scores))


if __name__ == "__main__":
    train(Path(sys.argv[1]))
