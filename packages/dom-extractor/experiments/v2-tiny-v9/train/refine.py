"""Fit paragraph classifiers using only the frozen checkpoint's training errors."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from align import align
from common import fit, pack, token_f1


def examples(root, cache):
    matrix = np.memmap(cache / "train.bin", mode="r", dtype="<f4").reshape(-1, 467)
    offset = 0
    train = json.loads((root / "train.json").read_bytes())
    valid = json.loads((root / "valid.json").read_bytes())
    if {r["sha256"] for r in train} & {r["sha256"] for r in valid}:
        raise ValueError("validation leakage")
    with (cache / "train.jsonl").open() as source:
        for row, line in zip(train, source, strict=True):
            trace = json.loads(line)
            if trace["id"] != row["id"] or row["sha256"] != trace["sha256"]:
                raise ValueError("stale trace")
            blocks = trace["blocks"]
            n = len(blocks)
            offset += n
            if not n or not row["body"]:
                continue
            ref = row["body"]
            # Block IDs can shift after pruning. Align by text when it fits better.
            gold = set(row.get("keep") or [])

            def quality(mask):
                return token_f1(
                    ref, " ".join(blocks[i][1] for i in np.flatnonzero(mask))
                )

            target = np.array([b[0] in gold for b in blocks])
            score = quality(target)
            if score < 0.97:
                by_text = align(ref, blocks)
                other = quality(by_text)
                if other > score:
                    target, score = by_text, other
            if score < 0.80 or not target.any():
                continue
            p = np.array([b[2] for b in blocks])
            words = np.array([len(b[1].split()) for b in blocks])
            errors = (p >= 0.49) != target
            first, last = np.flatnonzero(target)[[0, -1]]
            idx = np.arange(n)
            edge = (abs(idx - first) <= 3) | (abs(idx - last) <= 3)
            # Prioritize mistakes where a good extraction is demonstrably possible.
            gap = max(0, score - token_f1(ref, trace["prediction"]))
            weight = (np.clip(words, 2, 80) / 12) ** 0.45
            weight *= min(1.8, (750 / (words[target].sum() + 40)) ** 0.45)
            weight *= (0.7 if gold else 1.25) * score**2
            weight *= (1 + 0.8 * errors + 0.35 * edge) * (1 + min(1, 3 * gap))
            yield matrix[offset - n : offset], target, p, weight, words, edge
    if offset != len(matrix):
        raise ValueError("bad trace length")


def prepare(root, cache):
    rng = np.random.default_rng(29)
    labels, probs, weights = [], [], []
    hard = pages = false_pos = false_neg = 0
    with (cache / "selected.f32").open("wb") as file:
        for x, y, p, w, words, edge in examples(root, cache):
            keep = y | (p > 0.035) | (words >= 10) | edge | (rng.random(len(p)) < 0.2)
            pages += 1
            hard += int(((p >= 0.49) != y).any())
            false_pos += int(((p >= 0.49) & ~y).sum())
            false_neg += int(((p < 0.49) & y).sum())
            x[keep].tofile(file)
            labels.extend(y[keep])
            probs.extend(p[keep])
            weights.extend(w[keep])
    print(
        "pages",
        pages,
        "with errors",
        hard,
        "FP",
        false_pos,
        "FN",
        false_neg,
        "selected",
        len(labels),
        flush=True,
    )
    np.savez(cache / "labels.npz", y=labels, p=probs, w=weights)


def replace_body(cache, model, name, append=False):
    data = (cache / "tiny.bin").read_bytes()
    # v9 stores article, title and date before the body forest.
    pos = 16
    for _ in range(4):
        start = pos
        remaining = struct.unpack_from("<H", data, pos + 4)[0]
        pos += 6
        while remaining:
            feature = struct.unpack_from("<H", data, pos)[0]
            pos += 2
            remaining -= 1
            if feature < 32768:
                pos += 2
                remaining += 2
    if append:
        count = struct.unpack_from("<H", data, start + 4)[0]
        extra = struct.unpack_from("<H", model, 4)[0]
        model = (
            data[start : start + 4]
            + struct.pack("<H", count + extra)
            + data[start + 6 : pos]
            + model[6:]
        )
    (cache / (name + ".bin")).write_bytes(data[:start] + model + data[pos:])


def corrections(x, y, p, w, count=42, leaves=16, rate=0.16):
    """Newton updates on top of the actual quantized JS body logits."""
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(87)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    w = w / w.mean()
    raw = bytearray(struct.pack("<fH", 0.0, count))
    for i in range(count):
        prob = 1 / (1 + np.exp(-logits))
        curvature = np.maximum(prob * (1 - prob), 0.01)
        residual = y - prob
        # Sample easy blocks less frequently. Use every block to estimate
        # the final leaf updates, including the regularization term.
        sample = rng.random(len(y)) < np.minimum(1, 0.20 + abs(residual) * 2)
        tree = DecisionTreeRegressor(
            max_leaf_nodes=leaves,
            min_samples_leaf=45,
            max_features=0.45,
            random_state=i,
        )
        tree.fit(
            x[sample],
            (residual / curvature)[sample],
            sample_weight=(w * curvature)[sample],
        )
        t = tree.tree_
        leaf = tree.apply(x)
        delta = np.bincount(leaf, w * residual) / (np.bincount(leaf, w * curvature) + 3)
        step = np.rint(np.clip(delta * rate, -0.5, 0.5) * 4096).astype(int)
        logits += step[leaf] / 4096

        def emit(j):
            if t.children_left[j] == -1:
                raw.extend(struct.pack("<H", 49152 + int(step[j])))
                return
            bits = struct.unpack("<I", struct.pack("<f", t.threshold[j]))[0] >> 10
            raw.extend(
                struct.pack(
                    "<HH", int(t.feature[j]) | ((bits >> 16) << 9), bits & 65535
                )
            )
            emit(t.children_left[j])
            emit(t.children_right[j])

        emit(0)
        yield struct.pack("<fH", 0.0, i + 1) + raw[6:]


def train(cache, variant):
    data = np.load(cache / "labels.npz")
    x = np.memmap(cache / "selected.f32", mode="r", dtype="<f4").reshape(-1, 467)
    y, p, w = data["y"], data["p"], data["w"]
    if variant == "corrections":
        for n, part in enumerate(corrections(x, y, p, w), start=1):
            if n in [8, 16, 24, 32, 40, 42]:
                replace_body(cache, part, "step" + str(n), append=True)
        return
    configs = {"full": (142, 20, 24, 0.12, 0.75), "deep": (116, 25, 18, 0.13, 0.8)}
    model = fit(x, y, w, *configs[variant])
    replace_body(cache, pack(model), variant)


if __name__ == "__main__":
    root, cache = map(Path, sys.argv[1:3])
    for variant in sys.argv[3:]:
        if variant == "prepare":
            prepare(root, cache)
        else:
            train(cache, variant)
