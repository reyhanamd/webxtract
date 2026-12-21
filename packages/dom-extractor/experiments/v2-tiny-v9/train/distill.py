"""Use Readability as a training-only teacher for Tiny's short-story model."""

import json
import sys
from pathlib import Path

import numpy as np

from align import align
from common import fit, pack, token_f1
from short import dataset


def teacher_targets(root, cache, output, meta, y):
    refs = {
        r["id"]: r
        for r in json.loads((root / "train.json").read_bytes())
        if r.get("body")
    }
    teacher = [
        json.loads(s) for s in (output / "teacher.jsonl").read_text().splitlines()
    ]
    if [r["id"] for r in teacher] != list(refs):
        raise ValueError("incomplete or stale teacher labels")
    by_id = {r["id"]: r for r in teacher}
    # Estimate the gap on full articles before applying the crop. No validation
    # or test predictions take part in this comparison.
    quality_by_id = {}
    with (cache / "train.jsonl").open() as source:
        for line in source:
            r = json.loads(line)
            if r["id"] not in refs:
                continue
            page = by_id[r["id"]]
            ref = refs[r["id"]]
            if r["sha256"] != ref["sha256"] or page["sha256"] != ref["sha256"]:
                raise ValueError("stale teacher or baseline")
            quality_by_id[r["id"]] = (
                token_f1(ref["body"], page.get("text")),
                token_f1(ref["body"], r["prediction"]),
            )
    wins = {k for k, (a, b) in quality_by_id.items() if a >= 0.90 and b < 0.90}
    print("teacher-only passes", len(wins), "/", len(quality_by_id))
    target, confidence, advantage = [], [], []
    accepted = 0
    # Align the full teacher text to surviving blocks only. Cropped-away
    # paragraphs never become negative examples. Reject unreliable pages.
    for r, _ in meta:
        page = by_id[r["id"]]
        ref = refs[r["id"]]
        if page["sha256"] != ref["sha256"] or page["sha256"] != r["sha256"]:
            raise ValueError("stale HTML")
        text = page.get("text") or ""
        quality, _ = quality_by_id[r["id"]]
        n = len(r["blocks"])
        advantage.extend([r["id"] in wins] * n)
        if quality >= 0.90:
            accepted += 1
            target.extend(align(text, r["blocks"]))
            confidence.extend([quality] * n)
        else:
            target.extend(y[len(target) : len(target) + n])
            confidence.extend([0.0] * n)
    print(
        "teacher pages",
        accepted,
        "/",
        len(meta),
        "parse errors",
        sum(bool(p.get("error")) for p in teacher),
    )
    print(
        "teacher-only passes retained after cropping",
        sum(m["id"] in wins for m, _ in meta),
    )
    return np.asarray(target), np.asarray(confidence), np.asarray(advantage)


def train(root, cache, output):
    x, y, w, meta = dataset(cache, "train")
    val, _, _, check = dataset(cache, "valid")
    teacher, confidence, advantage = teacher_targets(root, cache, output, meta, y)
    # Preserve the exact feature space, tree budget, decoder and seed.
    # The reference always wins in the confirmed variant.
    agreement = (teacher == y) & (confidence > 0)
    hard = (x[:, 0] >= 0.49) != y
    print(
        "confirmed mistakes",
        int((agreement & hard).sum()),
        "teacher disagreements",
        int((teacher != y).sum()),
    )
    base = (cache / "table30.bin").read_bytes()
    for variant in ("control", "confirmed", "soft", "selective"):
        weight = w.copy()
        inputs, labels = x, y
        if variant == "confirmed":
            weight *= 1 + 1.5 * agreement * hard * confidence
        if variant == "selective":
            weight *= 1 + 2 * agreement * advantage
        if variant == "soft":
            # Weighted duplicates implement fractional binary targets.
            changed = teacher != y
            amount = 0.2 * confidence[changed]
            inputs = np.vstack((x, x[changed]))
            labels = np.r_[y, teacher[changed]]
            weight = np.r_[w, w[changed] * amount]
            weight[np.flatnonzero(changed)] *= 1 - amount
        model = fit(inputs, labels, weight, 40, 12, 22, 0.15, 0.8)
        packed = base + pack(model)
        (output / (variant + ".bin")).write_bytes(packed)
        if variant == "control" and (cache / "short40.bin").read_bytes() != packed:
            raise ValueError("control did not reproduce the previous checkpoint")
        pred = model.predict_proba(val)[:, 1]
        i, scores = 0, []
        for r, m in check:
            n = len(r["blocks"])
            blended = 0.35 * pred[i : i + n] + 0.65 * val[i : i + n, 0]
            text = " ".join(
                b[1] for b, score in zip(r["blocks"], blended) if score >= 0.49
            )
            scores.append(token_f1(text, m["body"]))
            i += n
        print(
            variant,
            "synthetic validation",
            sum(v >= 0.9 for v in scores),
            "/",
            len(scores),
            "mean",
            round(float(np.mean(scores)), 5),
            flush=True,
        )


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:4]))
