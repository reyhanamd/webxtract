"""Generate short-body counterfactuals without taking text from evaluation sites."""

from pathlib import Path
import json
import sys

import numpy as np

from align import align
from common import token_f1


def crop(root, cache, split):
    pages = json.loads((root / (split + ".json")).read_bytes())
    rng = np.random.default_rng(241)
    out = {}
    with (cache / (split + ".jsonl")).open() as source:
        for r, line in zip(pages, source, strict=True):
            trace = json.loads(line)
            assert trace["sha256"] == r["sha256"]
            b = trace["blocks"]
            ref = r.get("body")
            if not ref or not b:
                continue
            ids = set(r.get("keep") or [])
            match = [i for i, v in enumerate(b) if v[0] in ids]

            def quality(indices):
                return token_f1(ref, " ".join(b[i][1] for i in indices))

            if quality(match) < 0.95:
                match = np.flatnonzero(align(ref, b)).tolist()
            if not match or quality(match) < 0.94:
                continue
            n = int(rng.choice([55, 95, 165, 240, 320]))
            length = 0
            for j, ix in enumerate(match):
                length += len(b[ix][1].split())
                if length >= n:
                    break
            if length < 25 or length > 420:
                continue
            retained = match[: j + 1]
            # Drop the remainder of the story. Retain surrounding candidates.
            out[r["id"]] = dict(
                keep=retained,
                remove=match[j + 1 :],
                body="\n\n".join(b[i][1] for i in retained),
            )
    print(split, len(out))
    (cache / (split + ".crop.json")).write_text(json.dumps(out))


if __name__ == "__main__":
    for split in ("train", "valid"):
        crop(Path(sys.argv[1]), Path(sys.argv[2]), split)
