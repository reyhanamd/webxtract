"""Verify one new site per article, all input hashes and split independence."""

import sys, json, hashlib, gzip, re, unicodedata
from pathlib import Path
from collections import Counter, defaultdict

root = Path(sys.argv[1])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(k):
    return json.loads((root / (k + ".json")).read_bytes())


def phrase(s):
    w = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s or "").casefold())
    return {hash(" ".join(w[i : i + 8])) for i in range(len(w) - 7)}


def check():
    test = read("challenge")
    if (
        digest(root / "challenge.json")
        != (root / "challenge.sha").read_text().split()[0]
    ):
        raise ValueError("changed references")
    used = set(read("prior"))
    hashes = set()
    lookup = defaultdict(list)
    sizes = {}
    for r in read("train") + read("valid") + read("augment") + read("reviewed"):
        used.add(r["site"])
        hashes.add(r["sha256"])
        f = phrase(r.get("body"))
        sizes[r["id"]] = len(f)
        for w in f:
            lookup[w].append(r["id"])
    for r in test:
        p = root / r["path"]
        b = p.read_bytes()
        if p.suffix == ".gz":
            b = gzip.decompress(b)
        if (
            hashlib.sha256(b).hexdigest() != r["sha256"]
            or r["sha256"] in hashes
            or r["site"] in used
        ):
            raise ValueError("overlap or altered page")
        used.add(r["site"])
        hashes.add(r["sha256"])
        f = phrase(r["body"])
        counts = Counter(k for w in f for k in lookup[w])
        if any(n / (len(f) + sizes[k] - n) > 0.5 for k, n in counts.items()):
            raise ValueError("possible syndicated duplicate")
    print("verified", len(test), "sites")
    if "--freeze" in sys.argv:
        Path("results").mkdir(exist_ok=True)
        with Path("results/frozen.sha256").open("x") as out:
            for p in [
                Path("tiny.mjs"),
                Path("tiny.bin"),
                Path("tiny.bin.br"),
                Path("tiny.batch.mjs"),
                Path("batch.mjs"),
                Path("../v2-tiny-v8/tiny.mjs"),
                Path("../v2-tiny-v8/tiny.bin"),
                Path("../v2-tiny-v8/bench/score.py"),
                root / "challenge.json",
                *sorted(Path("bench").glob("*.py")),
                *sorted(Path("bench").glob("*.mjs")),
            ]:
                print(digest(p), p, sep="  ", file=out)
        with Path("results/blind.sha").open("x") as out:
            print(digest(root / "challenge.json"), file=out)


if __name__ == "__main__":
    check()
