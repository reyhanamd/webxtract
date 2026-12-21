"""Train from archived block IDs or align reference text to DOM blocks."""

from common import *


def tok(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).lower())


def align(ref, blocks):
    # Require consecutive phrase matches for long blocks. A repeated tiny
    # label alone is weak evidence until its neighboring blocks match.
    tokens = tok(ref)
    chunks = {n: set(zip(*(tokens[i:] for i in range(n)))) for n in (1, 2, 3, 4)}
    vals = []
    for _, text, _ in blocks:
        terms = tok(text)
        n = min(4, len(terms))
        if not n:
            vals.append(0)
            continue
        match = sum(s in chunks[n] for s in zip(*(terms[i:] for i in range(n))))
        vals.append(match / (len(terms) - n + 1))
    return np.array(
        [
            v >= 0.60
            and (
                len(b[1]) > 16
                or max(vals[max(i - 2, 0) : i] + vals[i + 1 : i + 3] + [0]) >= 0.75
            )
            for i, (b, v) in enumerate(zip(blocks, vals))
        ]
    )
