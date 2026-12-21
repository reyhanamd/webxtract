"""Extend the sibling release with the trained span model."""

from pathlib import Path
import sys, struct


def pack(edge, author="v8", cut=0.5):
    v8 = Path("../v2-tiny-v8/tiny.bin").read_bytes()
    data = bytearray(v8)
    if author != "v8":
        # Forest sizes follow the shared ranker configurations in train/auth.py.
        heads = b"".join(
            Path("fit/" + author + key + ".bin").read_bytes()
            for key in ["rank", "rerank", "presence"]
        )
        if len(heads) != 9686 or len(data) != 29540:
            raise ValueError("unexpected classifier layout")
        data[-len(heads) :] = heads
    struct.pack_into("<f", data, 12, float(cut))
    data += Path("fit/" + edge + ".bin").read_bytes()
    Path("tiny.bin").write_bytes(data)


if __name__ == "__main__":
    pack(*sys.argv[1:])
