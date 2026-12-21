"""Apply reviewed changes to a separate copy. Never infer labels from predictions."""

import json, sys
from pathlib import Path

source, revisions, dest = map(Path, sys.argv[1:])
changes = json.loads(revisions.read_bytes())
rows = json.loads(source.read_bytes())
for row in rows:
    if row["id"] not in changes:
        continue
    entry = changes.pop(row["id"])
    if row["sha256"] != entry["sha256"] or row["author"] != entry["prior"]:
        raise ValueError("Source label or HTML changed")
    if entry["status"] in ("visible credit", "article metadata"):
        if not entry["author"]:
            raise ValueError("Missing corrected byline")
        row["author"] = entry["author"]
    elif entry["status"] not in ("unresolved", "no explicit credit found"):
        raise ValueError("Unexpected decision")
if changes:
    raise ValueError("Missing rows")
with dest.open("x") as out:
    json.dump(rows, out)
