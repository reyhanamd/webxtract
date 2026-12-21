"""Use the previous scoring policy on two independent cohorts."""

import sys, json, statistics
from pathlib import Path

sys.path.insert(0, "../v2-tiny-v8/bench")
from score import score

root = Path(sys.argv[1])
rows = json.loads((root / "challenge.json").read_bytes())
report = {}
for name in sys.argv[2:]:
    results = json.loads(Path("results/" + name + ".json").read_bytes())
    assert [y["id"] for y in results] == [r["id"] for r in rows]
    report[name] = {}
    for group in ["reserve", "mozilla", "all", "blank"]:
        samples = [
            (r, y)
            for r, y in zip(rows, results)
            if r["src"] == group
            or group == "all"
            or (group == "blank" and not r["author"] and r["src"] == "reserve")
        ]
        data = [score(r, y) for r, y in samples]
        values = dict(
            n=len(data),
            hits=[sum(k) for k in list(zip(*data))[:5]],
            mean_body=statistics.mean(x[5] for x in data),
            errors=sum("error" in y for r, y in samples),
            median=statistics.median(y["ms"] for r, y in samples),
        )
        report[name][group] = values
        print(
            name,
            group,
            len(data),
            values["hits"],
            round(values["mean_body"], 4),
            values["errors"],
            round(values["median"], 2),
        )
Path("results/metrics.json").write_text(json.dumps(report, indent=2))
