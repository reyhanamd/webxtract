"""Reuse the prior offline review layout. Show source groups independently."""

from collections import Counter
import sys, json
from pathlib import Path
from eng_universe.extraction.v2.candidates import _alnum_tokens

sys.path.insert(0, "../v2-tiny-v8/bench")
from score import score

d = Path("results")


def load(k):
    return json.loads((d / (k + ".json")).read_bytes())


pages = json.loads((Path(sys.argv[1]) / "challenge.json").read_bytes())
evidence = load("evidence")
engines = {k: load(k) for k in ["v9", "v8", "readability"]}
out = []
for i, r in enumerate(pages):
    row = {
        k: r[k] for k in ("id", "site", "url", "author", "body", "title", "date", "src")
    }
    row["evidence"] = evidence[i]
    for k, preds in engines.items():
        p = preds[i]
        assert p["id"] == row["id"]
        ref, got = [Counter(_alnum_tokens(t or "")) for t in (r["body"], p.get("body"))]
        match = sum((ref & got).values())
        row[k] = dict(
            p,
            flags=score(r, p),
            precision=match / max(1, sum(got.values())),
            recall=match / max(1, sum(ref.values())),
        )
    out.append(row)
raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
template = Path("../v2-tiny-v8/bench/template.html").read_text()
template = (
    template.replace("All 500 sites", "All sites")
    .replace(
        '<option value="v8">Tiny v8</option>', '<option value="v9">Tiny v9</option>'
    )
    .replace(
        '<option value="v7">Tiny v7</option>', '<option value="v8">Tiny v8</option>'
    )
    .replace("selectedIndex = 83", "selectedIndex = 0")
)
template = (
    template.replace(
        '<select id="engine"',
        '''<select id="cohort" aria-label="Cohort"><option value="reserve">WCXB held out</option><option value="mozilla">Mozilla fixtures</option></select><select id="engine"''',
    )
    .replace(
        "list = all.filter((r) => {",
        'list = all.filter((r) => {if(r.src!==$("cohort").value)return false;',
    )
    .replace('$("engine").onchange =', '$("cohort").onchange = $("engine").onchange =')
)
(d / "Webxtract-v9-Review.html").write_text(template.replace("@@DATA@@", raw))
