import json
import sqlite3
from pathlib import Path

from analyze_gaps import clip, merge, mm, size

P = Path("/tmp/dsv41-pipeline-1210")
x = json.loads((P / "a3_host_causes.json").read_text())
a = json.loads(Path("/tmp/dsv41-p1208/pipeline_analysis.json").read_text())
by = {(w["dp"], r["to_step"]): r for w in a["workers"] for r in w["transitions"]}
rows = []
for w in a["workers"]:
    c = sqlite3.connect("file:" + w["worker"] + "?mode=ro", uri=True)
    ss = dict(c.execute("select id,value from STRING_IDS"))
    keep = [
        i
        for i, n in ss.items()
        if ("mooncake_backend.py" in n and n.endswith(": put")) or "batch_put_from_multi_buffers" in n
    ]
    scopes = [
        dict(s=int(s), e=int(e), tid=t, name=ss[n])
        for s, e, t, n in c.execute(
            "select startNs,endNs,globalTid,name from PYTORCH_API where type=50003 and name in ("
            + ",".join("?" for _ in keep)
            + ")",
            keep,
        )
    ]
    c.close()
    for r in [r for r in x["transitions"] if r["dp"] == w["dp"]]:
        t = by[w["dp"], r["to_step"]]
        aa = t["start_ns"]
        bb = t["end_ns"]
        selected = [s for s in scopes if s["s"] < bb and s["e"] > aa]
        iv = merge((s["s"], s["e"]) for s in selected if "mooncake_backend.py" in s["name"])
        bi = merge((s["s"], s["e"]) for s in selected if "batch_put_from_multi_buffers" in s["name"])
        rows.append(
            dict(
                dp=w["dp"],
                to_step=r["to_step"],
                put_boundary_ms=size(clip(iv, aa, bb)) / 1e6,
                builtin_put_boundary_ms=size(clip(bi, aa, bb)) / 1e6,
                scopes=selected,
            )
        )
print(json.dumps({k: mm([r[k] for r in rows]) for k in ["put_boundary_ms", "builtin_put_boundary_ms"]}, indent=2))
(P / "store_tail.json").write_text(
    json.dumps(
        dict(
            summary={k: mm([r[k] for r in rows]) for k in ["put_boundary_ms", "builtin_put_boundary_ms"]},
            transitions=rows,
        ),
        indent=2,
    )
    + "\n"
)
