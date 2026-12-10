import csv
import json
import sqlite3
import statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path("/tmp/dsv41-pipeline-1210")
REPORT = Path("/home/gengc/code/open_source/vllm/.worktrees/llm-service-optimization/reports/dsv41_a3_a5_prefill_1208")
COMPUTE = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}


def merge(seq):
    out = []
    for s, e in sorted(seq):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def size(seq):
    return sum(e - s for s, e in seq)


def clip(seq, a, b):
    return merge((max(a, s), min(b, e)) for s, e in seq if s < b and e > a)


def intersect(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append([s, e])
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def holes(seq, a, b):
    out = []
    p = a
    for s, e in clip(seq, a, b):
        if s > p:
            out.append([p, s])
        p = e
    if p < b:
        out.append([p, b])
    return out


def mm(v):
    return dict(mean=statistics.mean(v), min=min(v), max=max(v), n=len(v)) if v else None


def load_db(db):
    c = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True)
    ss = dict(c.execute("select id,value from STRING_IDS"))
    scopes = [
        dict(s=int(s), e=int(e), tid=t, name=ss[n])
        for s, e, t, n in c.execute("select startNs,endNs,globalTid,name from PYTORCH_API where type=50003")
    ]
    ops = [
        dict(s=int(s), e=int(e), tid=t, cid=cid, name=ss[n])
        for s, e, t, cid, n in c.execute(
            "select startNs,endNs,globalTid,connectionId,name from PYTORCH_API where type=50001"
        )
    ]
    bygroup = {o["cid"]: o for o in ops if o["cid"] is not None}
    hosts = {raw: bygroup[g] for g, raw in c.execute("select id,connectionId from CONNECTION_IDS") if g in bygroup}
    for s, e, t, cid, n in c.execute("select startNs,endNs,globalTid,connectionId,name from CANN_API"):
        hosts.setdefault(cid, dict(s=int(s), e=int(e), tid=t, cid=cid, name=ss[n]))
    physical = {
        (int(s), int(st), int(ta)): (int(e), cid)
        for s, e, st, ta, cid in c.execute("select startNs,endNs,streamId,taskId,connectionId from TASK")
    }
    c.close()
    tasks = []
    for line, r in enumerate(csv.DictReader((db.parent / "kernel_details.csv").open()), 2):
        if r["Accelerator Core"] == "COMMUNICATION" and not r["Name"].startswith("hcom_"):
            continue
        if r["Stream ID"] == "N/A" or r["Task ID"] == "N/A":
            continue
        s = int(Decimal(r["Start Time(us)"]) * 1000)
        key = (s, int(r["Stream ID"]), int(r["Task ID"]))
        e, cid = physical[key]
        tasks.append(
            dict(
                s=s,
                e=e,
                stream=key[1],
                task=key[2],
                connection=cid,
                type=r["Type"],
                core=r["Accelerator Core"],
                shape=r["Input Shapes"],
                csv_line=line,
                host=hosts.get(cid),
            )
        )
    return scopes, ops, tasks


def a5_worker(db):
    scopes, ops, tasks = load_db(db)
    dp = int(db.parent.parent.name.split("_")[0][2:])
    targets = sorted(
        (r for r in scopes if r["name"] == "nn.Module: AscendDeepseekV41ForCausalLM_0"), key=lambda r: r["s"]
    )
    runners = [r for r in scopes if "model_runner" in r["name"] and r["name"].endswith(": execute_model")]
    samples = [r for r in scopes if "model_runner" in r["name"] and r["name"].endswith(": sample_tokens")]
    dummies = [r for r in scopes if r["name"].endswith(": _dummy_run")]
    steps = []
    for idx, target in enumerate(targets):
        dummy = next(
            (r for r in dummies if r["tid"] == target["tid"] and r["s"] <= target["s"] < target["e"] <= r["e"]), None
        )
        if dummy:
            run = dummy
            end = dummy["e"]
        else:
            run = min(
                (r for r in runners if r["tid"] == target["tid"] and r["s"] <= target["s"] < target["e"] <= r["e"]),
                key=lambda r: r["s"],
            )
            sample = min(
                (r for r in samples if run["e"] <= r["s"] < run["e"] + 100_000_000), key=lambda r: r["s"], default=None
            )
            assert sample is not None
            end = sample["e"]
        layers = sorted(
            (
                r
                for r in scopes
                if r["name"].startswith("nn.Module: DeepseekV41DecoderLayer_")
                and r["tid"] == run["tid"]
                and target["s"] <= r["s"] < target["e"]
            ),
            key=lambda r: r["s"],
        )
        assert len(layers) == 40
        own = [t for t in tasks if t["host"] and t["host"]["tid"] == run["tid"] and run["s"] <= t["host"]["s"] < end]
        assert own
        iv = merge((t["s"], t["e"]) for t in own)
        first = next(t for t in own if t["type"] == "HcPre")
        step = dict(
            step=idx,
            dp=dp,
            mode="dummy" if dummy else "real",
            runner_start_ns=run["s"],
            host_end_ns=end,
            tid=run["tid"],
            device_start_ns=iv[0][0],
            device_end_ns=iv[-1][1],
            own=iv,
            before_start_ns=iv[0][0],
            before_end_ns=min(t["s"] for t in own if layers[0]["s"] <= t["host"]["s"] < layers[0]["e"]),
            query_shape=first["shape"],
            task_count=len(own),
        )
        steps.append(step)
    return dict(dp=dp, database=str(db), steps=steps), tasks, scopes, ops


def compute(worker, tasks):
    au = merge((t["s"], t["e"]) for t in tasks)
    cu = merge((t["s"], t["e"]) for t in tasks if t["core"] in COMPUTE)
    steps = worker["steps"]
    tr = []
    gs = []
    for i, r in enumerate(steps):
        others = merge(x for j, r2 in enumerate(steps) if j != i for x in r2["own"])
        for name, a, b in [
            ("full", r["device_start_ns"], r["device_end_ns"]),
            ("before_layers", r["before_start_ns"], r["before_end_ns"]),
        ]:
            h = holes(r["own"], a, b)
            allfill = size(intersect(h, au))
            of = size(intersect(h, others))
            gs.append(
                dict(
                    step=r["step"],
                    mode=r["mode"],
                    window=name,
                    wall_ms=(b - a) / 1e6,
                    own_gap_ms=size(h) / 1e6,
                    filled_other_step_ms=of / 1e6,
                    filled_background_or_unowned_ms=(allfill - of) / 1e6,
                    no_task_ms=(size(h) - allfill) / 1e6,
                )
            )
        if i:
            p = steps[i - 1]
            a = p["device_end_ns"]
            b = r["device_start_ns"]
            gap = (b - a) / 1e6
            x = dict(
                from_step=p["step"],
                to_step=r["step"],
                kind=p["mode"] + "→" + r["mode"],
                signed_gap_ms=gap,
                start_ns=a,
                end_ns=b,
                host_next_entry_lead_ms=(a - r["runner_start_ns"]) / 1e6,
            )
            if b > a:
                x.update(
                    no_task_ms=(b - a - size(clip(au, a, b))) / 1e6,
                    no_compute_task_ms=(b - a - size(clip(cu, a, b))) / 1e6,
                )
            tr.append(x)
    a = steps[0]["device_start_ns"]
    b = steps[-1]["device_end_ns"]
    worker.update(
        transitions=tr,
        step_gaps=gs,
        pipeline=dict(
            wall_ms=(b - a) / 1e6,
            no_task_ms=(b - a - size(clip(au, a, b))) / 1e6,
            no_compute_task_ms=(b - a - size(clip(cu, a, b))) / 1e6,
        ),
    )
    return worker


def main():
    out = []
    for db in sorted((ROOT / "a5").rglob("ascend_pytorch_profiler_*.db")):
        w, t, s, o = a5_worker(db)
        compute(w, t)
        out.append(w)
        print(
            "A5",
            w["dp"],
            [
                (
                    r["step"],
                    r["mode"],
                    round((r["device_end_ns"] - r["device_start_ns"]) / 1e6, 2),
                    r["query_shape"].split(";")[0],
                )
                for r in w["steps"]
            ],
            flush=True,
        )
    gs = [r for w in out for r in w["step_gaps"]]
    tr = [r for w in out for r in w["transitions"]]
    summary = dict(
        step_count=sum(len(w["steps"]) for w in out),
        workers=len(out),
        transitions={
            k: mm([r[k] for r in tr if k in r])
            for k in ["signed_gap_ms", "no_task_ms", "no_compute_task_ms", "host_next_entry_lead_ms"]
        },
        transition_types={
            kind: dict(
                count=len(rr := [r for r in tr if r["kind"] == kind]),
                signed_gap_ms=mm([r["signed_gap_ms"] for r in rr]),
                no_task_ms=mm([r["no_task_ms"] for r in rr if "no_task_ms" in r]),
            )
            for kind in sorted(set(r["kind"] for r in tr))
        },
    )
    for mode in ["all", "real", "dummy"]:
        for window in ["full", "before_layers"]:
            rr = [r for r in gs if r["window"] == window and (mode == "all" or r["mode"] == mode)]
            summary[mode + "_" + window] = {
                k: mm([r[k] for r in rr])
                for k in [
                    "wall_ms",
                    "own_gap_ms",
                    "filled_other_step_ms",
                    "filled_background_or_unowned_ms",
                    "no_task_ms",
                ]
            }
    summary["any_task_coverage_pct"] = 100 * (
        1 - sum(w["pipeline"]["no_task_ms"] for w in out) / sum(w["pipeline"]["wall_ms"] for w in out)
    )
    summary["compute_task_residence_coverage_pct"] = 100 * (
        1 - sum(w["pipeline"]["no_compute_task_ms"] for w in out) / sum(w["pipeline"]["wall_ms"] for w in out)
    )
    result = dict(summary=summary, workers=out)
    (ROOT / "a5_pipeline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
