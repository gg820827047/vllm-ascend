#!/usr/bin/env python3
"""Render the dated 4P2D report and its compact downloadable evidence bundle."""

import html
import json
import zipfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
STYLE = """
:root{color-scheme:light;--ink:#183344;--line:#d9e3eb;--accent:#146780}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f4f7fa;
font:16px/1.8 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main,footer{max-width:1180px;margin:auto;padding:24px}
header{padding-bottom:0}nav{display:flex;flex-wrap:wrap;gap:12px 24px}
a{color:var(--accent)}h1{font-size:30px;line-height:1.4}h2{font-size:23px;margin-top:36px}
h3{font-size:19px}main{background:#fff;border:1px solid var(--line);border-radius:12px;
margin:20px auto}p,li{overflow-wrap:anywhere}pre{padding:16px;overflow:auto;
background:#edf3f7;border-radius:8px}code{font-size:.9em}pre code{font-size:14px}
.table-wrap{overflow-x:auto;margin:18px 0}table{width:100%;border-collapse:collapse;
font-size:14px;min-width:620px}td,th{border-bottom:1px solid var(--line);
padding:10px 12px;text-align:left;vertical-align:top}th{background:#eaf2f7}
summary{cursor:pointer}footer{font-size:14px;color:#526b7c}
a:focus-visible{outline:3px solid #d39731;outline-offset:3px}
@media(max-width:700px){header,main,footer{padding:16px}main{margin:12px}
h1{font-size:25px}h2{font-size:21px}}
"""


def render(source, title):
    """Keep prose and exact tables in Markdown, with a buildless HTML view."""
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    body = parser.render(source)
    body = body.replace('href="README.md"', 'href="report.html"').replace('href="details.md"', 'href="details.html"')
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    nav = (
        '<a href="../llm_service_optimization/index.html">性能专项主页</a>'
        '<a href="report.html#prefill">本轮P</a><a href="report.html#decode">本轮D</a>'
        '<a href="report.html#next">下一步</a><a href="details.html">统计与观测说明</a>'
        '<a href="pd_modules.xlsx" download="4P2D_20261216_模块耗时.xlsx">P／D Excel</a>'
    )
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body><header><nav>{nav}</nav></header><main>{body}</main>"
        "<footer>采集：2026-12-16；报告更新：2026-12-17。"
        "基于离线profiling与P trace；尚无本轮无profiler优化收益实测。</footer></body></html>"
    )


def validate():
    """Reject inconsistent table totals before emitting published HTML."""
    data = json.loads((ROOT / "module_times.json").read_text())
    for side in ("P", "D"):
        rows = data[side]
        columns = list(rows[-1])[1:]
        for column in columns:
            assert abs(sum(row[column] for row in rows[:-1]) - rows[-1][column]) < 1e-6
        assert abs(sum(rows[-1][column] for column in columns[1:]) - rows[-1][columns[0]]) < 1e-6


def main():
    validate()
    (ROOT / "report.html").write_text(render((ROOT / "README.md").read_text(), "4P2D：P／D分段与负载不均"))
    (ROOT / "details.html").write_text(render((ROOT / "details.md").read_text(), "4P2D：统计口径、MAC与专家计数"))
    names = [
        "README.md",
        "details.md",
        "build.py",
        "report.html",
        "details.html",
        "pd_modules.xlsx",
        "p_modules.csv",
        "d_modules.csv",
        "module_times.json",
        "p_dp_load.csv",
        "p_layer_balance.csv",
        "p_moe_rank_comparison.csv",
        "d_dp_activity.csv",
        "validation.json",
    ]
    with zipfile.ZipFile(ROOT / "report_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(ROOT / name, name)
    print("Built 4P2D report, detail view and compact report bundle")


if __name__ == "__main__":
    main()
