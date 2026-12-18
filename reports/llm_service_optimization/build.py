#!/usr/bin/env python3
"""Build the offline service optimization map and its editable task exports."""

import csv
import html
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV_FIELDS = [
    ("id", "ID"),
    ("category_name", "主题"),
    ("stage_names", "请求位置"),
    ("title", "子事项"),
    ("kind", "任务类型"),
    ("priority", "优先级"),
    ("status", "当前状态"),
    ("owner", "责任人"),
    ("role_name", "建议责任角色"),
    ("collaborator_names", "协同角色"),
    ("dependency_names", "前置任务"),
    ("current", "已有证据与范围"),
    ("action_text", "分析或实施步骤"),
    ("deliverable", "交付物"),
    ("expected_benefit", "预期收益"),
    ("metric", "验证指标"),
    ("acceptance", "验收条件"),
    ("evidence_names", "证据索引"),
]


def escape(value):
    return html.escape(str(value), quote=True)


def home_focus_html():
    """Keep only current actions visible; the full ledger stays available below."""
    rows = json.loads((ROOT / "home_focus.json").read_text())["rows"]
    cells = []
    for row in rows:
        links = " / ".join(f'<a href="#task-{task}">{task}</a>' for task in row["tasks"])
        cells.append(
            f"<tr><td><b>{escape(row['title'])}</b><br>{escape(row['scope'])}</td>"
            f"<td>{escape(row['action'])}</td><td>{links}</td></tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>事项／位置</th><th>下一步</th><th>台账</th>'
        "</tr></thead><tbody>" + "".join(cells) + "</tbody></table></div>"
    )


def enrich(data):
    stage_names = {s["id"]: s["title"] for s in data["stages"]}
    stage_names["X"] = "跨阶段"
    ids = {t["id"] for t in data["tasks"]}
    assert len(ids) == len(data["tasks"]), "Duplicate task ID"
    evidence_ids = {e["id"] for e in data["evidence"]}
    for task in data["tasks"]:
        assert set(task["depends"]) <= ids, task["id"]
        assert set(task["evidence"]) <= evidence_ids, task["id"]
        assert set(task["stages"]) <= set(stage_names), task["id"]
        task["category_name"] = data["categories"][task["category"]]
        task["stage_names"] = " / ".join(f"{s} {stage_names[s]}" for s in task["stages"])
        task["role_name"] = data["roles"][task["owner_role"]]
        task["collaborator_names"] = " / ".join(data["roles"][r] for r in task["collaborators"])
        task["dependency_names"] = " / ".join(task["depends"]) or "—"
        task["action_text"] = "；".join(task["actions"])
        task["evidence_names"] = " / ".join(task["evidence"]) or "—"
    # A task may require an earlier analysis; reject circular experiment plans.
    by_id = {t["id"]: t for t in data["tasks"]}

    def visit(task_id, path):
        assert task_id not in path, f"Cyclic dependency: {path} -> {task_id}"
        for dep in by_id[task_id]["depends"]:
            visit(dep, path | {task_id})

    for task_id in by_id:
        visit(task_id, set())
    for row in data["observability"]["rows"]:
        assert set(row["tasks"]) <= ids, row["title"]
    for finding in data["recent"]["findings"]:
        assert set(finding["tasks"]) <= ids, finding["id"]
        assert set(finding["evidence"]) <= evidence_ids, finding["id"]
    for project in data["peer_review"]["projects"]:
        assert set(project["tasks"]) <= ids, project["id"]
        assert set(project["evidence"]) <= evidence_ids, project["id"]
    for item in data["multistream_review"]["conclusions"]:
        assert set(item["tasks"]) <= ids, item["topic"]
    note_ids = [note["id"] for note in data["multistream_review"]["notes"]]
    assert len(note_ids) == len(set(note_ids)), "Duplicate mechanism note ID"


def review_table_html(table):
    header = "".join(f"<th>{escape(value)}</th>" for value in table["headers"])
    rows = "".join("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>" for row in table["rows"])
    return (
        f'<h3>{escape(table["title"])}</h3><div class="table-wrap">'
        f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def review_note_html(note):
    paragraphs = "".join(f"<p>{escape(value)}</p>" for value in note["paragraphs"])
    tables = "".join(review_table_html(table) for table in note.get("tables", []))
    code = f"<pre><code>{escape(note['code'])}</code></pre>" if note.get("code") else ""
    links = " · ".join(f'<a href="{escape(link["source"])}">{escape(link["title"])}</a>' for link in note["links"])
    return (
        f'<details id="mechanism-{escape(note["id"])}" class="mechanism-note">'
        f'<summary>{escape(note["title"])}</summary><p class="muted">{escape(note["scope"])}</p>'
        f"{paragraphs}{code}{tables}<p>{links}</p></details>"
    )


def multistream_review_html(data):
    section = data["multistream_review"]
    conclusions = {
        "title": "阶段结论与后续归属",
        "headers": ["事项", "当前状态", "已知证据与边界", "下一步 / 台账"],
        "rows": [
            [item["topic"], item["status"], item["finding"], item["next"] + " / " + "、".join(item["tasks"])]
            for item in section["conclusions"]
        ],
    }
    handoff = " / ".join(f'<a href="#task-{task}">{task}</a>' for task in ["A05", "A06", "C03", "A08", "B08"])
    steps = "".join(f"<li>{escape(step)}</li>" for step in section["next_steps"])
    notes = "".join(review_note_html(note) for note in section["notes"])
    return (
        f"<h2>{escape(section['title'])}</h2><p>{escape(section['scope'])}</p>"
        f'<p class="note"><b>{escape(section["verdict"])}</b></p>'
        f'<p class="note warn">{escape(section["hypothesis_limit"])}</p>'
        f"{review_table_html(conclusions)}<p>跟进任务：{handoff}</p>"
        f"<h3>下一轮只验证这些问题</h3><ol>{steps}</ol>"
        f"<h3>原理与profiling对照笔记（持续更新）</h3><p>展开查看，表中时间口径分别标注。</p>{notes}"
    )


def review_table_markdown(table):
    headers = table["headers"]
    lines = [
        f"### {table['title']}",
        "",
        "| " + " | ".join(map(markdown_cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(markdown_cell, row)) + " |" for row in table["rows"])
    return lines + [""]


def multistream_review_markdown(data):
    section = data["multistream_review"]
    lines = [
        f"## {section['title']}",
        "",
        section["scope"],
        "",
        section["verdict"],
        "",
        section["hypothesis_limit"],
        "",
    ]
    for item in section["conclusions"]:
        lines.extend(
            [
                f"### {item['topic']}：{item['status']}",
                "",
                item["finding"],
                "",
                f"后续：{item['next']}。台账：{' / '.join(item['tasks'])}。",
                "",
            ]
        )
    lines.extend(["### 下一轮验证", ""])
    lines.extend(f"{index}. {step}" for index, step in enumerate(section["next_steps"], 1))
    lines.append("")
    for note in section["notes"]:
        lines.extend([f"### {note['title']}", "", note["scope"], ""])
        for paragraph in note["paragraphs"]:
            lines.extend([paragraph, ""])
        if note.get("code"):
            lines.extend(["```text", note["code"], "```", ""])
        for table in note.get("tables", []):
            lines.extend(review_table_markdown(table))
        lines.extend([" · ".join(f"[{link['title']}]({link['source']})" for link in note["links"]), ""])
    return lines


def recent_html(data):
    section = data["recent"]
    timing = section["timing"]
    report_links = "".join(
        f'<p><a href="{escape(report["source"])}">{escape(report["title"])}</a> · {escape(report["detail"])}</p>'
        for report in section.get("reports", [])
    )
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(row[key])}</td>" for key in ["boundary", "time", "meaning"]) + "</tr>"
        for row in timing["rows"]
    )
    cards = []
    for finding in section["findings"]:
        facts = "".join(f"<li>{escape(fact)}</li>" for fact in finding["facts"])
        tasks = " / ".join(f'<a href="#task-{task}">{task}</a>' for task in finding["tasks"])
        evidence = " / ".join(f'<a href="#evidence-{item}">{item}</a>' for item in finding["evidence"])
        cards.append(
            f'<article id="finding-{finding["id"]}"><h3>{escape(finding["title"])}</h3>'
            f"<p><b>{escape(finding['level'])}</b> · {escape(finding['stage'])}</p>"
            f"<ul>{facts}</ul><p class='note warn'>{escape(finding['limit'])}</p>"
            f"<p>跟进：{tasks}<br>证据：{evidence}</p></article>"
        )
    return (
        f"<h2>{escape(section['title'])}</h2><p>{escape(section['scope'])}</p>"
        f"{report_links}"
        f"<h3>{escape(timing['title'])}</h3><p>{escape(timing['reference'])}</p>"
        '<div class="table-wrap"><table><thead><tr><th>边界</th><th>时间</th><th>解读</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div><div class='evidence-grid recent-cards'>{''.join(cards)}</div>"
    )


def recent_markdown(data):
    section = data["recent"]
    timing = section["timing"]
    lines = [
        f"## {section['title']}",
        "",
        section["scope"],
        "",
        *[f"[{report['title']}]({report['source']})：{report['detail']}" for report in section.get("reports", [])],
        "",
        f"### {timing['title']}",
        "",
        timing["reference"],
        "",
        "| 边界 | 时间 | 解读 |",
        "| --- | --- | --- |",
    ]
    for row in timing["rows"]:
        lines.append("| " + " | ".join(markdown_cell(row[key]) for key in ["boundary", "time", "meaning"]) + " |")
    for finding in section["findings"]:
        lines.extend(["", f"### {finding['title']}", "", f"{finding['level']}。位置：{finding['stage']}。", ""])
        lines.extend(f"- {fact}" for fact in finding["facts"])
        lines.extend(
            [
                "",
                f"边界：{finding['limit']}",
                "",
                f"跟进：{' / '.join(finding['tasks'])}。证据：{' / '.join(finding['evidence'])}。",
            ]
        )
    return lines + [""]


def peer_html(data):
    section = data["peer_review"]
    takeaways = "".join(f"<li>{escape(item)}</li>" for item in section["takeaways"])
    rules = "".join(f"<li>{escape(item)}</li>" for item in section["measurement_rules"])
    experiments = "".join(f"<li>{escape(item)}</li>" for item in section["first_experiments"])
    summary = "".join(f"<p>{escape(item)}</p>" for item in section["daily_summary"])
    rows = []
    for project in section["projects"]:
        tasks = " / ".join(f'<a href="#task-{task}">{task}</a>' for task in project["tasks"])
        evidence = " / ".join(f'<a href="#evidence-{item}">{item}</a>' for item in project["evidence"])
        rows.append(
            f'<tr id="peer-{project["id"]}"><th scope="row">{project["id"]} {escape(project["title"])}'
            f'<p class="muted">对方报告：{escape(project["reported"])}</p></th>'
            f"<td><b>{escape(project['priority'])}</b><p>{escape(project['placement'])}</p>"
            f"<p>{escape(project['verdict'])}</p></td><td>{escape(project['match'])}<p>{evidence}</p></td>"
            f"<td>{escape(project['next'])}<p>跟进：{tasks}</p></td></tr>"
        )
    return (
        f"<h2>{escape(section['title'])}</h2><p>{escape(section['scope'])}</p>"
        f"<p class='note warn'>{escape(section['provenance'])}</p>"
        f"<h3>对我们最有价值的启发</h3><ul>{takeaways}</ul>"
        '<div class="table-wrap"><table id="peer-table"><thead><tr>'
        "<th>对方项目与原文结果</th><th>位置与优先级</th><th>我们的profiling / 代码证据</th><th>下一步</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"<h3>收益如何比较</h3><ul>{rules}</ul><h3>首批实验顺序</h3><ol>{experiments}</ol>"
        f'<div class="note"><h3>今天的进展 · 可直接用于简报</h3>{summary}</div>'
    )


def peer_markdown(data):
    section = data["peer_review"]
    lines = [f"## {section['title']}", "", section["scope"], "", section["provenance"], ""]
    lines.extend(f"- {item}" for item in section["takeaways"])
    lines.extend(
        [
            "",
            "| 对方项目与原文结果 | 位置与优先级 | 我们的证据 | 下一步与任务 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for project in section["projects"]:
        cells = [
            f"{project['id']} {project['title']}；对方报告：{project['reported']}",
            f"{project['placement']}；{project['priority']}；{project['verdict']}",
            f"{project['match']}；证据 {' / '.join(project['evidence'])}",
            f"{project['next']}；跟进 {' / '.join(project['tasks'])}",
        ]
        lines.append("| " + " | ".join(map(markdown_cell, cells)) + " |")
    lines.extend(["", "### 收益比较口径", ""])
    lines.extend(f"- {item}" for item in section["measurement_rules"])
    lines.extend(["", "### 首批实验顺序", ""])
    lines.extend(f"{i}. {item}" for i, item in enumerate(section["first_experiments"], 1))
    lines.extend(["", "### 今天的进展", ""])
    for item in section["daily_summary"]:
        lines.extend([item, ""])
    return lines


def observability_html(data):
    section = data["observability"]
    rows = []
    for row in section["rows"]:
        links = " / ".join(f'<a href="#task-{task_id}">{task_id}</a>' for task_id in row["tasks"])
        cells = "".join(f"<td>{escape(row[field])}</td>" for field in ["profiling", "collect", "measure"])
        rows.append(f"<tr><th scope='row'>{escape(row['title'])}</th>{cells}<td>{links}</td></tr>")
    notes = "".join(f"<li>{escape(note)}</li>" for note in section["notes"])
    return (
        f"<h2>{escape(section['title'])}</h2><p>{escape(section['intro'])}</p>"
        f"<p class='note warn'>{escape(section['priority'])}</p>"
        '<div class="table-wrap"><table id="observability-table"><thead><tr>'
        "<th>位置</th><th>单独看 worker profiling</th><th>需要补采</th><th>计时口径</th><th>任务</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div><ul>{notes}</ul>"
    )


def observability_markdown(data):
    section = data["observability"]
    lines = [
        f"## {section['title']}",
        "",
        section["intro"],
        "",
        section["priority"],
        "",
        "| 位置 | 单独看worker profiling | 需要补采 | 计时口径 | 任务 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in section["rows"]:
        cells = [row[k] for k in ["title", "profiling", "collect", "measure"]] + [" / ".join(row["tasks"])]
        lines.append("| " + " | ".join(map(markdown_cell, cells)) + " |")
    lines.extend([""] + [f"- {note}" for note in section["notes"]] + [""])
    return lines


def task_row(task):
    actions = "".join(f"<li>{escape(a)}</li>" for a in task["actions"])
    evidence = " ".join(f'<a href="#evidence-{e}">{e}</a>' for e in task["evidence"])
    stages = " ".join(f'<span class="tag">{s}</span>' for s in task["stages"])
    dependencies = " ".join(f'<a href="#task-{d}">{d}</a>' for d in task["depends"]) or "—"
    return f"""<tr id="task-{task["id"]}" data-task="{task["id"]}">
<th scope="row"><b>{task["id"]}</b><span class="priority">{task["priority"]}</span></th>
<td>{stages}<div class="muted">{escape(task["category_name"])}</div><span class="tag">{task["kind"]}</span></td>
<td class="task-detail"><details><summary>{escape(task["title"])}</summary><ol>{actions}</ol>
<p><b>交付：</b>{escape(task["deliverable"])}</p><p><b>验收：</b>{escape(task["acceptance"])}</p></details></td>
<td><b>{escape(task["owner"])}</b><div>{escape(task["role_name"])}</div>
<small>协同：{escape(task["collaborator_names"]) or "—"}</small></td>
<td><span class="status">{task["status"]}</span><p>{escape(task["current"])}</p>{evidence}</td>
<td><p>{escape(task["expected_benefit"])}</p><small><b>测量：</b>{escape(task["metric"])}</small></td>
<td>{dependencies}</td></tr>"""


def stage_button(stage):
    return f"""<button class="stage" type="button" data-stage="{stage["id"]}" aria-pressed="false">
<span class="stage-id">{stage["id"]}</span><strong>{escape(stage["title"])}</strong>
<span>{escape(stage["subtitle"])}</span></button>"""


def options(values):
    return "".join(f'<option value="{escape(k)}">{escape(v)}</option>' for k, v in values)


def render_html(data):
    stages = {s["id"]: stage_button(s) for s in data["stages"]}
    history = "".join(
        f"<tr><th scope='row'>{h['id']} {escape(h['title'])}</th>"
        f"<td>{escape(h['stage'])}</td><td><b>{escape(h['status'])}</b><p>{escape(h['conclusion'])}</p></td>"
        f"<td><a href='#evidence-{h['evidence']}'>{h['evidence']}</a><br>{escape(h['followup'])}</td></tr>"
        for h in data["history"]
    )
    evidence = "".join(
        f"<article id='evidence-{e['id']}'><h3>{e['id']} · {escape(e['title'])}</h3>"
        f"<p>{escape(e['detail'])}</p><a href='{escape(e['source'])}'>对应资料 ↗</a></article>"
        for e in data["evidence"]
    )
    roles = "".join(f"<li><b>{escape(name)}</b>：具体责任人待认领</li>" for name in data["roles"].values())
    category_cards = "".join(
        f'<button type="button" class="theme" data-category="{key}"><b>{escape(data["categories"][key])}</b>'
        f"<span>{sum(t['category'] == key for t in data['tasks'])} 项 · 点击筛选</span></button>"
        for key in ["A", "B", "C", "D", "F"]
    )
    substitutions = {
        "TITLE": escape(data["title"]),
        "DATE": escape(data["date"]),
        "SCOPE": escape(data["scope"]),
        "COUNT": str(len(data["tasks"])),
        "FOUNDATION": str(sum(t["category"] in ["G", "R"] for t in data["tasks"])),
        "CANDIDATES": str(sum(t["kind"] == "优化候选" for t in data["tasks"])),
        "THEMES": category_cards,
        "OBSERVABILITY": observability_html(data),
        "RECENT": recent_html(data),
        "HOME_FOCUS": home_focus_html(),
        "MULTISTREAM_REVIEW": multistream_review_html(data),
        "PEER_REVIEW": peer_html(data),
        "HISTORY": history,
        "EVIDENCE": evidence,
        "ROLES": roles,
        "TASK_ROWS": "\n".join(task_row(t) for t in data["tasks"]),
        "CATEGORY_OPTIONS": options(data["categories"].items()),
        "STAGE_OPTIONS": options([(s["id"], f"{s['id']} {s['title']}") for s in data["stages"]] + [("X", "X 跨阶段")]),
        "STATUS_OPTIONS": options((x, x) for x in dict.fromkeys(t["status"] for t in data["tasks"])),
        "ROLE_OPTIONS": options(data["roles"].items()),
        "SCRIPT": (ROOT / "interactions.js").read_text(),
        "DATA": json.dumps(data, ensure_ascii=False).replace("</", "<\\/"),
        **stages,
    }
    page = (ROOT / "page_template.html").read_text()
    for key, value in substitutions.items():
        page = page.replace(f"@@{key}@@", value)
    assert "@@" not in page, "Unresolved HTML placeholder"
    return page


def markdown_cell(value):
    return str(value).replace("|", " / ").replace("\n", " ")


def render_markdown(data):
    """The shareable brief follows the latest-entry page, without old narratives."""
    lines = [
        f"# {data['title']}",
        "",
        f"更新：{data['date']}",
        "",
        "- [模型执行对标：0.34 vs A5，0.32作基线](model_comparison.html)",
        "- [AgentX业务场景：两轮压测与优化方向](business_comparison.html)",
        "- [最新4P2D报告：12月16→17日均衡前后P／D对比](../dsv41_4p2d_20261217/README.md)",
        "- [本轮Excel：P／D模块变化](../dsv41_4p2d_20261217/pd_modules.xlsx)",
        "- [0.32 → 0.34 → A5模块对比与复测工具](index.html#module-comparison)",
        "- [本轮分模块、空挡与采集边界](../dsv41_4p2d_20261217/details.html)",
        "- [12月16日未强制均衡基线](../dsv41_4p2d_20261216/README.md)",
        "- [历史D／A5基线：实际B12](../dsv41_a3_a5_pd_latest/report.html#decode)",
        "",
        "## 当前投入",
        "",
    ]
    for row in json.loads((ROOT / "home_focus.json").read_text())["rows"]:
        lines.append(f"- **{row['title']}**（{row['scope']}）：{row['action']} 台账：{' / '.join(row['tasks'])}。")
    lines += [
        "",
        "P同形状B1样本：Device窗口1521.86→895.27ms，融合MoE1005.51→376.69ms；DP16×TP1×PCP4／EP64。",
        "D主模型图34.07→32.28ms；本轮14个真实B1。固定接受长度同时改为3.51，TPOT下降不能全部归给均衡。",
        "先排除同步Trace扰动，再落实真实路由EPLB、DP历史工作量及框架准备；Trace与profiling错轮，TTFT原因尚未闭环。",
        "",
        "[完整可筛选台账](index.html#task-list) · [全部任务CSV](tasks.csv) · "
        "[融合差异](../dsv41_a3_a5_fusions/index.html) · [历史归档](archive_20261207.html)",
        "",
    ]
    return "\n".join(lines)


def main():
    data = json.loads((ROOT / "tasks.json").read_text())
    enrich(data)
    (ROOT / "index.html").write_text(render_html(data))
    (ROOT / "plan.md").write_text(render_markdown(data))
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([title for _, title in CSV_FIELDS])
    for task in data["tasks"]:
        writer.writerow([task.get(key, "") for key, _ in CSV_FIELDS])
    (ROOT / "tasks.csv").write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    print(f"Built {len(data['tasks'])} tasks, {len(data['stages'])} stages; HTML / Markdown / CSV")


if __name__ == "__main__":
    main()
