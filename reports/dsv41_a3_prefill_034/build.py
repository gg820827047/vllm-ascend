#!/usr/bin/env python3
"""Render the focused 0.34 P-side verification, without replacing prior baselines."""

# ruff: noqa: E501
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def capability_section():
    """Separate observed fused execution from conditional version capabilities."""
    d = json.loads((ROOT / "fusion_capabilities.json").read_text())
    text = '<section id="fusions"><h2>0.32 → 0.34：A3新增融合能力</h2><p>范围为当前DeepSeek V4.1工作。对照此前0.32执行路径，不代表所有后期回移补丁的0.32版本都缺少这些能力。</p><div class="scroll"><table><thead><tr><th>能力</th><th>此前路径 → 0.34</th><th>如何启用／本轮状态</th></tr></thead><tbody>'
    for row in d["additions"]:
        text += (
            f'<tr><td><b>{html.escape(row["name"])}</b><br><a href="{row["source"]}">源码／PR</a></td>'
            f"<td>{html.escape(row['before'])}<br>→ {html.escape(row['after'])}</td>"
            f"<td><b>{html.escape(row['state'])}</b><br>{html.escape(row['enable'])}<br>{html.escape(row['evidence'])}</td></tr>"
        )
    text += '</tbody></table></div><p class="small"><b>TopK＋Map是条件性版本能力：</b>这些样本没有已观察到的独立Map开销，不作为当前profiling已定位的可回收收益点。<a href="#eplb-map-scope">查看算子名与三批样本核对</a>。</p><p><b>本轮Engram Gate位于layer1、14入口</b>（0起编号，即第2、15层）；每个Worker每步各一次，16Worker×3次共96个任务。结合Host提交关联和下一层Attention序号定位，并由模型循环中“先Engram、后layer”的源码确认。<a href="engram_layer_evidence.csv">逐任务证据</a>。</p><details id="eplb-map-scope"><summary>独立Map叫什么、之前的强制均衡样本里有没有</summary><div class="scroll"><table><thead><tr><th>Profiling位置</th><th>名称</th></tr></thead><tbody><tr><td>Host调用</td><td><code>vllm::ascend_eplb_map_to_physical</code></td></tr><tr><td>Device kernel</td><td><code>_map_to_physical_kernel</code></td></tr></tbody></table></div><p>本次逐一复核此前0.32 P、此前D、本轮0.34 P：每批16个Worker，均未发现独立Map核。此前P的强制均衡已由真实调用确认；D在这里仅复核Map是否出现，不把它的均衡状态另作推断。</p><p><code>_compute_slot_mappings_kernel</code>处理KV缓存槽位，不能当作EPLB专家ID映射。</p><p>EPLB规划决定专家如何放置及使用副本；每轮路由还需要在NPU把逻辑专家ID转换为物理专家槽位。融合的是TopK与这一步查表，不是把整个EPLB算法塞进算子。实际kernel名仍是MoeGatingTopKHash，需要看是否传入映射表才能判断。</p><p>enable_force_eplb会在路由结果后替换为确定性的均匀专家ID；它不等于构造EPLB映射状态。本轮1920次Gating的映射表输入均为空，因此未使用TopK＋Map融合，和可能开启强制均衡并不矛盾。<a href="gating_map_evidence.json">全部Worker计数及实参证据</a>。</p></details><details><summary>哪些还没补齐，哪些不计新增融合</summary><ul>'
    for row in d["not_new_or_not_observed"]:
        text += f"<li><b>{html.escape(row['name'])}</b>：{html.escape(row['status'])}</li>"
    text += '</ul><p>P与D使用同类模型路径时都可能受益，但本轮只确认P；D需新版本采集。A5专用精度／packed-cache接口不直接登记为A3已支持。没有同配置A/B收益数据。</p></details><p class="small">更新2026-12-08 · <a href="fusion_capabilities.json">结构化清单与来源</a> · <a href="https://github.com/vllm-project/vllm-ascend/pull/22911">EPLB融合路由扩展#22911</a>。固定0.34参考SHA仍不冒充nightly采集SHA。</p></section>'
    return text


def main():
    d = json.loads((ROOT / "summary.json").read_text())
    sources = json.loads((ROOT / "sources.json").read_text())
    metrics = {r["key"]: r for r in d["metrics"]}
    labels = [
        "prep_tasks",
        "prep_repeat_tasks",
        "prep_repeat_residence_ms",
        "metadata_tail",
        "host_prefill_input_to_first_hc_ms",
        "host_metadata_submission_span_ms",
        "gloo_before_first_hc_ms",
        "device_metadata_tasks",
        "device_metadata_residence_ms",
    ]
    rows = ""
    for key in labels:
        r = metrics[key]
        fmt = lambda x, unit=r["unit"]: f"{x:.2f}" if unit == "ms" else f"{x:.0f}"
        rows += f"<tr><td>{r['title']}</td><td>{fmt(r['old']['mean'])}</td><td>{fmt(r['new']['mean'])}</td><td>{r['unit']}</td></tr>"
    body = f"""<p class="small">更新 2026-12-08 · 采集于12月7日 · vllm-prof-p.tar.gz · A3 P侧</p>
<h1>0.34 P侧：共享专家已融合，metadata重复准备减少</h1>
<nav><a href="../llm_service_optimization/index.html">优化主页</a><a href="#fusions">0.32→0.34融合能力</a><a href="#moe">MegaMoE证据</a><a href="#metadata">metadata对照</a><a href="#next">下一步</a></nav>
<p><b>本轮已验证两条执行路径变化：</b>MegaMoE带有共享专家权重，独立共享MLP计算链消失；准备阶段RepeatInterleave从21次减为2次。完整prepare_attn函数耗时未采到，不能宣称Host问题已全部解决。</p>
<section><h2>本轮范围</h2><p>1P1D；包内实际拓扑<b>DP4×TP4／EP16</b>，16个Worker各3次本地执行。CANN 9.3.0.P257，torch_npu 2.10.0.post7。已观察到decoder replay。</p><p>HcPre前段为<b>8192 query</b>，第21层为128；MegaMoE输入分别为2048／32行，属于TP4下的切分，不能把2048当作整个step的输入量。实际历史KV长度未记录。</p><p class="small">用户提供nightly-releases-v0.34.0-a3-openeule（通常镜像名以openeuler结尾）。未取得采集容器digest／SHA；nightly tag不是固定版本。<a href="../dsv41_a3_a5_prefill_1207/report.html">先前2P2D／TP1分模块基线</a>保留独立口径。</p></section>
<section id="moe"><h2>共享专家融合：已生效</h2><ul><li>全包<b>1920个MegaMoe任务</b>均有额外共享权重：5120×4608、2304×5120，INT8；对应scale为UINT64。</li><li>1920次功能MoE调用中，未见独立共享专家的DynamicQuant／QuantBatchMatmulV3／激活计算链。<code>moe_forward_shared</code>这个框架名称仍存在，不代表共享专家仍独立计算。</li><li>0.34固定参考源码将mode3映射为共享专家融合，并向MegaMoE传入shared_l1/l2_weights；与采集参数一致。</li></ul><p>独立共享专家成本现在不能继续加在MegaMoE之外，也不再把“为本轮接入共享融合”列为待开发。不同拓扑、query及采集开销下的MegaMoE耗时下降，不能全部归因mode3。</p><p class="small">1919条MegaMoe可关联到Host提交；另1条缺CONNECTION_IDS关联，保留物理任务键与完整共享权重实参，未靠时间强行分层。</p></section>
{capability_section()}
<section id="metadata"><h2>metadata：重复工作减少，仍有剩余开销</h2><div class="scroll"><table><thead><tr><th>同一定义的观测项</th><th>原TP1采集</th><th>本轮0.34</th><th>单位</th></tr></thead><tbody>{rows}</tbody></table></div>
<p><b>最明确的是21→2次重复长度展开，以及模型前准备1080→649个设备任务。</b>0.34参考源码已有同批等价可见长度复用：query坐标、序列长度及replay floor一致才复用；不同floor和后续构建隔离。</p><p>Host区间包含框架、依赖和同步等待，Gloo也从15.15降至2.53ms。原完整prepare_attn为85.98ms，本轮没有该函数范围；<b>不能拿85.98和表中的30.60直接相减</b>。本轮with_modules／profile_memory关闭，旧轮开启，采集开销也不同。</p><p class="small">原口径：DP0六个B1／12284→128的step；新口径：16Worker×3次本地执行均值，8192→128。不是同配置A/B。设备驻留和可重叠，不能直接作为端到端收益。metadata任务数量增至21个，不表示这21次都重复；准备成本仍需逐项核对。</p></section>
<section id="next"><h2>下一步只保留三项</h2><ol><li><b>共享融合转为验收：</b>保持这轮拓扑／query／路由不变，对照mode2与3，确认数值、稳定性和完整step收益。</li><li><b>metadata查剩余开销：</b>补prepare_attn外层计时和producer／首消费者event，定位剩余649个准备任务中的重复构建；已具备的同批长度复用不重复回移。</li><li><b>旧分支与新镜像分开：</b>旧0.32仍按其缺失功能推进；本0.34已观察到96次A3 Engram Gate融合任务，不再建议盲目重复迁移同类Gate。来源与语义仍以实际源码核对。</li></ol></section>
<details><summary>任务实参、固定参考源码与复核方法</summary><p><a href="summary.json">精简数据</a> · <a href="evidence.json">16Worker逐步证据</a> · <a href="analyze.py">只读复核脚本</a>。脚本读取原始SQLite与kernel_details，按物理键校验任务；准备任务按提交范围归属，未将设备时间接近直接视为同step。</p>"""
    for s in sources:
        body += f'<p><a href="{s["url"]}#L{s["snippet_start"]}">{html.escape(s["path"])} · {s["revision"][:12]}</a>：固定分支参考，不冒充采集SHA。</p><pre>{html.escape(s["snippet"])}</pre>'
    body += "</details>"
    css = "body{max-width:1120px;margin:auto;padding:28px;color:#183344;background:#f4f7fa;font:15px/1.75 system-ui,sans-serif}h1{font-size:30px;line-height:1.4}h2{font-size:22px}section,details{background:white;border:1px solid #d9e3eb;border-radius:10px;padding:22px;margin:20px 0}a{color:#146780}nav{display:flex;gap:20px;flex-wrap:wrap}.small{font-size:12px;color:#526b7c}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;min-width:650px;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e3eb;text-align:left}th{background:#eaf2f7}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}summary{cursor:pointer}a:focus-visible,summary:focus-visible{outline:3px solid #d39731}@media(max-width:600px){body{padding:15px}section,details{padding:16px}h1{font-size:25px}}"
    (ROOT / "report.html").write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A3 P侧0.34：MegaMoE与metadata复核</title><style>{css}</style><body>{body}</body></html>'
    )
    print("Built P034 focused verification")


if __name__ == "__main__":
    main()
