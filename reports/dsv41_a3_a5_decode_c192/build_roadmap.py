#!/usr/bin/env python3
"""Record observed fusion differences and order work by the requested implementation layer."""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dsv41_a3_a5_decode"))
from analyze import shapes  # noqa: E402

REFERENCE_SHA = "36b73a9c431d12e7b462f34c89de1da9b18b278d"


def source(identifier, path, start, end, *, repo=HERE, commit=REFERENCE_SHA):
    raw = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=repo)
    return dict(
        id=identifier,
        commit=commit,
        path=path,
        line=start,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        url=f"https://github.com/{'vllm-project/vllm' if path.startswith('vllm/') else 'gg820827047/vllm-ascend'}/blob/{commit}/{path}#L{start}",
        snippet="\n".join(f"{i}: {v}" for i, v in enumerate(raw.decode().splitlines(), 1) if start <= i <= end),
    )


def qw_projection_evidence(raw, indices):
    """Separate Q/weight GEMMs from the four K GEMMs of the same kernel type."""
    totals, counts, witnesses = collections.Counter(), collections.Counter(), {}
    selected = set(indices)
    for step in raw["steps"]:
        if step["index"] not in selected:
            continue
        for row in step["tasks"]:
            if row["phase"] != "target":
                continue
            out, inp = shapes(row["output"]), shapes(row["shape"])
            o = out[0] if out else ()
            x = inp[0] if inp else ()
            if row["type"] == "MatMulV2" and x[-1:] == (5120,) and o[-1:] == (32,):
                role = "weight_projection"
            elif row["type"] == "QuantBatchMatmulV3" and o[-1:] == (4096,):
                role = "query_projection"
            elif row["type"] == "MatMulV2" and x[-1:] == (512,) and o[-1:] == (128,):
                role = "key_projection_excluded"
            else:
                continue
            totals[role] += row["e"] - row["s"]
            counts[role] += 1
            witnesses.setdefault(role, {k: row.get(k) for k in ("type", "shape", "output", "dtype", "csv_line")})
    n = len(selected)
    return {
        role: dict(resident_ms_per_step=ns / n / 1e6, calls_per_step=counts[role] / n, witness=witnesses[role])
        for role, ns in totals.items()
    }


def main():
    """Join captured fusion witnesses to reference-source availability gates.

    Measure Q/weight projections separately from same-type K projections,
    retain unsupported or unknown interfaces explicitly, and export framework,
    existing-switch and kernel work as three distinct implementation layers.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--core-repo", type=Path, default=HERE.parents[2] / "vllm-core-v032")
    args = parser.parse_args()
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))["samples"]
    qw = {}
    for key in ("a3_dp0", "a3_dp16"):
        raw = json.loads(gzip.decompress((args.cache / f"{key}_inventory.json.gz").read_bytes()))
        qw[key] = qw_projection_evidence(raw, data[key]["selected_indices"])
    qw_mean = (
        sum(sum(v[r]["resident_ms_per_step"] for r in ("query_projection", "weight_projection")) for v in qw.values())
        / 2
    )

    def observed(typ, module=None):
        row = next(
            r
            for r in data["a5"]["type_stats"]
            if r["phase"] == "target" and r["type"] == typ and (module is None or r["module"] == module)
        )
        return {k: row[k] for k in ("type", "module", "calls_per_step", "resident_ms_per_step", "witness")}

    fusions = [
        dict(
            id="qw",
            module="Indexer",
            a5="IndexerPrologueQw",
            scope="Q／weight前处理融合；精确内部覆盖待A5 wheel源码",
            observation=observed("IndexerPrologueQwKernel___call__"),
            a3="8次query投影＋8次weight投影，另有RoPE／量化；两类投影合计约0.218ms",
            availability="框架优先核对接口；尚未证实A3有同INT8合同的现成融合后端",
            switch="脚本已设INDEXER_PROLOGUE_QW=1但未命中；固定参考无该环境变量定义，须查采集镜像消费点",
            action="有A3兼容接口则在_prepare_indexer_inputs接入并保留fallback；没有则移出一键融合清单",
            status="A3开关可用性未确认",
        ),
        dict(
            id="compressor",
            module="KV／Compressor",
            a5="CompressorV2",
            scope="wkv／wgate投影＋gated pooling；Norm仍在外部",
            observation=observed("CompressorV2"),
            a3="独立wkv／wgate投影＋pool_projected",
            availability="参考代码为A5 wheel分支，且A5投影权重转BF16；A3 ratio-2保留FP32",
            switch="硬件／接口分支自动选择，无已证实的A3等精度启动开关",
            action="先查是否已有A3 FP32合同接口；不支持则交算子团队，不能直接切A5分支",
            status="受硬件／精度合同限制",
        ),
        dict(
            id="cache_epilogue",
            module="KV写回",
            a5="KvCompressEpilogV2",
            scope="量化＋打包＋按slot写cache；不包含前面的RoPE",
            observation=observed("KvCompressEpilogV2"),
            a3="BF16 cache上的ScatterNdUpdateSk，RoPE独立",
            availability="A5融合同时改变为MXFP8／MXFP4打包cache；不等价于A3 BF16写回",
            switch="由packed-cache硬件能力选择；不是开启A3 RoPE融合的通用开关",
            action="先查A3同cache格式的既有融合接口；不能把改cache精度当作框架融合收益",
            status="非A3同格式一键替换",
        ),
        dict(
            id="post_scatter",
            module="Indexer K写回",
            a5="_FusedPostScatterKernel",
            scope="已观测到K后处理／cache写回融合；内部Norm／RoPE等细项待wheel源码",
            observation=observed("_FusedPostScatterKernel___call__"),
            a3="K投影、Norm、RoPE、量化／写回为拆分路径",
            availability="A5输出为打包K／scale，A3为INT8 K／FP16 scale，接口不同",
            switch="固定参考走packed_cache_ops／indexer_prologue_k选择；无已证实的A3同合同开关",
            action="先确认A3现有接口覆盖，再做Python适配；不以算子名字推断可直接替换",
            status="A3兼容性未确认",
        ),
        dict(
            id="norm_quant",
            module="Norm／量化",
            a5="RmsNormDynamicMxQuant",
            scope="RMSNorm＋MX量化",
            observation=observed("RmsNormDynamicMxQuant"),
            a3="已有RmsNormCast；量化格式及浮点输出消费者不同",
            availability="fuse_norm_quant参考默认已true；A3已有融合不能重复算收益",
            switch="核对编译融合实际命中及额外浮点输出合同，不建议重复开默认开关",
            action="存在同INT8／浮点双输出接口才适配；本模块A3独占时间已低于A5",
            status="不是当前新增开关收益",
        ),
        dict(
            id="gmm",
            module="MoE路由专家",
            a5="GroupedMatmul＋SwigluGroupQuant",
            scope="SwiGLU＋量化融合，GMM仍独立",
            observation=observed("SwigluGroupQuant", "MoE-RoutedExpert"),
            a3="已经是GroupedMatmulSwigluQuant：GMM1＋SwiGLU＋量化融合",
            availability="A3已命中40次，不是A5有、A3缺失的融合",
            switch="无需再为此新增开关",
            action="保留现有融合；单核GMM调优放最后",
            status="A3已经融合",
        ),
    ]
    work = [
        dict(
            id="F1",
            tier=1,
            category="vllm-ascend框架",
            title="先建立已有融合接口支持表，并接通兼容后端",
            modules="Indexer／KV／Norm",
            change="逐一核对上表融合在实际A3容器中的torch.ops schema、硬件与dtype限制；已有兼容接口时改_prepare_indexer_inputs、Compressor与cache写回的Python选择分支，保留fallback。",
            switch="INDEXER_PROLOGUE_QW脚本已设1；先查真实消费点及未命中原因，不再建议重复置1。",
            evidence="A5融合名字和调用数已证实；A3目前仍走拆分。不能把“有A5接口”写成“A3只差开关”。",
            acceptance="输出／scale／cache合同不变，profiling出现目标融合且拆分节点减少，再比较A3完整step。无兼容接口则停止该调用替换，转最后层。",
            sources=["a3_indexer", "compressor", "packed_cache", "cache_spec"],
        ),
        dict(
            id="F2",
            tier=1,
            category="vllm-ascend框架",
            title="减少图外元数据重复准备，接通已有复用／入图路径",
            modules="Device-Metadata／图外准备",
            change="核对MRV2的TargetDeviceMetadataManager.run_build与capture/replay是否真实命中；目标／草稿分别保留持久buffer，在语义相同的组内复用query_start_loc、position与block-table转换，消除确认重复的Cast／Gather／ViewCopy。已有接线不重复开发。",
            switch="FULL_DECODE_ONLY已开，不将“打开图模式”重复列收益；这是Python生命周期／调用编排改动。",
            evidence="A3图前每轮3次SparseFlashMlaMetadata、2次QLI Metadata及69次Cast；参考源码已有producer capture路径，但采集SHA未知，不能断言当前未实现。图前约5.689ms缺记录任务的间隔尚不能归因。",
            acceptance="记录同一输入／输出消费者与buffer生命周期，减少重复调用或扩大graph覆盖，dummy／DSpark／异步多步正确；以完整Device窗口验收。不得把全部间隔当成可省时间。",
            sources=["metadata_graph", "draft_metadata"],
        ),
        dict(
            id="S1",
            tier=2,
            category="已有编译／融合开关",
            title="分离验证static kernel与super kernel的实际命中",
            modules="主／草稿图中的小算子与编译执行",
            change="先核对MRV2实际进入AscendCompiler／npugraph_ex；命中后按switch_trials.json做单变量A/B。static用于静态执行路径，super是编译聚合／调度优化，不保证数学算子已融合。",
            switch="ascend_compilation_config：enable_static_kernel=true且enable_super_kernel=false；再单独测试两者true。参考版本只设static=true会默认带开super，必须显式分离。",
            evidence="提供的A3脚本static=false；A5该开关未知，不能说A5已开所以快。两个开关都是现有字段，无需改kernel tiling。",
            acceptance="看effective config、compiler选项和实际产物／graph任务命中，不能仅看启动脚本；正确性与冷启动成本另记，完整step稳定改善才保留。",
            sources=["compilation_config", "compiler_options"],
        ),
        dict(
            id="S2",
            tier=2,
            category="已有MoE融合后端",
            title="正确性恢复后再验证已有MC2／MegaMoE选择",
            modules="MoE Dispatch／FFN／Combine",
            change="先解决已复现的跨rank单请求／dummy／DSpark卡死，再比较当前后端与现有融合后端；检查配置归一化后到底选了什么实现。",
            switch="enable_fused_mc2=1／2只是已有入口；参考代码中2会归一化为内部1。还会自动关闭multistream_overlap_shared_expert，必须记录整段MoE影响。",
            evidence="当前D样本两边都不是MegaMoE，A5共享专家也独立；此项不是已证实的A5融合优势。此前A3开MegaMoE卡死，不能直接作为立即可开收益。",
            acceptance="全EP组执行顺序、dummy与真实请求、DSpark正确，保留回退路径；验证融合命中和整段MoE关键路径，不能加总共享多流与融合的重复收益。",
            sources=["moe_switch", "moe_mutex"],
        ),
        dict(
            id="K1",
            tier=3,
            category="最后：新增／修改算子",
            title="HC分核、RoPE写回新kernel及无现成接口的融合",
            modules="HC／KV／Indexer／草稿尾",
            change="原来的HC Pre mDimNum/kDimNum、HC Post token×D、拟新增RopeScatterCache／IndexerPrologueQwInt8／草稿尾kernel全部后移。框架和已有开关验证后仍有瓶颈，再交算子团队。",
            switch="不是现成serve开关；本轮不作为优先实施项。",
            evidence="HC差额大只能说明值得记录，不能越过用户可实施的框架／开关工作直接排到第一。",
            acceptance="另行形成算子需求和同A3基准；不提前承诺A3−A5差额可回收。",
            sources=[],
        ),
    ]
    work.insert(
        0,
        dict(
            id="F0",
            tier=1,
            category="先试：框架图配置",
            title="补30-token图档位，验证去掉草稿额外padding",
            modules="草稿图：当前35 query／7容量，实际请求条目支持6条",
            change="在原--compilation-config的cudagraph_capture_sizes中补入30，保留其它档位、FULL_DECODE_ONLY和5个候选。原24／32两档按query宽度5取整成25／35，补30后有机会用6×5=30；主图仍按6×6=36。若实际DP同步批次大于6，不能强行减小。后续可在vllm-ascend图配置／描述符生成处按目标、草稿query宽度补齐常用batch档位。",
            switch="cudagraph_capture_sizes：原列表中仅增加30，不能把整个列表替换成[30]。这是图配置试验，不改算子。",
            evidence="当前主图36／6、草稿35／7，且采样条目长度6。原脚本capture sizes含24／32而无30；固定参考CudaGraphManager按decode_query_len向上取整。解释与采集形状吻合，但采集SHA和运行DP同步标量未提供，保留为待验证假设。",
            acceptance="启动确认实际捕获并选择30-query／6容量草稿图；主图仍36，实际请求／KV／候选／输出语义不变。若仍选35，先查effective config、DP同步和dispatch，不能强制改metadata冒充优化。收益以A3完整step A/B实测，不能按query比例直接换算ms。",
            sources=["graph_rounding", "draft_dispatch", "draft_metadata"],
        ),
    )
    brief = {
        "F0": (
            "原capture sizes只补30，验证草稿35→30、主图仍36；消除额外padding",
            "改--compilation-config中的cudagraph_capture_sizes，保留其它项",
        ),
        "F1": (
            "已有A3兼容接口则接入Python分支并保留fallback；无则不强切A5后端",
            "INDEXER_PROLOGUE_QW已设1，先查真实消费点和未命中原因",
        ),
        "F2": (
            "复用同输入的元数据／Cast／Gather，核对并接通已有producer入图路径",
            "FULL_DECODE_ONLY已开；不把再次开图列成收益",
        ),
        "S1": (
            "先确认MRV2编译入口；分开测试static kernel与super kernel",
            "static=true、super=false；再分别测试两者true",
        ),
        "S2": (
            "先修单请求／dummy卡死，通过后再测现有MoE融合后端",
            "enable_fused_mc2=1／2；会影响共享专家多流，不能盲开",
        ),
        "K1": ("HC分核、RoPE写回新kernel、无现成接口的自研融合，全部后移", "不是现成开关，最后交算子团队处理"),
    }
    for item in work:
        item["brief_change"], item["brief_switch"] = brief[item["id"]]
    sources = [
        source("a3_indexer", "vllm_ascend/attention/dsa_v41.py", 445, 460),
        source("compressor", "vllm_ascend/models/deepseek_v41/compressor.py", 122, 158),
        source("packed_cache", "vllm_ascend/models/deepseek_v41/mixed_quant_attention.py", 328, 352),
        source("cache_spec", "vllm_ascend/models/deepseek_v41/cache_config.py", 45, 84),
        source("metadata_graph", "vllm_ascend/worker/device_metadata.py", 175, 224),
        source("draft_metadata", "vllm_ascend/worker/v2/spec_decode/dspark/speculator.py", 290, 320),
        source("compilation_config", "vllm_ascend/ascend_config.py", 146, 184),
        source("compiler_options", "vllm_ascend/compilation/compiler_interface.py", 148, 170),
        source("moe_switch", "vllm_ascend/ascend_config.py", 721, 733),
        source("moe_mutex", "vllm_ascend/ascend_config.py", 853, 868),
    ]
    core_sha = "5df63a7203cdb9328d824a27b682e77c7b9928be"
    sources += [
        source(
            "graph_rounding", "vllm/v1/worker/gpu/cudagraph_utils.py", 317, 334, repo=args.core_repo, commit=core_sha
        ),
        source(
            "draft_dispatch",
            "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py",
            449,
            473,
            repo=args.core_repo,
            commit=core_sha,
        ),
    ]
    sizes = [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        72,
        80,
        88,
        96,
        104,
        112,
        120,
        128,
        136,
        144,
        152,
        160,
        168,
        176,
        184,
        192,
        200,
        208,
        216,
        224,
        232,
        240,
        248,
        256,
        272,
        288,
        304,
        320,
        336,
    ]
    candidate = sorted(set(sizes + [30]))

    def choose(capture_sizes, width, required):
        return min(
            ((n + width - 1) // width) * width for n in capture_sizes if ((n + width - 1) // width) * width >= required
        )

    bucket = dict(
        scope="Merge cudagraph_capture_sizes into the existing --compilation-config; preserve other fields. This is a reference-code prediction, not an NPU-tested gain.",
        baseline_cudagraph_capture_sizes=sizes,
        candidate_cudagraph_capture_sizes=candidate,
        baseline_prediction=dict(target_query=choose(sizes, 6, 36), draft_query=choose(sizes, 5, 30)),
        candidate_prediction=dict(target_query=choose(candidate, 6, 36), draft_query=choose(candidate, 5, 30)),
        assumptions="Six requests and no larger group-agreed draft batch; effective config and graph dispatch must confirm the selection. Never force metadata sizes or change output semantics.",
        estimated_gain_ms=None,
    )
    (HERE / "graph_bucket_trial.json").write_text(json.dumps(bucket, ensure_ascii=False, indent=2) + "\n")
    result = dict(
        priority_rule="框架调用／编排 → 已有融合／编译开关 → 新增或修改单算子；绝对模块差额仍单独展示，不等于开发收益。",
        caveat="Observed fusion names establish implementation differences, not causal speedups under different shapes/quantization. Capture source SHAs remain unknown.",
        qw_projection=qw,
        qw_projection_mean_ms=qw_mean,
        fusions=fusions,
        work_items=work,
        sources=sources,
    )
    (HERE / "framework_roadmap.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    trials = dict(
        scope="Merge this subsection into additional-config; do not replace unrelated settings. Existing fixed-reference fields only; verify the actual container version and compiler path before running.",
        baseline={"enable_npugraph_ex": True, "enable_static_kernel": False, "enable_super_kernel": False},
        static_only={"enable_npugraph_ex": True, "enable_static_kernel": True, "enable_super_kernel": False},
        static_and_super={"enable_npugraph_ex": True, "enable_static_kernel": True, "enable_super_kernel": True},
    )
    (HERE / "switch_trials.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2) + "\n")
    print("Fusion inventory", len(fusions), "work tiers", [r["tier"] for r in work], "A3 Q/W GEMMs ms", qw_mean)


if __name__ == "__main__":
    main()
