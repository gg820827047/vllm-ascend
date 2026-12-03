(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("tracking-data").textContent);
  const storageKey = "dsv41-decode-optimization-v1";
  const rounds = ["B0 基线", "B1 特性后", "B2 特性后", "B3 特性后"];
  const fields = [
    ["name", "本轮名称／特性"], ["change", "具体改动、开关与累积特性"],
    ["code", "镜像／代码SHA／CANN"], ["topology", "DP／TP／EP与硬件"],
    ["workload", "实际batch／query／历史KV长度"], ["cache", "权重与KV精度"],
    ["config", "图模式／路由均衡／采样配置"], ["stats", "样本筛选／均值权重"],
    ["path", "profiling路径／样本数量"], ["output", "实际输出token／接受率"],
    ["correctness", "正确性／稳定性结论"],
  ];
  const original = () => ({
    version: data.version,
    modules: rounds.map((_, c) => Object.fromEntries(data.modules.map(r => [r.id, c ? null : r.a3]))),
    phases: rounds.map((_, c) => Object.fromEntries(data.phases.map(r => [r.id, c ? null : r.a3]))),
    device: rounds.map((_, c) => c ? null : data.device.a3),
    parents: [null, 0, 1, 2],
    meta: rounds.map((_, c) => Object.fromEntries(fields.map(([key]) => [key, c ? "" : ({
      name: "12月3日历史参考（正式验证请同环境复跑替换）",
      change: "历史参考；尚无本轮优化结果",
      code: "采集镜像SHA未提供；MRV2／CANN 9.2.1",
      topology: "A3；DP32×TP1／EP32；所采一个D节点的16 Worker",
      workload: data.conditions,
      cache: "W8A8专家／BF16投影；主Attention KV BF16；Indexer INT8 K＋FP16 scale",
      config: "force EPLB=true；DSpark5；synthetic接受长度配置3.51；FULL_DECODE_ONLY",
      stats: "同一组完整实际B12图对；local step≥5；逐Worker均值等权，不剔除延迟长尾",
      path: "vllm_profile_ascend_pt_7.150.2.170.tar.gz；224个本地step，16 Worker各13～15个",
      output: "实际输出token／接受率未知；不以Device窗口换算TPOT",
      correctness: "参考profiling；尚无本轮优化正确性验证",
    })[key] || ""]))),
  });

  function validate(value) {
    if (!value || value.version !== data.version) throw Error("记录版本不匹配");
    const number = n => n === null || (typeof n === "number" && Number.isFinite(n) && n >= 0);
    for (const kind of ["modules", "phases"]) {
      if (!Array.isArray(value[kind]) || value[kind].length !== rounds.length) throw Error("列数不匹配");
      for (const col of value[kind]) {
        if (!col || data[kind].some(r => !number(col[r.id]) || !(r.id in col))) throw Error("模块数值缺失或无效");
      }
    }
    if (!Array.isArray(value.device) || value.device.length !== rounds.length || !value.device.every(number)) {
      throw Error("Device窗口无效");
    }
    if (!Array.isArray(value.parents) || value.parents.length !== rounds.length || value.parents[0] !== null ||
        value.parents.some((p, c) => c > 0 && (!Number.isInteger(p) || p < 0 || p >= c))) throw Error("对照基线无效");
    if (!Array.isArray(value.meta) || value.meta.length !== rounds.length ||
        value.meta.some(m => !m || fields.some(([k]) => typeof m[k] !== "string" || m[k].length > 20000))) {
      throw Error("实验记录不完整");
    }
    return value;
  }
  let state = original();
  let savedMessage = "填写会自动保存在当前浏览器。";
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved) { state = validate(JSON.parse(saved)); savedMessage = "已恢复此浏览器保存的记录。"; }
  } catch (_) { savedMessage = "浏览器存储不可用或旧记录无效；请用导出JSON保存填写。"; }
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const cell = (row, text) => { const node = element("td", text); row.append(node); return node; };
  const format = n => n === null ? "—" : n.toFixed(2);
  const signed = n => n === null ? "—" : (n > 0 ? "+" : "") + n.toFixed(2);
  const status = message => { document.getElementById("status").textContent = message; };
  const latest = () => { for (let c = rounds.length - 1; c > 0; c--) if (state.device[c] !== null) return c; return null; };
  const total = (kind, c) => {
    const values = data[kind].map(r => state[kind][c][r.id]);
    return values.every(v => v !== null) ? values.reduce((a, b) => a + b, 0) : null;
  };
  const checks = c => {
    const measured = state.device[c], a = total("modules", c), b = total("phases", c);
    if (measured === null || a === null || b === null) return "待填写完整";
    return Math.abs(a - measured) <= 0.10 && Math.abs(b - measured) <= 0.10 ? "两表已闭合" : "不闭合，检查归属";
  };
  function header(id, extra = false) {
    const row = element("tr");
    for (const text of ["模块／指标", "A5参考", ...rounds, ...(extra ? ["最近实验较B0省时"] : [])]) row.append(element("th", text));
    document.getElementById(id).replaceChildren(row);
  }
  function numericInput(kind, key, c) {
    const input = element("input");
    Object.assign(input, { type: "number", min: "0", step: "any", placeholder: "待测" });
    input.dataset.kind = kind; input.dataset.key = key; input.dataset.col = c;
    input.setAttribute("aria-label", rounds[c] + " " + key + " ms");
    input.addEventListener("input", () => {
      const value = input.value === "" ? null : input.valueAsNumber;
      const valid = value === null || (Number.isFinite(value) && value >= 0);
      input.setCustomValidity(valid ? "" : "请输入非负毫秒数");
      if (kind === "device") state.device[c] = valid ? value : null;
      else state[kind][c][key] = valid ? value : null;
      render(); save();
    });
    return input;
  }
  function buildTable(kind) {
    header(kind === "modules" ? "module-head" : "phase-head", true);
    const body = document.getElementById(kind === "modules" ? "module-body" : "phase-body");
    for (const item of data[kind]) {
      const row = element("tr");
      if (["Overlap", "Gap", "Unlinked", "NewFusion"].includes(item.id)) row.className = "accounting";
      cell(row, item.label); cell(row, format(item.a5));
      rounds.forEach((_, c) => cell(row).append(numericInput(kind, item.id, c)));
      const change = cell(row); change.dataset.changeKind = kind; change.dataset.changeKey = item.id;
      body.append(row);
    }
    const row = element("tr"); cell(row, "加和（此视图）");
    cell(row, format(data.device.a5));
    rounds.forEach((_, c) => { const n = cell(row); n.dataset.totalKind = kind; n.dataset.col = c; });
    cell(row);
    document.getElementById(kind === "modules" ? "module-foot" : "phase-foot").append(row);
  }
  function buildResults() {
    header("result-head");
    const body = document.getElementById("result-body");
    const rows = [
      ["device", "实测Device窗口（必填）"], ["moduleError", "模块加和−实测窗口"],
      ["phaseError", "阶段加和−实测窗口"], ["closure", "数值核对"],
      ["parent", "较所选基线省时(ms)"], ["saving", "较B0累计省时(ms)"], ["percent", "较B0累计缩短(%)"],
    ];
    for (const [key, label] of rows) {
      const row = element("tr"); cell(row, label);
      cell(row, key === "device" ? format(data.device.a5) : "—");
      rounds.forEach((_, c) => {
        const n = cell(row);
        if (key === "device") n.append(numericInput("device", "window", c));
        else { n.dataset.result = key; n.dataset.col = c; }
      });
      body.append(row);
    }
  }
  function buildConfig() {
    const head = element("tr"); head.append(element("th", "记录项"));
    rounds.forEach(label => head.append(element("th", label)));
    document.getElementById("config-head").append(head);
    const body = document.getElementById("config-body"), parent = element("tr"); cell(parent, "基于哪轮");
    rounds.forEach((_, c) => {
      const n = cell(parent);
      if (!c) { n.textContent = "基线"; return; }
      const select = element("select"); select.dataset.parent = c;
      select.setAttribute("aria-label", rounds[c] + "基于哪轮");
      for (let p = 0; p < c; p++) { const option = element("option", rounds[p]); option.value = p; select.append(option); }
      select.addEventListener("change", () => { state.parents[c] = Number(select.value); render(); save(); }); n.append(select);
    }); body.append(parent);
    for (const [key, label] of fields) {
      const row = element("tr"); cell(row, label);
      rounds.forEach((_, c) => {
        const input = element("textarea"); input.dataset.meta = key; input.dataset.col = c;
        input.setAttribute("aria-label", rounds[c] + " " + label); input.placeholder = "填写本轮实际条件";
        input.maxLength = 20000;
        input.addEventListener("input", () => { state.meta[c][key] = input.value; save(); }); cell(row).append(input);
      }); body.append(row);
    }
  }
  function hydrate() {
    document.querySelectorAll("input[data-kind]").forEach(n => {
      const c = Number(n.dataset.col);
      const value = n.dataset.kind === "device" ? state.device[c] : state[n.dataset.kind][c][n.dataset.key];
      n.value = value === null ? "" : value.toFixed(2);
      n.title = value === null ? "待测" : "载入数值（ms）：" + value;
      n.setCustomValidity("");
    });
    document.querySelectorAll("textarea[data-meta]").forEach(n => { n.value = state.meta[Number(n.dataset.col)][n.dataset.meta]; });
    document.querySelectorAll("select[data-parent]").forEach(n => { n.value = state.parents[Number(n.dataset.parent)]; });
    render();
  }
  function render() {
    const c = latest(), baseline = state.device[0], current = c === null ? null : state.device[c];
    const saving = baseline !== null && current !== null ? baseline - current : null;
    document.getElementById("a5-card").textContent = format(data.device.a5) + " ms";
    document.getElementById("baseline-card").textContent = baseline === null ? "待填写" : format(baseline) + " ms";
    document.getElementById("latest-card").textContent = current === null ? "待填写" : format(current) + " ms";
    document.getElementById("latest-label").textContent = c === null ? "" : rounds[c] + " · " + checks(c);
    document.getElementById("saving-card").textContent = saving === null ? "—" : signed(saving) + " ms";
    document.getElementById("saving-percent").textContent = saving === null || !baseline ? "" : signed(saving / baseline * 100) + "% 缩短";
    document.querySelectorAll("[data-change-kind]").forEach(n => {
      const values = state[n.dataset.changeKind], key = n.dataset.changeKey;
      const delta = c === null || values[0][key] === null || values[c][key] === null ? null : values[0][key] - values[c][key];
      n.textContent = signed(delta); n.className = delta === null ? "pending" : delta > 0 ? "gain" : delta < 0 ? "loss" : "";
    });
    document.querySelectorAll("[data-total-kind]").forEach(n => { n.textContent = format(total(n.dataset.totalKind, Number(n.dataset.col))); });
    document.querySelectorAll("[data-result]").forEach(n => {
      const col = Number(n.dataset.col), measured = state.device[col], base = state.device[0];
      let value = null;
      if (n.dataset.result === "closure") { n.textContent = checks(col); return; }
      if (n.dataset.result === "moduleError" || n.dataset.result === "phaseError") {
        const sum = total(n.dataset.result === "moduleError" ? "modules" : "phases", col);
        value = sum === null || measured === null ? null : sum - measured;
      } else if (col && measured !== null) {
        const parent = state.device[state.parents[col]];
        if (n.dataset.result === "parent") value = parent === null ? null : parent - measured;
        else if (base !== null) value = n.dataset.result === "percent" ? (base ? (base - measured) / base * 100 : null) : base - measured;
      }
      n.textContent = signed(value);
    });
  }
  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify(state)); status("已保存在当前浏览器；建议导出JSON备份。"); }
    catch (_) { status("浏览器无法保存；请导出JSON备份。"); }
  }
  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type })), a = element("a");
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  document.getElementById("export-json").addEventListener("click", () => download("d-optimization-record.json", JSON.stringify(state, null, 2), "application/json"));
  document.getElementById("export-csv").addEventListener("click", () => {
    const rows = [["视图／记录项", "模块／指标", "A5参考(ms)", ...rounds]];
    for (const kind of ["modules", "phases"]) {
      for (const r of data[kind]) rows.push([kind === "modules" ? "模块" : "阶段（不与模块相加）", r.label, r.a5, ...state[kind].map(col => col[r.id] ?? "")]);
    }
    rows.push(["实测", "Device窗口", data.device.a5, ...state.device.map(v => v ?? "")]);
    rows.push(["记录", "基于哪轮", "", "基线", ...state.parents.slice(1).map(p => rounds[p])]);
    for (const [key, label] of fields) rows.push(["记录", label, "", ...state.meta.map(m => m[key])]);
    rows.push(["核对", "两表闭合", "", ...rounds.map((_, c) => checks(c))]);
    const quote = v => '"' + String(v).replaceAll('"', '""') + '"';
    download("d-optimization-comparison.csv", "\ufeff" + rows.map(row => row.map(quote).join(",")).join("\r\n"), "text/csv;charset=utf-8");
  });
  const file = document.getElementById("import-file");
  document.getElementById("import-json").addEventListener("click", () => file.click());
  file.addEventListener("change", async () => {
    try {
      const selected = file.files[0]; if (!selected) return;
      if (selected.size > 1024 * 1024) throw Error("记录超过1MB");
      state = validate(JSON.parse(await selected.text())); hydrate(); save();
    } catch (error) { status("未导入：" + error.message); }
    finally { file.value = ""; }
  });
  document.getElementById("reset").addEventListener("click", () => {
    if (!window.confirm("恢复历史参考并清空实验？请先导出需要保留的记录。")) return;
    state = original(); hydrate(); save();
  });
  buildTable("modules"); buildTable("phases"); buildResults(); buildConfig(); hydrate(); status(savedMessage);
  document.getElementById("reference").textContent = data.reference;
  document.getElementById("conditions").textContent = data.conditions;
})();
