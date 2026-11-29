// 前端只有一个文件：拿数据、渲染、不引任何框架。
"use strict";

const $ = (id) => document.getElementById(id);
const state = { meta: null, report: null };

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
  }[c]));
}

function fmt(x, n = 2) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  if (typeof x !== "number") return String(x);
  return Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(n);
}

// ---------------------------------------------------------------- 元数据
async function boot() {
  try {
    const r = await fetch("/api/meta");
    const m = await r.json();
    state.meta = m;
    $("ver").textContent = "v" + m.version;

    $("action").innerHTML = m.actions.map((a) =>
      `<option value="${esc(a.id)}">${esc(a.name)} · ${esc(a.en)}</option>`).join("");
    $("camera").innerHTML = m.cameras.map((c) =>
      `<option value="${esc(c.id || c.name)}">${esc(c.name || c.id)}</option>`).join("");
    $("file").innerHTML = m.samples.length
      ? m.samples.map((s) => `<option value="${esc(s.file)}">${esc(s.file)}</option>`).join("")
      : `<option value="">samples 目录里没有 .npz/.json</option>`;

    // 样例自带的动作/机位优先
    const s0 = m.samples.find((s) => s.action) || m.samples[0];
    if (s0 && s0.action) $("action").value = s0.action;
    if (s0 && s0.camera) {
      const hit = [...$("camera").options].find((o) => o.value === s0.camera);
      if (hit) $("camera").value = s0.camera;
    }
    $("action").addEventListener("change", renderShoot);
    $("file").addEventListener("change", renderFileNote);
    renderFileNote();
    renderShoot();
    setupVideo(m);

    // 支持 ?file=...&action=...&camera=...&auto=1 直接出结果
    const q = new URLSearchParams(location.search);
    if (q.get("file")) {
      const hit = [...$("file").options].find((o) => o.value === q.get("file"));
      if (hit) $("file").value = q.get("file");
      renderFileNote();
    }
    if (q.get("action")) $("action").value = q.get("action");
    if (q.get("camera")) {
      const hit = [...$("camera").options].find((o) => o.value === q.get("camera"));
      if (hit) $("camera").value = q.get("camera");
    }
    renderShoot();
    if (q.get("auto")) run();
  } catch (e) {
    $("placeholder").innerHTML = `<div class="empty">连不上本地服务：${esc(e.message)}</div>`;
  }
}

function renderFileNote() {
  const m = state.meta;
  if (!m) return;
  const s = m.samples.find((x) => x.file === $("file").value);
  const el = $("fileNote");
  if (!s) { el.hidden = true; return; }
  el.hidden = false;
  const bits = [];
  if (s.action) bits.push(`动作 ${esc(s.action)}`);
  if (s.camera) bits.push(`机位 ${esc(s.camera)}`);
  if (s.size_kb) bits.push(`${s.size_kb} KB`);
  el.innerHTML = `${bits.join(" · ")}${s.note ? "<br>" + esc(s.note) : ""}`;
}

// ---------------------------------------------------------------- 视频 -> 骨骼
let pollTimer = null;

function setupVideo(m) {
  const vs = m.videos || [];
  $("video").innerHTML = vs.length
    ? vs.map((v) => `<option value="${esc(v.file)}">${esc(v.file)}（${v.size_mb} MB）</option>`).join("")
    : `<option value="">videos 目录里还没有视频</option>`;

  const sp = m.sapiens || {};
  $("sapiensTip").innerHTML = sp.ok
    ? `可以跑视频：${esc(sp.why)}。一条 26 秒的视频大约 2–3 分钟。`
    : `<span class="bad">这台机器跑不了视频推理：${esc(sp.why)}</span>；只能分析 samples 里已有的 npz。`;
  $("extract").disabled = !sp.ok;

  $("extract").addEventListener("click", () => {
    if (!$("video").value) return flash("videos 目录里没有视频，先拖一个进来");
    startExtract($("video").value);
  });

  // 拖拽 & 点选上传
  const drop = $("drop");
  drop.addEventListener("click", () => $("pick").click());
  $("pick").addEventListener("change", () => {
    if ($("pick").files[0]) uploadVideo($("pick").files[0]);
  });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.add("over");
  }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.remove("over");
  }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) uploadVideo(f);
  });
}

function flash(msg) {
  $("sapiensTip").innerHTML = `<span class="bad">${esc(msg)}</span>`;
}

async function uploadVideo(file) {
  const t = $("sapiensTip");
  t.textContent = `上传 ${file.name}（${(file.size / 1048576).toFixed(1)} MB）……`;
  try {
    const r = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
      method: "POST", body: file,
    });
    const j = await r.json();
    if (!j.ok) return flash(j.error || "上传失败");
    const m = await (await fetch("/api/meta")).json();
    state.meta = m;
    setupVideo(m);
    $("video").value = j.file;
    t.innerHTML = `已收到 <b>${esc(j.file)}</b>，点「从视频提取骨骼」。`;
  } catch (e) {
    flash("上传失败：" + e.message);
  }
}

async function startExtract(video) {
  clearInterval(pollTimer);
  const btn = $("extract");
  btn.disabled = true;
  btn.textContent = "提取中……";
  $("prog").hidden = false;
  $("barI").style.width = "0%";
  $("progMsg").textContent = "正在启动推理（加载模型约 10 秒）……";
  try {
    const r = await fetch("/api/extract", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video, action: $("action").value, camera: $("camera").value }),
    });
    const j = await r.json();
    if (!j.ok) throw new Error(j.error || "启动失败");
    pollTimer = setInterval(() => pollJob(j.job), 1200);
  } catch (e) {
    $("progMsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`;
    btn.disabled = false;
    btn.textContent = "从视频提取骨骼";
  }
}

async function pollJob(id) {
  try {
    const j = await (await fetch(`/api/job?id=${encodeURIComponent(id)}`)).json();
    if (!j.ok) throw new Error(j.error || "任务丢了");
    $("barI").style.width = (j.pct || 0) + "%";
    $("progMsg").textContent = `${j.msg || ""}（已用 ${j.elapsed || 0} 秒）`;
    if (j.state === "done") {
      clearInterval(pollTimer);
      $("barI").style.width = "100%";
      $("progMsg").innerHTML = `已生成 <b>${esc(j.npz)}</b>，正在分析……`;
      const m = await (await fetch("/api/meta")).json();
      state.meta = m;
      const act = $("action").value, cam = $("camera").value;
      setupVideo(m);
      $("file").innerHTML = m.samples.map((s) =>
        `<option value="${esc(s.file)}">${esc(s.file)}</option>`).join("");
      $("file").value = j.npz;
      $("action").value = act;
      $("camera").value = cam;
      renderFileNote();
      $("extract").disabled = false;
      $("extract").textContent = "从视频提取骨骼";
      document.querySelector("details.video").open = false;
      run();
    } else if (j.state === "error") {
      clearInterval(pollTimer);
      $("progMsg").innerHTML = `<span class="bad">提取失败：${esc(j.error)}</span>`;
      $("extract").disabled = false;
      $("extract").textContent = "从视频提取骨骼";
    }
  } catch (e) {
    clearInterval(pollTimer);
    $("progMsg").innerHTML = `<span class="bad">${esc(e.message)}</span>`;
  }
}

function renderShoot() {
  const m = state.meta;
  if (!m) return;
  const a = m.actions.find((x) => x.id === $("action").value);
  if (!a) return;
  const rec = (a.cameras && (a.cameras.recommended || a.cameras.推荐)) || [];
  const lines = [];
  lines.push(`<b>这个动作要看什么：</b>${esc(a.focus || "–")}`);
  lines.push(`<b>关键关节：</b>${esc((a.key_joints || []).join("、"))}`);
  if (rec.length) lines.push(`<b>推荐机位：</b>${esc(rec.join("、"))}`);
  (a.shooting || []).slice(0, 5).forEach((t) => lines.push("· " + esc(t)));
  $("shoot").innerHTML = lines.join("<br>");
}

// ---------------------------------------------------------------- 分析
async function run() {
  const btn = $("go");
  const body = {
    file: $("file").value,
    action: $("action").value,
    camera: $("camera").value,
  };
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span>分析中…';
  try {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const rep = await r.json();
    if (!rep || rep.error) throw new Error(rep && rep.error ? rep.error : "分析失败");
    state.report = rep;
    render(rep);
  } catch (e) {
    $("placeholder").hidden = false;
    $("placeholder").innerHTML = `<div class="empty">出错了：${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "开始分析";
  }
}

const LEVEL_CLASS = (lv) => {
  if (!lv) return "part";
  if (lv.includes("可评估") && !lv.includes("部分")) return "ok";
  if (lv.includes("拒答") || lv.includes("无法")) return "no";
  return "part";
};

function render(rep) {
  $("placeholder").hidden = true;
  $("verdictCard").hidden = false;
  $("level").className = "level " + LEVEL_CLASS(rep.verdict.level);
  $("level").textContent = rep.verdict.level;
  $("headline").textContent = rep.verdict.headline;

  const m = rep.meta;
  const st = [
    ["文件", m.file || m.name || "–"],
    ["帧数", m.frames],
    ["时长", fmt(m.seconds, 1) + " s"],
    ["机位", m.camera],
    ["周期", `${rep.cycles.n_valid}/${rep.cycles.n_cycles}`],
    ["耗时", fmt(m.elapsed_s, 2) + " s"],
  ];
  $("stats").innerHTML = st.map(([k, v]) => `<span>${esc(k)} <b>${esc(v)}</b></span>`).join("");

  // 主要问题
  const errs = rep.errors || [];
  $("errCard").hidden = !errs.length && !(rep.soft || []).length;
  $("errTag").textContent = errs.length ? `按严重程度排，最多说 3 条` : "没有发现明显偏差";
  $("errors").innerHTML = errs.map((e) => `
    <div class="err">
      <div class="hd">
        <span class="nm">${esc(e.name)}</span>
        <span class="val">${esc(e.value_text || e.value || "")}</span>
        ${e.grade ? `<span class="pill warn">${esc(e.grade)}</span>` : ""}
      </div>
      ${e.advice ? `<div class="adv">${esc(e.advice)}</div>` : ""}
      ${e.reason && e.reason !== e.advice ? `<div class="why">依据：${esc(e.reason)}</div>` : ""}
    </div>`).join("");
  $("soft").innerHTML = (rep.soft || []).length
    ? "<ul>" + rep.soft.map((s) => `<li><b>${esc(s.name)}</b>：${esc(s.note)}</li>`).join("") + "</ul>"
    : "";

  // 重拍
  const rt = rep.retake || [];
  $("retakeCard").hidden = !rt.length;
  $("retakes").innerHTML = rt.map((t) => `
    <div class="retake">
      <div class="nm">${esc(t.name)}${t.camera ? `　→ 换到「${esc(t.camera)}」` : ""}</div>
      <div class="tx">${esc(t.tip || t.reason)}</div>
    </div>`).join("");

  // 判据表
  const cs = rep.criteria || [];
  $("critCard").hidden = !cs.length;
  $("critTag").textContent = `${cs.length} 条`;
  $("critBody").innerHTML = cs.map((c) => {
    let verdict, cls;
    if (c.status === "已判定") {
      verdict = c.ok === false ? "不合格" : "合格";
      cls = c.ok === false ? "bad" : "ok";
    } else if (c.status === "拒答") {
      verdict = "拒答"; cls = "";
    } else if (c.status === "只给方向") {
      verdict = "只给方向"; cls = "warn";
    } else {
      verdict = c.status; cls = "";
    }
    const ref = c.ref ? refText(c.ref, c.unit) : "–";
    const val = c.value != null
      ? `${fmt(c.value, (c.unit || "").includes("°") ? 1 : 2)} ${c.unit || ""}`
      : "–";
    const role = c.role && c.role !== "主判据" ? ` <span class="pill">${esc(c.role)}</span>` : "";
    return `<tr>
      <td>${esc(c.name)}${role}</td>
      <td>${esc(c.plane || "–")}</td>
      <td><span class="pill ${cls}">${esc(verdict)}</span> ${esc(c.grade || "")}</td>
      <td class="num">${esc(val)}</td>
      <td class="num">${esc(ref)}</td>
      <td class="soft">${esc(c.reason || "")}</td>
    </tr>`;
  }).join("");

  // 关节表
  const js = rep.joints || [];
  $("jointCard").hidden = !js.length;
  $("jointBody").innerHTML = js.map((j) => {
    const cls = j.class === "清晰" ? "ok" : (j.class === "缺失但可补" ? "warn" : "bad");
    return `<tr>
      <td>${esc(j.label)}</td>
      <td><span class="pill ${cls}">${esc(j.class)}</span></td>
      <td>${esc(j.grade)}</td>
      <td class="num">${(j.clear_ratio * 100).toFixed(0)}%</td>
      <td class="num">${j.D == null ? "—" : (j.D * 100).toFixed(0) + "%"}</td>
      <td class="num">${fmt(j.q, 2)}</td>
      <td class="nowrap">${esc(j.form)}</td>
      <td class="soft">${esc(j.reason || "")}</td>
    </tr>`;
  }).join("");

  // 热力图
  const h = rep.heat;
  $("heatCard").hidden = !h || !h.n;
  if (h && h.n) {
    const head = `<tr><th class="rowh"></th>${h.bins.map(() => "<th></th>").join("")}</tr>`;
    const rows = h.n.map((row, ri) => {
      const tds = row.map((n, ci) => {
        const p = h.present[ri] ? h.present[ri][ci] : 0;
        const r = p > 0 ? n / p : 0;
        const a = Math.max(0, Math.min(1, r));
        const bg = r <= 0 ? "#eef2f6" : `rgba(31,122,107,${0.12 + 0.88 * a})`;
        return `<td class="cell" style="background:${bg}" title="${esc(h.joints[ri])} · 相位 ${(h.bins[ci] * 100).toFixed(0)}% · 看清 ${n}/${p} 次"></td>`;
      }).join("");
      return `<tr><th class="rowh">${esc(h.joints[ri])}</th>${tds}</tr>`;
    }).join("");
    $("heat").innerHTML = `<table>${head}${rows}</table>`;
    $("heatNote").textContent = `共 ${h.n_cycles} 个周期；整行发白的相位＝每次都被挡，补不回来`;
  }

  // 周期
  $("cycBody").innerHTML = `
    <table><tbody>
      <tr><th style="width:130px">主运动量</th><td>${esc(rep.cycles.driver || "–")}</td></tr>
      <tr><th>周期数</th><td>切出 ${rep.cycles.n_cycles} 个，有效 ${rep.cycles.n_valid} 个</td></tr>
      <tr><th>稳定性</th><td>CV = ${fmt(rep.cycles.cv, 3)}　${rep.cycles.stable ? "（稳定，可以做跨周期补全）" : "（不稳定，只给方向性提示）"}</td></tr>
      <tr><th>说明</th><td class="soft">${esc(rep.cycles.reason || "每个周期都完整、幅度一致。")}</td></tr>
    </tbody></table>`;

  // 技术细节
  const t = rep.tech || {};
  const cb = t.calibration || {};
  const src = cb.source || {};
  const measured = Object.keys(src).filter((k) => src[k] === "实测").length;
  $("techBody").innerHTML = `<table><tbody>
    <tr><th style="width:130px">标定段</th><td class="soft">${fmt(cb.seconds, 1)} s，${cb.still ? "静止检测通过" : "检测到明显移动"}；${measured}/${Object.keys(src).length} 根骨长是实测，其余由对称性假设</td></tr>
    <tr><th>标定质量 q</th><td class="num">${fmt(cb.q_overall, 2)}（越低，骨长闸门放得越宽）</td></tr>
    <tr><th>躯干像素长</th><td class="num">${fmt(cb.torso_px, 1)} px</td></tr>
    <tr><th>投票阈值</th><td class="soft">score &lt; 0.30、骨长偏离 ±15%、帧间跳变超局部 4 倍，三项里两项不通过就降级</td></tr>
    <tr><th>版本</th><td class="num">${esc(t.version || "")}</td></tr>
  </tbody></table>`;
}

function refText(ref, unit) {
  const u = unit ? " " + unit : "";
  const f = (x) => {
    const v = Number(x);
    if (!Number.isFinite(v)) return "–";
    if (Math.abs(v) >= 10 || Number.isInteger(v)) return String(Math.round(v));
    return String(Math.round(v * 100) / 100);
  };
  if (ref.dir === "min") return `≥ ${f(ref.low)}${u}`;
  if (ref.dir === "max") return `≤ ${f(ref.high)}${u}`;
  return `${f(ref.low)} – ${f(ref.high)}${u}`;
}

function summarize(rep) {
  const v = rep.verdict, m = rep.meta;
  const out = [];
  out.push(`【${m.file}】${m.action} · ${m.camera} · ${m.frames} 帧`);
  out.push(`结论：${v.level} — ${v.headline}`);
  if ((rep.errors || []).length) {
    out.push("最该改的：");
    rep.errors.forEach((e, i) => {
      out.push(`  ${i + 1}. ${e.name}：${e.value_text || e.value}（${e.grade || ""}）${e.advice ? " → " + e.advice : ""}`);
    });
  }
  const cs = rep.criteria || [];
  const ok = cs.filter((c) => c.status === "已判定" && c.ok !== false).length;
  const bad = cs.filter((c) => c.status === "已判定" && c.ok === false).length;
  const ref = cs.filter((c) => c.status === "拒答").length;
  out.push(`判据：合格 ${ok} / 不合格 ${bad} / 拒答 ${ref}`);
  if ((rep.retake || []).length) {
    out.push("拍不到的部分：");
    rep.retake.forEach((r) => out.push(`  · ${r.name}${r.camera ? " → 换到「" + r.camera + "」" : ""}：${r.tip}`));
  }
  return out.join("\n");
}

async function doExport() {
  if (!state.report) return;
  const nm = (state.report.meta.file || "report").replace(/\.[^.]+$/, "") + "_" + state.report.meta.camera;
  try {
    const r = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report: state.report, name: nm }),
    });
    const j = await r.json();
    $("exportTip").textContent = j.ok ? "已保存到 " + j.path : "导出失败：" + (j.error || "");
  } catch (e) {
    $("exportTip").textContent = "导出失败：" + e.message;
  }
}

async function doCopy() {
  if (!state.report) return;
  const txt = summarize(state.report);
  try {
    await navigator.clipboard.writeText(txt);
    $("exportTip").textContent = "文字摘要已复制";
  } catch (e) {
    $("exportTip").textContent = "浏览器不让写剪贴板，可以手动选中页面文字";
  }
}

$("go").addEventListener("click", run);
$("export").addEventListener("click", doExport);
$("copy").addEventListener("click", doCopy);
boot();
