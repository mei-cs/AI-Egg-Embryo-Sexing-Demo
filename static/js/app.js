/* ===== 前端交互逻辑 ===== */
const $ = (id) => document.getElementById(id);
const TOKEN_KEY = "egg_sex_token";
const USER_KEY = "egg_sex_username";

let token = localStorage.getItem(TOKEN_KEY) || "";
let username = localStorage.getItem(USER_KEY) || "";

/* ---------- Cookie 令牌双通道 ----------
 * 线上托管代理会重写 Authorization 请求头，因此登录态同时写入 Cookie；
 * 同源 fetch/<img> 会自动携带 Cookie，服务端任一通道校验通过即可。 */
function setTokenCookie(v) {
  document.cookie = "egg_sex_token=" + encodeURIComponent(v) +
    "; path=/; max-age=" + 7 * 24 * 3600 + "; SameSite=Lax";
}
function clearTokenCookie() {
  document.cookie = "egg_sex_token=; path=/; max-age=0; SameSite=Lax";
}

/* 强制登出：清空本地登录态 + 弹出登录框（可附提示语） */
function forceLogout(msg) {
  token = ""; username = "";
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
  clearTokenCookie();
  onLoginState();
  if (msg) {
    const el = $("auth-error");
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

/* ---------- 登录/注册弹窗 ---------- */
let authMode = "login";
function setAuthMode(m) {
  authMode = m;
  $("tab-login").classList.toggle("active", m === "login");
  $("tab-register").classList.toggle("active", m === "register");
  $("auth-submit").textContent = m === "login" ? "登 录" : "注 册";
}
$("tab-login").onclick = () => setAuthMode("login");
$("tab-register").onclick = () => setAuthMode("register");

$("auth-submit").onclick = async () => {
  const u = $("auth-username").value.trim();
  const p = $("auth-password").value;
  $("auth-error").classList.add("hidden");
  try {
    const r = await fetch(`/api/${authMode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: u, password: p }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "操作失败");
    token = data.token;
    username = data.username;
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, username);
    setTokenCookie(token);
    $("auth-error").classList.add("hidden");
    onLoginState();
  } catch (e) {
    $("auth-error").textContent = e.message;
    $("auth-error").classList.remove("hidden");
  }
};
$("auth-password").addEventListener("keydown", (e) => {
  if (e.key === "Enter") $("auth-submit").click();
});

function onLoginState() {
  if (token) {
    $("auth-mask").classList.add("hidden");
    $("user-name").textContent = "👤 " + username;
    $("user-name").classList.remove("hidden");
    $("btn-logout").classList.remove("hidden");
  } else {
    $("auth-mask").classList.remove("hidden");
    $("user-name").classList.add("hidden");
    $("btn-logout").classList.add("hidden");
  }
}
$("btn-logout").onclick = () => forceLogout();

/* ---------- 页面切换 ---------- */
document.querySelectorAll(".nav-link").forEach((a) => {
  a.onclick = (e) => {
    if (a.getAttribute("href") === "/tech") return;
    e.preventDefault();
    document.querySelectorAll(".nav-link").forEach((x) => x.classList.remove("active"));
    a.classList.add("active");
    document.querySelectorAll(".page").forEach((p) => p.classList.add("hidden"));
    $("page-" + a.dataset.page).classList.remove("hidden");
    if (a.dataset.page === "history") loadHistory();
  };
});

/* ---------- 认证请求封装 ---------- */
async function api(path, options = {}) {
  options.headers = Object.assign(options.headers || {}, {
    Authorization: "Bearer " + token,
  });
  const r = await fetch(path, options);
  if (r.status === 401) {
    // 401：登录态失效。读取服务端明确文案，强制登出并弹出登录框。
    let msg = "登录状态已失效，请重新登录";
    try {
      const d = await r.json();
      if (d && d.error) msg = d.error;
    } catch (_) { /* ignore */ }
    forceLogout(msg);
    throw new Error(msg);
  }
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "请求失败");
  return data;
}

/* ---------- 上传与识别 ---------- */
const dropZone = $("drop-zone");
const fileInput = $("file-input");
dropZone.onclick = () => fileInput.click();
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault(); dropZone.classList.remove("drag");
  if (e.dataTransfer.files.length) analyzeFile(e.dataTransfer.files[0]);
});
fileInput.onchange = () => { if (fileInput.files.length) analyzeFile(fileInput.files[0]); fileInput.value = ""; };

const LOADING_MSGS = [
  "正在预处理图像（灰度化 → 高斯滤波 → CLAHE 增强）…",
  "正在 Otsu 分割蛋体 ROI…",
  "正在提取血管网络（分形维 / 分叉点 / 对称性）…",
  "正在计算 GLCM 纹理特征…",
  "SVM 模型推理中…",
];
let loadingTimer = null;

function currentMode() {
  const el = document.querySelector('input[name="img-mode"]:checked');
  return el ? el.value : "auto";
}

async function analyzeBlob(blob, name) {
  if (!token) {
    forceLogout("请先登录后再上传图片识别");
    return;
  }
  $("result").classList.add("hidden");
  $("error-box").classList.add("hidden");
  $("loading").classList.remove("hidden");
  let mi = 0;
  $("loading-msg").textContent = LOADING_MSGS[0];
  loadingTimer = setInterval(() => {
    mi = (mi + 1) % LOADING_MSGS.length;
    $("loading-msg").textContent = LOADING_MSGS[mi];
  }, 900);
  try {
    const fd = new FormData();
    fd.append("image", blob, name || "egg.jpg");
    fd.append("mode", currentMode());
    const data = await api("/api/predict", { method: "POST", body: fd });
    showResult(data);
  } catch (e) {
    $("error-box").textContent = "❌ " + e.message;
    $("error-box").classList.remove("hidden");
  } finally {
    clearInterval(loadingTimer);
    $("loading").classList.add("hidden");
  }
}
function analyzeFile(file) {
  if (!file.type.startsWith("image/")) {
    $("error-box").textContent = "❌ 请上传图片文件（JPG/PNG/BMP）";
    $("error-box").classList.remove("hidden");
    return;
  }
  analyzeBlob(file, file.name);
}

/* ---------- 结果渲染 ---------- */
const FEAT_LABELS = {
  egg_length: "蛋体长径 (px)", egg_width: "蛋体短径 (px)", egg_area: "蛋体投影面积 (px²)",
  eccentricity: "椭圆离心率", extent: "Extent 面积占比",
  fractal_dim: "血管分形维 D", vessel_total_length: "血管总长度 (px)",
  branch_points: "血管分叉点数", vessel_density: "血管密度",
  symmetry_index: "血管对称性指数(越小越对称)",
  glcm_energy: "GLCM 能量", glcm_contrast: "GLCM 对比度",
  glcm_correlation: "GLCM 相关性", glcm_entropy: "GLCM 熵", glcm_homogeneity: "GLCM 均匀度",
};
function fillFeatTable(tid, keys, feats) {
  const tb = $(tid).querySelector("tbody");
  tb.innerHTML = keys
    .filter((k) => feats[k] !== undefined)
    .map((k) => `<tr><td>${FEAT_LABELS[k] || k}</td><td>${feats[k]}</td></tr>`)
    .join("");
}
function showResult(data) {
  const badge = $("sex-badge");
  badge.className = "sex-badge " + (data.sex === "F" ? "f" : "m");
  badge.textContent = data.sex === "F" ? "母" : "公";
  $("sex-title").textContent = data.sex_label;
  $("model-used").textContent = "🧠 " + data.model_used + " · " + data.route_reason;
  $("conf-text").textContent = data.confidence + "%";
  $("acc-text").textContent = data.model_accuracy + "%";
  setTimeout(() => {
    $("conf-fill").style.width = data.confidence + "%";
    $("acc-fill").style.width = data.model_accuracy + "%";
  }, 60);
  $("img-original").src = data.images.original;
  $("img-overlay").src = data.images.vessel_overlay;
  const px = data.pixels || null;
  const explain = $("result-explain");
  if (px && explain) {
    const lines = [];
    lines.push(`📋 结果解读：系统对这张图约 ${(px.img / 10000).toFixed(1)} 万个像素进行分割与量化——先定位蛋体（约 ${(px.egg / 10000).toFixed(1)} 万像素），再提取蛋体形态、血管网络、纹理共 15 项像素特征，据此得出性别判断。`);
    if (px.blood > 0) {
      lines.push(`✓ 本次已从图片中提取到血线/血管特征（${px.blood.toLocaleString()} 像素，覆盖蛋体约 ${(100 * px.blood / Math.max(px.egg, 1)).toFixed(1)}%）。`);
    } else {
      lines.push(`⚠️ 本次未从图片中提取到任何血管特征（血线分割 0 像素检出），判断主要依赖蛋体形态特征，可靠性有限。`);
    }
    lines.push(`「置信度」是模型对这一张图的判断把握；「模型自检成绩」是模型训练阶段的整体正确率，与单张图片无关。`);
    explain.innerHTML = lines.map((s) => `<p>${s}</p>`).join("");
  }
  fillFeatTable("feat-morph", ["egg_length", "egg_width", "egg_area", "eccentricity", "extent"], data.features);
  fillFeatTable("feat-vessel", ["fractal_dim", "vessel_total_length", "branch_points", "vessel_density", "symmetry_index"], data.features);
  fillFeatTable("feat-texture", ["glcm_energy", "glcm_contrast", "glcm_correlation", "glcm_entropy", "glcm_homogeneity"], data.features);
  $("result").classList.remove("hidden");
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- 示例图片 ---------- */
async function loadSamples() {
  try {
    const data = await fetch("/api/samples").then((r) => r.json());
    const list = $("sample-list");
    list.innerHTML = "";
    data.items.forEach((url) => {
      const img = new Image();
      img.src = url;
      img.title = "点击使用该示例图片识别";
      img.onclick = async () => {
        const blob = await fetch(url).then((r) => r.blob());
        analyzeBlob(blob, url.split("/").pop());
      };
      list.appendChild(img);
    });
  } catch (e) { /* ignore */ }
}

/* ---------- 历史记录 ---------- */
function fmtTime(ts) {
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
async function loadHistory() {
  const list = $("history-list");
  list.innerHTML = '<div class="empty-tip">加载中…</div>';
  try {
    const data = await api("/api/history");
    $("history-count").textContent = `共 ${data.items.length} 条`;
    if (!data.items.length) {
      list.innerHTML = '<div class="empty-tip">暂无记录，去"在线识别"上传一张鸡蛋照光图片吧 🥚</div>';
      return;
    }
    list.innerHTML = "";
    data.items.forEach((it) => {
      const div = document.createElement("div");
      div.className = "hist-item";
      div.innerHTML = `
        <img src="${it.thumb}" alt="蛋图" loading="lazy">
        <button class="hist-del" title="删除">🗑</button>
        <div class="hist-meta">
          <span class="sex-tag ${it.sex === "F" ? "f" : "m"}">${it.sex === "F" ? "♀ 母胚" : "♂ 公胚"}</span>
          <div>置信度 ${it.confidence}%</div>
          <div class="time">${fmtTime(it.created_at)}</div>
        </div>`;
      div.querySelector(".hist-del").onclick = async (e) => {
        e.stopPropagation();
        if (!confirm("确定删除这条记录吗？")) return;
        await api("/api/history/" + it.id, { method: "DELETE" });
        loadHistory();
      };
      div.onclick = () => showDetail(it.id);
      list.appendChild(div);
    });
  } catch (e) {
    list.innerHTML = `<div class="empty-tip">${e.message}</div>`;
  }
}

async function showDetail(id) {
  try {
    const d = await api("/api/history/" + id);
    const rows = Object.entries(d.features)
      .map(([k, v]) => `<tr><td>${FEAT_LABELS[k] || k}</td><td>${v}</td></tr>`)
      .join("");
    $("detail-body").innerHTML = `
      <h2 style="margin-bottom:6px">${d.sex === "F" ? "♀ 母胚 (Female)" : "♂ 公胚 (Male)"}
        <span class="muted" style="font-size:14px">置信度 ${d.confidence}% · 演示数据仅供参考 · ${fmtTime(d.created_at)}</span></h2>
      <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin:14px 0">
        <figure><img src="${d.images.original}"><figcaption style="text-align:center;font-size:12px;color:#6b7d76">原图</figcaption></figure>
        <figure><img src="${d.images.vessel_overlay}"><figcaption style="text-align:center;font-size:12px;color:#6b7d76">血管叠加</figcaption></figure>
      </div>
      <h3 style="margin:10px 0">特征明细</h3>
      <table style="width:100%;border-collapse:collapse;font-size:13px">
        <tbody>${rows}</tbody></table>`;
    $("detail-mask").classList.remove("hidden");
  } catch (e) { alert(e.message); }
}
$("detail-close").onclick = () => $("detail-mask").classList.add("hidden");
$("detail-mask").onclick = (e) => {
  if (e.target === $("detail-mask")) $("detail-mask").classList.add("hidden");
};

/* ---------- 初始化 ---------- */
(async function init() {
  if (token) {
    // 页面加载即向服务器校验本地令牌是否仍然有效，
    // 失效（401）时 api() 会强制登出并弹出登录框提示。
    try {
      const me = await api("/api/me");
      username = me.username || username;
      localStorage.setItem(USER_KEY, username);
      onLoginState();
    } catch (e) {
      if (token) onLoginState();   // 非 401（如网络抖动）则维持原状态
    }
  } else {
    onLoginState();
  }
  loadSamples();
})();
