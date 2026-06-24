const urlInput = document.getElementById("urlInput");
const scanBtn = document.getElementById("scanBtn");
const logoutBtn = document.getElementById("logoutBtn");
const statusText = document.getElementById("statusText");
const resultBox = document.getElementById("resultBox");
const reasonsList = document.getElementById("reasonsList");

let debounceTimer = null;
let lastScannedValue = "";

function setStatus(text, cssClass = "") {
  statusText.textContent = text;
  statusText.className = `status ${cssClass}`.trim();
}

function escapeHtml(unsafe) {
  return unsafe
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderResult(result) {
  const cls = result.is_phishing ? "danger" : (result.risk_level === "中" ? "warn" : "safe");
  const verdict = result.is_phishing ? "疑似钓鱼网站" : "疑似正常网站";
  const probabilityPercent = Math.round(result.phishing_probability * 10000) / 100;

  resultBox.className = `result-card ${cls}`;
  resultBox.innerHTML = `
    <p class="kicker">${escapeHtml(result.risk_level)}风险</p>
    <h3>${escapeHtml(verdict)}</h3>
    <p><strong>钓鱼概率：</strong>${probabilityPercent}%</p>
    <p><strong>模型置信度：</strong>${Math.round(result.confidence * 10000) / 100}%</p>
    <p class="muted">${escapeHtml(result.disclaimer)}</p>
  `;

  const items = [];
  for (const reason of result.reasons || []) {
    items.push(`<li>${escapeHtml(reason)}</li>`);
  }
  if ((result.reasons || []).length === 0) {
    items.push("<li>未检测到明显高风险 URL 模式。</li>");
  }
  reasonsList.innerHTML = items.join("");
}

async function scanNow() {
  const value = (urlInput.value || "").trim();
  if (!value) {
    setStatus("请先输入 URL。", "warn");
    return;
  }

  if (value === lastScannedValue) {
    return;
  }

  setStatus("检测中...", "loading");
  scanBtn.disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: value }),
    });
    const data = await response.json();

    if (!response.ok || !data.ok) {
      throw new Error(data.message || "检测失败。");
    }

    lastScannedValue = value;
    renderResult(data.result);
    setStatus("结果已更新", "ok");
  } catch (error) {
    setStatus(error.message || "发生错误", "err");
  } finally {
    scanBtn.disabled = false;
  }
}

function scheduleScan() {
  if (debounceTimer) {
    clearTimeout(debounceTimer);
  }
  debounceTimer = setTimeout(scanNow, 450);
}

urlInput.addEventListener("input", scheduleScan);
scanBtn.addEventListener("click", scanNow);

logoutBtn.addEventListener("click", async () => {
  try {
    await fetch("/logout", { method: "POST" });
  } finally {
    window.location.href = "/login";
  }
});
