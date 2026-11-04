/* Churn Insight — frontend logic (vanilla JS + Chart.js) */
const POLL_MS = 3000;
const nf = new Intl.NumberFormat("vi-VN");
const fmt = (v, d = 0) => new Intl.NumberFormat("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d }).format(v);
const pct = (v, d = 1) => `${fmt(v * 100, d)}%`;
const money = (v) => `£${fmt(v)}`;
const $ = (s) => document.querySelector(s);

const RISK_TXT = { high: "Rủi ro cao", medium: "Trung bình", low: "Thấp" };
const RISK_CLR = { high: "#f43f5e", medium: "#fbbf24", low: "#34d399" };

const state = {
  page: "analytics",
  version: null,
  charts: {},
  risk: { page: 1, size: 15, risk: "all", search: "", sort: "churn_proba", order: "desc" },
};

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

/* ------------------------------------------------------------------ Chart.js defaults */
Chart.defaults.color = "#8b95ad";
Chart.defaults.font.family = "'Be Vietnam Pro', sans-serif";
Chart.defaults.borderColor = "rgba(148,163,184,0.08)";
Chart.defaults.plugins.legend.labels.usePointStyle = true;

function drawChart(id, config) {
  if (state.charts[id]) state.charts[id].destroy();
  state.charts[id] = new Chart(document.getElementById(id), config);
}

function gradient(ctx, c1, c2) {
  const g = ctx.createLinearGradient(0, 0, 0, 300);
  g.addColorStop(0, c1);
  g.addColorStop(1, c2);
  return g;
}

/* ------------------------------------------------------------------ routing */
function route() {
  const page = (location.hash || "#analytics").slice(1);
  state.page = ["analytics", "risk", "sandbox"].includes(page) ? page : "analytics";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== `page-${state.page}`));
  document.querySelectorAll(".nav-link").forEach((a) => a.classList.toggle("active", a.dataset.page === state.page));
  loadPage();
}

function loadPage() {
  if (state.page === "analytics") return loadAnalytics();
  if (state.page === "risk") return loadRisk();
  if (state.page === "sandbox") return runPredict();
}

/* ------------------------------------------------------------------ ANALYTICS */
async function loadAnalytics(flash = false) {
  const [ov, an] = await Promise.all([api("/api/overview"), api("/api/analytics")]);

  $("#ov-sub").textContent =
    `Giao dịch ${ov.date_from} → ${ov.date_to} · Ngày chốt ${ov.snapshot_date} · Churn = không mua trong 90 ngày sau ngày chốt`;

  const kpis = [
    { l: "Khách hàng", v: nf.format(ov.customers), s: `${ov.countries} quốc gia`, c: "#7c8cff" },
    { l: "Tỷ lệ churn", v: pct(ov.churn_rate), s: `${nf.format(ov.churned)} khách churn`, c: "#f43f5e" },
    { l: "Doanh thu", v: money(ov.revenue), s: `${nf.format(ov.invoices)} hóa đơn`, c: "#4fd1c5" },
    { l: "Dòng giao dịch", v: nf.format(ov.transactions), s: `${nf.format(ov.products)} sản phẩm`, c: "#a78bfa" },
    { l: "Hóa đơn hủy", v: nf.format(ov.cancelled_invoices), s: "mã Invoice bắt đầu bằng 'C'", c: "#fbbf24" },
    { l: "Rủi ro cao", v: nf.format(ov.high_risk), s: "xác suất churn ≥ 70%", c: "#fb7185" },
  ];
  $("#kpis").innerHTML = kpis.map((k) => `
    <div class="kpi${flash ? " flash" : ""}" style="--kpi-c:${k.c}">
      <div class="kpi-label">${k.l}</div>
      <div class="kpi-value">${k.v}</div>
      <div class="kpi-sub">${k.s}</div>
    </div>`).join("");

  // Doanh thu & hóa đơn theo tháng
  const ctxM = document.getElementById("chart-monthly").getContext("2d");
  drawChart("chart-monthly", {
    data: {
      labels: an.monthly.map((r) => r.YearMonth),
      datasets: [
        { type: "line", label: "Doanh thu (£)", data: an.monthly.map((r) => r.revenue), yAxisID: "y",
          borderColor: "#7c8cff", backgroundColor: gradient(ctxM, "rgba(124,140,255,.35)", "rgba(124,140,255,0)"),
          fill: true, tension: 0.35, pointRadius: 2 },
        { type: "bar", label: "Số hóa đơn", data: an.monthly.map((r) => r.invoices), yAxisID: "y1",
          backgroundColor: "rgba(79,209,197,.35)", borderRadius: 4 },
      ],
    },
    options: {
      maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: {
        y: { ticks: { callback: (v) => `£${fmt(v / 1000)}k` } },
        y1: { position: "right", grid: { display: false } },
      },
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${nf.format(Math.round(c.raw))}` } } },
    },
  });

  // Churn theo ngày chốt
  const snap = an.churn_by_snapshot;
  drawChart("chart-snapshot", {
    type: "bar",
    data: {
      labels: snap.map((r) => r["Ngày chốt"]),
      datasets: [{
        label: "Tỷ lệ churn (%)", data: snap.map((r) => r["Tỷ lệ churn (%)"]), borderRadius: 6,
        backgroundColor: snap.map((r) => (r["Ngày chốt"] === ov.snapshot_date ? "#7c8cff" : "rgba(124,140,255,.35)")),
      }],
    },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { y: { min: 0, max: 100, ticks: { callback: (v) => `${v}%` } } } },
  });

  // Churn theo recency
  drawChart("chart-recency", {
    type: "bar",
    data: {
      labels: an.recency_buckets.map((r) => `${r.bucket} ngày`),
      datasets: [{ label: "Tỷ lệ churn", data: an.recency_buckets.map((r) => r.churn_rate * 100), borderRadius: 6,
        backgroundColor: an.recency_buckets.map((r) => `rgba(244,63,94,${0.25 + r.churn_rate * 0.7})`) }],
    },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false },
      tooltip: { callbacks: { afterLabel: (c) => `${nf.format(an.recency_buckets[c.dataIndex].customers)} khách` } } },
      scales: { y: { min: 0, max: 100, ticks: { callback: (v) => `${v}%` } } } },
  });

  // Quốc gia
  drawChart("chart-country", {
    type: "bar",
    data: {
      labels: an.countries.map((r) => r.Country),
      datasets: [{ label: "Số khách", data: an.countries.map((r) => r.customers), backgroundColor: "rgba(79,209,197,.6)", borderRadius: 5 }],
    },
    options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false },
      tooltip: { callbacks: { afterLabel: (c) => `Tỷ lệ churn: ${pct(an.countries[c.dataIndex].churn_rate)}` } } },
      scales: { x: { type: "logarithmic" } } },
  });

  // Phân phối xác suất
  const h = an.probability_hist;
  drawChart("chart-proba", {
    type: "bar",
    data: {
      labels: h.edges.slice(0, -1).map((e) => `${Math.round(e * 100)}%`),
      datasets: [
        { label: "Không churn (thật)", data: h.active, backgroundColor: "rgba(52,211,153,.6)", borderRadius: 3 },
        { label: "Churn (thật)", data: h.churned, backgroundColor: "rgba(244,63,94,.6)", borderRadius: 3 },
      ],
    },
    options: { maintainAspectRatio: false, scales: { x: { stacked: true, title: { display: true, text: "Xác suất churn dự báo" } }, y: { stacked: true } } },
  });

  // Top sản phẩm
  $("#tbl-products").innerHTML = `
    <thead><tr><th>#</th><th>Mã</th><th>Sản phẩm</th><th class="num">Doanh thu</th><th class="num">Số lượng</th><th class="num">Số khách mua</th></tr></thead>
    <tbody>${an.products.map((p, i) => `
      <tr><td>${i + 1}</td><td>${p.StockCode}</td><td>${p.description ?? ""}</td>
      <td class="num">${money(p.revenue)}</td><td class="num">${nf.format(p.quantity)}</td><td class="num">${nf.format(p.customers)}</td></tr>`).join("")}
    </tbody>`;

  // Funnel làm sạch
  const cl = an.cleaning;
  const max = cl.length ? cl[0]["Số dòng còn lại"] : 1;
  $("#funnel").innerHTML = cl.map((r) => `
    <div class="funnel-row">
      <div>${r["Bước"]}</div>
      <div><div class="funnel-bar" style="width:${(r["Số dòng còn lại"] / max) * 100}%"></div></div>
      <div class="funnel-num">${nf.format(r["Số dòng còn lại"])}
        ${r["Số dòng bị loại / tách"] ? `<small>−${nf.format(r["Số dòng bị loại / tách"])}</small>` : ""}</div>
    </div>`).join("");
}

/* ------------------------------------------------------------------ RISK MONITOR */
async function loadRisk() {
  const ov = await api("/api/overview");
  const pills = [
    { k: "all", n: ov.customers, l: "Tất cả khách hàng", c: "#7c8cff" },
    { k: "high", n: ov.high_risk, l: "Rủi ro cao (≥ 70%)", c: RISK_CLR.high },
    { k: "medium", n: ov.medium_risk, l: "Trung bình (40–70%)", c: RISK_CLR.medium },
    { k: "low", n: ov.low_risk, l: "Thấp (< 40%)", c: RISK_CLR.low },
  ];
  $("#risk-pills").innerHTML = pills.map((p) => `
    <div class="pill${state.risk.risk === p.k ? " active" : ""}" id="pill-${p.k}" data-risk="${p.k}">
      <div class="pill-n" style="color:${p.c}">${nf.format(p.n)}</div><div class="pill-l">${p.l}</div>
    </div>`).join("");
  document.querySelectorAll(".pill").forEach((el) => el.addEventListener("click", () => {
    state.risk.risk = el.dataset.risk; state.risk.page = 1; loadRisk();
  }));
  await loadCustomers();
}

async function loadCustomers() {
  const r = state.risk;
  const q = new URLSearchParams({ page: r.page, size: r.size, risk: r.risk, search: r.search, sort: r.sort, order: r.order });
  const data = await api(`/api/customers?${q}`);
  $("#tbl-customers").innerHTML = `
    <thead><tr><th>Customer ID</th><th>Quốc gia</th><th class="num">Recency</th><th class="num">Frequency</th>
      <th class="num">Monetary</th><th>Xác suất churn</th><th>Mức rủi ro</th><th>Nhãn thật</th></tr></thead>
    <tbody>${data.items.map((c) => `
      <tr data-id="${c.CustomerID}">
        <td><b>${c.CustomerID}</b></td><td>${c.Country}</td>
        <td class="num">${nf.format(c.Recency)} ngày</td><td class="num">${nf.format(c.Frequency)}</td>
        <td class="num">${money(c.Monetary)}</td>
        <td><span class="bar"><i style="width:${c.churn_proba * 100}%;background:${RISK_CLR[c.risk]}"></i></span>${pct(c.churn_proba)}</td>
        <td><span class="badge ${c.risk}">${RISK_TXT[c.risk]}</span></td>
        <td class="${c.churn ? "label-yes" : "label-no"}">${c.churn ? "Đã churn" : "Còn mua"}</td>
      </tr>`).join("") || `<tr><td colspan="8" class="muted">Không có khách hàng phù hợp.</td></tr>`}
    </tbody>`;
  const pages = Math.max(1, Math.ceil(data.total / r.size));
  $("#pg-info").textContent = `Trang ${r.page}/${pages} · ${nf.format(data.total)} khách`;
  $("#pg-prev").disabled = r.page <= 1;
  $("#pg-next").disabled = r.page >= pages;
  document.querySelectorAll("#tbl-customers tbody tr[data-id]").forEach((tr) =>
    tr.addEventListener("click", () => openCustomer(tr.dataset.id)));
}

async function openCustomer(id) {
  const d = await api(`/api/customers/${id}`);
  const c = d.customer;
  $("#drawer-body").innerHTML = `
    <h2>Khách hàng ${c.CustomerID}</h2>
    <p class="muted">${c.Country} · <span class="badge ${c.risk}">${RISK_TXT[c.risk]} — ${pct(c.churn_proba)}</span>
      · Nhãn thật: <b class="${c.churn ? "label-yes" : "label-no"}">${c.churn ? "Đã churn" : "Còn mua"}</b></p>
    <div class="stats">
      <div class="stat"><div class="stat-l">Recency</div><div class="stat-v">${nf.format(c.Recency)} ngày</div></div>
      <div class="stat"><div class="stat-l">Số hóa đơn</div><div class="stat-v">${nf.format(c.Frequency)}</div></div>
      <div class="stat"><div class="stat-l">Tổng chi tiêu</div><div class="stat-v">${money(c.Monetary)}</div></div>
      <div class="stat"><div class="stat-l">Đơn trung bình</div><div class="stat-v">${money(c.AOV)}</div></div>
      <div class="stat"><div class="stat-l">Số mã SP</div><div class="stat-v">${nf.format(c.ProductDiversity)}</div></div>
      <div class="stat"><div class="stat-l">Tỷ lệ hủy</div><div class="stat-v">${pct(c.CancelRate)}</div></div>
    </div>
    <h3 class="sub-h">Chi tiêu theo tháng (trước ngày chốt)</h3>
    <div class="chart-box"><canvas id="chart-cust"></canvas></div>
    <h3 class="sub-h">Vì sao mô hình đánh giá như vậy?</h3>
    <div class="explain" id="drawer-explain"></div>`;
  renderExplain("#drawer-explain", d.explanation);
  drawChart("chart-cust", {
    type: "bar",
    data: { labels: d.history.map((r) => r.YearMonth),
      datasets: [{ label: "Chi tiêu (£)", data: d.history.map((r) => r.revenue), backgroundColor: "rgba(124,140,255,.6)", borderRadius: 4 }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
  $("#drawer").classList.add("open");
  $("#drawer-mask").hidden = false;
}

function closeDrawer() {
  $("#drawer").classList.remove("open");
  $("#drawer-mask").hidden = true;
}

/* ------------------------------------------------------------------ SANDBOX */
const FIELDS = [
  { k: "recency", l: "Số ngày từ lần mua cuối", min: 0, max: 650, step: 1, v: 45, h: "Recency — tính đến ngày chốt" },
  { k: "frequency", l: "Số hóa đơn đã mua", min: 1, max: 100, step: 1, v: 6, h: "Frequency — hóa đơn hợp lệ" },
  { k: "monetary", l: "Tổng chi tiêu (£)", min: 0, max: 20000, step: 10, v: 2000, h: "Monetary" },
  { k: "product_diversity", l: "Số mã sản phẩm khác nhau", min: 1, max: 500, step: 1, v: 60, h: "Độ đa dạng sản phẩm" },
  { k: "cancelled_invoices", l: "Số hóa đơn hủy", min: 0, max: 30, step: 1, v: 1, h: "Hóa đơn có mã bắt đầu bằng 'C'" },
  { k: "monthly_spend_std", l: "Độ lệch chi tiêu theo tháng (£)", min: 0, max: 5000, step: 10, v: 300, h: "Độ ổn định chi tiêu" },
];
const PRESETS = {
  loyal: { recency: 7, frequency: 40, monetary: 15000, product_diversity: 300, cancelled_invoices: 2, monthly_spend_std: 800 },
  risky: { recency: 150, frequency: 3, monetary: 600, product_diversity: 30, cancelled_invoices: 1, monthly_spend_std: 150 },
  once: { recency: 250, frequency: 1, monetary: 200, product_diversity: 12, cancelled_invoices: 0, monthly_spend_std: 0 },
};

function buildForm() {
  $("#sandbox-form").innerHTML = FIELDS.map((f) => `
    <div class="field">
      <div class="field-top"><label for="in-${f.k}">${f.l}</label>
        <input type="number" id="num-${f.k}" min="${f.min}" step="${f.step}" value="${f.v}" /></div>
      <input type="range" id="in-${f.k}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.v}" />
      <div class="field-help">${f.h}</div>
    </div>`).join("");
  FIELDS.forEach((f) => {
    const r = $(`#in-${f.k}`), n = $(`#num-${f.k}`);
    r.addEventListener("input", () => { n.value = r.value; schedulePredict(); });
    n.addEventListener("input", () => { r.value = n.value; schedulePredict(); });
  });
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    const p = PRESETS[b.dataset.preset];
    FIELDS.forEach((f) => { $(`#in-${f.k}`).value = p[f.k]; $(`#num-${f.k}`).value = p[f.k]; });
    runPredict();
  }));
}

let predictTimer;
function schedulePredict() { clearTimeout(predictTimer); predictTimer = setTimeout(runPredict, 150); }

async function runPredict() {
  const body = Object.fromEntries(FIELDS.map((f) => [f.k, Number($(`#num-${f.k}`).value) || 0]));
  const r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const L = 251.3;
  const fg = $("#gauge-fg");
  fg.style.strokeDasharray = L;
  fg.style.strokeDashoffset = L * (1 - r.churn_proba);
  $("#gauge-value").textContent = pct(r.churn_proba);
  $("#gauge-label").innerHTML = `<span class="badge ${r.risk}">${RISK_TXT[r.risk]}</span>`;
  renderExplain("#sandbox-explain", r.explanation);
}

function renderExplain(sel, rows) {
  const el = $(sel);
  if (!rows) { el.innerHTML = `<p class="muted">Mô hình hiện tại không hỗ trợ giải thích tuyến tính — sẽ dùng SHAP (Giai đoạn 7).</p>`; return; }
  const max = Math.max(...rows.map((r) => Math.abs(r.contribution)), 0.01);
  el.innerHTML = rows.map((r) => {
    const w = (Math.abs(r.contribution) / max) * 50;
    const pos = r.contribution > 0;
    return `<div class="ex-row"><div>${r.label}</div>
      <div class="ex-track"><div class="ex-fill" style="${pos ? `left:50%` : `left:${50 - w}%`};width:${w}%;background:${pos ? "#f43f5e" : "#34d399"}"></div></div>
      <div class="ex-val" style="color:${pos ? "#fb7185" : "#6ee7b7"}">${pos ? "+" : ""}${fmt(r.contribution, 2)}</div></div>`;
  }).join("");
}

/* ------------------------------------------------------------------ LIVE STATUS */
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 3500);
}

async function poll() {
  try {
    const s = await api("/api/status");
    $("#live-dot").className = "live-dot on";
    $("#live-text").textContent = "Live — tự cập nhật";
    $("#live-version").textContent = `v${s.version}`;
    $("#live-loaded").textContent = s.loaded_at;
    $("#live-model").textContent = s.model.source === "provisional" ? "Tạm thời (LR)" : s.model.name;
    const banner = $("#model-banner");
    banner.hidden = s.model.source !== "provisional";
    banner.textContent = `⚠ ${s.model.note} Khi có models/churn_model.joblib, dashboard sẽ tự chuyển sang mô hình đó.`;

    if (state.version !== null && s.version !== state.version) {
      toast(`Dữ liệu đã thay đổi → nạp lại (v${s.version}, ${s.load_seconds}s)`);
      if (state.page === "analytics") loadAnalytics(true); else loadPage();
    }
    state.version = s.version;
  } catch {
    $("#live-dot").className = "live-dot off";
    $("#live-text").textContent = "Mất kết nối server";
  }
}

/* ------------------------------------------------------------------ init */
function init() {
  buildForm();
  $("#risk-search").addEventListener("input", (e) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => { state.risk.search = e.target.value; state.risk.page = 1; loadCustomers(); }, 250);
  });
  $("#risk-sort").addEventListener("change", (e) => { state.risk.sort = e.target.value; state.risk.page = 1; loadCustomers(); });
  $("#risk-order").addEventListener("click", (e) => {
    state.risk.order = state.risk.order === "desc" ? "asc" : "desc";
    e.target.textContent = state.risk.order === "desc" ? "↓ Giảm dần" : "↑ Tăng dần";
    loadCustomers();
  });
  $("#pg-prev").addEventListener("click", () => { state.risk.page--; loadCustomers(); });
  $("#pg-next").addEventListener("click", () => { state.risk.page++; loadCustomers(); });
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#drawer-mask").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => e.key === "Escape" && closeDrawer());

  window.addEventListener("hashchange", route);
  poll().then(route);
  setInterval(poll, POLL_MS);
}

init();
