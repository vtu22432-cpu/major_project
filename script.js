/**
 * ThyroAI — Frontend Application Logic
 * API integration, UI state, charts, form handling
 */

const API = "http://127.0.0.1:8000";

// ─── Model Data ──────────────────────────────────────────────────────────────
const MODEL_DATA = {
  "Gradient Boosting":   { accuracy: 0.8888, f1: 0.8861, type: "Boosting" },
  "Random Forest":       { accuracy: 0.8845, f1: 0.8825, type: "Ensemble" },
  "XGBoost":             { accuracy: 0.8763, f1: 0.8797, type: "Boosting" },
  "LightGBM":            { accuracy: 0.8839, f1: 0.8836, type: "Boosting" },
  "CatBoost":            { accuracy: 0.8501, f1: 0.8640, type: "Boosting" },
  "Extra Trees":         { accuracy: 0.8425, f1: 0.8454, type: "Ensemble" },
  "Logistic Regression": { accuracy: 0.4937, f1: 0.5833, type: "Linear"   },
  "Deep Neural Network": { accuracy: 0.1471, f1: 0.1382, type: "Deep Learning" },
  "1D CNN":              { accuracy: 0.8322, f1: 0.8333, type: "Deep Learning" },
  "Ensemble":            { accuracy: 0.8801, f1: 0.8827, type: "Ensemble" },
};

const FEATURE_IMPORTANCE = {
  "T3": 0.124, "FTI": 0.118, "TT4": 0.112, "T4U": 0.108,
  "TSH": 0.097, "TT4_T3_ratio": 0.088, "TSH_T3_ratio": 0.082,
  "FTI_TSH_product": 0.071, "referral_source": 0.055, "age_squared": 0.044,
};

let selectedModel = "Gradient Boosting";
let currentStep = 1;
let selectedCSVFile = null;
let charts = {};

// ─── Navigation ──────────────────────────────────────────────────────────────
function showSection(id) {
  const allSections = ["predict", "batch", "dashboard", "contact"];
  const hero = document.getElementById("hero");

  // Hide hero when going to sub-section
  if (id !== "hero") {
    hero.style.display = "none";
  } else {
    hero.style.display = "";
  }

  allSections.forEach(s => {
    const el = document.getElementById(s);
    if (el) el.style.display = s === id ? "block" : "none";
  });

  // Init dashboard charts on first open
  if (id === "dashboard") {
    setTimeout(() => initDashboard(), 50);
  }

  // Scroll to top
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function toggleMenu() {
  const links = document.querySelector(".nav-links");
  links.classList.toggle("open");
}

// Scroll effect on navbar
window.addEventListener("scroll", () => {
  const nb = document.getElementById("navbar");
  nb.classList.toggle("scrolled", window.scrollY > 20);
});

// ─── Step Navigation ─────────────────────────────────────────────────────────
function goStep(n) {
  const prev = currentStep;
  document.getElementById(`form-step-${prev}`).classList.add("hidden");
  document.getElementById(`form-step-${n}`).classList.remove("hidden");

  // Update step dots
  for (let i = 1; i <= 4; i++) {
    const dot = document.getElementById(`step-dot-${i}`);
    dot.classList.remove("active", "done");
    if (i === n) dot.classList.add("active");
    else if (i < n) dot.classList.add("done");
  }

  // Populate model grid on step 4
  if (n === 4) buildModelGrid();
  currentStep = n;
}

// ─── Model Grid ──────────────────────────────────────────────────────────────
function buildModelGrid() {
  const grid = document.getElementById("model-grid");
  grid.innerHTML = "";

  Object.entries(MODEL_DATA).forEach(([name, info]) => {
    const div = document.createElement("div");
    div.className = `model-btn ${name === selectedModel ? "selected" : ""}`;
    div.innerHTML = `
      <div class="m-name">${name}</div>
      <div class="m-acc">Accuracy: ${(info.accuracy * 100).toFixed(1)}%</div>
      <span class="m-badge">${info.type}</span>
    `;
    div.onclick = () => {
      document.querySelectorAll(".model-btn").forEach(b => b.classList.remove("selected"));
      div.classList.add("selected");
      selectedModel = name;
    };
    grid.appendChild(div);
  });
}

// ─── Prediction Form ─────────────────────────────────────────────────────────
function collectFormData() {
  const getBool = (id) => {
    const el = document.getElementById(id);
    return el ? el.checked : false;
  };
  const getVal = (id) => {
    const el = document.getElementById(id);
    if (!el || el.value === "") return null;
    return el.type === "number" ? parseFloat(el.value) : el.value;
  };

  return {
    age: getVal("age"),
    sex: getVal("sex"),
    on_thyroxine: getBool("on_thyroxine"),
    query_on_thyroxine: getBool("query_on_thyroxine"),
    on_antithyroid_meds: getBool("on_antithyroid_meds"),
    sick: getBool("sick"),
    pregnant: getBool("pregnant"),
    thyroid_surgery: getBool("thyroid_surgery"),
    I131_treatment: getBool("I131_treatment"),
    query_hypothyroid: getBool("query_hypothyroid"),
    query_hyperthyroid: getBool("query_hyperthyroid"),
    lithium: getBool("lithium"),
    goitre: getBool("goitre"),
    tumor: getBool("tumor"),
    hypopituitary: getBool("hypopituitary"),
    psych: getBool("psych"),
    TSH_measured: getBool("TSH_measured"),
    TSH: getVal("TSH"),
    T3_measured: getBool("T3_measured"),
    T3: getVal("T3"),
    TT4_measured: getBool("TT4_measured"),
    TT4: getVal("TT4"),
    T4U_measured: getBool("T4U_measured"),
    T4U: getVal("T4U"),
    FTI_measured: getBool("FTI_measured"),
    FTI: getVal("FTI"),
    TBG_measured: getBool("TBG_measured"),
    TBG: getVal("TBG"),
    referral_source: getVal("referral_source"),
    model_name: selectedModel,
  };
}

async function submitPrediction() {
  const btn = document.getElementById("diagnose-text");
  const spinner = document.getElementById("diagnose-spinner");
  btn.textContent = "Analysing…";
  spinner.classList.remove("hidden");

  const payload = collectFormData();

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Server error");
    }

    const data = await res.json();
    showResult(data);
  } catch (e) {
    showToast(`❌ ${e.message || "Could not connect to backend. Is it running?"}`, true);
  } finally {
    btn.textContent = "Run Diagnosis";
    spinner.classList.add("hidden");
  }
}

function showResult(data) {
  const card = document.getElementById("result-card");
  card.classList.remove("hidden");

  document.getElementById("result-class").textContent = data.prediction || "—";

  const risk = data.risk_level || "Medium";
  const riskEl = document.getElementById("result-risk");
  riskEl.textContent = risk + " Risk";
  riskEl.className = `result-pill risk-${risk.toLowerCase()}`;

  document.getElementById("result-rec").textContent = data.recommendation || "";

  const conf = data.confidence ? ` · Confidence: ${data.confidence}%` : "";
  document.getElementById("result-meta").textContent = `Model: ${data.model_used}${conf}`;

  // Icon
  const icons = { Low: "✅", Medium: "⚠️", High: "🔴" };
  document.getElementById("result-icon").textContent = icons[risk] || "⚕";

  // All model predictions
  const allDiv = document.getElementById("result-all-models");
  if (data.all_model_predictions && Object.keys(data.all_model_predictions).length > 0) {
    allDiv.innerHTML = `
      <h4>All Model Predictions</h4>
      <div class="all-models-grid">
        ${Object.entries(data.all_model_predictions).map(([m, v]) =>
          `<div class="all-model-chip"><span class="chip-name">${m}</span><span class="chip-val">${v}</span></div>`
        ).join("")}
      </div>`;
  }

  card.scrollIntoView({ behavior: "smooth", block: "start" });
}

function resetForm() {
  document.getElementById("result-card").classList.add("hidden");
  goStep(1);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ─── Batch Prediction ────────────────────────────────────────────────────────
function dragOver(e) {
  e.preventDefault();
  document.getElementById("upload-zone").classList.add("drag-over");
}
function dragLeave() {
  document.getElementById("upload-zone").classList.remove("drag-over");
}
function dropFile(e) {
  e.preventDefault();
  dragLeave();
  const file = e.dataTransfer.files[0];
  if (file && file.name.endsWith(".csv")) {
    selectedCSVFile = file;
    document.getElementById("upload-filename").textContent = `📎 ${file.name}`;
    document.getElementById("upload-filename").classList.remove("hidden");
  } else {
    showToast("❌ Please drop a .csv file.", true);
  }
}
function fileSelected(e) {
  const file = e.target.files[0];
  if (file) {
    selectedCSVFile = file;
    document.getElementById("upload-filename").textContent = `📎 ${file.name}`;
    document.getElementById("upload-filename").classList.remove("hidden");
  }
}

async function runBatchPredict() {
  if (!selectedCSVFile) {
    showToast("⚠️ Please select a CSV file first.", true);
    return;
  }

  const btn = document.getElementById("batch-text");
  const spinner = document.getElementById("batch-spinner");
  btn.textContent = "Processing…";
  spinner.classList.remove("hidden");

  const modelName = document.getElementById("batch-model").value;
  const formData = new FormData();
  formData.append("file", selectedCSVFile);

  try {
    const res = await fetch(`${API}/batch-predict?model_name=${encodeURIComponent(modelName)}`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Server error");
    }

    const data = await res.json();
    renderBatchResults(data);
  } catch (e) {
    showToast(`❌ ${e.message || "Could not connect to backend."}`, true);
  } finally {
    btn.textContent = "Run Batch Prediction";
    spinner.classList.add("hidden");
  }
}

function renderBatchResults(data) {
  const container = document.getElementById("batch-results");
  container.classList.remove("hidden");

  const rows = data.results || [];
  if (rows.length === 0) {
    container.innerHTML = "<p style='padding:1rem;color:var(--text-muted)'>No results.</p>";
    return;
  }

  const riskClass = r => ({ Low: "risk-low", Medium: "risk-medium", High: "risk-high" }[r] || "");

  container.innerHTML = `
    <table class="batch-table">
      <thead>
        <tr>
          <th>#</th>
          <th>Prediction</th>
          <th>Risk Level</th>
          <th>Recommendation</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => `
          <tr>
            <td>${r.row}</td>
            <td><strong>${r.prediction}</strong></td>
            <td><span class="result-pill ${riskClass(r.risk_level)}" style="font-size:.72rem;padding:.2rem .7rem">${r.risk_level}</span></td>
            <td style="color:var(--text-muted);font-size:.83rem">${r.recommendation}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;

  showToast(`✅ ${rows.length} patient(s) classified successfully.`);
  container.scrollIntoView({ behavior: "smooth" });
}

// ─── Dashboard ───────────────────────────────────────────────────────────────
async function initDashboard() {
  // Populate metric cards
  buildMetricCards();

  // Fetch model results from API (fallback to local data)
  let modelResults = MODEL_DATA;
  try {
    const res = await fetch(`${API}/model-results`);
    if (res.ok) {
      const raw = await res.json();
      // Merge API data
      Object.keys(raw).forEach(k => {
        if (modelResults[k]) {
          modelResults[k].accuracy = raw[k].accuracy;
          modelResults[k].f1 = raw[k].f1_score;
        }
      });
    }
  } catch (_) { /* use local */ }

  buildBarChart(modelResults);
  buildRadarChart(modelResults);
  buildFeatureChart();
}

function buildMetricCards() {
  const container = document.getElementById("metric-row");
  if (container.innerHTML.trim()) return; // Already built

  const best = "Gradient Boosting";
  const entries = Object.entries(MODEL_DATA);

  container.innerHTML = entries.map(([name, info]) => `
    <div class="metric-card ${name === best ? 'best' : ''}">
      <div class="m-card-name">${name}</div>
      <div class="m-card-val">${(info.accuracy * 100).toFixed(1)}%</div>
      <div class="m-card-sub">F1: ${(info.f1 * 100).toFixed(1)}%</div>
      ${name === best ? '<span class="m-card-badge">Top Model</span>' : ''}
    </div>
  `).join("");
}

function buildBarChart(modelResults) {
  const ctx = document.getElementById("barChart");
  if (!ctx) return;
  if (charts.bar) { charts.bar.destroy(); }

  const labels = Object.keys(modelResults);
  const accuracies = labels.map(l => (modelResults[l].accuracy * 100).toFixed(1));
  const f1s = labels.map(l => (modelResults[l].f1 * 100).toFixed(1));

  charts.bar = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Accuracy (%)", data: accuracies, backgroundColor: "rgba(99,210,190,0.75)", borderRadius: 6 },
        { label: "F1-Score (%)", data: f1s, backgroundColor: "rgba(74,158,255,0.6)", borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#8b949e", font: { size: 12 } } },
      },
      scales: {
        x: { ticks: { color: "#8b949e", font: { size: 11 } }, grid: { color: "rgba(255,255,255,0.04)" } },
        y: { min: 0, max: 100, ticks: { color: "#8b949e" }, grid: { color: "rgba(255,255,255,0.04)" } },
      },
    },
  });
}

function buildRadarChart(modelResults) {
  const ctx = document.getElementById("radarChart");
  if (!ctx) return;
  if (charts.radar) { charts.radar.destroy(); }

  // Top 6 models for radar
  const top = Object.entries(modelResults)
    .filter(([, v]) => v.accuracy > 0.75)
    .slice(0, 6);

  charts.radar = new Chart(ctx, {
    type: "radar",
    data: {
      labels: top.map(([n]) => n.replace(" ", "\n")),
      datasets: [{
        label: "Accuracy",
        data: top.map(([, v]) => (v.accuracy * 100).toFixed(1)),
        backgroundColor: "rgba(99,210,190,0.15)",
        borderColor: "#63d2be",
        pointBackgroundColor: "#63d2be",
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: "#8b949e" } } },
      scales: {
        r: {
          min: 70, max: 95,
          ticks: { color: "#8b949e", stepSize: 5 },
          grid: { color: "rgba(255,255,255,0.06)" },
          pointLabels: { color: "#8b949e", font: { size: 11 } },
        },
      },
    },
  });
}

function buildFeatureChart() {
  const ctx = document.getElementById("featureChart");
  if (!ctx) return;
  if (charts.feature) { charts.feature.destroy(); }

  const sorted = Object.entries(FEATURE_IMPORTANCE).sort((a, b) => b[1] - a[1]);

  charts.feature = new Chart(ctx, {
    type: "bar",
    data: {
      labels: sorted.map(([k]) => k),
      datasets: [{
        label: "Importance",
        data: sorted.map(([, v]) => v),
        backgroundColor: sorted.map((_, i) =>
          i === 0 ? "#63d2be" : `rgba(99,210,190,${0.75 - i * 0.06})`
        ),
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#8b949e" }, grid: { color: "rgba(255,255,255,0.04)" } },
        y: { ticks: { color: "#8b949e", font: { size: 11 } }, grid: { display: false } },
      },
    },
  });
}

// ─── Contact Form ─────────────────────────────────────────────────────────────
async function submitContact() {
  const name = document.getElementById("contact-name").value.trim();
  const email = document.getElementById("contact-email").value.trim();
  const message = document.getElementById("contact-msg").value.trim();

  if (!name || !email || !message) {
    showToast("⚠️ Please fill in all fields.", true);
    return;
  }

  const btn = document.getElementById("contact-text");
  const spinner = document.getElementById("contact-spinner");
  btn.textContent = "Sending…";
  spinner.classList.remove("hidden");

  document.getElementById("contact-success").classList.add("hidden");
  document.getElementById("contact-error").classList.add("hidden");

  try {
    const res = await fetch(`${API}/contact`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, email, message }),
    });
    if (!res.ok) throw new Error("Server error");
    document.getElementById("contact-success").classList.remove("hidden");
    document.getElementById("contact-name").value = "";
    document.getElementById("contact-email").value = "";
    document.getElementById("contact-msg").value = "";
  } catch (e) {
    const errEl = document.getElementById("contact-error");
    errEl.textContent = `❌ ${e.message || "Could not connect to backend."}`;
    errEl.classList.remove("hidden");
  } finally {
    btn.textContent = "Send Message";
    spinner.classList.add("hidden");
  }
}

// ─── Toast ────────────────────────────────────────────────────────────────────
function showToast(msg, isError = false) {
  const toast = document.getElementById("toast");
  toast.textContent = msg;
  toast.style.borderColor = isError ? "rgba(248,113,113,0.4)" : "rgba(99,210,190,0.3)";
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 3500);
}

// ─── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  // Show hero by default
  document.getElementById("hero").style.display = "";

  // Load model status from API (non-blocking)
  fetch(`${API}/models`).catch(() => {});
});
