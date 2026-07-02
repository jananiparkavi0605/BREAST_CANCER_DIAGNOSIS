const frm         = document.getElementById("frm");
const btn         = document.getElementById("btn");
const statusEl    = document.getElementById("status");
const errEl       = document.getElementById("err");
const resultEl    = document.getElementById("result");
const overlayImg  = document.getElementById("overlay");
const fileInput   = document.getElementById("image");
const previewImg  = document.getElementById("preview");
const fileNameEl  = document.getElementById("file-name");
const placeholder = document.getElementById("placeholder");
const dlBtn       = document.getElementById("dl-btn");
const gaugeWrap   = document.getElementById("gauge-wrap");
const gaugeLabel  = document.getElementById("gauge-label");
const skeleton    = document.getElementById("skeleton");

let lastResult = null;
let gaugeChart = null;

fileInput.addEventListener("change", () => {
  errEl.textContent = "";
  const f = fileInput.files?.[0];
  if (!f) { previewImg.style.display = "none"; return; }
  fileNameEl.textContent = f.name;
  previewImg.src = URL.createObjectURL(f);
  previewImg.style.display = "block";
});

frm.addEventListener("submit", async (e) => {
  e.preventDefault();
  errEl.textContent = "";
  overlayImg.style.display = "none";
  placeholder.style.display = "flex";
  resultEl.innerHTML = "Analyzing...";
  resultEl.style.display = "none";
  skeleton.style.display = "block";
  dlBtn.style.display = "none";
  lastResult = null;

  btn.disabled = true;
  statusEl.textContent = "Running model, please wait...";

  try {
    const res  = await fetch("/predict", { method: "POST", body: new FormData(frm) });
    const data = await res.json();

    if (!res.ok) {
      errEl.textContent = data.error || "Request failed.";
      skeleton.style.display = "none";
      resultEl.style.display = "block";
      resultEl.innerHTML = "No result.";
      return;
    }

    const badgeClass = data.prediction === "Malignant" ? "malignant" : "benign";
    const prob = (data.malignant_probability * 100).toFixed(2);
    const acc  = (data.model_accuracy * 100).toFixed(1);
    const time = new Date().toLocaleString();

    skeleton.style.display = "none";
    resultEl.style.display = "block";
    resultEl.innerHTML = `
      <span class="badge ${badgeClass}">${data.prediction}</span>
      <div><strong>Patient:</strong> ${data.patient.name}</div>
      <div><strong>Age:</strong> ${data.patient.age}</div>
      <div><strong>Modality:</strong> ${data.patient.modality}</div>
      <div><strong>Malignant Probability:</strong> ${prob}%</div>
      <div><strong>Model Accuracy:</strong> ${acc}%</div>
      <div style="font-size:0.8rem;color:#a0aec0;margin-top:6px">${time}</div>
    `;

    placeholder.style.display = "none";
    overlayImg.src = "data:image/png;base64," + data.gradcam_overlay_b64;
    overlayImg.style.display = "block";
    dlBtn.style.display = "block";

    // SHAP
    const shapImg = document.getElementById("shap-img");
    const shapPh  = document.getElementById("shap-placeholder");
    if (data.shap_b64) {
      shapPh.style.display = "none";
      shapImg.src = "data:image/png;base64," + data.shap_b64;
      shapImg.style.display = "block";
    } else {
      shapPh.textContent = "SHAP not available for this image.";
    }

    // draw confidence gauge
    const confidence = data.prediction === "Malignant" ? parseFloat(prob) : parseFloat((100 - data.malignant_probability * 100).toFixed(2));
    const gaugeColor = data.prediction === "Malignant" ? "#c0392b" : "#276749";
    gaugeWrap.style.display = "block";
    gaugeLabel.textContent  = `${data.prediction} confidence: ${confidence.toFixed(1)}%`;
    if (gaugeChart) gaugeChart.destroy();
    gaugeChart = new Chart(document.getElementById("gaugeChart"), {
      type: "doughnut",
      data: {
        datasets: [{
          data: [confidence, 100 - confidence],
          backgroundColor: [gaugeColor, "#e2e8f0"],
          borderWidth: 0,
          circumference: 180,
          rotation: 270
        }]
      },
      options: {
        cutout: "75%",
        plugins: {
          legend: { display: false },
          tooltip: { enabled: false }
        }
      }
    });

    lastResult = { data, prob, acc, time };

  } catch (err) {
    errEl.textContent = "Error: " + String(err);
    skeleton.style.display = "none";
    resultEl.style.display = "block";
    resultEl.innerHTML = "No result.";
  } finally {
    btn.disabled = false;
    statusEl.textContent = "";
  }
});

function buildReport({ name, age, modality, prediction, prob, acc, time, gradcam }) {
  const isMalignant  = prediction === "Malignant";
  const badgeColor   = isMalignant ? "#c0392b" : "#276749";
  const bgColor      = isMalignant ? "#fde8e8" : "#e6ffed";
  const confidence   = isMalignant ? prob : (100 - prob).toFixed(2);
  const confLabel    = isMalignant ? "Malignant confidence" : "Benign confidence";
  const barColor     = isMalignant ? "#c0392b" : "#276749";
  const interpretation = isMalignant
    ? `The model predicts <strong>Malignant</strong> tissue with a malignant probability of <strong>${prob}%</strong>. This suggests the presence of cancerous cells. Immediate clinical review is strongly recommended.`
    : `The model predicts <strong>Benign</strong> tissue with a benign confidence of <strong>${confidence}%</strong>. No strong indicators of malignancy were detected. Routine follow-up is advised.`;

  return `<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>Report – ${name}</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0;}
  body{font-family:'Segoe UI',sans-serif;background:#f0f4f8;color:#1a202c;}
  .page{max-width:820px;margin:40px auto;background:white;border-radius:16px;overflow:hidden;box-shadow:0 4px 24px rgba(0,0,0,0.1);}
  .header{background:linear-gradient(135deg,#c0392b,#8e1a1a);color:white;padding:32px 40px;text-align:center;}
  .header h1{font-size:1.7rem;margin-bottom:6px;}
  .header p{opacity:0.85;font-size:0.9rem;}
  .body{padding:32px 40px;}
  .section{margin-bottom:28px;}
  .section-title{font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:#a0aec0;margin-bottom:12px;border-bottom:1px solid #e2e8f0;padding-bottom:6px;}
  .badge{display:inline-block;padding:6px 22px;border-radius:20px;font-weight:700;font-size:1.1rem;background:${bgColor};color:${badgeColor};margin-bottom:16px;}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
  .field{background:#f7fafc;border-radius:10px;padding:12px 16px;}
  .field .label{font-size:0.75rem;color:#718096;font-weight:600;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:4px;}
  .field .value{font-size:1rem;font-weight:700;color:#2d3748;}
  .bar-wrap{background:#e2e8f0;border-radius:20px;height:14px;overflow:hidden;margin-top:8px;}
  .bar-fill{height:100%;border-radius:20px;background:${barColor};transition:width 0.4s;}
  .bar-label{display:flex;justify-content:space-between;font-size:0.8rem;color:#4a5568;margin-top:4px;}
  .interp{background:#f7fafc;border-radius:10px;padding:16px 20px;font-size:0.93rem;line-height:1.7;color:#4a5568;}
  .how{font-size:0.88rem;line-height:1.8;color:#4a5568;}
  .how li{margin-bottom:6px;}
  img{width:100%;border-radius:10px;margin-top:8px;}
  .footer{background:#f7fafc;padding:16px 40px;text-align:center;font-size:0.78rem;color:#a0aec0;border-top:1px solid #e2e8f0;}
</style></head>
<body>
<div class="page">
  <div class="header">
    <h1>🩺 Breast Cancer Detection Report</h1>
    <p>Generated on ${time}</p>
  </div>
  <div class="body">

    <div class="section">
      <div class="section-title">Patient Details</div>
      <div class="grid2">
        <div class="field"><div class="label">Patient Name</div><div class="value">${name}</div></div>
        <div class="field"><div class="label">Age</div><div class="value">${age} years</div></div>
        <div class="field"><div class="label">Imaging Modality</div><div class="value">${modality}</div></div>
        <div class="field"><div class="label">Report Date</div><div class="value">${time}</div></div>
      </div>
    </div>

    <div class="section">
      <div class="section-title">Diagnosis</div>
      <div class="badge">${prediction}</div>
      <div class="field" style="margin-top:8px">
        <div class="label">${confLabel}</div>
        <div class="value">${confidence}%</div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${confidence}%"></div></div>
        <div class="bar-label"><span>0%</span><span>50%</span><span>100%</span></div>
      </div>
      <div class="grid2" style="margin-top:12px">
        <div class="field"><div class="label">Malignant Probability</div><div class="value">${prob}%</div></div>
        <div class="field"><div class="label">Model Accuracy</div><div class="value">${acc}%</div></div>
      </div>
    </div>

    <div class="section">
      <div class="section-title">Interpretation</div>
      <div class="interp">${interpretation}</div>
    </div>

    <div class="section">
      <div class="section-title">Grad-CAM Heatmap Overlay</div>
      <img src="data:image/png;base64,${gradcam}" alt="Grad-CAM Overlay"/>
    </div>

  </div>
  <div class="footer">⚠️ This report is generated by an AI model and must be reviewed by a qualified medical professional before any clinical decision is made.</div>
</div>
</body></html>`;
}

function downloadReport() {
  if (!lastResult) return;
  const { data, prob, acc, time } = lastResult;
  const html = buildReport({
    name: data.patient.name, age: data.patient.age,
    modality: data.patient.modality, prediction: data.prediction,
    prob, acc, time, gradcam: data.gradcam_overlay_b64
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  a.download = `report_${data.patient.name.replace(/\s+/g, "_")}_${Date.now()}.html`;
  a.click();
}

// ── Dark mode ────────────────────────────────────────────────────────────────
function toggleDark() {
  const html = document.getElementById("html-root");
  const isDark = html.classList.toggle("dark");
  localStorage.setItem("darkMode", isDark ? "1" : "0");
  document.getElementById("darkToggle").textContent = isDark ? "☀️" : "🌙";
}

// apply on load
(function() {
  if (localStorage.getItem("darkMode") === "1") {
    document.getElementById("html-root")?.classList.add("dark");
    const btn = document.getElementById("darkToggle");
    if (btn) btn.textContent = "☀️";
  }
})();

// ── Confirm logout ────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("a.nav-logout").forEach(link => {
    link.addEventListener("click", e => {
      if (!confirm("Are you sure you want to logout?")) e.preventDefault();
    });
  });
});
