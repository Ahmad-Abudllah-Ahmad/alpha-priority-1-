/* ═══════════════════════════════════════════════════════════
   PetroGuard AI — Application Logic
   ═══════════════════════════════════════════════════════════ */

let chartInstances = {};

// ─── Tab Switching ───
function switchTab(tab) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('tab-' + tab).classList.add('active');
  document.querySelector(`[data-tab="${tab}"]`).classList.add('active');

  if (tab === 'analytics') loadAnalytics();
  if (tab === 'model-perf') loadModelPerf();
}

// ─── Init Dashboard ───
document.addEventListener('DOMContentLoaded', async () => {
  try {
    const [metrics, stats, fi] = await Promise.all([
      fetch('/api/metrics').then(r => r.json()),
      fetch('/api/stats').then(r => r.json()),
      fetch('/api/feature-importance').then(r => r.json())
    ]);

    // KPIs
    const fs = stats.field_sensor;
    document.getElementById('kpi-total-records').textContent = (fs.total_records + stats.iiot_machine.total_records).toLocaleString();
    document.getElementById('kpi-normal').textContent = (fs.normal_count + stats.iiot_machine.normal_count).toLocaleString();
    document.getElementById('kpi-failures').textContent = (fs.failure_count + stats.iiot_machine.failure_count).toLocaleString();
    document.getElementById('kpi-accuracy').textContent = (metrics.field_sensor.accuracy * 100).toFixed(1) + '%';
    document.getElementById('kpi-f1').textContent = metrics.field_sensor.f1_score.toFixed(3);
    document.getElementById('kpi-auc').textContent = metrics.field_sensor.roc_auc.toFixed(3);

    // Feature importance charts
    renderFeatureChart('chartFeatField', fi.field_sensor, '#3b82f6');
    renderFeatureChart('chartFeatIIoT', fi.iiot_machine, '#06b6d4');

    // Load batch predictions
    loadBatchPredictions('field');
  } catch (e) { console.error('Init error:', e); }
});

// ─── Feature Importance Chart ───
function renderFeatureChart(canvasId, data, color) {
  if (chartInstances[canvasId]) chartInstances[canvasId].destroy();
  const ctx = document.getElementById(canvasId).getContext('2d');
  const top10 = data.slice(0, 10);
  chartInstances[canvasId] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: top10.map(d => d.feature.replace(/_/g, ' ')),
      datasets: [{
        data: top10.map(d => d.importance),
        backgroundColor: top10.map((_, i) => `${color}${Math.round(255 - i * 18).toString(16).padStart(2,'0')}`),
        borderRadius: 6, barThickness: 18
      }]
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: '#2a3456' }, ticks: { color: '#8892a8', font: { size: 11 } } },
        y: { grid: { display: false }, ticks: { color: '#e8ecf4', font: { size: 11 } } }
      }
    }
  });
}

// ─── Batch Predictions ───
async function loadBatchPredictions(model) {
  try {
    const res = await fetch(`/api/predict/batch?model=${model}`);
    const data = await res.json();
    renderBatchCharts(data);
  } catch (e) { console.error('Batch error:', e); }
}

function renderBatchCharts(data) {
  // Probability distribution
  if (chartInstances['chartBatchProba']) chartInstances['chartBatchProba'].destroy();
  const ctx1 = document.getElementById('chartBatchProba').getContext('2d');
  const probas = data.results.map(r => r.failure_probability);
  chartInstances['chartBatchProba'] = new Chart(ctx1, {
    type: 'line',
    data: {
      labels: data.results.map(r => r.index),
      datasets: [{
        label: 'Failure Probability %',
        data: probas,
        borderColor: '#ef4444',
        backgroundColor: 'rgba(239,68,68,0.1)',
        fill: true, tension: 0.3, pointRadius: 0, borderWidth: 2
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#8892a8' } } },
      scales: {
        x: { grid: { color: '#2a3456' }, ticks: { color: '#8892a8', maxTicksLimit: 10 }, title: { display: true, text: 'Record Index', color: '#5a6478' } },
        y: { grid: { color: '#2a3456' }, ticks: { color: '#8892a8' }, title: { display: true, text: 'Probability %', color: '#5a6478' } }
      }
    }
  });

  // Prediction vs Actual
  if (chartInstances['chartPredVsActual']) chartInstances['chartPredVsActual'].destroy();
  const ctx2 = document.getElementById('chartPredVsActual').getContext('2d');
  const predCount = data.total_failures_predicted;
  const actCount = data.total_failures_actual;
  const normPred = data.total_records - predCount;
  const normAct = data.total_records - actCount;
  chartInstances['chartPredVsActual'] = new Chart(ctx2, {
    type: 'bar',
    data: {
      labels: ['Normal', 'Failure'],
      datasets: [
        { label: 'Actual', data: [normAct, actCount], backgroundColor: '#3b82f6', borderRadius: 6 },
        { label: 'Predicted', data: [normPred, predCount], backgroundColor: '#f59e0b', borderRadius: 6 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#8892a8' } } },
      scales: {
        x: { grid: { display: false }, ticks: { color: '#e8ecf4' } },
        y: { grid: { color: '#2a3456' }, ticks: { color: '#8892a8' } }
      }
    }
  });
}

// ─── Field Sensor Prediction ───
async function predictFieldSensor() {
  const body = {
    measurement_value: +document.getElementById('fs-measurement').value,
    Temp_p: +document.getElementById('fs-temp').value,
    hour: +document.getElementById('fs-hour').value,
    day_of_week: +document.getElementById('fs-dow').value,
    month: +document.getElementById('fs-month').value,
    operating_state: document.getElementById('fs-opstate').value,
    component_id: document.getElementById('fs-component').value,
    sensor_tag: document.getElementById('fs-sensor').value,
    unit: document.getElementById('fs-unit').value,
    operator_action: document.getElementById('fs-opaction').value,
    intervention: document.getElementById('fs-intervention').value,
    location: document.getElementById('fs-location').value,
    field: document.getElementById('fs-field').value,
    pad: document.getElementById('fs-pad').value
  };
  try {
    const res = await fetch('/api/predict/field-sensor', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const data = await res.json();
    renderResult('result-field', data);
  } catch (e) { console.error(e); }
}

// ─── IIoT Machine Prediction ───
async function predictIIoT() {
  const body = {
    temperature: +document.getElementById('ii-temp').value,
    vibration: +document.getElementById('ii-vib').value,
    pressure: +document.getElementById('ii-press').value,
    humidity: +document.getElementById('ii-hum').value,
    rotation_speed: +document.getElementById('ii-rpm').value,
    voltage: +document.getElementById('ii-volt').value,
    current: +document.getElementById('ii-curr').value,
    oil_level: +document.getElementById('ii-oil').value,
    load: +document.getElementById('ii-load').value,
    motor_temperature: +document.getElementById('ii-mtemp').value,
    gearbox_temperature: +document.getElementById('ii-gtemp').value,
    sound_level: +document.getElementById('ii-sound').value,
    fan_speed: +document.getElementById('ii-fan').value,
    reactive_power: +document.getElementById('ii-rp').value,
    active_power: +document.getElementById('ii-ap').value
  };
  try {
    const res = await fetch('/api/predict/iiot-machine', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const data = await res.json();
    renderResult('result-iiot', data);
  } catch (e) { console.error(e); }
}

// ─── Render Prediction Result ───
function renderResult(containerId, data) {
  const c = document.getElementById(containerId);
  const isFailure = data.prediction === 1;
  const riskColors = { LOW: '#10b981', MEDIUM: '#f59e0b', HIGH: '#f97316', CRITICAL: '#ef4444' };
  c.innerHTML = `
    <div class="result-display">
      <div style="text-align:center">
        <div class="result-badge ${isFailure ? 'badge-failure' : 'badge-normal'}">
          ${isFailure ? '⚠️ FAILURE DETECTED' : '✅ NORMAL OPERATION'}
        </div>
      </div>
      <div class="risk-meter">
        <div style="display:flex;justify-content:space-between;margin-bottom:6px">
          <span style="font-size:12px;color:var(--text-muted)">Risk Level</span>
          <span style="font-size:14px;font-weight:700;color:${riskColors[data.risk_level]}">${data.risk_level}</span>
        </div>
        <div class="risk-bar-bg"><div class="risk-bar-fill risk-${data.risk_level}" style="width:${data.failure_probability}%"></div></div>
        <div class="risk-label"><span>0%</span><span>50%</span><span>100%</span></div>
      </div>
      <div class="proba-grid">
        <div class="proba-item">
          <span class="proba-val" style="color:var(--accent-green)">${data.probabilities.normal}%</span>
          <span class="proba-label">Normal Prob.</span>
        </div>
        <div class="proba-item">
          <span class="proba-val" style="color:var(--accent-red)">${data.probabilities.failure}%</span>
          <span class="proba-label">Failure Prob.</span>
        </div>
        <div class="proba-item">
          <span class="proba-val" style="color:var(--accent-blue)">${data.confidence}%</span>
          <span class="proba-label">Confidence</span>
        </div>
        <div class="proba-item">
          <span class="proba-val" style="color:${riskColors[data.risk_level]}">${data.risk_level}</span>
          <span class="proba-label">Risk Level</span>
        </div>
      </div>
    </div>`;
}

// ─── Analytics Tab ───
async function loadAnalytics() {
  try {
    const stats = await fetch('/api/stats').then(r => r.json());
    const grid = document.getElementById('analytics-grid');
    const fs = stats.field_sensor;
    const ii = stats.iiot_machine;

    grid.innerHTML = `
      <div class="analytics-card">
        <h3>📡 Field Sensor Overview</h3>
        <div class="stat-row"><span class="stat-key">Total Records</span><span class="stat-val">${fs.total_records.toLocaleString()}</span></div>
        <div class="stat-row"><span class="stat-key">Features</span><span class="stat-val">${fs.total_features}</span></div>
        <div class="stat-row"><span class="stat-key">Failures</span><span class="stat-val" style="color:var(--accent-red)">${fs.failure_count}</span></div>
        <div class="stat-row"><span class="stat-key">Failure Rate</span><span class="stat-val">${fs.failure_rate_pct}%</span></div>
        <div class="stat-row"><span class="stat-key">Equipment IDs</span><span class="stat-val">${fs.equipment_count}</span></div>
        <div class="stat-row"><span class="stat-key">Wells</span><span class="stat-val">${fs.well_count}</span></div>
      </div>
      <div class="analytics-card">
        <h3>⚙️ IIoT Machine Overview</h3>
        <div class="stat-row"><span class="stat-key">Total Records</span><span class="stat-val">${ii.total_records.toLocaleString()}</span></div>
        <div class="stat-row"><span class="stat-key">Features</span><span class="stat-val">${ii.total_features}</span></div>
        <div class="stat-row"><span class="stat-key">Failures</span><span class="stat-val" style="color:var(--accent-red)">${ii.failure_count}</span></div>
        <div class="stat-row"><span class="stat-key">Failure Rate</span><span class="stat-val">${ii.failure_rate_pct}%</span></div>
      </div>
      <div class="analytics-card">
        <h3>🌡️ Measurement Statistics</h3>
        <div class="stat-row"><span class="stat-key">Mean Value</span><span class="stat-val">${fs.measurement_stats.mean}</span></div>
        <div class="stat-row"><span class="stat-key">Std Dev</span><span class="stat-val">${fs.measurement_stats.std}</span></div>
        <div class="stat-row"><span class="stat-key">Min</span><span class="stat-val">${fs.measurement_stats.min}</span></div>
        <div class="stat-row"><span class="stat-key">Max</span><span class="stat-val">${fs.measurement_stats.max}</span></div>
        <div class="stat-row"><span class="stat-key">Temp Mean</span><span class="stat-val">${fs.temp_stats.mean}°</span></div>
        <div class="stat-row"><span class="stat-key">Temp Range</span><span class="stat-val">${fs.temp_stats.min}° – ${fs.temp_stats.max}°</span></div>
      </div>
      <div class="analytics-card">
        <h3>📊 IIoT Sensor Ranges</h3>
        ${Object.entries(ii.sensor_stats).slice(0, 8).map(([k, v]) =>
          `<div class="stat-row"><span class="stat-key">${k.replace(/_/g,' ')}</span><span class="stat-val">${v.min} – ${v.max}</span></div>`
        ).join('')}
      </div>`;
  } catch (e) { console.error(e); }
}

// ─── Model Performance Tab ───
async function loadModelPerf() {
  try {
    const metrics = await fetch('/api/metrics').then(r => r.json());
    const grid = document.getElementById('model-grid');
    const colors = { accuracy: '#3b82f6', precision: '#f59e0b', recall: '#10b981', f1_score: '#8b5cf6', roc_auc: '#06b6d4', pr_auc: '#14b8a6' };

    function renderModel(name, m) {
      const metricBars = ['accuracy','precision','recall','f1_score','roc_auc','pr_auc'].map(k => `
        <div class="metric-bar">
          <div class="metric-header"><span class="metric-name">${k.replace(/_/g,' ').toUpperCase()}</span><span class="metric-value" style="color:${colors[k]}">${(m[k]*100).toFixed(1)}%</span></div>
          <div class="metric-track"><div class="metric-fill" style="width:${m[k]*100}%;background:${colors[k]}"></div></div>
        </div>`).join('');
      const cm = m.confusion_matrix;
      return `
        <div class="model-card">
          <h3>${name}</h3>
          ${metricBars}
          <h4 style="margin-top:20px;font-size:13px;color:var(--text-muted)">Confusion Matrix</h4>
          <table class="cm-table">
            <tr><th></th><th>Pred Normal</th><th>Pred Failure</th></tr>
            <tr><td style="color:var(--text-muted)">Actual Normal</td><td class="cm-tn">${cm[0][0]}</td><td class="cm-fp">${cm[0][1]}</td></tr>
            <tr><td style="color:var(--text-muted)">Actual Failure</td><td class="cm-fn">${cm[1][0]}</td><td class="cm-tp">${cm[1][1]}</td></tr>
          </table>
          <div style="margin-top:16px">
            <div class="stat-row"><span class="stat-key">CV F1 Score</span><span class="stat-val">${m.cv_f1_mean} ± ${m.cv_f1_std}</span></div>
            <div class="stat-row"><span class="stat-key">Test Samples</span><span class="stat-val">${m.test_samples}</span></div>
            <div class="stat-row"><span class="stat-key">Failure Rate</span><span class="stat-val">${m.failure_rate}%</span></div>
          </div>
        </div>`;
    }

    grid.innerHTML = renderModel('🔧 Model A — Field Sensor', metrics.field_sensor) +
                     renderModel('⚙️ Model B — IIoT Machine', metrics.iiot_machine);
  } catch (e) { console.error(e); }
}
