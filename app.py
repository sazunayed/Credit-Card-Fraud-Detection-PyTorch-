import os
import sys
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager

import config
from model import FraudNet
from data import get_loaders

model  = None
scaler = None


def load_model():
    global model, scaler
    if not os.path.exists(config.CHECKPOINT_PATH):
        print("ERROR: No checkpoint found. Run 'python train.py' first.")
        sys.exit(1)
    _, _, _, scaler, _ = get_loaders()
    model = FraudNet()
    model.load_state_dict(torch.load(config.CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    print(f"Model loaded from {config.CHECKPOINT_PATH}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    print("\n  Fraud Detection UI")
    print("  ──────────────────")
    print("  Open  http://localhost:8000")
    print("  Docs  http://localhost:8000/docs")
    print("  Stop  Ctrl + C\n")
    yield


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


class PredictRequest(BaseModel):
    features:  list[float]
    threshold: float = 0.5


class PredictResponse(BaseModel):
    probability: float
    is_fraud:    bool
    risk_level:  str
    threshold:   float


def run_inference(features: list, threshold: float = 0.5) -> dict:
    x        = np.array(features, dtype=np.float32).reshape(1, -1)
    x_scaled = scaler.transform(x)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

    with torch.no_grad():
        prob = torch.sigmoid(model(x_tensor)).item()

    if prob >= 0.85:
        risk = "CRITICAL"
    elif prob >= threshold:
        risk = "HIGH"
    elif prob >= threshold * 0.5:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "probability": round(prob * 100, 2),
        "is_fraud":    prob >= threshold,
        "risk_level":  risk,
        "threshold":   threshold,
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_CONTENT


@app.post("/predict", response_model=PredictResponse)
async def predict(body: PredictRequest):
    if len(body.features) != config.N_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {config.N_FEATURES} features, got {len(body.features)}",
        )
    try:
        return run_inference(body.features, body.threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)


HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fraud Detection</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --bg:         #f7f8fc;
  --surface:    #ffffff;
  --surface2:   #f0f2f8;
  --border:     #e2e6f0;
  --border2:    #cdd3e3;
  --text:       #1a1f36;
  --muted:      #6b7399;
  --muted2:     #9ba3c2;
  --accent:     #4f6ef7;
  --accent-bg:  #eef1fe;
  --danger:     #e53e3e;
  --danger-bg:  #fff5f5;
  --warn:       #d97706;
  --warn-bg:    #fffbeb;
  --success:    #059669;
  --success-bg: #ecfdf5;
  --shadow-sm:  0 1px 3px rgba(0,0,0,.06);
  --shadow:     0 4px 16px rgba(0,0,0,.08);
  --radius:     12px;
  --mono:       'JetBrains Mono', monospace;
  --sans:       'Inter', sans-serif;
}

body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  min-height: 100vh;
  padding: 2rem 1rem 4rem;
  -webkit-font-smoothing: antialiased;
}

body::before {
  content: '';
  position: fixed; inset: 0;
  background-image: radial-gradient(circle, #c8cfe8 1px, transparent 1px);
  background-size: 28px 28px;
  opacity: .45;
  pointer-events: none;
  z-index: 0;
}

.wrapper { position: relative; z-index: 1; max-width: 960px; margin: 0 auto; }

header { text-align: center; margin-bottom: 2.5rem; padding-top: .5rem; }

.badge {
  display: inline-flex;
  align-items: center;
  gap: .4rem;
  background: var(--accent-bg);
  border: 1px solid #c7d2fc;
  color: var(--accent);
  font-family: var(--mono);
  font-size: .68rem;
  font-weight: 500;
  letter-spacing: .08em;
  text-transform: uppercase;
  padding: .3rem .85rem;
  border-radius: 99px;
  margin-bottom: 1rem;
}

h1 {
  font-size: clamp(1.7rem, 3.5vw, 2.5rem);
  font-weight: 700;
  letter-spacing: -.03em;
  line-height: 1.15;
}
h1 span { color: var(--accent); }

.subtitle {
  color: var(--muted);
  font-size: .9rem;
  margin-top: .45rem;
  font-family: var(--mono);
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.6rem;
  margin-bottom: 1.25rem;
  box-shadow: var(--shadow-sm);
  transition: box-shadow .2s;
}
.card:hover { box-shadow: var(--shadow); }

.section-label {
  display: flex;
  align-items: center;
  gap: .6rem;
  font-size: .68rem;
  font-family: var(--mono);
  font-weight: 500;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 1.1rem;
}
.section-label::after { content: ''; flex: 1; height: 1px; background: var(--border); }
.section-label .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }

.quick-fills { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1.2rem; }

.pill {
  cursor: pointer;
  font-family: var(--mono);
  font-size: .71rem;
  font-weight: 500;
  padding: .32rem .85rem;
  border-radius: 99px;
  border: 1px solid var(--border2);
  color: var(--muted);
  background: var(--surface2);
  transition: all .15s;
  user-select: none;
}
.pill:hover        { border-color: var(--accent);   color: var(--accent);   background: var(--accent-bg); }
.pill.fraud        { border-color: #fca5a5; color: var(--danger); background: var(--danger-bg); }
.pill.fraud:hover  { border-color: var(--danger); background: #fee2e2; }
.pill.legit        { border-color: #6ee7b7; color: var(--success); background: var(--success-bg); }
.pill.legit:hover  { border-color: var(--success); background: #d1fae5; }

.feature-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: .6rem; }

.feature-item label {
  display: block;
  font-family: var(--mono);
  font-size: .65rem;
  font-weight: 500;
  color: var(--muted);
  margin-bottom: .28rem;
  letter-spacing: .04em;
}

.feature-item input {
  width: 100%;
  background: var(--surface2);
  border: 1px solid var(--border);
  border-radius: 8px;
  color: var(--text);
  font-family: var(--mono);
  font-size: .8rem;
  padding: .42rem .55rem;
  transition: border-color .15s, box-shadow .15s, background .15s;
  outline: none;
}
.feature-item input:hover { border-color: var(--border2); background: #fff; }
.feature-item input:focus { border-color: var(--accent); background: #fff; box-shadow: 0 0 0 3px rgba(79,110,247,.12); }

.controls {
  display: flex;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
  margin-top: 1.3rem;
  padding-top: 1.2rem;
  border-top: 1px solid var(--border);
}

.threshold-wrap {
  display: flex;
  align-items: center;
  gap: .55rem;
  font-family: var(--mono);
  font-size: .78rem;
  color: var(--muted);
}
.threshold-wrap input[type=range] { accent-color: var(--accent); width: 110px; cursor: pointer; }
#thr-val { color: var(--accent); font-weight: 600; min-width: 2.5rem; }

.btn {
  cursor: pointer;
  border: none;
  border-radius: 9px;
  font-family: var(--sans);
  font-size: .85rem;
  font-weight: 600;
  padding: .6rem 1.5rem;
  transition: all .15s;
  display: inline-flex;
  align-items: center;
  gap: .5rem;
}
.btn-primary { background: var(--accent); color: #fff; box-shadow: 0 2px 8px rgba(79,110,247,.35); }
.btn-primary:hover { background: #3d5ce6; box-shadow: 0 4px 16px rgba(79,110,247,.4); transform: translateY(-1px); }
.btn-primary:active { transform: translateY(0); }
.btn-primary:disabled { opacity: .6; cursor: not-allowed; transform: none; }

.error-msg {
  display: none;
  background: var(--danger-bg);
  border: 1px solid #fca5a5;
  color: var(--danger);
  font-family: var(--mono);
  font-size: .78rem;
  padding: .7rem 1rem;
  border-radius: 8px;
  margin-top: 1rem;
}

#result { display: none; }

.result-grid { display: grid; grid-template-columns: auto 1fr; gap: 1.5rem; align-items: center; }
@media (max-width: 540px) { .result-grid { grid-template-columns: 1fr; } }

.verdict-block { display: flex; flex-direction: column; align-items: center; gap: .5rem; }
.verdict-icon { width: 64px; height: 64px; border-radius: 16px; display: flex; align-items: center; justify-content: center; font-size: 1.8rem; }
.verdict-label { font-family: var(--mono); font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; padding: .25rem .7rem; border-radius: 99px; }

.icon-LOW      { background: #d1fae5; }
.icon-MEDIUM   { background: #fef3c7; }
.icon-HIGH     { background: #fee2e2; }
.icon-CRITICAL { background: #fee2e2; }

.label-LOW      { background: var(--success-bg); color: var(--success); border: 1px solid #6ee7b7; }
.label-MEDIUM   { background: var(--warn-bg);    color: var(--warn);    border: 1px solid #fcd34d; }
.label-HIGH     { background: var(--danger-bg);  color: var(--danger);  border: 1px solid #fca5a5; }
.label-CRITICAL { background: var(--danger-bg);  color: var(--danger);  border: 1px solid #fca5a5; animation: pulse-border 1.4s ease-in-out infinite; }

@keyframes pulse-border {
  0%,100% { box-shadow: 0 0 0 0 rgba(229,62,62,.3); }
  50%     { box-shadow: 0 0 0 6px rgba(229,62,62,0); }
}

.result-card-LOW      { border-left: 4px solid var(--success) !important; }
.result-card-MEDIUM   { border-left: 4px solid var(--warn)    !important; }
.result-card-HIGH     { border-left: 4px solid var(--danger)  !important; }
.result-card-CRITICAL { border-left: 4px solid var(--danger)  !important; }

.stats-col { display: flex; flex-direction: column; gap: .9rem; }

.stat-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.stat-name { font-family: var(--mono); font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; flex-shrink: 0; }
.stat-value { font-family: var(--mono); font-size: .95rem; font-weight: 600; color: var(--text); }

.bar-wrap { flex: 1; }
.bar-track { height: 7px; background: var(--surface2); border-radius: 4px; border: 1px solid var(--border); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; transition: width .7s cubic-bezier(.4,0,.2,1), background .3s; }

.history-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 1.1rem;
}
.history-header .section-label { margin-bottom: 0; flex: 1; }

.btn-clear-all {
  font-family: var(--mono);
  font-size: .68rem;
  font-weight: 500;
  padding: .25rem .7rem;
  border-radius: 99px;
  border: 1px solid var(--border2);
  color: var(--muted);
  background: var(--surface2);
  cursor: pointer;
  transition: all .15s;
  white-space: nowrap;
}
.btn-clear-all:hover { border-color: var(--danger); color: var(--danger); background: var(--danger-bg); }

.history-list {
  display: flex;
  flex-direction: column;
  gap: .45rem;
  max-height: 260px;
  overflow-y: auto;
}

.history-item {
  display: grid;
  grid-template-columns: 1.5rem 1fr auto auto auto auto;
  align-items: center;
  gap: .75rem;
  background: var(--surface2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: .5rem .85rem;
  font-family: var(--mono);
  font-size: .74rem;
  animation: fadeSlide .25s ease;
  transition: opacity .2s, transform .2s;
}

@keyframes fadeSlide { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: none; } }

.hi-num     { color: var(--muted2); font-size: .68rem; }
.hi-time    { color: var(--muted); }
.hi-LOW     { color: var(--success); font-weight: 600; }
.hi-MEDIUM  { color: var(--warn);    font-weight: 600; }
.hi-HIGH    { color: var(--danger);  font-weight: 600; }
.hi-CRITICAL{ color: var(--danger);  font-weight: 600; }
.hi-verdict { font-weight: 600; }

.btn-remove {
  background: none;
  border: none;
  cursor: pointer;
  color: var(--muted2);
  font-size: .8rem;
  padding: .1rem .3rem;
  border-radius: 4px;
  line-height: 1;
  transition: color .15s, background .15s;
}
.btn-remove:hover { color: var(--danger); background: var(--danger-bg); }

.empty-state {
  text-align: center;
  color: var(--muted2);
  font-family: var(--mono);
  font-size: .78rem;
  padding: 1.5rem;
  border: 1px dashed var(--border2);
  border-radius: 8px;
}

.spinner {
  display: none;
  width: 15px; height: 15px;
  border: 2px solid rgba(255,255,255,.4);
  border-top-color: #fff;
  border-radius: 50%;
  animation: spin .65s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--surface2); border-radius: 3px; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
</style>
</head>
<body>
<div class="wrapper">

  <header>
    <div class="badge">FastAPI &middot; PyTorch &middot; Deep Learning</div>
    <h1>Fraud <span>Detection</span> System</h1>
    
  </header>

  <div class="card">
    <div class="section-label"><span class="dot"></span>Quick Fill</div>
    <div class="quick-fills">
      <span class="pill legit" onclick="fillLegit()">&#10003; Normal Transaction</span>
      <span class="pill fraud" onclick="fillFraud()">&#9888; Suspicious Transaction</span>
      <span class="pill"       onclick="fillRandom()">&#8635; Random</span>
      <span class="pill"       onclick="clearInputs()">&#10005; Clear</span>
    </div>

    <div class="section-label"><span class="dot"></span>Transaction Features (30)</div>
    <div class="feature-grid" id="feature-grid"></div>

    <div class="controls">
      <button class="btn btn-primary" onclick="runPredict()" id="predict-btn">
        <span id="btn-text">Analyze Transaction</span>
        <div class="spinner" id="spinner"></div>
      </button>
      <div class="threshold-wrap">
        <span>Threshold</span>
        <input type="range" min="0.1" max="0.9" step="0.01" value="0.5"
               id="threshold" oninput="document.getElementById('thr-val').textContent=parseFloat(this.value).toFixed(2)">
        <span id="thr-val">0.50</span>
      </div>
    </div>
    <div class="error-msg" id="error-msg"></div>
  </div>

  <div class="card" id="result">
    <div class="section-label"><span class="dot"></span>Prediction Result</div>
    <div class="result-grid" id="result-grid"></div>
  </div>

  <div class="card">
    <div class="history-header">
      <div class="section-label"><span class="dot"></span>Prediction History</div>
      <button class="btn-clear-all" onclick="clearHistory()">&#10005; Clear All</button>
    </div>
    <div class="history-list" id="history-list">
      <div class="empty-state">No predictions yet &mdash; analyze a transaction above.</div>
    </div>
  </div>

</div>

<script>
const FEATURE_NAMES = [
  'Time','V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
  'V11','V12','V13','V14','V15','V16','V17','V18','V19','V20',
  'V21','V22','V23','V24','V25','V26','V27','V28','Amount'
];

const grid = document.getElementById('feature-grid');
FEATURE_NAMES.forEach((name, i) => {
  const wrap = document.createElement('div');
  wrap.className = 'feature-item';
  wrap.innerHTML = `<label>${name}</label><input type="number" step="any" id="f${i}" placeholder="0.00" value="0">`;
  grid.appendChild(wrap);
});

function getValues() {
  return FEATURE_NAMES.map((_, i) => parseFloat(document.getElementById(`f${i}`).value) || 0);
}
function setValues(vals) {
  vals.forEach((v, i) => { document.getElementById(`f${i}`).value = v.toFixed(4); });
}

const FRAUD_EXAMPLES = [
  [11080.0,-2.12549,5.973556,-11.034727,9.007147,-1.689451,-2.854415,-7.810441,2.03087,-5.902828,-12.840934,12.018913,-17.769143,-0.431036,-19.214325,-0.962465,-10.266609,-15.503392,-5.494928,-0.410481,1.493775,1.646518,-0.278485,-0.664841,-1.164555,1.701796,0.690806,2.119749,1.108933,1.0],
  [11629.0,-3.891192,7.098916,-11.426467,8.607557,-2.065706,-2.985288,-8.138589,2.973928,-6.27279,-13.193415,11.619723,-17.631606,-0.355194,-18.822087,-1.283129,-10.031097,-15.227008,-5.322009,-0.501751,1.382619,1.757085,-0.189709,-0.508629,-1.189308,1.188536,0.605242,1.881529,0.87526,1.0],
  [12597.0,-2.589617,7.016714,-13.705407,10.343228,-2.954461,-3.055116,-9.301289,3.349573,-5.654212,-11.853867,11.669205,-17.228662,0.055572,-18.493773,-0.304172,-10.629497,-14.441211,-5.105486,1.270226,1.488855,1.887738,0.333998,0.287659,-1.186406,-0.690273,0.631704,1.934221,0.789687,1.0],
];

const LEGIT_EXAMPLES = [
  [82450.0,1.314539,0.590643,-0.666593,0.716564,0.301978,-1.125467,0.388881,-0.28839,-0.132137,-0.597739,-0.325347,-0.216435,0.084204,-1.054631,0.967932,0.601226,0.631117,0.295078,-0.136151,-0.05804,-0.170307,-0.429655,-0.141341,-0.200195,0.639491,0.399476,-0.034321,0.031692,0.76],
  [50554.0,-0.798672,1.185093,0.904547,0.694584,0.219041,-0.319295,0.495236,0.139269,-0.760214,0.170547,0.821998,0.468322,-0.05755,0.573006,0.358688,-0.011633,-0.50457,0.72275,0.861541,-0.081298,0.202287,0.578699,-0.092245,0.013723,-0.246466,-0.380057,-0.39603,-0.112901,4.18],
  [55125.0,-0.391128,-0.24554,1.122074,-1.308725,-0.639891,0.008678,-0.701304,-0.027315,-2.628854,2.051312,0.575866,-0.594037,1.09788,-0.33834,0.617523,-0.75639,0.535141,1.016704,2.133828,0.065716,-0.133485,0.117403,-0.191748,-0.488642,-0.309774,0.0081,0.163716,0.239582,15.0],
];

function fillLegit()  { setValues(LEGIT_EXAMPLES[Math.floor(Math.random() * LEGIT_EXAMPLES.length)]); }
function fillFraud()  { setValues(FRAUD_EXAMPLES[Math.floor(Math.random() * FRAUD_EXAMPLES.length)]); }
function fillRandom() {
  const base = LEGIT_EXAMPLES[Math.floor(Math.random() * LEGIT_EXAMPLES.length)];
  setValues(base.map(v => v + (Math.random() - 0.5) * 0.5));
}
function clearInputs() {
  FEATURE_NAMES.forEach((_, i) => { document.getElementById(`f${i}`).value = '0'; });
  document.getElementById('result').style.display = 'none';
}

const riskEmoji = { LOW: '✓', MEDIUM: '⚠', HIGH: '⚠', CRITICAL: '🚨' };
const riskColor = { LOW: '#059669', MEDIUM: '#d97706', HIGH: '#e53e3e', CRITICAL: '#e53e3e' };
const barColor  = { LOW: '#10b981', MEDIUM: '#f59e0b', HIGH: '#ef4444', CRITICAL: '#ef4444' };

let histCount = 0;

async function runPredict() {
  const features  = getValues();
  const threshold = parseFloat(document.getElementById('threshold').value);

  document.getElementById('btn-text').textContent = 'Analyzing...';
  document.getElementById('spinner').style.display = 'block';
  document.getElementById('predict-btn').disabled  = true;
  document.getElementById('error-msg').style.display = 'none';

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, threshold }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Prediction failed');
    showResult(data, threshold);
    addHistory(data);
  } catch (err) {
    const el = document.getElementById('error-msg');
    el.textContent = '! ' + err.message;
    el.style.display = 'block';
  } finally {
    document.getElementById('btn-text').textContent = 'Analyze Transaction';
    document.getElementById('spinner').style.display = 'none';
    document.getElementById('predict-btn').disabled  = false;
  }
}

function showResult(data, threshold) {
  const risk   = data.risk_level;
  const prob   = data.probability;
  const color  = riskColor[risk];
  const bcolor = barColor[risk];

  const resultCard = document.getElementById('result');
  resultCard.style.display = 'block';
  resultCard.className = `card result-card-${risk}`;

  document.getElementById('result-grid').innerHTML = `
    <div class="verdict-block">
      <div class="verdict-icon icon-${risk}">${riskEmoji[risk]}</div>
      <div class="verdict-label label-${risk}">${risk}</div>
    </div>
    <div class="stats-col">
      <div class="stat-row">
        <span class="stat-name">Verdict</span>
        <span class="stat-value" style="color:${data.is_fraud ? '#e53e3e' : '#059669'};font-size:1.1rem">
          ${data.is_fraud ? '🔴 FRAUD' : '🟢 LEGIT'}
        </span>
      </div>
      <div class="stat-row">
        <span class="stat-name">Probability</span>
        <span class="stat-value" style="color:${color}">${prob.toFixed(2)}%</span>
      </div>
      <div class="stat-row">
        <span class="stat-name">Threshold</span>
        <span class="stat-value">${(threshold * 100).toFixed(0)}%</span>
      </div>
      <div class="stat-row" style="flex-direction:column;align-items:stretch;gap:.4rem">
        <div style="display:flex;justify-content:space-between;font-family:var(--mono);font-size:.68rem;color:var(--muted)">
          <span>Risk level</span><span id="bar-pct">0%</span>
        </div>
        <div class="bar-wrap">
          <div class="bar-track">
            <div id="bar-fill" class="bar-fill" style="width:0%;background:${bcolor}"></div>
          </div>
        </div>
      </div>
    </div>
  `;

  requestAnimationFrame(() => requestAnimationFrame(() => {
    const fill = document.getElementById('bar-fill');
    const pct  = document.getElementById('bar-pct');
    if (fill) fill.style.width = prob + '%';
    if (pct)  pct.textContent  = prob.toFixed(1) + '%';
  }));
}

function addHistory(data) {
  histCount++;
  const list  = document.getElementById('history-list');
  const empty = list.querySelector('.empty-state');
  if (empty) empty.remove();

  const id   = `hi-${histCount}`;
  const now  = new Date().toLocaleTimeString();
  const item = document.createElement('div');
  item.className = 'history-item';
  item.id = id;
  item.innerHTML = `
    <span class="hi-num">#${histCount}</span>
    <span class="hi-time">${now}</span>
    <span class="hi-${data.risk_level}">${data.risk_level}</span>
    <span class="hi-verdict" style="color:${data.is_fraud ? '#e53e3e' : '#059669'}">${data.is_fraud ? 'FRAUD' : 'LEGIT'}</span>
    <span style="color:var(--muted);font-size:.7rem">${data.probability.toFixed(1)}%</span>
    <button class="btn-remove" onclick="removeHistoryItem('${id}')" title="Remove">&#10005;</button>
  `;
  list.prepend(item);
}

function removeHistoryItem(id) {
  const item = document.getElementById(id);
  if (!item) return;
  item.style.opacity   = '0';
  item.style.transform = 'translateX(10px)';
  setTimeout(() => {
    item.remove();
    checkEmpty();
  }, 200);
}

function clearHistory() {
  const list = document.getElementById('history-list');
  const items = list.querySelectorAll('.history-item');
  if (items.length === 0) return;
  items.forEach(item => {
    item.style.opacity   = '0';
    item.style.transform = 'translateX(10px)';
  });
  setTimeout(() => {
    list.innerHTML = '';
    checkEmpty();
  }, 220);
}

function checkEmpty() {
  const list = document.getElementById('history-list');
  if (list.querySelectorAll('.history-item').length === 0) {
    list.innerHTML = '<div class="empty-state">No predictions yet &mdash; analyze a transaction above.</div>';
  }
}

document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) runPredict();
});
</script>
</body>
</html>"""
