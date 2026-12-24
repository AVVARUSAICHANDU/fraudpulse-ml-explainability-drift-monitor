from __future__ import annotations

from typing import List
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.ml_service import FraudMLService


class TransactionRequest(BaseModel):
    amount_usd: float = Field(gt=0)
    tx_velocity_1h: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    account_age_days: float = Field(ge=0)
    is_foreign: int = Field(ge=0, le=1)


class DriftRequest(BaseModel):
    live_amounts: List[float] = Field(min_length=20)


def create_app() -> FastAPI:
    app = FastAPI(title="FraudPulse — Imbalanced ML, Explainability & Drift Monitor", version="1.0.0")
    svc = FraudMLService()

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return UI_HTML

    @app.get("/api/v1/model/card")
    def model_card():
        return svc.get_model_card()

    @app.post("/api/v1/predict")
    def predict(req: TransactionRequest):
        return svc.predict_and_explain(req.model_dump())

    @app.post("/api/v1/drift/check")
    def drift_check(req: DriftRequest):
        return svc.check_drift(req.live_amounts)

    return app


UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>FraudPulse — ML Inference, Explainability & Drift Monitor</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; padding: 28px; }
    .wrap { max-width: 980px; margin: 0 auto; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px; }
    .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; }
    .val { font-size: 22px; font-weight: 700; margin-top: 6px; }
    input { width: 110px; padding: 8px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #fff; margin-right: 8px; }
    button { background: #2563eb; color: #fff; border: none; padding: 9px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>FraudPulse — Imbalanced ML Pipeline, Explainability & Drift Monitor</h1>
    <div class="kpis">
      <div class="card"><div class="label">Validation PR-AUC</div><div class="val" id="pr">-</div></div>
      <div class="card"><div class="label">Validation ROC-AUC</div><div class="val" id="roc">-</div></div>
      <div class="card"><div class="label">Tuned Threshold</div><div class="val" id="th">-</div></div>
      <div class="card"><div class="label">Best F1 Score</div><div class="val" id="f1">-</div></div>
    </div>
    <div class="card">
      <h3>Score & Explain a Transaction</h3>
      <label>Amount $ <input id="amt" type="number" value="850" /></label>
      <label>1h Velocity <input id="vel" type="number" value="8" /></label>
      <label>Distance km <input id="dist" type="number" value="280" /></label>
      <label>Acct Age (d) <input id="age" type="number" value="12" /></label>
      <label>Foreign (0/1) <input id="for" type="number" value="1" /></label>
      <button onclick="score()">Predict</button>
      <div id="predOut" style="margin-top:14px;"></div>
    </div>
    <div class="card">
      <h3>Production Data Drift Monitor (PSI & KS-Test)</h3>
      <button onclick="testDrift(false)" style="background:#0f766e;">Simulate Normal Traffic</button>
      <button onclick="testDrift(true)" style="background:#dc2626;margin-left:8px;">Simulate Shifted Traffic (Drift)</button>
      <div id="driftOut" style="margin-top:14px;"></div>
    </div>
  </div>
  <script>
    async function init() {
      const m = await fetch('/api/v1/model/card').then(r => r.json());
      document.getElementById('pr').textContent = m.pr_auc;
      document.getElementById('roc').textContent = m.roc_auc;
      document.getElementById('th').textContent = m.tuned_threshold;
      document.getElementById('f1').textContent = m.validation_f1;
    }
    async function score() {
      const res = await fetch('/api/v1/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ amount_usd: +amt.value, tx_velocity_1h: +vel.value, distance_km: +dist.value, account_age_days: +age.value, is_foreign: +document.getElementById('for').value })
      }).then(r => r.json());
      document.getElementById('predOut').innerHTML = `<strong>Decision: ${res.decision}</strong> (Fraud Probability: ${(res.fraud_probability*100).toFixed(1)}%)<br/>Top Risk Drivers: ` + res.top_reasons.map(r => `${r.feature}=${r.value} (impact ${r.risk_impact})`).join(' | ');
    }
    async function testDrift(shifted) {
      const arr = Array.from({length: 100}, () => shifted ? 400 + Math.random()*800 : 30 + Math.random()*90);
      const d = await fetch('/api/v1/drift/check', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ live_amounts: arr }) }).then(r => r.json());
      document.getElementById('driftOut').innerHTML = `<strong>Status: ${d.drift_status}</strong> | PSI: ${d.psi} | KS-Stat: ${d.ks_statistic} (p=${d.ks_p_value})`;
    }
    init();
  </script>
</body>
</html>"""

app = create_app()
