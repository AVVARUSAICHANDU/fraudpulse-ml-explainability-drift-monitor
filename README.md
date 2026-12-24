# FraudPulse — Imbalanced ML Pipeline, Explainability & Drift Monitor

End-to-end **scikit-learn + FastAPI** fraud detection service featuring **PR-AUC evaluation on imbalanced data**, **threshold tuning**, **per-prediction risk explanations**, and **PSI + KS-Test production data-drift monitoring**.

## Quick Start
```bash
pip install -r requirements.txt
python -m pytest -v
uvicorn app.main:app --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome!
