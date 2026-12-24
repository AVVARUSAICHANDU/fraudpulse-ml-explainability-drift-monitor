from __future__ import annotations

from typing import Dict, List
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES = ["amount_usd", "tx_velocity_1h", "distance_km", "account_age_days", "is_foreign"]


class FraudMLService:
    """Trains an imbalanced fraud model, tunes decision threshold, explains predictions, and monitors drift."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.X_train, self.X_val, self.y_train, self.y_val = self._generate_dataset()
        self.model = GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=seed)
        self.model.fit(self.X_train, self.y_train)

        val_probs = self.model.predict_proba(self.X_val)[:, 1]
        self.pr_auc = round(float(average_precision_score(self.y_val, val_probs)), 4)
        self.roc_auc = round(float(roc_auc_score(self.y_val, val_probs)), 4)
        self.best_threshold, self.best_f1 = self._tune_threshold(self.y_val, val_probs)
        self.train_means = self.X_train.mean(axis=0)
        self.train_stds = np.where(self.X_train.std(axis=0) == 0, 1.0, self.X_train.std(axis=0))

    def _generate_dataset(self, n: int = 4000):
        # ~3% imbalanced fraud dataset
        n_fraud = int(n * 0.03)
        n_legit = n - n_fraud

        legit = np.column_stack([
            self.rng.lognormal(mean=4.0, sigma=0.7, size=n_legit),
            self.rng.poisson(1.5, size=n_legit),
            self.rng.exponential(15.0, size=n_legit),
            self.rng.uniform(30, 1200, size=n_legit),
            self.rng.binomial(1, 0.06, size=n_legit),
        ])
        fraud = np.column_stack([
            self.rng.lognormal(mean=6.2, sigma=0.6, size=n_fraud),
            self.rng.poisson(7.0, size=n_fraud),
            self.rng.exponential(220.0, size=n_fraud),
            self.rng.uniform(1, 90, size=n_fraud),
            self.rng.binomial(1, 0.65, size=n_fraud),
        ])
        X = np.vstack([legit, fraud])
        y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])
        return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    def _tune_threshold(self, y_true: np.ndarray, probs: np.ndarray):
        best_t, best_f1 = 0.5, 0.0
        for t in np.linspace(0.15, 0.85, 29):
            f1 = float(f1_score(y_true, (probs >= t).astype(int), zero_division=0))
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return round(best_t, 2), round(best_f1, 4)

    def predict_and_explain(self, features: Dict[str, float]) -> Dict[str, object]:
        vec = np.array([[features[k] for k in FEATURE_NAMES]], dtype=float)
        prob = float(self.model.predict_proba(vec)[0, 1])
        flagged = prob >= self.best_threshold

        # Z-score weighted by model feature importances for transparent per-prediction explanations
        importances = self.model.feature_importances_
        z_scores = (vec[0] - self.train_means) / self.train_stds
        # account_age_days inversely correlates with fraud risk
        directions = np.array([1.0, 1.0, 1.0, -1.0, 1.0])
        contributions = []
        for idx, name in enumerate(FEATURE_NAMES):
            risk_impact = round(float(importances[idx] * z_scores[idx] * directions[idx]), 4)
            contributions.append({"feature": name, "value": features[name], "risk_impact": risk_impact})
        contributions.sort(key=lambda c: c["risk_impact"], reverse=True)

        return {
            "fraud_probability": round(prob, 4),
            "decision_threshold": self.best_threshold,
            "decision": "FLAG_FRAUD" if flagged else "APPROVE",
            "top_reasons": contributions[:3],
        }

    def check_drift(self, live_amounts: List[float]) -> Dict[str, object]:
        ref = self.X_train[:, 0]
        live = np.array(live_amounts, dtype=float)
        ks_stat, ks_p = stats.ks_2samp(ref, live)

        # Population Stability Index (PSI) across decile bins
        quantiles = np.quantile(ref, np.linspace(0, 1, 11))
        quantiles[0] = -np.inf
        quantiles[-1] = np.inf
        ref_pct = np.histogram(ref, bins=quantiles)[0] / len(ref)
        live_pct = np.histogram(live, bins=quantiles)[0] / len(live)
        ref_pct = np.clip(ref_pct, 1e-4, 1.0)
        live_pct = np.clip(live_pct, 1e-4, 1.0)
        psi = float(np.sum((live_pct - ref_pct) * np.log(live_pct / ref_pct)))

        status = "CRITICAL_DRIFT" if psi >= 0.20 else ("MODERATE_DRIFT" if psi >= 0.10 else "STABLE")
        return {
            "feature": "amount_usd",
            "psi": round(psi, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_p), 6),
            "drift_status": status,
        }

    def get_model_card(self) -> Dict[str, object]:
        return {
            "model": "GradientBoostingClassifier",
            "fraud_rate_pct": round(float(self.y_train.mean() * 100), 2),
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "tuned_threshold": self.best_threshold,
            "validation_f1": self.best_f1,
        }
