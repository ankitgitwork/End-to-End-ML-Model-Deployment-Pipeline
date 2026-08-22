"""
Basic feature-drift monitoring: tracks the distribution of features seen
in live /predict requests and compares it against the training-time
baseline distribution using the Population Stability Index (PSI) --
a standard, simple drift metric.

PSI < 0.1   : no significant drift
0.1 - 0.25  : moderate drift, worth watching
> 0.25      : significant drift, consider retraining

This keeps a rolling in-memory window of recent requests (resets on
process restart -- a production system would persist this to a
database/time-series store, but the detection logic itself is the same
whether the window lives in memory or in Postgres).
"""
import os
from collections import deque
from typing import Dict, List

import numpy as np

from app.model_training import generate_synthetic_churn_data, FEATURE_NAMES

WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "500"))
N_BINS = 10


class DriftMonitor:
    def __init__(self, window_size: int = WINDOW_SIZE):
        self._window = deque(maxlen=window_size)
        self._baseline = self._build_baseline()

    @staticmethod
    def _build_baseline() -> Dict[str, np.ndarray]:
        """Uses the same synthetic data distribution the model was
        trained on as the reference distribution for drift comparison."""
        X, _ = generate_synthetic_churn_data()
        return {name: X[:, i] for i, name in enumerate(FEATURE_NAMES)}

    def record(self, features: Dict[str, float]):
        self._window.append(features)

    @staticmethod
    def _psi(baseline: np.ndarray, current: np.ndarray, bins: int = N_BINS) -> float:
        edges = np.quantile(baseline, np.linspace(0, 1, bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        edges = np.unique(edges)
        if len(edges) < 3:
            return 0.0

        baseline_counts, _ = np.histogram(baseline, bins=edges)
        current_counts, _ = np.histogram(current, bins=edges)

        baseline_pct = np.clip(baseline_counts / len(baseline), 1e-4, None)
        current_pct = np.clip(current_counts / len(current), 1e-4, None)

        return float(np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct)))

    def report(self, feature_names: List[str]) -> dict:
        if len(self._window) < 30:
            return {
                "status": "insufficient_data",
                "requests_recorded": len(self._window),
                "message": f"Need at least 30 live requests to compute drift (have {len(self._window)}).",
            }

        current = {name: np.array([r[name] for r in self._window]) for name in feature_names}

        per_feature = {}
        for name in feature_names:
            if name not in self._baseline:
                continue
            psi = self._psi(self._baseline[name], current[name])
            severity = "none" if psi < 0.1 else "moderate" if psi < 0.25 else "significant"
            per_feature[name] = {
                "psi": round(psi, 4),
                "severity": severity,
                "baseline_mean": round(float(self._baseline[name].mean()), 2),
                "current_mean": round(float(current[name].mean()), 2),
            }

        max_psi = max((v["psi"] for v in per_feature.values()), default=0.0)
        overall = "none" if max_psi < 0.1 else "moderate" if max_psi < 0.25 else "significant"

        return {
            "status": "ok",
            "requests_recorded": len(self._window),
            "overall_drift": overall,
            "features": per_feature,
        }
