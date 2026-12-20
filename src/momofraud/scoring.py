"""Real-time scorer: stateful feature engine + XGBoost booster. Used by the API and the simulator."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import FEATURES, OnlineFeatureEngine, static_features, ENGINE_OUTPUTS, TS_FEATURES

TYPE_CODE = {"TRANSFER": 0, "CASH_OUT": 1}
SCORED_TYPES = set(TYPE_CODE)


def hash_name(name: str) -> int:
    """Same hashing as the batch loader, so account identity matches between training and serving."""
    return int(pd.util.hash_array(np.array([str(name)], dtype=object))[0])


class FraudScorer:
    def __init__(self, model_path: str | Path, meta_path: str | Path):
        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))
        with open(meta_path, "r", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.threshold = float(self.meta["threshold"])
        self.features = self.meta["features"]
        assert self.features == FEATURES, "Model features do not match the code's FEATURES list"
        self.engine = OnlineFeatureEngine(self.meta.get("ema_half_life_hours", 24.0))
        self._ts_idx = [ENGINE_OUTPUTS.index(f) for f in TS_FEATURES]
        self._lock = threading.Lock()
        self.n_scored = 0
        self.n_alerts = 0

    # -- warm start -----------------------------------------------------------------------
    def warm_start(self, df: pd.DataFrame) -> None:
        """Replay recent history (steps, dest_id, amount) to rebuild recipient state."""
        obs = self.engine.observe
        for s, d, a in zip(df["step"].tolist(), df["dest_id"].tolist(), df["amount"].tolist()):
            obs(s, d, a)

    # -- scoring ----------------------------------------------------------------------------
    def _vector(self, tx: dict) -> np.ndarray:
        ts = self.engine.observe(int(tx["step"]), tx["dest_id"], float(tx["amount"]))
        st = static_features([tx["step"]], [tx["type_code"]], [tx["amount"]], [tx["oldbalanceOrg"]],
                             [tx["newbalanceOrig"]], [tx["oldbalanceDest"]], [tx["newbalanceDest"]])
        row = {k: float(v[0]) for k, v in st.items()}
        for name, val in zip(ENGINE_OUTPUTS, ts):
            row[name] = val
        return np.array([[row[f] for f in self.features]], dtype=np.float32)

    def score(self, tx: dict, explain: bool = False) -> dict:
        """Score one transaction (dict with step, type, amount, balances and nameDest or dest_id)."""
        t0 = time.perf_counter()
        ttype = tx["type"]
        if ttype not in SCORED_TYPES:
            return {"score": 0.0, "is_alert": False, "threshold": self.threshold, "risk_level": "low",
                    "scored": False, "reason": f"{ttype} transactions carry no observed fraud and are not scored",
                    "latency_ms": (time.perf_counter() - t0) * 1000}
        tx = dict(tx)
        tx["type_code"] = TYPE_CODE[ttype]
        if "dest_id" not in tx:
            tx["dest_id"] = hash_name(tx["nameDest"])
        with self._lock:                       # engine state is shared and order-sensitive
            x = self._vector(tx)
            self.n_scored += 1
        p = float(self.booster.inplace_predict(x)[0])
        is_alert = p >= self.threshold
        if is_alert:
            self.n_alerts += 1
        out = {"score": p, "is_alert": bool(is_alert), "threshold": self.threshold,
               "risk_level": "high" if p >= max(self.threshold * 1.5, 0.9) else ("medium" if is_alert else "low"),
               "scored": True}
        if explain:
            contrib = self.booster.predict(xgb.DMatrix(x, feature_names=self.features), pred_contribs=True)[0][:-1]
            top = np.argsort(-np.abs(contrib))[:3]
            out["top_factors"] = [{"feature": self.features[i], "value": float(x[0, i]),
                                   "contribution": float(contrib[i])} for i in top]
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        return out
