"""Feature engineering - ONE code path for training, evaluation, simulation and serving.

Two families of features:

* **Stateless** (`static_features`): derived from the transaction itself - balance
  reconciliation errors, emptied-account flag, amount-to-balance ratio, hour of day...
* **Stateful / time-series** (`OnlineFeatureEngine`): causal features computed from *past*
  transactions only - how active a recipient account has been in the last hours (exponentially
  decayed counters), time since it was last seen, and network-wide traffic volume in the previous
  hour relative to the last 24 h. The same engine is replayed over history for training and
  called one transaction at a time in the API, which removes training/serving skew.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

STATIC_FEATURES = [
    "type_cash_out", "log_amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "err_orig", "err_dest", "orig_emptied", "amount_to_balance",
    "dest_empty_before", "hour_of_day", "is_night",
]
TS_FEATURES = ["dest_prior_count", "dest_ema_count", "dest_ema_amount", "hours_since_dest_last"]
# Network-volume features are computed by the engine but NOT used by default: under a temporal split they
# latched onto the simulator's volume drift (AP 0.40 -> 0.07 in our ablation). See the technical report.
VOLUME_FEATURES = ["vol_prev_hour", "vol_ratio", "amt_mean_prev_hour"]
ENGINE_OUTPUTS = TS_FEATURES + VOLUME_FEATURES
FEATURES = STATIC_FEATURES + TS_FEATURES
# Features that rely on balances reconciliation (used for the ablation study).
BALANCE_FEATURES = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                    "err_orig", "err_dest", "orig_emptied", "amount_to_balance", "dest_empty_before"]
RAW_FEATURES = ["type_cash_out", "log_amount", "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest"]


def static_features(step, type_code, amount, old_org, new_org, old_dest, new_dest) -> dict:
    """Vectorised stateless features. Inputs are array-likes of equal length."""
    step = np.asarray(step, dtype=np.float64)
    amount = np.asarray(amount, dtype=np.float64)
    old_org = np.asarray(old_org, dtype=np.float64)
    new_org = np.asarray(new_org, dtype=np.float64)
    old_dest = np.asarray(old_dest, dtype=np.float64)
    new_dest = np.asarray(new_dest, dtype=np.float64)
    hour = (step - 1) % 24
    return {
        "type_cash_out": np.asarray(type_code, dtype=np.float64),
        "log_amount": np.log1p(amount),
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "err_orig": new_org + amount - old_org,        # != 0 when the balance update is inconsistent
        "err_dest": old_dest + amount - new_dest,      # != 0 when the recipient was not credited
        "orig_emptied": ((new_org == 0) & (old_org > 0)).astype(np.float64),
        "amount_to_balance": amount / (old_org + 1.0),
        "dest_empty_before": (old_dest == 0).astype(np.float64),
        "hour_of_day": hour,
        "is_night": ((hour < 6) | (hour >= 22)).astype(np.float64),
    }


class OnlineFeatureEngine:
    """Causal, O(1)-per-event time-series features.

    State per recipient account: [count, last_step, ema_count, ema_amount]. Exponentially
    decayed counters approximate a "last N hours" window with constant memory.
    """

    def __init__(self, half_life_hours: float = 24.0, window: int = 24):
        self.lam = math.log(2.0) / half_life_hours
        self.window = window
        self.dest: dict[int, list] = {}
        self._cnt: dict[int, int] = {}
        self._amt: dict[int, float] = {}
        self._cache_step = None
        self._cache = (0.0, 0.0, 0.0)

    # -- network-wide traffic ------------------------------------------------------------
    def _global(self, step: int):
        if self._cache_step != step:
            prev = self._cnt.get(step - 1, 0)
            base = sum(self._cnt.get(s, 0) for s in range(step - self.window, step)) / self.window
            ratio = prev / base if base > 0 else 1.0
            mean_amt = self._amt.get(step - 1, 0.0) / prev if prev else 0.0
            self._cache = (float(prev), float(ratio), float(mean_amt))
            self._cache_step = step
            for old in [s for s in self._cnt if s < step - self.window - 1]:   # bounded memory
                del self._cnt[old]
                self._amt.pop(old, None)
        return self._cache

    def observe(self, step: int, dest_id: int, amount: float) -> tuple:
        """Return the time-series features for this event, then update the state with it."""
        prev, ratio, mean_amt = self._global(step)
        st = self.dest.get(dest_id)
        if st is None:
            feats = (0.0, 0.0, 0.0, 744.0, prev, ratio, mean_amt)
            self.dest[dest_id] = [1, step, 1.0, float(amount)]
        else:
            dt = max(step - st[1], 0)
            decay = math.exp(-self.lam * dt)
            ema_c, ema_a = st[2] * decay, st[3] * decay
            feats = (float(st[0]), ema_c, ema_a, float(dt), prev, ratio, mean_amt)
            st[0] += 1
            st[1] = max(step, st[1])
            st[2] = ema_c + 1.0
            st[3] = ema_a + float(amount)
        self._cnt[step] = self._cnt.get(step, 0) + 1
        self._amt[step] = self._amt.get(step, 0.0) + float(amount)
        return feats


def ts_features_frame(df: pd.DataFrame, half_life_hours: float = 24.0) -> pd.DataFrame:
    """Replay the engine over a time-ordered frame (training / evaluation)."""
    eng = OnlineFeatureEngine(half_life_hours)
    steps = df["step"].to_numpy().tolist()
    dests = df["dest_id"].to_numpy().tolist()
    amts = df["amount"].to_numpy().tolist()
    out = np.empty((len(df), len(ENGINE_OUTPUTS)), dtype=np.float32)
    observe = eng.observe
    for i in range(len(steps)):
        out[i] = observe(steps[i], dests[i], amts[i])
    return pd.DataFrame(out, columns=ENGINE_OUTPUTS, index=df.index)


def build_feature_frame(df: pd.DataFrame, half_life_hours: float = 24.0,
                        include_volume: bool = False) -> pd.DataFrame:
    """Feature matrix (float32) aligned with `df` (must be sorted by step)."""
    st = static_features(df["step"], df["type"], df["amount"], df["oldbalanceOrg"],
                         df["newbalanceOrig"], df["oldbalanceDest"], df["newbalanceDest"])
    static = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in st.items()}, index=df.index)
    ts = ts_features_frame(df, half_life_hours)
    cols = FEATURES + (VOLUME_FEATURES if include_volume else [])
    return pd.concat([static, ts], axis=1)[cols]
