"""Replay the test period transaction by transaction through the real-time scorer."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import PAL
from .config import resolve
from .data import load_paysim
from .features import build_feature_frame
from .scoring import FraudScorer

TYPE_NAME = {0: "TRANSFER", 1: "CASH_OUT"}


def run_simulation(cfg: dict, max_rows: int | None = None) -> dict:
    mdir = resolve(cfg["paths"]["model_dir"]); rdir = resolve(cfg["paths"]["report_dir"])
    fdir = rdir / "figures"; fdir.mkdir(parents=True, exist_ok=True)
    scorer = FraudScorer(mdir / "xgb_fraud.json", mdir / "model_meta.json")
    df = load_paysim(cfg)
    vend = cfg["split"]["valid_end_step"]
    hist, test = df[df["step"] <= vend], df[df["step"] > vend]
    if max_rows:
        test = test.iloc[:max_rows]

    t = time.time(); scorer.warm_start(hist); warm_s = time.time() - t

    cols = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "dest_id"]
    arr = {c: test[c].tolist() for c in cols}
    n = len(test)
    scores = np.empty(n); lat = np.empty(n)
    for i in range(n):
        tx = {"step": arr["step"][i], "type": TYPE_NAME[arr["type"][i]], "amount": arr["amount"][i],
              "oldbalanceOrg": arr["oldbalanceOrg"][i], "newbalanceOrig": arr["newbalanceOrig"][i],
              "oldbalanceDest": arr["oldbalanceDest"][i], "newbalanceDest": arr["newbalanceDest"][i],
              "dest_id": arr["dest_id"][i]}
        r = scorer.score(tx)
        scores[i] = r["score"]; lat[i] = r["latency_ms"]

    # Parity: batch pipeline vs streaming path
    X = build_feature_frame(df, scorer.meta["ema_half_life_hours"])
    import xgboost as xgb
    batch = scorer.booster.inplace_predict(X.loc[test.index].to_numpy(dtype=np.float32))
    parity = float(np.max(np.abs(batch - scores)))

    y = test["isFraud"].to_numpy(); amt = test["amount"].to_numpy().astype(float)
    alert = scores >= scorer.threshold
    hourly = pd.DataFrame({"step": test["step"].to_numpy(), "alert": alert, "fraud": y,
                           "tp": alert & (y == 1), "fp": alert & (y == 0),
                           "prot": np.where(alert & (y == 1), amt, 0.0), "fraud_amt": np.where(y == 1, amt, 0.0)})
    h = hourly.groupby("step").sum()
    out = {
        "transactions": int(n), "alerts": int(alert.sum()), "frauds": int(y.sum()),
        "true_positives": int((alert & (y == 1)).sum()), "false_positives": int((alert & (y == 0)).sum()),
        "missed_frauds": int((~alert & (y == 1)).sum()),
        "amount_protected_share": float(h["prot"].sum() / h["fraud_amt"].sum()),
        "amount_protected": float(h["prot"].sum()), "fraud_amount_total": float(h["fraud_amt"].sum()),
        "latency_ms": {"mean": float(lat.mean()), "p50": float(np.percentile(lat, 50)),
                       "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
                       "max": float(lat.max())},
        "throughput_tx_per_s": float(1000.0 / lat.mean()),
        "warm_start_seconds": round(warm_s, 1), "warm_start_rows": int(len(hist)),
        "batch_stream_max_abs_score_diff": parity,
        "alerts_per_hour_mean": float(h["alert"].mean()), "hours_simulated": int(len(h)),
    }
    (rdir / "simulation.json").write_text(json.dumps(out, indent=2))
    h.to_csv(rdir / "simulation_hourly.csv")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(h.index, h["fraud"], color=PAL["fraud"], alpha=.35, label="Actual frauds / hour")
    ax.plot(h.index, h["tp"], color=PAL["fraud"], lw=1.6, label="Frauds alerted (true positives)")
    ax.plot(h.index, h["fp"], color=PAL["safe"], lw=1.2, label="False alerts")
    ax.set_xlabel("Hour of the month (step)"); ax.set_ylabel("Count per hour"); ax.legend()
    ax.set_title("Real-time replay of the test period: alerts vs actual fraud")
    fig.tight_layout(); fig.savefig(fdir / "12_stream_alerts.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(lat, bins=np.linspace(0, np.percentile(lat, 99.5), 50), color=PAL["safe"])
    ax[0].axvline(np.percentile(lat, 95), color="black", ls="--", label="p95"); ax[0].legend()
    ax[0].set_xlabel("Latency per transaction (ms)"); ax[0].set_ylabel("Transactions"); ax[0].set_title("Scoring latency")
    ax[1].plot(h.index, h["prot"].cumsum() / 1e6, color=PAL["fraud"], label="Protected")
    ax[1].plot(h.index, h["fraud_amt"].cumsum() / 1e6, color="#a0aec0", label="Total fraud value")
    ax[1].set_xlabel("Hour (step)"); ax[1].set_ylabel("Cumulative value (millions)"); ax[1].legend()
    ax[1].set_title("Fraud value protected")
    fig.tight_layout(); fig.savefig(fdir / "13_latency_value.png", dpi=150); plt.close(fig)
    return out
