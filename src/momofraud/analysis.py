"""Time-series analysis of the transaction log (hourly aggregates, seasonality, drift)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import hourly_aggregates

PAL = {"safe": "#2b6cb0", "fraud": "#e53e3e", "neutral": "#4a5568", "accent": "#dd6b20"}


def hourly_series(cfg: dict) -> pd.DataFrame:
    agg = hourly_aggregates(cfg)
    h = agg.groupby("step").agg(n=("n", "sum"), amount=("amount", "sum"),
                                n_fraud=("n_fraud", "sum"), fraud_amount=("fraud_amount", "sum"))
    h = h.reindex(range(1, 744), fill_value=0)
    h["n_legit"] = h["n"] - h["n_fraud"]
    h["fraud_rate"] = h["n_fraud"] / h["n"].replace(0, np.nan)
    h["hour_of_day"] = (h.index - 1) % 24
    h["day"] = (h.index - 1) // 24 + 1
    return h


def acf(x: np.ndarray, nlags: int = 72) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = (x ** 2).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / denom for k in range(1, nlags + 1)])


def decompose(series: pd.Series, period: int = 24) -> pd.DataFrame:
    """Classical additive decomposition (centred moving-average trend + mean seasonal profile)."""
    trend = series.rolling(period, center=True, min_periods=period // 2).mean()
    detr = series - trend
    seasonal_profile = detr.groupby((series.index - 1) % period).mean()
    seasonal = pd.Series([seasonal_profile[(i - 1) % period] for i in series.index], index=series.index)
    resid = series - trend - seasonal
    return pd.DataFrame({"observed": series, "trend": trend, "seasonal": seasonal, "resid": resid})


def summary_stats(h: pd.DataFrame, cfg: dict) -> dict:
    a = acf(h["n_legit"].to_numpy(), 48)
    fr = h["n_fraud"].to_numpy()
    s1 = cfg["split"]["train_end_step"]
    return {
        "hours": int(len(h)),
        "transactions": int(h["n"].sum()),
        "frauds": int(h["n_fraud"].sum()),
        "fraud_rate": float(h["n_fraud"].sum() / h["n"].sum()),
        "fraud_amount_share": float(h["fraud_amount"].sum() / h["amount"].sum()),
        "legit_acf_lag24": float(a[24]),
        "fraud_acf_lag24": float(acf(fr, 48)[24]),
        "fraud_per_hour_mean": float(fr.mean()),
        "fraud_per_hour_cv": float(fr.std() / fr.mean()),
        "legit_per_hour_cv": float(h["n_legit"].std() / h["n_legit"].mean()),
        "fraud_rate_train_period": float(h.loc[:s1, "n_fraud"].sum() / h.loc[:s1, "n"].sum()),
        "fraud_rate_last_week": float(h.loc[h.index > 575, "n_fraud"].sum() / h.loc[h.index > 575, "n"].sum()),
        "legit_volume_first_week": float(h.loc[h.index <= 168, "n_legit"].mean()),
        "legit_volume_last_week": float(h.loc[h.index > 575, "n_legit"].mean()),
    }


def make_figures(cfg: dict, fig_dir) -> dict:
    fig_dir.mkdir(parents=True, exist_ok=True)
    h = hourly_series(cfg)
    stats = summary_stats(h, cfg)
    s1, s2 = cfg["split"]["train_end_step"], cfg["split"]["valid_end_step"]

    # 1. hourly volumes (log) + fraud per hour with split bands
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax[0].plot(h.index, h["n_legit"], color=PAL["safe"], lw=1)
    ax[0].set_yscale("log"); ax[0].set_ylabel("Legitimate tx / hour (log)")
    ax[1].plot(h.index, h["n_fraud"], color=PAL["fraud"], lw=1)
    ax[1].set_ylabel("Fraudulent tx / hour"); ax[1].set_xlabel("Hour of the month (step)")
    for a in ax:
        a.axvspan(1, s1, color="#edf2f7", alpha=.6, lw=0); a.axvspan(s1, s2, color="#fefcbf", alpha=.6, lw=0)
        a.axvspan(s2, 743, color="#fed7d7", alpha=.35, lw=0)
    ax[0].text(250, ax[0].get_ylim()[1] * .55, "train", ha="center"); ax[0].text(550, ax[0].get_ylim()[1] * .55, "valid", ha="center")
    ax[0].text(672, ax[0].get_ylim()[1] * .55, "test", ha="center")
    ax[0].set_title("Legitimate traffic fades after day 16-17 while fraud keeps a steady pace")
    fig.tight_layout(); fig.savefig(fig_dir / "01_hourly_volume.png", dpi=150); plt.close(fig)

    # 2. fraud rate over time (drift)
    daily = h.groupby("day").agg(n=("n", "sum"), f=("n_fraud", "sum"))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(daily.index, daily["f"] / daily["n"] * 100, color=PAL["fraud"])
    ax.set_xlabel("Day of the month"); ax.set_ylabel("Fraud rate (% of tx)")
    ax.set_title("Prevalence drift: daily fraud rate rises from ~0.06% (days 6-17) to 1-3% and more")
    fig.tight_layout(); fig.savefig(fig_dir / "02_fraud_rate_drift.png", dpi=150); plt.close(fig)

    # 3. hour-of-day profiles (first 14 days, before the volume collapse)
    early = h[h.index <= 14 * 24]
    prof = early.groupby("hour_of_day").agg(legit=("n_legit", "mean"), fraud=("n_fraud", "mean"))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(prof.index, prof["legit"] / prof["legit"].mean(), color=PAL["safe"], marker="o", label="Legitimate")
    ax.plot(prof.index, prof["fraud"] / prof["fraud"].mean(), color=PAL["fraud"], marker="o", label="Fraud")
    ax.axhline(1, color="#a0aec0", lw=.8, ls="--")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Relative volume (mean = 1)")
    ax.set_title("Daily seasonality: legitimate traffic cycles, fraud does not (days 1-14)")
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "03_hour_of_day.png", dpi=150); plt.close(fig)

    # 4. ACF
    a_l, a_f = acf(early["n_legit"].to_numpy(), 72), acf(early["n_fraud"].to_numpy(), 72)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = .4
    ax.bar(np.arange(73) - w / 2, a_l, w, color=PAL["safe"], label="Legitimate volume")
    ax.bar(np.arange(73) + w / 2, a_f, w, color=PAL["fraud"], label="Fraud count")
    for k in (24, 48, 72):
        ax.axvline(k, color="#a0aec0", lw=.8, ls=":")
    ax.set_xlabel("Lag (hours)"); ax.set_ylabel("Autocorrelation"); ax.legend()
    ax.set_title("Autocorrelation: legitimate volume peaks at lags 24/48/72 h; fraud is memory-less")
    fig.tight_layout(); fig.savefig(fig_dir / "04_acf.png", dpi=150); plt.close(fig)

    # 5. decomposition of legitimate volume over the first 14 days
    dec = decompose(early["n_legit"].astype(float))
    fig, ax = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
    for a, c, col in zip(ax, ["observed", "trend", "seasonal", "resid"], [PAL["neutral"], PAL["accent"], PAL["safe"], PAL["fraud"]]):
        a.plot(dec.index, dec[c], color=col, lw=1); a.set_ylabel(c)
    ax[-1].set_xlabel("Hour (first 14 days)")
    fig.suptitle("Additive decomposition of legitimate hourly volume (period = 24 h)", y=.995)
    fig.tight_layout(); fig.savefig(fig_dir / "05_decomposition.png", dpi=150); plt.close(fig)

    return {"stats": stats, "hourly": h}
