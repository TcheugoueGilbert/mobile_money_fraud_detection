"""Training + evaluation pipeline (temporal split, 3 models + rule baseline, ablations, figures)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .analysis import PAL
from .config import resolve
from .data import load_paysim, temporal_split
from .evaluate import alert_budget_table, at_threshold, choose_threshold, ranking_metrics
from .features import BALANCE_FEATURES, FEATURES, TS_FEATURES, build_feature_frame


def _neg_sample(X, y, n_neg, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
    idx = np.sort(np.concatenate([pos, neg]))
    return X.iloc[idx], y[idx]


def _xgb(params, **over):
    p = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    p.update(over)
    return xgb.XGBClassifier(eval_metric="aucpr", **p)


def run_training(cfg: dict, quick: bool = False) -> dict:
    t_start = time.time()
    rdir = resolve(cfg["paths"]["report_dir"])
    fdir = rdir / "figures"; fdir.mkdir(parents=True, exist_ok=True)
    mdir = resolve(cfg["paths"]["model_dir"]); mdir.mkdir(parents=True, exist_ok=True)

    df = load_paysim(cfg)
    X = build_feature_frame(df, cfg["features"]["ema_half_life_hours"])
    y = df["isFraud"].to_numpy()
    amount = df["amount"].to_numpy().astype(np.float64)
    s = cfg["split"]
    tr = (df["step"] <= s["train_end_step"]).to_numpy()
    va = ((df["step"] > s["train_end_step"]) & (df["step"] <= s["valid_end_step"])).to_numpy()
    te = (df["step"] > s["valid_end_step"]).to_numpy()
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    amt_te = amount[te]
    split_info = {k: {"rows": int(m.sum()), "frauds": int(y[m].sum()), "fraud_rate": float(y[m].mean())}
                  for k, m in [("train", tr), ("valid", va), ("test", te)]}

    mp = cfg["model"]
    scores, models = {}, {}

    # --- XGBoost (production model) with early stopping on the validation period
    t = time.time()
    xp = dict(mp["xgboost"])
    if quick:
        xp["n_estimators"] = 60
    mx = _xgb(xp, early_stopping_rounds=xp.get("early_stopping_rounds", 30))
    mx.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    models["XGBoost"] = mx
    scores["XGBoost"] = {"val": mx.predict_proba(Xva)[:, 1], "test": mx.predict_proba(Xte)[:, 1]}
    train_time = {"XGBoost": time.time() - t}

    # --- Random forest (negative down-sampling for speed on 1 CPU)
    t = time.time()
    rp = dict(mp["random_forest"]); nneg = rp.pop("negatives_sample")
    Xs, ys = _neg_sample(Xtr, ytr, nneg)
    rf = RandomForestClassifier(class_weight="balanced_subsample", **rp).fit(Xs, ys)
    models["Random Forest"] = rf
    scores["Random Forest"] = {"val": rf.predict_proba(Xva)[:, 1], "test": rf.predict_proba(Xte)[:, 1]}
    train_time["Random Forest"] = time.time() - t

    # --- Logistic regression baseline
    t = time.time()
    lp = dict(mp["logistic_regression"]); nneg = lp.pop("negatives_sample")
    Xs, ys = _neg_sample(Xtr, ytr, nneg)
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", **lp)).fit(Xs, ys)
    models["Logistic Regression"] = lr
    scores["Logistic Regression"] = {"val": lr.predict_proba(Xva)[:, 1], "test": lr.predict_proba(Xte)[:, 1]}
    train_time["Logistic Regression"] = time.time() - t

    # --- Rule baseline: the simulator's own "isFlaggedFraud" (>200k transfer rule)
    flag = df["isFlaggedFraud"].to_numpy()[te].astype(float)
    scores["Rule: isFlaggedFraud"] = {"val": df["isFlaggedFraud"].to_numpy()[va].astype(float), "test": flag}

    # --- Metrics per model on the untouched test period
    ta = cfg["alerting"]["target_precision"]
    results = {}
    for name, sc in scores.items():
        thr = choose_threshold(yva, sc["val"], ta) if not name.startswith("Rule") else {"threshold": 0.5, "rule": "rule", "val_precision": None, "val_recall": None}
        res = {**ranking_metrics(yte, sc["test"]), "threshold_info": thr,
               "at_threshold": at_threshold(yte, sc["test"], thr["threshold"], amt_te)}
        if name in train_time:
            res["train_seconds"] = round(train_time[name], 1)
        results[name] = res

    best_thr = results["XGBoost"]["threshold_info"]
    budget = alert_budget_table(yte, scores["XGBoost"]["test"], amt_te, cfg["alerting"]["alert_budgets"])

    # --- Ablation (feature groups) with a lighter XGBoost, evaluated on the test period
    ab_sets = {
        "Type + amount": ["type_cash_out", "log_amount"],
        "+ hour of day (seasonality)": ["type_cash_out", "log_amount", "hour_of_day", "is_night"],
        "+ recipient history (time series)": ["type_cash_out", "log_amount"] + TS_FEATURES,
        "No balance features (type, amount, hour, recipient history)": [f for f in FEATURES if f not in BALANCE_FEATURES],
        "+ recipient balances": ["type_cash_out", "log_amount", "oldbalanceDest", "newbalanceDest", "err_dest", "dest_empty_before"],
        "Full model (all features)": FEATURES,
    }
    ablation = []
    ab_params = dict(xp); ab_params.update(n_estimators=40 if quick else 100, learning_rate=0.15)
    Xab, yab = _neg_sample(Xtr, ytr, 400000)      # lighter training set for the many ablation fits
    for name, cols in ab_sets.items():
        m = _xgb(ab_params).fit(Xab[cols], yab)
        p = m.predict_proba(Xte[cols])[:, 1]
        ablation.append({"feature_set": name, "n_features": len(cols), **ranking_metrics(yte, p)})

    # --- Volume-feature experiment (documented negative result)
    Xv = build_feature_frame(df, cfg["features"]["ema_half_life_hours"], include_volume=True)
    base = ["type_cash_out", "log_amount"] + TS_FEATURES
    vol_cols = base + ["vol_prev_hour", "vol_ratio", "amt_mean_prev_hour"]
    Xvtr, yvtr = _neg_sample(Xv[tr], ytr, 400000)
    mv = _xgb(ab_params).fit(Xvtr[vol_cols], yvtr)
    volume_test = {"without_volume": next(a for a in ablation if a["feature_set"] == "+ recipient history (time series)")["pr_auc"],
                   "with_volume": ranking_metrics(yte, mv.predict_proba(Xv.loc[te, vol_cols])[:, 1])["pr_auc"]}
    del Xv

    # --- Feature importance (gain)
    gain = mx.get_booster().get_score(importance_type="gain")
    imp = pd.Series({f: gain.get(f, 0.0) for f in FEATURES}).sort_values(ascending=False)
    imp = (imp / imp.sum())

    # ---- Figures
    _figures(fdir, scores, yte, yva, results, budget, imp, ablation, best_thr, amt_te, df[te], mx)

    # ---- Persist model + metadata
    mx.get_booster().save_model(str(mdir / "xgb_fraud.json"))
    meta = {
        "model_version": f"{__version__}-{datetime.now(timezone.utc):%Y%m%d}",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES, "threshold": best_thr["threshold"], "threshold_rule": best_thr["rule"],
        "ema_half_life_hours": cfg["features"]["ema_half_life_hours"],
        "best_iteration": int(getattr(mx, "best_iteration", mx.n_estimators)),
        "split": split_info, "test_pr_auc": results["XGBoost"]["pr_auc"],
    }
    (mdir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    out = {"split": split_info, "models": results, "alert_budget": budget, "ablation": ablation,
           "volume_experiment": volume_test, "feature_importance": imp.round(5).to_dict(),
           "meta": meta, "total_seconds": round(time.time() - t_start, 1)}
    (rdir / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def _figures(fdir, scores, yte, yva, results, budget, imp, ablation, thr, amt_te, dte, mx):
    names = ["XGBoost", "Random Forest", "Logistic Regression"]
    cols = {"XGBoost": PAL["fraud"], "Random Forest": PAL["safe"], "Logistic Regression": PAL["accent"]}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for n in names:
        p, r, _ = precision_recall_curve(yte, scores[n]["test"])
        ax[0].plot(r, p, color=cols[n], label=f"{n} (AP={results[n]['pr_auc']:.3f})")
        fpr, tpr, _ = roc_curve(yte, scores[n]["test"])
        ax[1].plot(fpr, tpr, color=cols[n], label=f"{n} (AUC={results[n]['roc_auc']:.3f})")
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-recall (test period)")
    ax[1].plot([0, 1], [0, 1], "--", color="#a0aec0"); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate")
    ax[1].set_title("ROC (test period)")
    for a in ax: a.legend(loc="lower left" if a is ax[0] else "lower right")
    fig.tight_layout(); fig.savefig(fdir / "06_pr_roc.png", dpi=150); plt.close(fig)

    c = results["XGBoost"]["at_threshold"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"XGBoost @ threshold {thr['threshold']:.3f}")
    fig.tight_layout(); fig.savefig(fdir / "07_confusion.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    imp.head(12)[::-1].plot.barh(ax=ax, color=PAL["safe"])
    ax.set_xlabel("Share of total gain"); ax.set_title("XGBoost feature importance")
    fig.tight_layout(); fig.savefig(fdir / "08_feature_importance.png", dpi=150); plt.close(fig)

    ab = pd.DataFrame(ablation)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.barh(ab["feature_set"][::-1], ab["pr_auc"][::-1], color=PAL["accent"])
    for i, v in enumerate(ab["pr_auc"][::-1]):
        ax.text(v + .008, i, f"{v:.3f}", va="center")
    ax.set_xlim(0, 1.12); ax.set_xlabel("PR-AUC on the test period")
    ax.set_title("Ablation: what each feature group adds")
    fig.tight_layout(); fig.savefig(fdir / "09_ablation.png", dpi=150); plt.close(fig)

    b = pd.DataFrame(budget)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(b["budget_pct_of_traffic"], b["recall"] * 100, marker="o", color=PAL["fraud"], label="Fraud caught (count)")
    ax.plot(b["budget_pct_of_traffic"], b["amount_protected_share"] * 100, marker="s", color=PAL["safe"], label="Fraud value protected")
    ax.set_xlabel("Review budget (% of transactions reviewed)"); ax.set_ylabel("%"); ax.legend()
    ax.set_title("Analyst capacity vs. fraud caught (test period)")
    fig.tight_layout(); fig.savefig(fdir / "10_alert_budget.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    p = scores["XGBoost"]["test"]
    bins = np.linspace(0, 1, 41)
    ax.hist(p[yte == 0], bins=bins, color=PAL["safe"], alpha=.8, label="Legitimate", log=True)
    ax.hist(p[yte == 1], bins=bins, color=PAL["fraud"], alpha=.8, label="Fraud", log=True)
    ax.axvline(thr["threshold"], color="black", ls="--", label="alert threshold")
    ax.set_xlabel("Fraud score"); ax.set_ylabel("Transactions (log)"); ax.legend()
    ax.set_title("Score distribution on the test period")
    fig.tight_layout(); fig.savefig(fdir / "11_score_distribution.png", dpi=150); plt.close(fig)
