"""Metrics suited to extremely imbalanced fraud data (PR-AUC, alert budgets, value protected)."""
from __future__ import annotations

import math
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix)


def choose_threshold(y: np.ndarray, p: np.ndarray, target_precision: float) -> dict:
    """Pick the alert threshold on the validation period. Falls back to the F1-optimal threshold
    if the target precision is unreachable."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    ok = np.where(prec >= target_precision)[0]
    if len(ok):
        # Among thresholds meeting the precision target, take the F1-best one. Picking the pure
        # max-recall point would sit exactly on the lowest-scored fraud, which is a fragile threshold.
        i = ok[np.argmax(f1[ok])]
        rule = f"F1-best threshold among those with precision >= {target_precision:.2f}"
    else:
        i = int(np.argmax(f1))
        rule = "F1-optimal (target precision unreachable)"
    return {"threshold": float(thr[i]), "val_precision": float(prec[i]), "val_recall": float(rec[i]), "rule": rule}


def at_threshold(y, p, thr, amount=None) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {"threshold": float(thr), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
           "precision": float(prec), "recall": float(rec), "f1": float(f1),
           "flag_rate": float(pred.mean()), "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0}
    if amount is not None:
        fraud_amt = float(amount[y == 1].sum())
        out["amount_protected_share"] = float(amount[(y == 1) & (pred == 1)].sum() / fraud_amt) if fraud_amt else 0.0
    return out


def ranking_metrics(y, p) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}


def alert_budget_table(y, p, amount, budgets) -> list[dict]:
    """If analysts can review only a fraction `b` of traffic, what do we catch?"""
    order = np.argsort(-p)
    n, total_fraud, fraud_amt = len(y), int(y.sum()), float(amount[y == 1].sum())
    rows = []
    for b in budgets:
        k = max(1, int(math.ceil(b * n)))
        top = order[:k]
        tp = int(y[top].sum())
        rows.append({"budget_pct_of_traffic": b * 100, "alerts": k, "tp": tp,
                     "precision": tp / k, "recall": tp / total_fraud if total_fraud else 0.0,
                     "amount_protected_share": float(amount[top][y[top] == 1].sum() / fraud_amt) if fraud_amt else 0.0})
    return rows
