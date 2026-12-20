"""Generate a single-file HTML dashboard (KPIs, tables, charts) from the report artefacts."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from .config import resolve

FIGS = [
    ("Traffic over time", "01_hourly_volume.png", "Legitimate traffic collapses after day 16-17 while fraud continues at a steady pace."),
    ("Fraud-rate drift", "02_fraud_rate_drift.png", "Prevalence drifts from ~0.1% to several percent; thresholds must be re-validated on recent data."),
    ("Daily seasonality", "03_hour_of_day.png", "Legitimate volume follows a 24 h cycle; fraud does not, which makes the hour of day a useful signal."),
    ("Autocorrelation", "04_acf.png", "Legitimate volume correlates with itself at 24/48/72 h, fraud counts do not."),
    ("Model comparison", "06_pr_roc.png", "Precision-recall and ROC curves on the untouched test period."),
    ("Ablation", "09_ablation.png", "How much each feature family contributes (PR-AUC, test period)."),
    ("Feature importance", "08_feature_importance.png", "Share of total gain in the production XGBoost model."),
    ("Alert budget", "10_alert_budget.png", "What fraction of fraud is caught for a given analyst review capacity."),
    ("Real-time replay", "12_stream_alerts.png", "Test period replayed transaction by transaction through the scoring engine."),
    ("Latency & value", "13_latency_value.png", "Per-transaction latency and cumulative fraud value protected."),
]


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _kpi(label, value, sub=""):
    return f'<div class="kpi"><div class="v">{html.escape(str(value))}</div><div class="l">{html.escape(label)}</div><div class="s">{html.escape(sub)}</div></div>'


def build_dashboard(cfg: dict, out_path: str | Path | None = None) -> Path:
    rdir = resolve(cfg["paths"]["report_dir"]); fdir = rdir / "figures"
    m = json.loads((rdir / "metrics.json").read_text())
    sim = json.loads((rdir / "simulation.json").read_text())
    ts = json.loads((rdir / "timeseries_stats.json").read_text())
    xg = m["models"]["XGBoost"]; at = xg["at_threshold"]

    kpis = "".join([
        _kpi("PR-AUC (test)", f"{xg['pr_auc']:.4f}", "XGBoost, temporal split"),
        _kpi("Recall", f"{at['recall']*100:.2f}%", f"{at['tp']:,} of {at['tp']+at['fn']:,} frauds"),
        _kpi("Precision", f"{at['precision']*100:.2f}%", f"{at['fp']} false alerts"),
        _kpi("Value protected", f"{sim['amount_protected_share']*100:.1f}%", "of fraudulent amount"),
        _kpi("Latency p95", f"{sim['latency_ms']['p95']:.2f} ms", "scoring, single core"),
        _kpi("Throughput", f"{sim['throughput_tx_per_s']:,.0f} tx/s", "single core, in-process"),
    ])
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{v['pr_auc']:.4f}</td><td>{v['roc_auc']:.4f}</td>"
        f"<td>{v['at_threshold']['precision']*100:.1f}%</td><td>{v['at_threshold']['recall']*100:.1f}%</td>"
        f"<td>{v['at_threshold']['f1']:.3f}</td></tr>" for n, v in m["models"].items())
    abl = "".join(f"<tr><td>{html.escape(a['feature_set'])}</td><td>{a['n_features']}</td><td>{a['pr_auc']:.3f}</td><td>{a['roc_auc']:.3f}</td></tr>" for a in m["ablation"])
    bud = "".join(f"<tr><td>{b['budget_pct_of_traffic']:.0f}%</td><td>{b['alerts']:,}</td><td>{b['precision']*100:.1f}%</td><td>{b['recall']*100:.1f}%</td><td>{b['amount_protected_share']*100:.1f}%</td></tr>" for b in m["alert_budget"])
    figs = "".join(
        f'<section class="card"><h3>{html.escape(t)}</h3><img alt="{html.escape(t)}" src="{_img(fdir / f)}"><p>{html.escape(c)}</p></section>'
        for t, f, c in FIGS if (fdir / f).exists())
    sp = m["split"]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Mobile Money Fraud Detection - Dashboard</title>
<style>
:root{{--bg:#f7fafc;--fg:#1a202c;--card:#fff;--mut:#4a5568;--bd:#e2e8f0;--acc:#e53e3e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111827;--fg:#e5e7eb;--card:#1f2937;--mut:#9ca3af;--bd:#374151}}}}
body{{margin:0;font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--fg)}}
header{{padding:28px 32px;border-bottom:1px solid var(--bd)}} h1{{margin:0;font-size:24px}} header p{{margin:6px 0 0;color:var(--mut)}}
main{{max-width:1200px;margin:0 auto;padding:24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:24px}}
.kpi,.card{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px}}
.kpi .v{{font-size:26px;font-weight:700;color:var(--acc)}} .kpi .l{{font-weight:600}} .kpi .s{{color:var(--mut);font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}}
.card img{{max-width:100%;height:auto;border-radius:6px;background:#fff}} .card h3{{margin:0 0 8px}} .card p{{color:var(--mut);font-size:13px;margin:8px 0 0}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:right}}
th:first-child,td:first-child{{text-align:left}} th{{color:var(--mut);font-weight:600}} h2{{margin:28px 0 12px}}
.note{{background:var(--card);border-left:4px solid var(--acc);padding:12px 16px;border-radius:6px;color:var(--mut);font-size:14px}}
</style></head><body>
<header><h1>Mobile Money Fraud Detection</h1>
<p>Time-aware fraud scoring on the PaySim log (6.36M transactions, 30 days). Model {html.escape(m['meta']['model_version'])}, trained {html.escape(m['meta']['trained_at'][:10])}.</p></header>
<main>
<div class="kpis">{kpis}</div>
<p class="note"><b>Read this first.</b> PaySim is a simulator: its fraud leaves a deterministic footprint in the account balances, so the full model is near-perfect.
The ablation table shows the harder, more realistic situation without balance features (PR-AUC {next(a['pr_auc'] for a in m['ablation'] if a['feature_set'].startswith('No balance')):.2f}).
Test period: {sp['test']['rows']:,} transactions, {sp['test']['frauds']:,} frauds ({sp['test']['fraud_rate']*100:.2f}%), versus {sp['train']['fraud_rate']*100:.2f}% in training.</p>
<h2>Models on the test period (steps 601-743)</h2>
<div class="card tw"><table><tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{rows}</table></div>
<h2>Ablation: contribution of feature groups</h2>
<div class="card tw"><table><tr><th>Feature set</th><th>#</th><th>PR-AUC</th><th>ROC-AUC</th></tr>{abl}</table></div>
<h2>Analyst review budget</h2>
<div class="card tw"><table><tr><th>Budget (% of traffic)</th><th>Alerts</th><th>Precision</th><th>Recall</th><th>Value protected</th></tr>{bud}</table></div>
<h2>Time-series facts</h2>
<div class="card tw"><table><tr><th>Indicator</th><th>Value</th></tr>
<tr><td>Autocorrelation at 24 h, legitimate volume</td><td>{ts['legit_acf_lag24']:.2f}</td></tr>
<tr><td>Autocorrelation at 24 h, fraud count</td><td>{ts['fraud_acf_lag24']:.2f}</td></tr>
<tr><td>Coefficient of variation, legit / fraud per hour</td><td>{ts['legit_per_hour_cv']:.2f} / {ts['fraud_per_hour_cv']:.2f}</td></tr>
<tr><td>Legit volume per hour, first week vs last week</td><td>{ts['legit_volume_first_week']:,.0f} vs {ts['legit_volume_last_week']:,.0f}</td></tr>
<tr><td>Fraud rate, steps 1-500 vs last week</td><td>{ts['fraud_rate_train_period']*100:.2f}% vs {ts['fraud_rate_last_week']*100:.2f}%</td></tr></table></div>
<h2>Charts</h2><div class="grid">{figs}</div>
</main></body></html>"""
    out = Path(out_path) if out_path else rdir / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    return out
