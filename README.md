# Mobile Money Fraud Detection

**Time-aware, real-time fraud scoring for mobile-money transactions** - from raw logs to a REST API, with an
honest evaluation protocol (temporal split, ablations, latency and parity tests).

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![xgboost](https://img.shields.io/badge/model-XGBoost-orange)
![api](https://img.shields.io/badge/API-FastAPI-009688) ![tests](https://img.shields.io/badge/tests-13%20passing-brightgreen)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

> This project rebuilds the original *fraud-detection-for-mobile-transactions* notebook (random split, 100k-row
> subsample, plain accuracy-style scoring) into a production-style system. The original files are kept in
> [`legacy/`](legacy/) for reference.

---

## Table of contents
1. [Why this project](#why-this-project)
2. [Key results](#key-results)
3. [What is different from the original notebook](#what-is-different-from-the-original-notebook)
4. [Architecture](#architecture)
5. [Repository layout](#repository-layout)
6. [Quick start](#quick-start)
7. [API reference](#api-reference)
8. [Method in detail](#method-in-detail)
9. [Limitations and honest caveats](#limitations-and-honest-caveats)
10. [Roadmap](#roadmap)
11. [Documentation and deliverables](#documentation-and-deliverables)
12. [License and data](#license-and-data)

## Why this project
Mobile-money services move cash through phones, and fraudsters exploit that with account take-overs: drain the
victim's wallet with a `TRANSFER`, then `CASH_OUT` at an agent. Losses happen in minutes, so detection must be
**fast** (milliseconds), **precise** (analysts cannot review thousands of false alarms) and **robust over time**
(fraud patterns and traffic drift).

## Key results
All numbers below are from the **untouched test period** (hours 601-743 of the month) of the PaySim log,
after training on hours 1-500 and choosing the alert threshold on hours 501-600.

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| **XGBoost (production)** | **0.99999** | 1.0000 | 100% | 99.94% |
| Random Forest | 1.0000 | 1.0000 | 100% | 100% |
| Logistic Regression | 0.930 | 0.993 | 95.9% | 69.8% |
| Simulator rule `isFlaggedFraud` | 0.042 | 0.503 | 100% | 0.5% |

Real-time replay of the test period (43,550 transactions, 1,600 frauds), one CPU core:

| Metric | Value |
|---|---|
| Frauds alerted | 1,599 / 1,600 (the one miss is a zero-amount transaction) |
| False alerts | 0 |
| Scoring latency (mean / p95 / p99) | 0.17 ms / 0.33 ms / 0.47 ms |
| Throughput | ~5,800 transactions per second |
| Batch vs streaming score difference | 0.0 (no training/serving skew) |

**Read this before celebrating.** PaySim is a simulator and its fraud leaves a near-deterministic footprint in
account balances. The honest stress test is the ablation below, which removes those balance features:

| Feature set (XGBoost, test PR-AUC) | PR-AUC |
|---|---|
| Type + amount | 0.187 |
| + hour of day (seasonality) | 0.521 |
| + recipient history (time-series) | 0.532 |
| Type, amount, hour **and** recipient history (no balances) | 0.630 |
| Type, amount + recipient balances | 0.773 |
| Full model | 1.000 |

![ablation](reports/figures/09_ablation.png)


## Architecture
```mermaid
flowchart LR
  A[PaySim CSV 6.36M rows] --> B[Chunked loader<br/>filter TRANSFER/CASH_OUT, hash accounts]
  B --> C[Feature engine<br/>static + causal time-series]
  C --> D[Temporal split<br/>train / valid / test]
  D --> E[XGBoost + baselines]
  E --> F[Threshold on validation]
  F --> G[(model + metadata)]
  G --> H[FastAPI /score]
  C -. same code path .-> H
  E --> I[Reports, figures, dashboard.html]
```

## Repository layout
```
configs/config.yaml        # paths, split, model and alerting parameters
src/momofraud/
  data.py                  # chunked loading, parquet cache, hourly aggregates, temporal split
  features.py              # stateless features + OnlineFeatureEngine (one code path)
  analysis.py              # time-series analysis: seasonality, ACF, decomposition, drift
  pipeline.py              # training, baselines, ablation, figures, model export
  evaluate.py              # PR-AUC, threshold selection, alert budgets, value protected
  scoring.py               # FraudScorer: stateful features + booster (API and replay)
  stream.py                # transaction-by-transaction replay, latency, parity
  api.py                   # FastAPI service
  dashboard.py             # single-file HTML dashboard
  cli.py                   # python -m momofraud <command>
tests/                     # 13 tests: features, metrics, API
models/                    # xgb_fraud.json + model_meta.json (shipped)
reports/                   # metrics.json, simulation.json, dashboard.html, figures/
docs/                      # technical report and user guide (Word)
blog/                      # Medium article and LinkedIn post
legacy/                    # original notebook and README
```

## Quick start
```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. data (not committed - 490 MB): https://www.kaggle.com/ntnu-testimon/paysim1
cp ~/Downloads/PS_20174392719_1491204439457_log.csv data/

# 3. full pipeline: prepare -> analyze -> train -> simulate -> dashboard   (~5 min on 1 CPU, ~2 GB RAM)
make all            # or: python -m momofraud all --data data/PS_20174392719_1491204439457_log.csv

# 4. serve
make serve          # http://localhost:8000/docs  and  /dashboard

# 5. tests
make test
```
A trained model is already included in `models/`, so you can start the API without the dataset:
```bash
PYTHONPATH=src uvicorn momofraud.api:app --port 8000
```
Docker: `docker build -t momo-fraud-api . && docker run -p 8000:8000 momo-fraud-api`

Each stage is available on its own: `prepare`, `analyze`, `train`, `simulate`, `dashboard`
(add `--quick` for a smoke test).

## API reference
`POST /score` - score one transaction. Transactions of one account population must be sent **in chronological order**
because the recipient state is updated by every call.

```bash
curl -s -X POST "http://localhost:8000/score?explain=true" -H "content-type: application/json" -d '{
  "step": 744, "type": "TRANSFER", "amount": 181000, "nameOrig": "C1305486145",
  "oldbalanceOrg": 181000, "newbalanceOrig": 0, "nameDest": "C553264065",
  "oldbalanceDest": 0, "newbalanceDest": 0}'
```
```json
{"score": 1.0, "is_alert": true, "threshold": 0.0569, "risk_level": "high", "scored": true,
 "latency_ms": 5.9, "top_factors": [{"feature": "err_orig", "value": 0.0, "contribution": 15.4}, "..."]}
```

| Endpoint | Purpose |
|---|---|
| `POST /score?explain=bool` | score one transaction, optional top-3 reason codes |
| `POST /score/batch` | up to 5,000 transactions, sorted by `step` |
| `GET /health` | status, model version, threshold, counters |
| `GET /metrics` | evaluation metrics of the deployed model |
| `GET /dashboard` | HTML dashboard |
| `GET /docs` | interactive OpenAPI documentation |

`PAYMENT`, `CASH_IN` and `DEBIT` are accepted but not scored: the data contains no fraud in those types
(`scored: false`).

## Method in detail
**Data.** PaySim simulates a month (743 hourly steps) of mobile-money activity. 6,362,620 transactions, 8,213 frauds (0.129%),
all of them `TRANSFER` or `CASH_OUT`. Account names are replaced by 64-bit hashes during loading.

**Time-series analysis** (`reports/figures/01-05`):
legitimate volume has strong daily seasonality (autocorrelation 0.75 at 24 h) while fraud arrives at a steady,
memory-less rate (autocorrelation -0.00 at 24 h; coefficient of variation 0.45 vs 1.57). Legitimate traffic fades after
day 17 (11,478 to 955 transactions per hour between the first and last week) so the fraud rate drifts from about 0.06% to 1-3%.

**Features** (17). Stateless: type, log amount, balances, reconciliation errors (`newOrig + amount - oldOrig`,
`oldDest + amount - newDest`), emptied-account flag, amount-to-balance, empty-recipient flag, hour of day, night flag.
Time-series (causal, past data only): recipient transaction count, exponentially decayed count and amount
(24 h half-life), hours since the recipient was last seen.

**Validation.** Train 1-500 (0.21% fraud), validation 501-600 (1.30%), test 601-743 (3.67%). The threshold is the F1-best
one among those reaching 90% validation precision. Metrics emphasise PR-AUC, which is the right lens at this imbalance.

**Models.** XGBoost with early stopping on the validation period (best iteration 71), Random Forest and Logistic Regression
baselines, and the simulator's own rule as a naive baseline.

**Negative result kept on purpose.** Network-wide volume features (previous-hour traffic, ratio to the 24 h mean)
cut ablation PR-AUC from 0.532 to 0.360: under a temporal split they latch onto the simulator's volume collapse. They are
implemented but disabled (`VOLUME_FEATURES`).

## Limitations 
* **Synthetic data.** Near-perfect scores reflect the simulator, not real-world difficulty. Expect far lower numbers on
  production data and re-run the ablation there.
* **Dataset artefacts**: day 3 and the last day have unusual fraud shares, and one fraud has amount 0. Fraud arrival is
  uniform in time by construction, which makes `hour_of_day` unusually informative.
* **Single simulated month**: no long-horizon drift test, no adversarial adaptation.
* **Sender history not used**: almost every `nameOrig` appears once in PaySim. In production add sender-side features.
* **In-memory recipient state**: one API worker keeps the state; scaling out needs a shared store such as Redis (see the technical report).
* **Labels** are immediate in the simulation; real chargebacks arrive late, so retraining needs delayed-label handling.

## Roadmap
- Redis-backed feature store and multi-worker serving
- Drift monitoring (PSI on features and score, alert-rate control charts)
- Cost-sensitive threshold using the real fraud/false-alert costs
- Graph features (recipient fan-in, TRANSFER -> CASH_OUT chains)
- Evaluation on the other two datasets shipped in the original archive (MoMTSim, synthetic mobile money)

## Documentation and deliverables
* `docs/Technical_Report.docx` - aims, design, deployment, operations (for the tech team)
* `docs/User_Guide.docx` - how analysts and operators use the dashboard and API
* `blog/medium_article.md`, `blog/linkedin_post.md`
* `reports/dashboard.html` - open in any browser

## License and data
Code: MIT (see `LICENSE`).

Data: Kaggle PaySim (E. Lopez-Rojas et al.), not redistributed here.
