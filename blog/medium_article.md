# Catching Mobile-Money Fraud in Under a Millisecond (and Why My 99.99% Score Doesn't Impress Me)

*How I rebuilt a fraud-detection notebook into a time-aware, real-time system, and what an honest evaluation looks like when the dataset is too easy.*

**Tags:** machine learning, fraud detection, fintech, time series, XGBoost, FastAPI, MLOps

---

In mobile money, a fraudster has about five minutes. They take over a wallet, push everything out with a `TRANSFER`, and withdraw it with a `CASH_OUT` at an agent. After that, the money is gone.

I started from a popular open notebook that detects this kind of fraud on the PaySim dataset. It reports around 99% "accuracy" with a random train/test split on a 100,000-row sample. Those numbers look great, and they tell you very little about whether the model would work in production.

So I rebuilt it as a system: a data pipeline, a time-series analysis, a feature engine shared between training and serving, a temporal evaluation, a REST API and a dashboard. This article walks through the decisions that mattered, including the ones that didn't work.

## The data in one paragraph

PaySim simulates one month (743 hourly steps) of mobile-money activity: 6.36 million transactions, 8,213 of them fraudulent (0.13%). Every fraud is a `TRANSFER` or a `CASH_OUT`, so the model only needs to score those two types, 2.77 million rows. I streamed the 490 MB CSV in chunks, hashed account names to integers and cached the result as parquet. The whole thing fits in about 1.5 GB of RAM.

## Mistake number one: a random split

With a random split, the model trains on transactions from hour 700 and is tested on transactions from hour 300. In production you never get that luxury.

I split by time instead:

| Period | Hours | Fraud rate |
|---|---|---|
| Train | 1-500 | 0.21% |
| Validation | 501-600 | 1.30% |
| Test | 601-743 | 3.67% |

The fraud rate climbs from period to period. That is not a bug; it is the first finding of the time-series analysis.

## What the time series says

Aggregating by hour gives two very different curves:

- **Legitimate traffic has a strong daily rhythm.** Its autocorrelation at 24 hours is 0.75, and it peaks in the evening.
- **Fraud has no rhythm at all.** Autocorrelation at 24 hours is about zero, and it arrives at a steady ~11 per hour all month.
- **Legitimate traffic fades** after day 17 (from about 11,500 to 950 transactions per hour), while fraud keeps going. The fraud share of traffic drifts from ~0.06% to 1-3% and more.

Two consequences:

1. **The hour of the day is a feature.** Fraud at 3 a.m. is much more suspicious than at 6 p.m. Adding only `hour_of_day` and a night flag to type and amount lifts test PR-AUC from 0.19 to 0.52.
2. **Thresholds drift.** A threshold tuned in week two means something different in week four. You monitor the alert rate, not just the AUC.

## One feature engine, two uses

The classic way to get burned in production is training/serving skew: the features you computed in a notebook are not the ones your API computes. I wrote a single `OnlineFeatureEngine` that keeps O(1) state per recipient account (count, last seen, and exponentially decayed count and amount with a 24-hour half-life). It is replayed over history to build the training set and called one transaction at a time by the API.

Because everything is causal (an event only sees the past), the replay of the test period through the API produces scores **identical** to the batch pipeline. Maximum difference: 0.0.

## The result, and why I distrust it

On the untouched test period:

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| XGBoost | 0.99999 | 100% | 99.94% |
| Random Forest | 1.0000 | 100% | 100% |
| Logistic Regression | 0.930 | 95.9% | 69.8% |
| Simulator's own rule (`isFlaggedFraud`) | 0.042 | 100% | 0.5% |

XGBoost catches 1,599 of 1,600 frauds with zero false alerts, and scores a transaction in **0.17 ms** on average (p95 0.33 ms) on one CPU core. The single miss is a zero-amount cash-out, which moves no money.

That should make you suspicious, and it made me suspicious. So I ran an ablation.

## The ablation that keeps me honest

PaySim fraud leaves a near-deterministic footprint in the balances: the sender is emptied, and the recipient's balance does not add up. Feed the model balance-reconciliation features and it is nearly perfect. Remove them and see what is left:

| Feature set | Test PR-AUC |
|---|---|
| Type + amount | 0.187 |
| + hour of day | 0.521 |
| + recipient history | 0.532 |
| Type, amount, hour and recipient history (no balances) | **0.630** |
| Type, amount + recipient balances | 0.773 |
| Everything | 1.000 |

This is the table I would show a risk committee. The headline 0.99999 says the pipeline works. The 0.63 says how hard the problem might be when balance data is unreliable, which on real systems it often is. And notice what time-awareness buys: hour of day plus recipient history together are worth +0.44 PR-AUC over type and amount alone.

## A negative result worth keeping

My first instinct was to add network-wide volume features: how many transactions happened in the last hour, relative to the 24-hour average. They looked sensible. Under a temporal split they were harmful: PR-AUC dropped from 0.532 to 0.360.

The reason is the volume collapse I mentioned earlier. In this dataset low volume correlates with a higher fraud *share*, so the model learned "quiet network means fraud", which separates time periods rather than fraudsters. I left the features in the code, disabled, with a comment explaining why. Documenting what failed saves the next person a day.

## Turning a model into an alert policy

Metrics are not decisions. Two things made the output usable:

- **A validation-chosen threshold.** I pick the F1-best threshold among those with at least 90% validation precision. Picking the pure max-recall point lands exactly on the lowest-scored fraud, which is fragile.
- **An alert-budget table.** If analysts can review 3% of traffic, the top-ranked 3% already protects about 80% of the fraudulent *value*, because large frauds rank first. At 4% it protects all of it. This is the number operations teams actually plan around.

## Serving it

The API is FastAPI. `POST /score` returns the score, an alert flag, a risk level and, on request, the top three factors behind the score (from XGBoost's native contributions), so an analyst sees "sender emptied, recipient not credited" instead of a bare number.

```bash
curl -s -X POST "localhost:8000/score?explain=true" -H "content-type: application/json" -d '{
  "step": 744, "type": "TRANSFER", "amount": 181000,
  "oldbalanceOrg": 181000, "newbalanceOrig": 0,
  "nameDest": "C553264065", "oldbalanceDest": 0, "newbalanceDest": 0}'
```

There is a Dockerfile, a health check, 13 automated tests and a self-contained HTML dashboard. One deliberate constraint: the recipient state lives in process memory, so the service runs a single worker. Scaling out means moving that state to Redis, and I documented how.

## What I would do next

- Move recipient state to Redis and process events partitioned by recipient.
- Add drift monitoring (PSI on features and scores, control charts on the alert rate).
- Use real fraud and false-alert costs to set the threshold.
- Add graph features such as recipient fan-in and TRANSFER-to-CASH_OUT chains.
- Re-run the ablation on real operator data. That is the only number that matters.

## Takeaways

1. **Split by time.** A random split is a lie in any time-ordered problem.
2. **Report PR-AUC and alert budgets**, not accuracy. At 0.13% prevalence, predicting "never fraud" is 99.87% accurate.
3. **Use one feature code path** for training and serving, and test that it gives identical scores.
4. **Run an ablation** before you believe a near-perfect number. It tells you where the signal really comes from.
5. **Keep your negative results.** They are the cheapest documentation you will ever write.

*The code, tests, dashboard and documentation are in the repository. The dataset is the Kaggle PaySim simulation (E. Lopez-Rojas et al.); results on simulated data should not be read as production performance.*
