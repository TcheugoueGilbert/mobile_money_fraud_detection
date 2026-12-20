🚨 My fraud model scored 99.999% PR-AUC. I don't trust it. Here's why that's the interesting part.

I rebuilt an open mobile-money fraud notebook (PaySim, 6.36M transactions) into a real-time system, and tried to evaluate it honestly:

✅ Temporal split instead of a random one (train hours 1-500, test hours 601-743)
✅ Time-series features: hour-of-day seasonality + causal recipient history
✅ ONE feature engine for training and serving: streaming vs batch scores differ by 0.0
✅ 0.17 ms average scoring latency on one CPU core (p95 0.33 ms)
✅ FastAPI service with reason codes, Docker, 13 tests, HTML dashboard

The headline: XGBoost catches 1,599 of 1,600 frauds with zero false alerts.

The reality check: PaySim frauds leave a near-perfect trace in account balances. Remove the balance features and PR-AUC falls to 0.63. Hour of day alone takes it from 0.19 to 0.52, because legitimate traffic has a daily rhythm (autocorrelation 0.75 at 24h) and fraud doesn't (≈0).

Also learned:
• Network-volume features looked smart and hurt (0.53 → 0.36). They learned the simulator's volume collapse, not fraud.
• Fraud prevalence drifted from 0.06% to 1-3%+, so thresholds need monitoring, not a one-time tune.
• Reviewing just 3% of traffic protected ~80% of fraudulent value.

Near-perfect numbers on synthetic data prove the pipeline works. They don't prove the problem is easy. Ablations tell you which one you're looking at.

📝 Full write-up (Medium) + code + docs: [link]

What's your go-to check before you believe a model score that looks too good?

#MachineLearning #FraudDetection #FinTech #MobileMoney #TimeSeries #XGBoost #MLOps #DataScience
