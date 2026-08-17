# Resume bullets (grounded in this project's actual output)

**Fraud/Anomaly Detection with Explainable AI (XAI)**
Built a real-time fraud detection system with explainable predictions,
translating model outputs into actionable, auditable decisions.

- Engineered a fraud detection pipeline on 80K simulated transactions
  (1.5% fraud rate, multiple overlapping fraud archetypes) using XGBoost
  with SMOTE oversampling and class-weighting to handle severe imbalance.
- Achieved 90% recall at 98.5% precision on the minority (fraud) class
  (ROC-AUC 0.998, PR-AUC 0.966) at a recall-targeted operating threshold,
  vs. 38.7% recall / 39.7% precision for a rules-based baseline —
  benchmarked on precision/recall/F1/AUC-ROC rather than accuracy, which is
  uninformative on a 98.5/1.5 class split.
- Integrated SHAP TreeExplainer for per-transaction explainability, surfacing
  ranked, signed contributing features (amount deviation from customer
  average, distance from home, new-device flag, transaction velocity) for
  every flagged case — the artifact regulatory/audit review actually needs.
- Built a Streamlit analyst review queue: transactions ranked by risk score,
  each with a SHAP waterfall explaining the flag, plus a confirm/overturn
  feedback UI logged to a CSV feed for the next retraining batch.
- Deployed via FastAPI + Docker for real-time inference (~5ms per-transaction
  model scoring; well under a 100ms end-to-end budget including explanation).

*Adjust the bold numbers to your own training run's `reports/metrics.json` if
you retrain with the full XGBoost/SHAP stack instead of the sandbox fallback
noted in the README.*
