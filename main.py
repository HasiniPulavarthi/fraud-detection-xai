"""
FastAPI real-time fraud scoring service.

Endpoints:
  GET  /health              liveness check
  POST /score                score a single transaction, return risk + SHAP explanation
  POST /score/batch          score a list of transactions
  POST /feedback             log an analyst's confirm/overturn decision (for retraining)

Run:
    uvicorn api.main:app --reload --port 8000
"""
import sys
import time
import csv
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explain import FraudExplainer, FEATURE_DESCRIPTIONS  # noqa: E402

FEEDBACK_LOG = ROOT / "reports" / "analyst_feedback.csv"

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time, explainable fraud scoring for transactions.",
    version="1.0.0",
)

_explainer: Optional[FraudExplainer] = None


def get_explainer() -> FraudExplainer:
    global _explainer
    if _explainer is None:
        _explainer = FraudExplainer()
    return _explainer


class Transaction(BaseModel):
    transaction_id: int = Field(..., example=123456)
    amount: float = Field(..., example=482.50)
    hour_of_day: int = Field(..., ge=0, le=23, example=2)
    day_of_week: int = Field(..., ge=0, le=6, example=5)
    is_card_present: int = Field(..., ge=0, le=1, example=0)
    distance_from_home_km: float = Field(..., example=1450.0)
    time_since_last_txn_min: float = Field(..., example=3.2)
    txn_count_last_24h: int = Field(..., example=9)
    failed_pin_attempts_last_1h: int = Field(..., example=2)
    is_new_device: int = Field(..., ge=0, le=1, example=1)
    is_new_merchant_for_customer: int = Field(..., ge=0, le=1, example=1)
    amount_dev_from_avg: float = Field(..., example=4.8)
    hour_dev_from_typical: float = Field(..., example=9.0)
    is_foreign_country: int = Field(..., ge=0, le=1, example=1)
    is_high_risk_country: int = Field(..., ge=0, le=1, example=1)
    is_high_risk_merchant: int = Field(..., ge=0, le=1, example=1)
    account_age_days: int = Field(..., example=740)


class FeedbackEvent(BaseModel):
    transaction_id: int
    model_flagged: bool
    model_risk_score: float
    analyst_decision: str = Field(..., pattern="^(confirmed_fraud|overturned_legitimate)$")
    analyst_id: Optional[str] = "analyst_demo"
    notes: Optional[str] = None


@app.get("/health")
def health():
    explainer = get_explainer()
    return {
        "status": "ok",
        "explanation_backend": explainer._backend,
        "operating_threshold": explainer.threshold,
    }


@app.post("/score")
def score_transaction(txn: Transaction):
    explainer = get_explainer()
    row = pd.DataFrame([txn.dict()])

    t0 = time.perf_counter()
    result = explainer.explain(row)
    latency_ms = (time.perf_counter() - t0) * 1000

    return {
        "transaction_id": txn.transaction_id,
        "risk_score": result["risk_score"],
        "flagged": result["flagged"],
        "operating_threshold": result["operating_threshold"],
        "explanation_backend": result["explanation_backend"],
        "top_features": result["top_features"],
        "inference_latency_ms": round(latency_ms, 3),
    }


@app.post("/score/batch")
def score_batch(transactions: list[Transaction]):
    explainer = get_explainer()
    df = pd.DataFrame([t.dict() for t in transactions])
    t0 = time.perf_counter()
    results = explainer.explain_batch(df)
    latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "count": len(results),
        "total_latency_ms": round(latency_ms, 2),
        "avg_latency_ms_per_txn": round(latency_ms / max(len(results), 1), 3),
        "results": results.to_dict(orient="records"),
    }


@app.post("/feedback")
def log_feedback(event: FeedbackEvent):
    """Analyst review-queue feedback loop: confirm/overturn decisions get
    appended to a log that a retraining job can later pull as labeled data
    (fraud teams call this the 'analyst-in-the-loop' pattern)."""
    FEEDBACK_LOG.parent.mkdir(exist_ok=True)
    is_new = not FEEDBACK_LOG.exists()
    with open(FEEDBACK_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "timestamp", "transaction_id", "model_flagged", "model_risk_score",
            "analyst_decision", "analyst_id", "notes",
        ])
        if is_new:
            writer.writeheader()
        writer.writerow({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "transaction_id": event.transaction_id,
            "model_flagged": event.model_flagged,
            "model_risk_score": event.model_risk_score,
            "analyst_decision": event.analyst_decision,
            "analyst_id": event.analyst_id,
            "notes": event.notes or "",
        })
    return {"status": "logged", "transaction_id": event.transaction_id}


@app.get("/feature_descriptions")
def feature_descriptions():
    return FEATURE_DESCRIPTIONS


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
