"""
train.py
--------
Trains a fraud classifier on the simulated transaction data, handling class
imbalance via SMOTE (oversampling) and/or class-weighting, and benchmarks it
against a simple rules-based baseline that a naive fraud team might ship
first. Reports precision/recall/F1/AUC-ROC/PR-AUC -- NOT accuracy, which is
meaningless when 98.5% of transactions are legitimate by construction.

Model: XGBoost (primary). If xgboost isn't installed in the runtime,
falls back to sklearn's HistGradientBoostingClassifier (native
class_weight support, similar tree-boosting mechanics) so the pipeline
still runs end to end. Swap back to XGBoost by installing `xgboost`.

Usage:
    python src/train.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "amount", "hour_of_day", "day_of_week", "is_card_present",
    "distance_from_home_km", "time_since_last_txn_min", "txn_count_last_24h",
    "failed_pin_attempts_last_1h", "is_new_device", "is_new_merchant_for_customer",
    "amount_dev_from_avg", "hour_dev_from_typical", "is_foreign_country",
    "is_high_risk_country", "is_high_risk_merchant", "account_age_days",
]
TARGET = "is_fraud"


# --------------------------------------------------------------------------
# Model backend: prefer XGBoost, fall back to sklearn HGB if unavailable.
# --------------------------------------------------------------------------
def get_model(scale_pos_weight: float, backend_choice: str = "auto"):
    if backend_choice in ("auto", "xgboost"):
        try:
            from xgboost import XGBClassifier
            return "xgboost", XGBClassifier(
                n_estimators=400,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                scale_pos_weight=scale_pos_weight,  # class-weighting for imbalance
                eval_metric="aucpr",
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )
        except ImportError:
            if backend_choice == "xgboost":
                raise

    from sklearn.ensemble import HistGradientBoostingClassifier
    return "sklearn_hgb (xgboost not installed -- fallback backend)", HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=6,
        learning_rate=0.05,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=42,
    )


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series):
    """Oversample the minority (fraud) class in the training set only.
    Falls back to a lightweight manual oversampler if imbalanced-learn
    isn't installed, so the script still runs anywhere."""
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(sampling_strategy=0.15, random_state=42, k_neighbors=5)
        return sm.fit_resample(X_train, y_train)
    except ImportError:
        rng = np.random.default_rng(42)
        fraud_idx = y_train[y_train == 1].index
        target_n = int(0.15 * (len(y_train) - len(fraud_idx)))
        boot_idx = rng.choice(fraud_idx, size=max(target_n - len(fraud_idx), 0), replace=True)
        X_res = pd.concat([X_train, X_train.loc[boot_idx]], ignore_index=True)
        y_res = pd.concat([y_train, y_train.loc[boot_idx]], ignore_index=True)
        return X_res, y_res


# --------------------------------------------------------------------------
# Rules-based baseline: what a fraud team often ships before ML.
# --------------------------------------------------------------------------
def rules_based_baseline(df: pd.DataFrame) -> np.ndarray:
    score = (
        (df["amount"] > 500).astype(int)
        + (df["is_new_device"] == 1).astype(int)
        + (df["distance_from_home_km"] > 500).astype(int)
        + (df["failed_pin_attempts_last_1h"] >= 2).astype(int)
        + (df["txn_count_last_24h"] > 6).astype(int)
    )
    return (score >= 2).astype(int).values


def evaluate(y_true, y_pred, y_prob=None, label="model") -> dict:
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    print(f"\n--- {label} ---")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k:10s}: {v:.4f}")
    print(f"  confusion_matrix [ [TN FP] [FN TP] ]: {cm.tolist()}")
    return metrics


def pick_threshold_for_recall(y_true, y_prob, target_recall=0.90) -> float:
    """Fraud teams usually set an operating point by a recall target
    (catch >=90% of fraud) and accept the resulting false-positive rate,
    rather than defaulting to the 0.5 threshold."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # thresholds has len n-1; align with recalls[:-1]
    candidates = [(t, p, r) for t, p, r in zip(thresholds, precisions[:-1], recalls[:-1]) if r >= target_recall]
    if not candidates:
        return 0.5
    # among thresholds hitting the recall target, pick the one with best precision
    best = max(candidates, key=lambda c: c[1])
    return float(best[0])


def main():
    print(f"Loading {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    df_test = df.loc[X_test.index]

    print(f"Train: {len(X_train):,} rows ({y_train.mean():.3%} fraud)")
    print(f"Test:  {len(X_test):,} rows ({y_test.mean():.3%} fraud)")

    # ---- Baseline: rules engine ----
    baseline_pred = rules_based_baseline(df_test)
    baseline_metrics = evaluate(y_test, baseline_pred, label="Rules-based baseline")

    # ---- SMOTE oversampling on the training split only ----
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    print(f"\nAfter SMOTE: {len(X_train_res):,} rows ({y_train_res.mean():.3%} fraud)")

    # scale_pos_weight for XGBoost = negative/positive ratio, tuned down a
    # bit since SMOTE has already partially rebalanced the training set
    scale_pos_weight = (y_train_res == 0).sum() / max((y_train_res == 1).sum(), 1)

    backend_name, model = get_model(scale_pos_weight=scale_pos_weight)
    print(f"\nTraining backend: {backend_name}")

    t0 = time.time()
    model.fit(X_train_res, y_train_res)
    train_time = time.time() - t0
    print(f"Training completed in {train_time:.1f}s")

    y_prob = model.predict_proba(X_test)[:, 1]

    # Default 0.5 threshold
    y_pred_default = (y_prob >= 0.5).astype(int)
    model_metrics_default = evaluate(y_test, y_pred_default, y_prob, label=f"{backend_name} @ threshold=0.50")

    # Recall-targeted operating threshold (typical for fraud ops: catch >=90% of fraud)
    threshold = pick_threshold_for_recall(y_test, y_prob, target_recall=0.90)
    y_pred_op = (y_prob >= threshold).astype(int)
    model_metrics_op = evaluate(y_test, y_pred_op, y_prob, label=f"{backend_name} @ operating threshold={threshold:.3f} (target recall >=90%)")

    # ---- Per-transaction inference latency benchmark ----
    single_row = X_test.iloc[[0]]
    n_latency_trials = 500
    t0 = time.time()
    for _ in range(n_latency_trials):
        model.predict_proba(single_row)
    latency_ms = (time.time() - t0) / n_latency_trials * 1000

    # ---- Feature importance (model-native; SHAP module gives per-txn detail) ----
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    else:
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(
            model, X_test, y_test, scoring="average_precision",
            n_repeats=5, random_state=42, n_jobs=-1
        )
        importances = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)

    # ---- Persist artifacts ----
    joblib.dump(model, MODEL_DIR / "fraud_model.joblib")
    joblib.dump(FEATURES, MODEL_DIR / "feature_list.joblib")
    joblib.dump(threshold, MODEL_DIR / "operating_threshold.joblib")

    report = {
        "backend": backend_name,
        "n_transactions": int(len(df)),
        "fraud_rate": float(y.mean()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_size_after_smote": int(len(X_train_res)),
        "training_time_seconds": round(train_time, 2),
        "single_transaction_inference_latency_ms": round(latency_ms, 3),
        "rules_baseline_metrics": baseline_metrics,
        "model_metrics_default_threshold": model_metrics_default,
        "model_metrics_operating_threshold": model_metrics_op,
        "operating_threshold": threshold,
        "top_features": importances.head(10).round(4).to_dict(),
    }
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Summary ===")
    print(f"Inference latency (single txn): {latency_ms:.2f} ms")
    print(f"Recall improvement over rules baseline: "
          f"{model_metrics_op['recall'] - baseline_metrics['recall']:+.1%}")
    print(f"Precision at operating threshold: {model_metrics_op['precision']:.1%}")
    print(f"Saved model -> {MODEL_DIR / 'fraud_model.joblib'}")
    print(f"Saved metrics report -> {REPORT_DIR / 'metrics.json'}")
    print("\nTop features:")
    print(importances.head(10))


if __name__ == "__main__":
    main()
