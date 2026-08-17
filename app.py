"""
Streamlit dashboard simulating a fraud-analyst review queue:
  - Flagged transactions ranked by risk score
  - Per-transaction SHAP-style waterfall explaining the flag
  - Analyst feedback UI (confirm / overturn) logged for retraining

Run:
    streamlit run dashboard/app.py
"""
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explain import FraudExplainer  # noqa: E402

st.set_page_config(page_title="Fraud Review Queue", layout="wide")

FEEDBACK_LOG = ROOT / "reports" / "analyst_feedback.csv"


@st.cache_resource
def load_explainer():
    return FraudExplainer()


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "transactions.csv")
    return df


def score_all(_explainer, df: pd.DataFrame) -> pd.DataFrame:
    X = df[_explainer.features]
    scores = _explainer.predict_proba(X)
    out = df.copy()
    out["risk_score"] = scores
    out["flagged"] = out["risk_score"] >= _explainer.threshold
    return out


def waterfall_chart(top_features: list[dict], base_rate: float):
    features = [f["feature"] for f in top_features][::-1]
    labels = [f["label"] for f in top_features][::-1]
    contribs = [f["contribution"] for f in top_features][::-1]
    colors = ["#d62728" if c > 0 else "#2ca02c" for c in contribs]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(labels, contribs, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (→ increases fraud risk)")
    ax.set_title("Why this transaction was flagged", fontsize=11)
    fig.tight_layout()
    return fig


def log_feedback(row, decision: str):
    FEEDBACK_LOG.parent.mkdir(exist_ok=True)
    entry = pd.DataFrame([{
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_id": row["transaction_id"],
        "model_flagged": row["flagged"],
        "model_risk_score": row["risk_score"],
        "analyst_decision": decision,
        "analyst_id": "analyst_demo",
        "notes": "",
    }])
    header = not FEEDBACK_LOG.exists()
    entry.to_csv(FEEDBACK_LOG, mode="a", header=header, index=False)


def main():
    st.title("🔍 Fraud Review Queue")
    st.caption(
        "Transactions the model flagged as high-risk, ranked by risk score. "
        "Every flag comes with an explanation an analyst can audit before acting on it."
    )

    explainer = load_explainer()
    df = load_data()

    if "feedback_given" not in st.session_state:
        st.session_state.feedback_given = {}

    with st.spinner("Scoring transactions..."):
        scored = score_all(explainer, df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions scanned", f"{len(scored):,}")
    col2.metric("Flagged for review", f"{scored['flagged'].sum():,}")
    col3.metric("Operating threshold", f"{explainer.threshold:.3f}")
    col4.metric("Explanation engine", explainer._backend)

    st.divider()

    queue = scored[scored["flagged"]].sort_values("risk_score", ascending=False).head(50)

    left, right = st.columns([1, 1.3])

    with left:
        st.subheader(f"Review queue ({len(queue)} shown, top 50 by risk)")
        display_cols = ["transaction_id", "risk_score", "amount", "merchant_category",
                         "transaction_country", "is_new_device", "distance_from_home_km"]
        st.dataframe(
            queue[display_cols].style.format({"risk_score": "{:.3f}", "amount": "${:.2f}"}),
            height=560,
            use_container_width=True,
        )
        selected_id = st.selectbox(
            "Select a transaction to inspect", queue["transaction_id"].tolist()
        )

    with right:
        row = queue[queue["transaction_id"] == selected_id].iloc[0]
        st.subheader(f"Transaction {int(selected_id)}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk score", f"{row['risk_score']:.1%}")
        m2.metric("Amount", f"${row['amount']:.2f}")
        m3.metric("Ground truth (sim.)", "FRAUD" if row["is_fraud"] == 1 else "legitimate")

        result = explainer.explain(pd.DataFrame([row]))
        fig = waterfall_chart(result["top_features"], result["base_rate"])
        st.pyplot(fig)

        with st.expander("Raw transaction features"):
            st.json({k: row[k] for k in explainer.features})

        st.markdown("**Analyst decision**")
        b1, b2 = st.columns(2)
        already_done = st.session_state.feedback_given.get(selected_id)
        if b1.button("✅ Confirm fraud", disabled=bool(already_done), use_container_width=True):
            log_feedback(row, "confirmed_fraud")
            st.session_state.feedback_given[selected_id] = "confirmed_fraud"
            st.rerun()
        if b2.button("↩️ Overturn (false positive)", disabled=bool(already_done), use_container_width=True):
            log_feedback(row, "overturned_legitimate")
            st.session_state.feedback_given[selected_id] = "overturned_legitimate"
            st.rerun()

        if already_done:
            st.success(f"Logged: **{already_done}** — will feed the next retraining batch.")

    st.divider()
    if FEEDBACK_LOG.exists():
        st.subheader("📋 Analyst feedback log (feeds retraining)")
        fb = pd.read_csv(FEEDBACK_LOG)
        st.dataframe(fb.tail(20), use_container_width=True)
        overturned = (fb["analyst_decision"] == "overturned_legitimate").mean()
        st.caption(f"Analyst overturn rate so far: {overturned:.1%} — "
                   f"tracked as a live proxy for model precision drift.")


if __name__ == "__main__":
    main()
