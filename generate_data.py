"""
generate_data.py
-----------------
Simulates a realistic credit-card / e-commerce transaction dataset with a
~1-2% fraud rate. Fraud is not random noise -- it's generated from a mixture
of "fraud archetypes" (card testing, account takeover, geo-mismatch,
late-night high-value bursts) so that a model trained on it, and SHAP
explanations pulled from it, both tell a coherent story.

Output: data/transactions.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_TRANSACTIONS = 80_000
FRAUD_RATE = 0.015  # ~1.5%

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "restaurant", "fuel",
    "online_retail", "utilities", "entertainment", "jewelry", "crypto_exchange"
]
# categories fraudsters disproportionately hit
HIGH_RISK_CATEGORIES = {"electronics", "online_retail", "jewelry", "crypto_exchange"}

COUNTRIES = ["US", "GB", "CA", "DE", "FR", "IN", "BR", "NG", "RU", "CN", "AU", "SG"]
HIGH_RISK_COUNTRIES = {"NG", "RU"}  # purely synthetic risk labels for simulation purposes


def make_customer_base(n_customers: int) -> pd.DataFrame:
    """Each customer has a stable 'home profile' -- typical spend, home country,
    typical hour of activity -- so we can later measure deviation from it."""
    return pd.DataFrame({
        "customer_id": np.arange(n_customers),
        "home_country": RNG.choice(COUNTRIES, size=n_customers, p=_country_probs()),
        "avg_amount": np.clip(RNG.lognormal(mean=3.6, sigma=0.7, size=n_customers), 5, 2000),
        "typical_hour": RNG.integers(7, 23, size=n_customers),
        "account_age_days": RNG.integers(15, 3650, size=n_customers),
        "card_present_rate": RNG.beta(6, 2, size=n_customers),  # most txns are card-present historically
    })


def _country_probs():
    # weight toward a handful of "home" markets
    base = np.array([25, 12, 8, 8, 8, 10, 6, 3, 4, 6, 5, 5], dtype=float)
    return base / base.sum()


def simulate(n_transactions: int = N_TRANSACTIONS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_customers = max(2000, n_transactions // 12)
    customers = make_customer_base(n_customers)

    cust_idx = RNG.integers(0, n_customers, size=n_transactions)
    txns = customers.iloc[cust_idx].reset_index(drop=True)

    txns["transaction_id"] = np.arange(n_transactions)
    txns["is_fraud"] = 0

    n_fraud = int(n_transactions * fraud_rate)
    fraud_idx = RNG.choice(n_transactions, size=n_fraud, replace=False)
    txns.loc[fraud_idx, "is_fraud"] = 1

    # ---- Base (legitimate-pattern) features, generated for everyone first ----
    txns["amount"] = RNG.lognormal(mean=np.log(txns["avg_amount"] + 1), sigma=0.35)
    txns["hour_of_day"] = np.clip(
        RNG.normal(loc=txns["typical_hour"], scale=2.5).round().astype(int) % 24, 0, 23
    )
    txns["day_of_week"] = RNG.integers(0, 7, size=n_transactions)
    txns["merchant_category"] = RNG.choice(MERCHANT_CATEGORIES, size=n_transactions)
    txns["transaction_country"] = txns["home_country"]
    txns["is_card_present"] = (RNG.random(n_transactions) < txns["card_present_rate"]).astype(int)
    txns["distance_from_home_km"] = np.abs(RNG.normal(5, 8, size=n_transactions)).round(1)
    txns["time_since_last_txn_min"] = np.abs(RNG.exponential(180, size=n_transactions)).round(1)
    txns["txn_count_last_24h"] = RNG.poisson(2.2, size=n_transactions)
    txns["failed_pin_attempts_last_1h"] = np.zeros(n_transactions, dtype=int)
    txns["is_new_device"] = (RNG.random(n_transactions) < 0.05).astype(int)
    txns["is_new_merchant_for_customer"] = (RNG.random(n_transactions) < 0.35).astype(int)

    # ---- Overwrite fraud rows with one of several fraud archetypes ----
    fraud_mask = txns["is_fraud"] == 1
    fraud_rows = txns.index[fraud_mask].to_numpy()
    archetype = RNG.choice(
        ["card_testing", "account_takeover", "geo_mismatch", "late_night_burst"],
        size=len(fraud_rows), p=[0.30, 0.25, 0.25, 0.20]
    )

    for arch, idx in zip(archetype, fraud_rows):
        if arch == "card_testing":
            # many small, rapid-fire transactions to validate a stolen card
            txns.loc[idx, "amount"] = RNG.uniform(0.5, 5.0)
            txns.loc[idx, "time_since_last_txn_min"] = RNG.uniform(0.1, 3.0)
            txns.loc[idx, "txn_count_last_24h"] = RNG.integers(8, 40)
            txns.loc[idx, "is_card_present"] = 0
            txns.loc[idx, "is_new_merchant_for_customer"] = 1
            txns.loc[idx, "merchant_category"] = RNG.choice(list(HIGH_RISK_CATEGORIES))

        elif arch == "account_takeover":
            # new device, failed pin attempts, then a large purchase
            txns.loc[idx, "is_new_device"] = 1
            txns.loc[idx, "failed_pin_attempts_last_1h"] = RNG.integers(2, 6)
            txns.loc[idx, "amount"] = RNG.uniform(300, 3000)
            txns.loc[idx, "is_card_present"] = 0
            txns.loc[idx, "merchant_category"] = RNG.choice(list(HIGH_RISK_CATEGORIES))

        elif arch == "geo_mismatch":
            # transaction country far from customer's home country/typical hour
            txns.loc[idx, "transaction_country"] = RNG.choice(
                [c for c in COUNTRIES if c not in HIGH_RISK_COUNTRIES] + list(HIGH_RISK_COUNTRIES) * 3
            )
            txns.loc[idx, "distance_from_home_km"] = RNG.uniform(2000, 15000)
            txns.loc[idx, "amount"] = RNG.uniform(100, 1500)
            txns.loc[idx, "is_new_device"] = RNG.choice([0, 1], p=[0.4, 0.6])

        else:  # late_night_burst
            txns.loc[idx, "hour_of_day"] = RNG.integers(0, 5)
            txns.loc[idx, "amount"] = RNG.uniform(200, 2500)
            txns.loc[idx, "txn_count_last_24h"] = RNG.integers(4, 12)
            txns.loc[idx, "time_since_last_txn_min"] = RNG.uniform(1, 20)
            txns.loc[idx, "is_new_merchant_for_customer"] = 1

    # ---- Realism pass: real fraud signals are noisy, not perfectly separable ----
    # 1) Blur a fraction of fraud cases so they look almost normal (fraudsters adapt).
    subtle_idx = RNG.choice(fraud_rows, size=int(0.35 * len(fraud_rows)), replace=False)
    txns.loc[subtle_idx, "amount"] = txns.loc[subtle_idx, "avg_amount"] * RNG.uniform(0.8, 1.3, size=len(subtle_idx))
    txns.loc[subtle_idx, "distance_from_home_km"] = np.abs(RNG.normal(20, 40, size=len(subtle_idx)))
    txns.loc[subtle_idx, "is_new_device"] = RNG.choice([0, 1], size=len(subtle_idx), p=[0.7, 0.3])
    txns.loc[subtle_idx, "failed_pin_attempts_last_1h"] = 0
    txns.loc[subtle_idx, "txn_count_last_24h"] = RNG.poisson(2.5, size=len(subtle_idx))

    # 2) Give a slice of *legitimate* transactions fraud-like traits (false-positive
    #    territory: travelers, big legit purchases, new phones) so precision has to be earned.
    legit_idx = txns.index[~fraud_mask].to_numpy()
    hard_negative_idx = RNG.choice(legit_idx, size=int(0.04 * len(legit_idx)), replace=False)
    half = len(hard_negative_idx) // 2
    travelers, big_spenders = hard_negative_idx[:half], hard_negative_idx[half:]
    txns.loc[travelers, "transaction_country"] = RNG.choice(COUNTRIES, size=len(travelers))
    txns.loc[travelers, "distance_from_home_km"] = RNG.uniform(500, 9000, size=len(travelers))
    txns.loc[travelers, "is_new_device"] = RNG.choice([0, 1], size=len(travelers), p=[0.6, 0.4])
    txns.loc[big_spenders, "amount"] = txns.loc[big_spenders, "avg_amount"] * RNG.uniform(3, 8, size=len(big_spenders))
    txns.loc[big_spenders, "is_new_merchant_for_customer"] = 1
    txns.loc[big_spenders, "merchant_category"] = RNG.choice(list(HIGH_RISK_CATEGORIES), size=len(big_spenders))

    # 3) General measurement noise everywhere (sensors/timestamps aren't perfectly clean).
    txns["distance_from_home_km"] += np.abs(RNG.normal(0, 3, size=n_transactions))
    txns["txn_count_last_24h"] = np.clip(
        txns["txn_count_last_24h"] + RNG.integers(-1, 2, size=n_transactions), 0, None
    )

    # ---- Derived / engineered features (also useful for SHAP narratives) ----
    txns["amount_dev_from_avg"] = (txns["amount"] - txns["avg_amount"]) / (txns["avg_amount"] + 1e-6)
    txns["hour_dev_from_typical"] = (txns["hour_of_day"] - txns["typical_hour"]).abs()
    txns["is_foreign_country"] = (txns["transaction_country"] != txns["home_country"]).astype(int)
    txns["is_high_risk_country"] = txns["transaction_country"].isin(HIGH_RISK_COUNTRIES).astype(int)
    txns["is_high_risk_merchant"] = txns["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)
    txns["amount"] = txns["amount"].round(2)

    txns = txns.sample(frac=1.0, random_state=7).reset_index(drop=True)  # shuffle
    return txns


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    df = simulate()
    out_path = out_dir / "transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} transactions -> {out_path}")
    print(f"Fraud rate: {df['is_fraud'].mean():.4%}  ({df['is_fraud'].sum():,} fraud / {len(df):,} total)")
    print(df.groupby("is_fraud")[["amount", "distance_from_home_km", "txn_count_last_24h"]].mean())
