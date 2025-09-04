
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

HOME = ["RENT", "OWN", "MORTGAGE", "OTHER"]
PURPOSE = ["debt_consolidation", "small_business", "credit_card", "home_improvement", "other"]
STATES = ["CA","NY","TX","FL","IL","PA","OH","GA","NC","MI","WA","MA","NJ","VA","AZ","TN","IN","MO","MD","WI"]

def logistic(p):
    return 1/(1+np.exp(-p))

def synthesize(n: int) -> pd.DataFrame:
    annual_income = rng.lognormal(mean=11.0, sigma=0.5, size=n)  # ~ 60k median
    dti = np.clip(rng.normal(0.25, 0.1, n), 0.01, 0.95)  # debt-to-income ratio
    credit_score = np.clip(rng.normal(680, 60, n).round(), 300, 850).astype(int)
    loan_amount = rng.lognormal(mean=10.5, sigma=0.6, size=n)  # ~ 36k median
    interest_rate = np.clip(rng.normal(0.12, 0.04, n), 0.03, 0.35)  # 3% - 35%
    term_months = rng.choice([36, 60], size=n, p=[0.55, 0.45])
    employment_length = np.clip(rng.normal(5, 3, n).round(), 0, 40).astype(int)
    num_delinquencies = np.clip(rng.poisson(0.4, n), 0, 10).astype(int)
    num_open_accounts = np.clip(rng.normal(9, 3, n).round(), 1, 40).astype(int)

    home_ownership = rng.choice(HOME, size=n, p=[0.35, 0.15, 0.45, 0.05])
    purpose = rng.choice(PURPOSE, size=n, p=[0.45, 0.08, 0.25, 0.12, 0.10])
    state = rng.choice(STATES, size=n)

    # Latent linear score for default
    beta = (
        -3.0
        + 3.0 * dti
        + 0.015 * (0.35 - interest_rate) * -100  # higher rate -> higher default
        - 0.004 * (credit_score - 680)
        + 0.000005 * (loan_amount - 35000)
        - 0.000002 * (annual_income - 60000)
        + 0.04 * (term_months == 60)
        + 0.12 * (home_ownership == "RENT")
        + 0.06 * (purpose == "small_business")
        + 0.08 * (num_delinquencies >= 2)
    )
    p_default = logistic(beta)
    default = (rng.uniform(0,1,n) < p_default).astype(int)

    df = pd.DataFrame({
        "annual_income": annual_income,
        "debt_to_income": dti,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "term_months": term_months,
        "employment_length": employment_length,
        "num_delinquencies": num_delinquencies,
        "num_open_accounts": num_open_accounts,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "state": state,
        "default": default,
    })
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--out", type=str, default="data/loans.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = synthesize(args.rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape {df.shape} and default rate {df['default'].mean():.3f}")

if __name__ == "__main__":
    main()
