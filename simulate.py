"""
A/B Test Project 1 — E-commerce Pricing
=========================================
Stage 2: Simulate Experiment Data

Key concepts:
  - Random assignment: each user is independently assigned to control/treatment
  - Bernoulli trial: each user either converts (1) or doesn't (0)
  - Realistic noise: true conversion rates vary around the expected values
  - Session data: timestamps, device type, traffic source — real-world richness
  - Seed: fixing numpy random seed = reproducible results

We simulate 4,420 users (the number design.py calculated we need).
Each user gets: group, converted (0/1), revenue, device, source, timestamp.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path(__file__).parent
np.random.seed(42)   # reproducible — same results every run


def load_config():
    config_path = BASE_DIR / "design_config.json"
    with open(config_path) as f:
        return json.load(f)


def simulate_experiment(config):
    n          = config["n_per_group"]       # users per group
    p_control  = config["baseline_cvr"]      # 5% control conversion rate
    p_treat    = config["expected_cvr"]      # 7% treatment conversion rate
    price_ctrl = config["price_control"]     # $99
    price_trt  = config["price_treat"]       # $89.10
    days       = config["duration_days"]     # 9 days

    print(f"\n{'='*55}")
    print("A/B TEST SIMULATE — E-commerce Pricing")
    print(f"{'='*55}")
    print(f"  Simulating {n*2:,} users over {days} days...")

    # ── Assign groups ────────────────────────────────────────────────────────
    # 50/50 random split — this is the core of A/B testing
    # In production: use a hash of user_id for deterministic assignment
    groups = np.array(["control"] * n + ["treatment"] * n)
    np.random.shuffle(groups)   # randomize order (simulates arrival order)

    # ── Simulate conversions (Bernoulli trials) ───────────────────────────────
    # Each user independently converts with probability p_control or p_treat
    # This is a coin flip — heads = bought, tails = didn't buy
    converted = np.where(
        groups == "control",
        np.random.binomial(1, p_control, n * 2),   # control users
        np.random.binomial(1, p_treat,   n * 2),   # treatment users
    )

    # ── Calculate revenue per user ────────────────────────────────────────────
    # Only converted users generate revenue
    # Add small price variation (±$2) to simulate coupons, rounding, etc.
    revenue = np.where(
        converted == 1,
        np.where(
            groups == "control",
            price_ctrl + np.random.normal(0, 2, n * 2),
            price_trt  + np.random.normal(0, 2, n * 2),
        ),
        0.0
    )
    revenue = np.maximum(revenue, 0)   # no negative revenue

    # ── Simulate session metadata ─────────────────────────────────────────────
    # Real A/B tests capture this — useful for segment analysis
    devices = np.random.choice(
        ["mobile", "desktop", "tablet"],
        size=n * 2,
        p=[0.55, 0.38, 0.07]      # realistic 2024 device split
    )
    sources = np.random.choice(
        ["organic", "paid_search", "email", "social", "direct"],
        size=n * 2,
        p=[0.30, 0.25, 0.20, 0.15, 0.10]
    )

    # ── Simulate timestamps (spread over test duration) ───────────────────────
    start_date = datetime(2026, 5, 1)
    timestamps = [
        start_date + timedelta(
            days=np.random.uniform(0, days),
            hours=np.random.uniform(0, 24)
        )
        for _ in range(n * 2)
    ]

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = pd.DataFrame({
        "user_id":    range(1, n * 2 + 1),
        "group":      groups,
        "converted":  converted,
        "revenue":    revenue.round(2),
        "device":     devices,
        "source":     sources,
        "timestamp":  timestamps,
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Summary stats ─────────────────────────────────────────────────────────
    ctrl  = df[df["group"] == "control"]
    treat = df[df["group"] == "treatment"]

    ctrl_cvr  = ctrl["converted"].mean()
    treat_cvr = treat["converted"].mean()
    ctrl_rev  = ctrl["revenue"].sum()
    treat_rev = treat["revenue"].sum()

    print(f"\n  OBSERVED RESULTS:")
    print(f"  {'Group':<12} {'Users':>7} {'Converts':>9} {'CVR':>8} {'Revenue':>12}")
    print(f"  {'-'*52}")
    print(f"  {'Control':<12} {len(ctrl):>7,} {ctrl['converted'].sum():>9,} {ctrl_cvr:>7.2%} ${ctrl_rev:>11,.2f}")
    print(f"  {'Treatment':<12} {len(treat):>7,} {treat['converted'].sum():>9,} {treat_cvr:>7.2%} ${treat_rev:>11,.2f}")
    print(f"\n  Observed lift: {(treat_cvr - ctrl_cvr)/ctrl_cvr*100:+.1f}% relative")
    print(f"  Revenue diff:  ${treat_rev - ctrl_rev:+,.2f} over test period")

    # Device breakdown
    print(f"\n  CONVERSION BY DEVICE:")
    for device in ["mobile", "desktop", "tablet"]:
        sub = df[df["device"] == device]
        c   = sub[sub["group"] == "control"]["converted"].mean()
        t   = sub[sub["group"] == "treatment"]["converted"].mean()
        print(f"  {device:<10}: control={c:.2%}  treatment={t:.2%}  lift={t-c:+.2%}")

    # Save
    out = BASE_DIR / "experiment_data.csv"
    df.to_csv(out, index=False)
    print(f"\n  Saved {len(df):,} rows -> {out}")
    print(f"{'='*55}\n")

    return df


if __name__ == "__main__":
    config = load_config()
    df     = simulate_experiment(config)
