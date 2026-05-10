"""
A/B Test Project 1 — E-commerce Pricing
=========================================
Stage 1: Experiment Design + Sample Size Calculator

Key concepts demonstrated here:
  - MDE (Minimum Detectable Effect): smallest lift worth caring about
  - Statistical Power (1-β): probability of detecting a real effect
  - Significance Level (α): how often we accept a false positive
  - Sample size formula: derived from z-scores for α and β
  - Type I Error: saying treatment works when it doesn't (false positive)
  - Type II Error: missing a real effect (false negative)

The experiment:
  Control   → regular price $99, no badge  → baseline conversion ~5%
  Treatment → sale price $89.10 (10% off) + urgency badge → expected ~7%

Question: how many users do we need before we can trust the result?
"""

import numpy as np
import json
from pathlib import Path

# Pure numpy normal distribution (replaces scipy.stats.norm.ppf)
# Using the inverse error function which is available in numpy
def norm_ppf(p):
    """Percent point function (inverse CDF) of standard normal — pure numpy."""
    # Rational approximation (Beasley-Springer-Moro algorithm)
    a = [0, -3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]
    b = [0, -5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = np.sqrt(-2*np.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p <= p_high:
        q = p - 0.5; r = q*q
        return (((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6])*q / \
               (((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1)
    else:
        q = np.sqrt(-2*np.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

BASE_DIR = Path(__file__).parent
BASE_DIR.mkdir(exist_ok=True)


# ─── Experiment parameters ────────────────────────────────────────────────────
# These are the 4 decisions you make BEFORE running the test.
# Changing them after seeing data = p-hacking (a serious sin in statistics).

BASELINE_CVR   = 0.05   # Control conversion rate (5% of visitors buy)
EXPECTED_CVR   = 0.07   # Treatment conversion rate we want to detect (7%)
ALPHA          = 0.05   # Significance level — 5% false positive rate (industry standard)
POWER          = 0.80   # Statistical power — 80% chance of detecting a real effect
PRICE_CONTROL  = 99.00  # Regular price
PRICE_TREAT    = 89.10  # Sale price (10% off)
DAILY_VISITORS = 500    # How many visitors hit the page per day


# ─── Step 1: Calculate MDE (Minimum Detectable Effect) ───────────────────────
def calc_mde(baseline, expected):
    """
    MDE = the smallest lift we want to be able to detect.
    If the true lift is smaller than MDE, we don't care — not worth shipping.

    Expressed as:
      - Absolute: 7% - 5% = 2 percentage points
      - Relative: (7% - 5%) / 5% = 40% lift
    """
    absolute_mde = expected - baseline
    relative_mde = absolute_mde / baseline
    return absolute_mde, relative_mde


# ─── Step 2: Sample size formula ─────────────────────────────────────────────
def calc_sample_size(baseline, expected, alpha=0.05, power=0.80):
    """
    The core formula every data scientist must know.

    Derived from two z-scores:
      z_alpha/2 = z-score for false positive rate (two-tailed)
      z_beta    = z-score for false negative rate (power)

    n = (z_α/2 + z_β)² × (p1(1-p1) + p2(1-p2)) / (p1 - p2)²

    Intuition:
      - Smaller effect → need more users (harder to detect)
      - Lower alpha → need more users (stricter false positive bar)
      - Higher power → need more users (less likely to miss real effects)
    """
    # z-scores from the normal distribution
    z_alpha = norm_ppf(1 - alpha / 2)   # two-tailed → divide alpha by 2
    z_beta  = norm_ppf(power)           # one-sided power

    # Pooled variance of both groups
    var1 = baseline * (1 - baseline)
    var2 = expected * (1 - expected)

    # Sample size per group
    n = ((z_alpha + z_beta) ** 2 * (var1 + var2)) / (expected - baseline) ** 2
    return int(np.ceil(n))  # always round UP — never run underpowered tests


# ─── Step 3: Calculate test duration ─────────────────────────────────────────
def calc_duration(n_per_group, daily_visitors):
    """
    Total users needed = n_per_group × 2 (control + treatment)
    Duration = total users / daily visitors
    """
    total_users = n_per_group * 2
    days        = np.ceil(total_users / daily_visitors)
    return int(days)


# ─── Step 4: Revenue impact analysis ─────────────────────────────────────────
def calc_revenue_impact(n_per_group, baseline_cvr, expected_cvr,
                        price_control, price_treat):
    """
    Even if the treatment converts better, the lower price might mean
    less total revenue. This is the real business question.

    Revenue per 1000 visitors = conversions × price
    """
    # Per group (n_per_group visitors each)
    control_revenue   = n_per_group * baseline_cvr * price_control
    treatment_revenue = n_per_group * expected_cvr * price_treat

    # Per 1000 visitors (normalized for comparison)
    control_rev_1k   = 1000 * baseline_cvr * price_control
    treatment_rev_1k = 1000 * expected_cvr * price_treat

    revenue_lift_pct = (treatment_rev_1k - control_rev_1k) / control_rev_1k * 100

    return {
        "control_revenue":    round(control_revenue, 2),
        "treatment_revenue":  round(treatment_revenue, 2),
        "control_rev_1k":     round(control_rev_1k, 2),
        "treatment_rev_1k":   round(treatment_rev_1k, 2),
        "revenue_lift_pct":   round(revenue_lift_pct, 2),
    }


# ─── Main design runner ───────────────────────────────────────────────────────
def run_design():
    print(f"\n{'='*55}")
    print("A/B TEST DESIGN — E-commerce Pricing")
    print(f"{'='*55}")

    # MDE
    abs_mde, rel_mde = calc_mde(BASELINE_CVR, EXPECTED_CVR)
    print(f"\n📐 EXPERIMENT PARAMETERS")
    print(f"  Baseline CVR (control):    {BASELINE_CVR*100:.1f}%")
    print(f"  Expected CVR (treatment):  {EXPECTED_CVR*100:.1f}%")
    print(f"  MDE (absolute):            +{abs_mde*100:.1f} percentage points")
    print(f"  MDE (relative):            +{rel_mde*100:.0f}% lift")
    print(f"  Significance level (α):    {ALPHA} → {ALPHA*100:.0f}% false positive rate")
    print(f"  Statistical power (1-β):   {POWER} → {POWER*100:.0f}% chance to detect real effect")

    # Sample size
    n = calc_sample_size(BASELINE_CVR, EXPECTED_CVR, ALPHA, POWER)
    total = n * 2
    print(f"\n📊 SAMPLE SIZE")
    print(f"  Users needed per group:    {n:,}")
    print(f"  Total users needed:        {total:,}")

    # Duration
    days = calc_duration(n, DAILY_VISITORS)
    print(f"\n⏱️  TEST DURATION")
    print(f"  Daily visitors:            {DAILY_VISITORS:,}")
    print(f"  Estimated duration:        {days} days (~{days//7} weeks)")

    # Revenue impact
    rev = calc_revenue_impact(n, BASELINE_CVR, EXPECTED_CVR,
                              PRICE_CONTROL, PRICE_TREAT)
    print(f"\n💰 REVENUE IMPACT (per {n:,} visitors per group)")
    print(f"  Control  revenue:          ${rev['control_revenue']:,.2f}")
    print(f"  Treatment revenue:         ${rev['treatment_revenue']:,.2f}")
    print("  Per 1,000 visitors:")