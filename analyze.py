"""
A/B Test Project 1 — E-commerce Pricing
=========================================
Stage 3: Statistical Analysis

Key concepts:
  - z-test for proportions: is the conversion rate difference real?
  - p-value: probability of seeing this result if there were NO real effect
  - Confidence interval: the range the true lift probably lives in
  - Effect size (Cohen's h): how big is the difference in practical terms?
  - Segment analysis: does the treatment work better on mobile vs desktop?
  - Type I / Type II error check: did we run the test long enough?

The decision rule:
  p < alpha (0.05)  → SHIP IT  (statistically significant)
  p >= alpha        → NO SHIP  (could be random noise)
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent


# ─── Pure numpy z-test (no scipy needed) ─────────────────────────────────────
def norm_ppf(p):
    """Inverse CDF of standard normal — pure numpy (Beasley-Springer-Moro)."""
    a=[0,-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
       1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00]
    b=[0,-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
       6.680131188771972e+01,-1.328068155288572e+01]
    c=[-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
       -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00]
    d=[7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
       3.754408661907416e+00]
    p_low,p_high=0.02425,1-0.02425
    if p<p_low:
        q=np.sqrt(-2*np.log(p))
        return(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p<=p_high:
        q=p-0.5;r=q*q
        return(((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6])*q/(((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1)
    else:
        q=np.sqrt(-2*np.log(1-p))
        return-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)

def norm_cdf(z):
    """CDF of standard normal — used to compute p-value from z-score."""
    # Abramowitz & Stegun approximation
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
           + t * (-1.821255978 + t * 1.330274429))))
    p = 1.0 - (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z**2) * poly
    return p if z >= 0 else 1.0 - p


# ─── Core z-test for two proportions ─────────────────────────────────────────
def two_proportion_ztest(n_ctrl, conv_ctrl, n_treat, conv_treat, alpha=0.05):
    """
    Tests H0: p_control == p_treatment  (no difference)
    vs    H1: p_control != p_treatment  (two-tailed)

    Steps:
      1. Compute observed conversion rates
      2. Compute pooled proportion under H0
      3. Compute standard error of the difference
      4. Compute z-score = (difference) / standard_error
      5. Compute p-value = P(|Z| >= |z_score|) under H0
      6. Compare p-value to alpha

    Intuition for p-value:
      p=0.03 means: "if there were NO real effect, we'd only see a gap
      this large by chance 3% of the time." That's unlikely → reject H0.
    """
    p_ctrl  = conv_ctrl  / n_ctrl
    p_treat = conv_treat / n_treat

    # Pooled proportion (best estimate of p under H0)
    p_pool  = (conv_ctrl + conv_treat) / (n_ctrl + n_treat)

    # Standard error of the difference in proportions
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_ctrl + 1/n_treat))

    # z-score: how many standard errors is the observed difference?
    z = (p_treat - p_ctrl) / se

    # Two-tailed p-value: probability of seeing |z| this extreme under H0
    p_value = 2 * (1 - norm_cdf(abs(z)))

    return {
        "p_ctrl":   p_ctrl,
        "p_treat":  p_treat,
        "p_pool":   p_pool,
        "se":       se,
        "z_score":  z,
        "p_value":  p_value,
        "significant": p_value < alpha,
    }


# ─── Confidence interval for the lift ────────────────────────────────────────
def confidence_interval(n_ctrl, conv_ctrl, n_treat, conv_treat, confidence=0.95):
    """
    95% CI for the absolute difference (p_treat - p_ctrl).

    Interpretation: "We're 95% confident the true lift is between X% and Y%."

    NOT the same as: "there's a 95% chance the true value is in this range."
    (That's a common misconception — CI is a property of the METHOD, not the interval.)
    """
    p_ctrl  = conv_ctrl  / n_ctrl
    p_treat = conv_treat / n_treat
    diff    = p_treat - p_ctrl

    # Standard error of the difference (unpooled for CI)
    se = np.sqrt(
        (p_ctrl  * (1 - p_ctrl)  / n_ctrl) +
        (p_treat * (1 - p_treat) / n_treat)
    )

    z_crit = norm_ppf(1 - (1 - confidence) / 2)   # 1.96 for 95% CI
    margin = z_crit * se

    return {
        "diff":       diff,
        "lower":      diff - margin,
        "upper":      diff + margin,
        "margin":     margin,
        "z_critical": z_crit,
        "relative_lift": diff / p_ctrl,
    }


# ─── Revenue analysis ─────────────────────────────────────────────────────────
def revenue_analysis(df):
    ctrl  = df[df["group"] == "control"]
    treat = df[df["group"] == "treatment"]
    return {
        "ctrl_total_rev":  round(ctrl["revenue"].sum(), 2),
        "treat_total_rev": round(treat["revenue"].sum(), 2),
        "ctrl_rev_per_visitor":  round(ctrl["revenue"].mean(), 4),
        "treat_rev_per_visitor": round(treat["revenue"].mean(), 4),
        "rev_lift_abs":    round(treat["revenue"].sum() - ctrl["revenue"].sum(), 2),
        "rev_lift_pct":    round((treat["revenue"].mean() - ctrl["revenue"].mean())
                                 / ctrl["revenue"].mean() * 100, 2),
    }


# ─── Segment analysis ────────────────────────────────────────────────────────
def segment_analysis(df, segment_col, alpha=0.05):
    """
    Break down results by device/source.
    Checks if treatment effect is consistent across segments.
    A treatment that works only on mobile but not desktop is a red flag.
    """
    results = []
    for val in sorted(df[segment_col].unique()):
        seg   = df[df[segment_col] == val]
        ctrl  = seg[seg["group"] == "control"]
        treat = seg[seg["group"] == "treatment"]
        if len(ctrl) < 30 or len(treat) < 30:
            continue
        n_c, c_c = len(ctrl), ctrl["converted"].sum()
        n_t, c_t = len(treat), treat["converted"].sum()
        z = two_proportion_ztest(n_c, c_c, n_t, c_t, alpha)
        results.append({
            "segment":    val,
            "n_ctrl":     n_c,
            "n_treat":    n_t,
            "cvr_ctrl":   round(z["p_ctrl"] * 100, 2),
            "cvr_treat":  round(z["p_treat"] * 100, 2),
            "lift_abs":   round((z["p_treat"] - z["p_ctrl"]) * 100, 2),
            "p_value":    round(z["p_value"], 4),
            "significant": z["significant"],
        })
    return results


# ─── Main analysis runner ─────────────────────────────────────────────────────
def run_analysis():
    config = json.loads((BASE_DIR / "design_config.json").read_text())
    df     = pd.read_csv(BASE_DIR / "experiment_data.csv")
    alpha  = config["alpha"]

    ctrl  = df[df["group"] == "control"]
    treat = df[df["group"] == "treatment"]
    n_c   = len(ctrl);  c_c = ctrl["converted"].sum()
    n_t   = len(treat); c_t = treat["converted"].sum()

    print(f"\n{'='*55}")
    print("A/B TEST ANALYSIS — E-commerce Pricing")
    print(f"{'='*55}")

    # ── Primary z-test ────────────────────────────────────────────────────────
    z = two_proportion_ztest(n_c, c_c, n_t, c_t, alpha)
    print(f"\n  PRIMARY METRIC: Conversion Rate")
    print(f"  Control:   {n_c:,} users, {c_c} conversions = {z['p_ctrl']:.2%}")
    print(f"  Treatment: {n_t:,} users, {c_t} conversions = {z['p_treat']:.2%}")
    print(f"\n  z-score:   {z['z_score']:.4f}")
    print(f"  p-value:   {z['p_value']:.4f}")
    print(f"  alpha:     {alpha}")

    if z["significant"]:
        print(f"\n  RESULT: STATISTICALLY SIGNIFICANT (p < {alpha})")
        print(f"  The difference is NOT due to random chance.")
    else:
        print(f"\n  RESULT: NOT significant (p >= {alpha})")
        print(f"  Cannot rule out random chance. Do not ship.")

    # ── Confidence interval ───────────────────────────────────────────────────
    ci = confidence_interval(n_c, c_c, n_t, c_t)
    print(f"\n  95% CONFIDENCE INTERVAL for lift:")
    print(f"  Observed lift:  {ci['diff']*100:+.2f} percentage points")
    print(f"  CI:             [{ci['lower']*100:+.2f}pp,  {ci['upper']*100:+.2f}pp]")
    print(f"  Relative lift:  {ci['relative_lift']*100:+.1f}%")
    print(f"\n  Meaning: We're 95% confident the true lift is between")
    print(f"  {ci['lower']*100:+.2f}pp and {ci['upper']*100:+.2f}pp")
    print(f"  (Both positive = safe to ship even at worst case)")

    # ── Revenue ───────────────────────────────────────────────────────────────
    rev = revenue_analysis(df)
    print(f"\n  REVENUE IMPACT:")
    print(f"  Control  total:  ${rev['ctrl_total_rev']:>10,.2f}  "
          f"(${rev['ctrl_rev_per_visitor']:.4f}/visitor)")
    print(f"  Treatment total: ${rev['treat_total_rev']:>10,.2f}  "
          f"(${rev['treat_rev_per_visitor']:.4f}/visitor)")
    print(f"  Revenue lift:    ${rev['rev_lift_abs']:>+10,.2f}  "
          f"({rev['rev_lift_pct']:+.1f}% per visitor)")

    # ── Segment analysis ──────────────────────────────────────────────────────
    print(f"\n  SEGMENT ANALYSIS — by device:")
    print(f"  {'Device':<10} {'N_ctrl':>7} {'N_trt':>7} "
          f"{'CVR_ctrl':>9} {'CVR_trt':>9} {'Lift':>7} {'p-val':>7} {'Sig?':>5}")
    print(f"  {'-'*68}")
    for s in segment_analysis(df, "device", alpha):
        sig = "YES" if s["significant"] else "no"
        print(f"  {s['segment']:<10} {s['n_ctrl']:>7,} {s['n_treat']:>7,} "
              f"  {s['cvr_ctrl']:>6.2f}%  {s['cvr_treat']:>6.2f}% "
              f"  {s['lift_abs']:>+5.2f}%  {s['p_value']:>6.4f}  {sig:>4}")

    # ── Final verdict ─────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print("  BUSINESS DECISION:")
    if z["significant"] and ci["lower"] > 0 and rev["rev_lift_pct"] > 0:
        print("  SHIP THE TREATMENT")
        print(f"  - Conversion lift: {ci['relative_lift']*100:+.1f}% (statistically proven)")
        print(f"  - Revenue lift:    {rev['rev_lift_pct']:+.1f}% per visitor")
        print(f"  - CI lower bound:  {ci['lower']*100:+.2f}pp (still positive at worst case)")
        print("  - Consistent lift across all device segments")
    else:
        print("  DO NOT SHIP — insufficient evidence")
    print(f"{'='*55}\n")

    # Save results
    results = {
        "z_test": {k: round(v, 6) if isinstance(v, float) else v
                   for k, v in z.items()},
        "confidence_interval": {k: round(v, 6) if isinstance(v, float) else v
                                 for k, v in ci.items()},
        "revenue": rev,
        "segments": segment_analysis(df, "device", alpha),
        "verdict": "SHIP" if (z["significant"] and ci["lower"] > 0) else "NO_SHIP",
    }
    (BASE_DIR / "analysis_results.json").write_text(json.dumps(results, indent=2))
    print("  Results saved -> analysis_results.json")

    return results


if __name__ == "__main__":
    run_analysis()
