# 🛒 A/B Test — E-commerce Pricing

> Statistical experiment testing whether a 10% price discount + urgency badge increases conversion rate and total revenue on a product page.

---

## Result: SHIP THE TREATMENT

| Metric | Control | Treatment | Lift | p-value |
|--------|---------|-----------|------|---------|
| Conversion Rate | 4.62% | 6.24% | +35.3% | 0.0169 |
| Revenue / visitor | $4.57 | $5.56 | +21.8% | — |
| 95% CI (lift) | — | — | [+0.29pp, +2.96pp] | — |

---

## The Experiment

- **Control:** Regular price $99.00, no badge
- **Treatment:** Sale price $89.10 (10% off) + "Only 3 left!" urgency badge
- **Users:** 4,420 (2,210 per group)
- **Duration:** 9 days (500 daily visitors)

---

## Pipeline

```
design.py     →    simulate.py    →    analyze.py    →    ab_dashboard.html
(Sample size       (4,420 users        (z-test,            (Chart.js
 calculator)        simulated)          CI, revenue,         dashboard)
                                        segments)
```

---

## Key Concepts

### Sample Size Formula
```python
n = (z_α/2 + z_β)² × (p1(1-p1) + p2(1-p2)) / (p1 - p2)²
# With α=0.05, power=80%, baseline=5%, expected=7% → n=2,210/group
```

### z-test for Two Proportions
```python
p_pool = (conv_ctrl + conv_treat) / (n_ctrl + n_treat)
se     = sqrt(p_pool * (1-p_pool) * (1/n_ctrl + 1/n_treat))
z      = (p_treat - p_ctrl) / se
p_val  = 2 * (1 - norm_cdf(abs(z)))
# z=2.39 > 1.96 → significant at α=0.05
```

### The Revenue Check
Even with conversion up, lower price could mean less revenue. Always check:
```
Revenue per 1,000 visitors:
  Control:   1000 × 4.62% × $99.00  = $4,573
  Treatment: 1000 × 6.24% × $89.10  = $5,560  (+21.6%)
```

---

## Stats Glossary

| Term | Plain English |
|------|--------------|
| **p-value 0.0169** | If there's no real effect, we'd see this gap by chance only 1.69% of the time |
| **95% CI [+0.29pp, +2.96pp]** | We're 95% confident the true lift is in this range |
| **α = 0.05** | We accept a 5% chance of a false positive |
| **Power = 80%** | 80% chance of detecting a real effect if one exists |
| **MDE = +2pp** | Smallest lift worth detecting |

---

## Running the Pipeline

```bash
pip install pandas numpy
python design.py     # calculate sample size → design_config.json
python simulate.py   # simulate 4,420 users → experiment_data.csv
python analyze.py    # run z-test + CI → analysis_results.json
open ab_dashboard.html
```

*Built: May 2026 | Part of A/B Testing portfolio*
