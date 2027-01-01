# Final test plan

Written on 2027-01-01, before any result from 2025-2026 was seen.

- **Model:** the linear risk model in `pipeline/risk.py`, with its inputs and settings unchanged.
- **Baselines:** same as last month, same as last 3 months, and the two-number formula.
- **Training data:** every month from January 2012 to October 2024. Both trained methods are refitted on it once, as the
  yearly retraining in notebook 3 did.
- **Test data:** month-ends from January 2025 to October 2026, each scored on the volatility of the following month.
- **Main score:** average error in volatility points, compared with "same as last month".

| Result | What we will say |
|---|---|
| Error is lower and the whole 95% range is above zero | The model holds up |
| Error is lower but the range includes zero | Promising, not proven |
| Error is the same or higher | The model does not hold up |

Also reported, whatever they show: the comparison with the two-number formula, each year on its own, and how often
stocks called low risk really were calm.

LightGBM and the stock-picking models are not tested: they already failed on 2021-2024.

The test runs once. `pipeline/final_test.py` refuses to run again when a result exists. Nothing is changed afterwards to
improve the score.
