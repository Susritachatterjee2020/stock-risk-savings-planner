# The models and their results

[Back to the README](../README.md)

Every result is reported, including the failures. Settings were fixed before scoring.

## First models

[The second notebook](../notebooks/02_stock_picking_models.ipynb) trains logistic regression and LightGBM on
2012-2020 and scores them on 2021-2024. **Neither beats the constant answer:**

| Model | Inputs | Accuracy | 95% range |
|---|---|---|---|
| Always "no" | | 51.0% | |
| Logistic regression | All 20 | 48.9% | 45.6-52.0% |
| Logistic regression | No economic data | 50.3% | 47.2-53.1% |
| LightGBM | All 20 | 50.9% | 48.7-53.1% |
| LightGBM | No economic data | 50.9% | 49.1-52.7% |

Settings were fixed before seeing any score. Every experiment is kept in `results/stock_picking_experiments.csv`.
Retraining every year from 2016 to 2024 gives the same conclusion. The code is in `pipeline/stock_picking_models.py`.

## Risk model

[The third notebook](../notebooks/03_risk_model.ipynb) predicts each stock's volatility next month, with the same
split. Error is the average miss in volatility points.

| Method | Error | Less error than last month's value | 95% range |
|---|---|---|---|
| Same as last month | 8.05 | | |
| Same as last 3 months | 7.23 | 10.2% | 5.8 to 13.8% |
| Two-number formula | 6.79 | 15.7% | 10.7 to 20.6% |
| **Linear model** | **6.75** | **16.1%** | 12.0 to 20.3% |
| LightGBM | 7.73 | 3.9% | -17.6 to 20.0% |

- The linear model looked best here, but **failed the final test below**. Use the two-number formula.
- Of the stocks it called low risk, 64% were in the calmest third and 8% in the wildest.
- LightGBM memorised February 2020 and raised two false alarms in 2022.
- It cannot foresee shocks such as COVID. Low risk means usually calmer, not safe.

Results are kept in `results/risk_model_experiments.csv`, and the code is in `pipeline/risk_model.py`.

## Final test on 2025-2026

The pass rule was set before looking: to hold up, a model had to beat "same as last month" with its whole 95% range
above zero. The test was run once.
**The linear risk model does not hold up.**

| Method | Error | Less error than last month's value | 95% range |
|---|---|---|---|
| Same as last month | 11.80 | | |
| Same as last 3 months | 10.49 | 11.1% | -1.4 to 22.2% |
| **Two-number formula** | **9.81** | **16.8%** | 5.3 to 28.5% |
| Linear model | 43.79 | **-271%** (worse) | -781 to 10.0% |

- **Why:** the largest 12-month rise in the training data was 884%. Sandisk reached 4,584% in 2026, and the model
  answered with impossible numbers.
- **What survived:** the order of stocks by risk. Of those called low risk, 68% were in the calmest third and 6% in the
  wildest. The app uses this ranking, with volatility numbers from the formula.
- **What to use:** the two-number formula for a number.
- 2025-2026 has now been seen, so it can never again give a fair test. A repaired model needs data from 2027 onward.

[The fifth notebook](../notebooks/05_final_test_results.ipynb) has the full story.

![Stocks predicted to be riskier really were, 2021-2024](images/risk_groups.png)
