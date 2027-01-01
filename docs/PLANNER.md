# The savings planner

[Back to the README](../README.md)

Plain rules and a simulation, with no machine learning.

## Savings planner

[The fourth notebook](../notebooks/04_savings_planner.ipynb) turns a person's income, spending, debts and goals into a
plan. `python -m pipeline.savings_planner` prints the plans for the made-up people. To try your own, copy one of them in
`pipeline/savings_planner.py` and change the numbers.

- **Order of spare money:** one month of essentials, debts above 8% interest, a 3 or 6 month emergency fund, then goals.
- **Risk level:** the most cautious of three limits: feelings about losses, steadiness of income, and time left.
- **Goals:** 3,000 simulated futures. Deposits are set to succeed in 75% of them, and a goal that is out of reach
  comes with ways to fix it.
- **Assumptions** are at the top of the file: stocks grow 6% a year, bonds 3.5%, cash 2.5%, and prices rise 2.5%.
  They are not forecasts, and long goals depend on them heavily.
- **Left out:** taxes, pensions, pay rises and fees. It does not name stocks to buy.

![One goal in 3,000 simulated futures](images/goal_simulation.png)
