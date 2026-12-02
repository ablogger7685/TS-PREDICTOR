---
name: ts-predictor
description: Analyze a time series CSV of 10,000+ points (prices, values, any numeric sequence over time) and predict the next N steps with probabilities, validated on held-out data against a naive baseline. Use when the user uploads a CSV of time-ordered numeric data and asks for a prediction, forecast, or "what happens next".
---

# TS Predictor

## When to use
- User uploads or references a CSV of time-ordered numeric values (stock/crypto prices, sensor data, sales, etc.).
- User asks to predict, forecast, or estimate the next values or direction.

## How to run
1. Find the CSV (check `/mnt/user-data/uploads` if not in context).
2. Run:
   ```
   python scripts/predict.py --csv <path> --horizon 5
   ```
   Options: `--col` (column name, default `close` ya last numeric), `--train-frac` (default 0.7), `--lam` (ridge regularization).
3. Read the JSON and explain it simply.

## How to present results
- First give the **verdict** field. If the model did not beat the naive baseline, say so clearly before anything else.
- For each horizon, give predicted price, predicted change %, `prob_up`, and the 68% range.
- Explain `oos_directional_accuracy`: 50% is coin-flip level; compare it with the baseline.
- Note the data size and the validation method.

## Rules
- Never state a forecast as certain. Use probabilities and ranges.
- If `oos_skill_vs_zero_forecast` is not positive, do not present the prediction as useful. Say the series looks close to random.
- Past validation does not guarantee future accuracy.
- Always add: this is not financial advice. For money decisions, consult a licensed advisor and manage risk.
