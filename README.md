# Next-Day Trend Predictor (AAPL)

A KNN classifier predicting whether AAPL's next-day close will be higher than today's, using engineered features (returns, moving averages, volatility). The project's centerpiece is a model-complexity curve showing the bias–variance tradeoff in action.

## Result

**58.7% test accuracy at k=13**, vs ~53% for the naive "always up" baseline — a modest but real ~6-point edge. The narrow 2-point train-test gap indicates healthy generalization rather than overfitting.

![Model Complexity Curve](complexity_curve.png)

## What's in this project

- Data pulled via `yfinance` (AAPL, 2023)
- Engineered features: daily return, 5-day MA, 20-day MA, 10-day rolling volatility
- Binary target: 1 if next day closes higher, else 0
- KNN classifier with k swept from 1 to 30 to produce the complexity curve
- Final model evaluated at the test-curve peak (k=13)

## What I learned

- **Feature engineering matters more than the model.** Raw prices aren't useful; engineered features describing each day's *situation* are what carry signal.
- **The model-complexity curve makes overfitting visible.** At k=1, train accuracy was 100% and test was 50% — a 50-point gap. As k increased, both converged. The "sweet spot" is where test accuracy peaks.
- **Look-ahead bias hides in plain sight.** The last row's target had no real "tomorrow," but `.astype(int)` quietly labeled it `0`. Catching this is the kind of bug that quietly hurts time-series ML projects.
- **Markets are nearly random at daily resolution.** A 58.7% accuracy is a small but meaningful edge; it would not survive transaction costs in real trading. This is consistent with weak-form market efficiency.

## Limitations

- Small test set (46 samples) — results carry noise.
- Random train/test split rather than time-ordered. Real backtesting requires a chronological split to avoid leaking future information.
- Only price-derived features. Adding volume signals, technical indicators, or news sentiment would test whether external information adds signal.
- Single stock (AAPL) and single year (2023). Robustness across stocks and regimes is untested.

## Next steps

- Switch to a time-ordered split and re-evaluate.
- Test on multiple stocks and longer date ranges.
- Compare KNN to logistic regression and random forest baselines.

## How to run

Install dependencies:

\`\`\`
pip install yfinance pandas numpy scikit-learn matplotlib
\`\`\`

Open `trend_predictor.ipynb` and run all cells top to bottom.