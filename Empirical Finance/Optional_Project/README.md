# Do factor strategies fail when they are needed most?

Robust inference on the Sharpe ratios of the market, value and momentum factors in calm and
crisis periods. Research project for Empirical Finance, Lund University (autumn 2026).

**Question.** Do the risk-adjusted returns of equity factor strategies fall significantly during
crises, once inference accounts for the fat tails and volatility clustering of daily returns?

**Method.** Annualised Sharpe ratios by regime (NBER recessions vs other months), and a
studentized circular block bootstrap test of the difference (Ledoit & Wolf, 2008), resampling
each regime separately. Robustness: alternative market-stress episodes, excluding the 1% most
extreme days, and fixed block lengths of 5, 20 and 60 days.

**Main result (daily data, July 1963 – October 2026).**

| Factor | Sharpe, calm | Sharpe, recession | Difference | 95% CI | p |
|---|---|---|---|---|---|
| Market (Mkt-RF) | 0.62 | −0.25 | −0.88 | [−1.62, −0.14] | 0.021 |
| Value (HML) | 0.43 | 0.32 | −0.11 | [−1.01, 0.79] | 0.810 |
| Momentum (Mom) | 0.72 | −0.07 | −0.79 | [−1.72, 0.14] | 0.101 |

## Contents

| Path | What it is |
|---|---|
| `report/` | The report: `proposal.tex`, `references.bib`, compiled `proposal.pdf`, table and figure |
| `code/sharpe_regimes.py` | The full analysis |
| `code/data/` | Input data (see below) |
| `code/outputs/` | All result tables (CSV and LaTeX) and the figure |

## Reproduce

```
pip install -r requirements.txt
cd code
python sharpe_regimes.py
```

It takes about two minutes. The random seed is fixed, so all numbers are reproduced exactly.

## Data

- Daily Fama/French 5 factors (2x3) and the daily momentum factor, from the
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- NBER-based recession indicator USREC, from [FRED](https://fred.stlouisfed.org/series/USREC).

Both were downloaded on 23 December 2026 and are included for reproducibility, for academic use.

## Credits

The bootstrap code extends our earlier project,
[block-bootstrap-volatility](https://github.com/vpercap-rg/block-bootstrap-volatility)
(Advanced Machine Learning, Lund University). New here: the Sharpe-ratio statistic and its HAC
standard error, the studentized test of the regime difference, and the application to factor returns.
