# Optional research project: Sharpe ratios of factors in calm vs crisis periods

- `../report/` — the proposal and empirical application (`proposal.tex`, `references.bib`, compiled `proposal.pdf`).
  Upload the folder to Overleaf, or compile locally. Only the names and the date are still to fill in.
- `sharpe_regimes.py` — the full analysis. Run from this folder:
  `pip install numpy pandas scipy matplotlib arch`, then `python sharpe_regimes.py` (about 2 minutes).
- `data/` — Kenneth French daily factors (unzipped) and FRED USREC, downloaded 23 December 2026.
- `outputs/` — results: T1 main (NBER), T2 episodes, T3 excluding 1% extreme days, T4 block lengths,
  the LaTeX table and the figure. Copy `tab_sharpe_nber.tex` and `fig_sharpe_regimes.pdf` into
  `report/tables` and `report/figures` if you rerun.
