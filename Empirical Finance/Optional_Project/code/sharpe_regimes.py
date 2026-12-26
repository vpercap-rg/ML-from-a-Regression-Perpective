"""Sharpe ratios of factor strategies in calm vs crisis periods, with robust inference.

Run from this folder:  python sharpe_regimes.py
Inputs  (data/):    F-F_Research_Data_5_Factors_2x3_daily.csv, F-F_Momentum_Factor_daily.csv, USREC.csv
Outputs (outputs/): CSV tables, a LaTeX table for the report, and a figure (PDF + PNG).

Method
------
For each factor and regime we compute the annualised Sharpe ratio SR = sqrt(252) * mean / sd of
daily returns. The question is whether Delta = SR(crisis) - SR(calm) differs from zero.

Inference follows Ledoit & Wolf (2008): a studentized circular block bootstrap.
  * The standard error of each regime's SR comes from the delta method with a HAC
    (Newey-West, Bartlett kernel) estimate of the long-run covariance of (r_t, r_t^2), so it
    accounts for fat tails and volatility clustering.
  * Regimes are resampled separately (independent circular block bootstraps), so each
    bootstrap sample keeps the actual number of crisis and calm days.
  * Each bootstrap Delta* is studentized by its own HAC standard error. The 95% interval is
    symmetric: Delta_hat +/- q * se(Delta_hat), with q the 95% quantile of |Delta* - Delta_hat| / se*.
  * p-value for H0: Delta = 0 = share of bootstrap |t*| at least as large as |Delta_hat| / se.
For comparison we also report the naive i.i.d.-normal standard error of Lo (2002).

Builds on the bootstrap code of Holm & Perez (2026), github.com/vpercap-rg/block-bootstrap-volatility.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 20261223
B = 2000                 # bootstrap replications
ANN = 252
ALPHA = 0.05
FACTORS = {"Mkt-RF": "Market (Mkt-RF)", "HML": "Value (HML)", "Mom": "Momentum (Mom)"}

# Alternative regime definition (robustness): market-stress episodes, as in Holm & Perez (2026)
EPISODES = {
    "Black Monday 1987": ("1987-10-14", "1987-12-31"),
    "Dot-com bust":      ("2000-03-24", "2003-03-31"),
    "Financial crisis":  ("2007-10-09", "2009-06-30"),
    "COVID crash":       ("2020-02-20", "2020-06-30"),
    "2022 bear market":  ("2022-01-04", "2022-10-12"),
}


# ------------------------------------------------------------------ data
def read_french(path, first_col_name):
    """Read a Ken French daily CSV: skip the text header, stop at the copyright footer."""
    lines = Path(path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(",") and first_col_name in l)
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            break
        rows.append(parts)
    cols = ["date"] + [c.strip() for c in lines[start].split(",")[1:]]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float)
    df = df.replace([-99.99, -999], np.nan)
    return df / 100.0                       # percent -> decimal


def load_data():
    ff5 = read_french(DATA / "F-F_Research_Data_5_Factors_2x3_daily.csv", "Mkt-RF")
    mom = read_french(DATA / "F-F_Momentum_Factor_daily.csv", "Mom")
    df = ff5[["Mkt-RF", "HML"]].join(mom[["Mom"]], how="inner").dropna()
    usrec = pd.read_csv(DATA / "USREC.csv", parse_dates=["observation_date"])
    usrec = usrec.set_index("observation_date")["USREC"]
    month = df.index.to_period("M").to_timestamp()
    df["nber"] = usrec.reindex(month).values.astype(int)
    ep = pd.Series(0, index=df.index)
    for s, e in EPISODES.values():
        ep.loc[s:e] = 1
    df["episodes"] = ep.values
    return df


# ------------------------------------------------------------------ Sharpe ratio and HAC standard error
def nw_bandwidth(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def sharpe_se_hac(x, L):
    """Annualised SR and its HAC (delta-method) standard error. x: 1-D array, or 2-D (B, n) rows."""
    x = np.atleast_2d(x)
    n = x.shape[1]
    m1 = x.mean(axis=1)
    m2 = (x ** 2).mean(axis=1)
    sd = np.sqrt(m2 - m1 ** 2)
    sr = m1 / sd
    # gradient of SR = m1 / sqrt(m2 - m1^2) with respect to (m1, m2)
    g1 = m2 / sd ** 3
    g2 = -0.5 * m1 / sd ** 3
    # long-run covariance of (x - m1, x^2 - m2), Bartlett kernel
    u = x - m1[:, None]
    v = x ** 2 - m2[:, None]
    def lrcov(a, b):
        s = (a * b).mean(axis=1)
        for k in range(1, L + 1):
            w = 1 - k / (L + 1)
            s = s + w * ((a[:, k:] * b[:, :-k]).mean(axis=1) + (b[:, k:] * a[:, :-k]).mean(axis=1))
        return s
    s11, s22, s12 = lrcov(u, u), lrcov(v, v), lrcov(u, v)
    var = (g1 ** 2 * s11 + 2 * g1 * g2 * s12 + g2 ** 2 * s22) / n
    return sr * np.sqrt(ANN), np.sqrt(np.maximum(var, 0)) * np.sqrt(ANN)


def sharpe_se_iid(x):
    """Lo (2002) i.i.d.-normal standard error of the (annualised) Sharpe ratio."""
    sr_d = x.mean() / x.std()
    return sr_d * np.sqrt(ANN), np.sqrt((1 + 0.5 * sr_d ** 2) / len(x)) * np.sqrt(ANN)


# ------------------------------------------------------------------ circular block bootstrap
def cbb_indices(n, B, l, rng):
    k = int(np.ceil(n / l))
    starts = rng.integers(0, n, size=(B, k))
    return ((starts[:, :, None] + np.arange(l)) % n).reshape(B, -1)[:, :n]


def block_length(x):
    """Politis-White (circular) block length, the larger of those for r and r^2."""
    from arch.bootstrap import optimal_block_length
    a = optimal_block_length(x)["circular"].iloc[0]
    b = optimal_block_length((x - x.mean()) ** 2)["circular"].iloc[0]
    return int(max(1, np.ceil(max(a, b))))


def test_difference(x_crisis, x_calm, rng, l=None, chunk=250):
    """Studentized circular block bootstrap test of SR(crisis) - SR(calm) = 0."""
    Lc, Ln = nw_bandwidth(len(x_crisis)), nw_bandwidth(len(x_calm))
    sr_c, se_c = sharpe_se_hac(x_crisis, Lc)
    sr_n, se_n = sharpe_se_hac(x_calm, Ln)
    d_hat, se_d = (sr_c - sr_n)[0], np.sqrt(se_c ** 2 + se_n ** 2)[0]
    lc = l or block_length(x_crisis)
    ln = l or block_length(x_calm)
    t_star = np.empty(B)
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        xc = x_crisis[cbb_indices(len(x_crisis), b, lc, rng)]
        xn = x_calm[cbb_indices(len(x_calm), b, ln, rng)]
        src, sec = sharpe_se_hac(xc, Lc)
        srn, sen = sharpe_se_hac(xn, Ln)
        t_star[s:s + b] = np.abs((src - srn) - d_hat) / np.sqrt(sec ** 2 + sen ** 2)
    q = np.quantile(t_star, 1 - ALPHA)
    p = float(np.mean(t_star >= abs(d_hat) / se_d))
    iid_c, iid_se_c = sharpe_se_iid(x_crisis)
    iid_n, iid_se_n = sharpe_se_iid(x_calm)
    se_iid = np.sqrt(iid_se_c ** 2 + iid_se_n ** 2)
    z = stats.norm.ppf(1 - ALPHA / 2)
    return dict(sr_calm=sr_n[0], sr_crisis=sr_c[0], delta=d_hat, se_hac=se_d,
                ci_lo=d_hat - q * se_d, ci_hi=d_hat + q * se_d, p_boot=p,
                se_iid=se_iid, ci_iid_lo=d_hat - z * se_iid, ci_iid_hi=d_hat + z * se_iid,
                p_iid=2 * (1 - stats.norm.cdf(abs(d_hat) / se_iid)),
                block_crisis=lc, block_calm=ln, n_crisis=len(x_crisis), n_calm=len(x_calm),
                se_crisis=se_c[0], se_calm=se_n[0])


def run(df, regime_col, rng, l=None, trim=None):
    rows = []
    for f, label in FACTORS.items():
        x = df[f].values
        keep = np.ones(len(x), bool)
        if trim is not None:                       # drop the trim share of most extreme days
            keep = np.abs(x) <= np.quantile(np.abs(x), 1 - trim)
        crisis = df[regime_col].values == 1
        res = test_difference(x[keep & crisis], x[keep & ~crisis], rng, l)
        rows.append(dict(factor=label, regime=regime_col, **res))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ outputs
def latex_table(t, path):
    def fmt_p(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"
    lines = [r"\begin{tabular}{lrrrcc}", r"\toprule",
             r"Factor & SR calm & SR crisis & $\hat\Delta$ & 95\% CI & $p$-value \\", r"\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{r.factor} & {r.sr_calm:.2f} & {r.sr_crisis:.2f} & {r.delta:.2f} & "
                     f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}] & {fmt_p(r.p_boot)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def figure(main, alt, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, sharex=True)
    for ax, t, title in [(axes[0], main, "NBER recessions"), (axes[1], alt, "Market-stress episodes")]:
        y = np.arange(len(t))[::-1]
        for i, (_, r) in enumerate(t.iterrows()):
            for off, sr, se, col, lab in [(0.15, r.sr_calm, r.se_calm, "#1baf7a", "Calm"),
                                          (-0.15, r.sr_crisis, r.se_crisis, "#eb6834", "Crisis")]:
                ax.errorbar(sr, y[i] + off, xerr=1.96 * se, fmt="o", color=col, ms=5, capsize=0, lw=2,
                            label=lab if i == 0 else None)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(t["factor"])
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Annualised Sharpe ratio (95% interval, HAC)")
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    df = load_data()
    info = dict(start=df.index[0].date(), end=df.index[-1].date(), n=len(df),
                nber_days=int(df.nber.sum()), episode_days=int(df.episodes.sum()))
    print(info)
    pd.Series(info).to_csv(OUT / "sample_info.csv", header=False)

    main_t = run(df, "nber", rng)
    alt_t = run(df, "episodes", rng)
    trim_t = run(df, "nber", rng, trim=0.01)
    sens = pd.concat([run(df, "nber", rng, l=l).assign(block_fixed=l) for l in (5, 20, 60)])

    main_t.to_csv(OUT / "T1_main_nber.csv", index=False, float_format="%.4f")
    alt_t.to_csv(OUT / "T2_robust_episodes.csv", index=False, float_format="%.4f")
    trim_t.to_csv(OUT / "T3_robust_trim1pct.csv", index=False, float_format="%.4f")
    sens.to_csv(OUT / "T4_block_length_sensitivity.csv", index=False, float_format="%.4f")
    latex_table(main_t, OUT / "tab_sharpe_nber.tex")
    latex_table(alt_t, OUT / "tab_sharpe_episodes.tex")
    figure(main_t, alt_t, OUT / "fig_sharpe_regimes")

    show = ["factor", "sr_calm", "sr_crisis", "delta", "ci_lo", "ci_hi", "p_boot",
            "ci_iid_lo", "ci_iid_hi", "p_iid", "block_crisis", "block_calm", "n_crisis", "n_calm"]
    for name, t in [("MAIN (NBER)", main_t), ("ROBUST: episodes", alt_t), ("ROBUST: trim 1%", trim_t)]:
        print(f"\n{name}\n", t[show].round(3).to_string(index=False))
    print("\nBLOCK LENGTH SENSITIVITY\n",
          sens[["factor", "block_fixed", "delta", "ci_lo", "ci_hi", "p_boot"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
