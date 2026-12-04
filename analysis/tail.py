"""Near-term calibration of Bitcoin's downside (pre-registered; see tailcheck.py).

Across 2014-2026 only two state variables predicted the worst move over the next 26 weeks with the same sign in all
three cycles: price vs its 200-week average, and time since the all-time high. A quantile regression on those two
gives the 10th, 25th and 50th percentile of that worst move from today's state. The simulated paths are then
resampled (within each 25k chunk) so their own 26-week worst move hits those three quantiles exactly; everything
downstream (premium, balance sheet, MSTR, peaks) is simulated on the resampled paths, so it stays coherent.

Also here: intraday lows. Each simulated week gets a low drawn from a Brownian bridge between its two closes with
that week's volatility (kappa = 1, which reproduces the median gap between past cycle wicks and the lowest weekly close)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf

Q = (0.10, 0.25, 0.50); TARGET = np.array([0.10, 0.15, 0.25, 0.50]); WMAX = 5.0


def design(B):
    """Weekly closes -> predictors and the 26-week worst-move target (log)."""
    lb = np.log(B); ma = B.rolling(200).mean(); ath = B.cummax()
    days = B.groupby((B == ath).cumsum()).cumcount() * 7.0
    fmin = B[::-1].rolling(26, min_periods=26).min()[::-1].shift(-1)          # min of the next 26 weekly closes
    return pd.DataFrame({"lr": np.log(B / ma), "ds": np.log1p(days), "y": np.log(fmin / B)}, index=B.index)


def fit(B, upto=None):
    """Quantile fits using only rows whose 26-week window had closed by `upto`."""
    D = design(B)
    if upto is not None: D = D.loc[: pd.Timestamp(upto) - pd.Timedelta(weeks=26)]
    D = D.dropna()
    return {q: smf.quantreg("y ~ lr + ds", D).fit(q=q).params for q in Q}


def thresholds(fits, price, ma200, days):
    x = dict(lr=np.log(price / ma200), ds=np.log1p(days))
    t = np.array([fits[q]["Intercept"] + fits[q]["lr"] * x["lr"] + fits[q]["ds"] * x["ds"] for q in Q])
    return np.maximum.accumulate(t)                                            # keep quantiles ordered


def state_now(B):
    ath_i = int(np.argmax(B.values)); return float(B.iloc[-1]), float(B.rolling(200).mean().iloc[-1]), float((B.index[-1] - B.index[ath_i]).days)


def resample_idx(m26, thr, rng):
    """m26: log worst move over weeks 1-26 per path. Systematic resampling to the target bin shares (weights capped)."""
    b = np.searchsorted(thr, m26); n = len(m26)
    share = np.bincount(b, minlength=4) / n
    w = np.where(share[b] > 0, TARGET[b] / np.maximum(share[b], 1e-12), 0.0); w = np.minimum(w, WMAX); w /= w.sum()
    c = np.cumsum(w); u = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(c, u), n - 1)


def wick(lx, s, u):
    """Intraweek lows (log) for weeks 1..T from closes lx (n x T+1), bridge scale s, uniforms u (n x T)."""
    a, b = lx[:, :-1], lx[:, 1:]
    return (a + b - np.sqrt((b - a) ** 2 - 2 * s ** 2 * np.log(u))) / 2
