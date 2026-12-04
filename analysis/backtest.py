"""Backtests: what actually moved MSTR, how it leads/lags BTC, and which
factors explain (and predict) the premium (mNAV). Writes results/backtest.json."""
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date")
B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0)["btc"]
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
res = {}

# ------------------------------------------------------------------ A. exact attribution
# ln P = ln(mNAV_eq) + ln(BTC) + ln(BTC per share)   (identity)
legs = [("2020-08-14", "2021-02-12", "2020-21 run-up"),
        ("2021-02-12", "2022-12-30", "2021-22 bust"),
        ("2022-12-30", "2024-11-22", "2023-24 bull"),
        ("2024-11-22", "2026-12-03", "2025-26 bust"),
        ("2020-08-14", "2026-12-03", "Full period")]
att = []
for a, b, name in legs:
    x, y = W.loc[a], W.loc[b]
    d = {"btc": np.log(y.btc / x.btc), "mnav": np.log(y.mnav_eq / x.mnav_eq), "bps": np.log(y.bps / x.bps)}
    tot = np.log(y.mstr / x.mstr)
    att.append(dict(leg=name, start=a, end=b, mstr_x=round(y.mstr / x.mstr, 2), btc_x=round(y.btc / x.btc, 2),
                    mnav_from=round(x.mnav_eq, 2), mnav_to=round(y.mnav_eq, 2),
                    bps_x=round(y.bps / x.bps, 2),
                    share_btc=round(d["btc"] / tot, 3), share_mnav=round(d["mnav"] / tot, 3),
                    share_bps=round(d["bps"] / tot, 3),
                    check=round((d["btc"] + d["mnav"] + d["bps"]) - tot, 6)))
res["attribution_legs"] = att

# weekly-return variance decomposition (covariance shares; sums to 1)
r = np.log(W[["mstr", "btc", "mnav_eq", "bps"]]).diff().dropna()
def cov_shares(df):
    v = df.mstr.var()
    return {k: round(df.mstr.cov(df[c]) / v, 3) for k, c in [("btc", "btc"), ("mnav", "mnav_eq"), ("bps", "bps")]}
res["variance_shares"] = {
    "2021-2026": cov_shares(r.loc["2021-01-01":]),
    "2023-2026": cov_shares(r.loc["2023-01-01":]),
    "2025-2026": cov_shares(r.loc["2025-01-01":])}
# how much of mNAV's weekly move is just BTC? (R^2 of dln mNAV on BTC return, same week)
x = r.loc["2021-01-01":]
b = np.polyfit(x.btc, x.mnav_eq, 1); pred = np.polyval(b, x.btc)
res["mnav_btc_link"] = {"beta": round(b[0], 3), "r2": round(1 - ((x.mnav_eq - pred) ** 2).sum() / ((x.mnav_eq - x.mnav_eq.mean()) ** 2).sum(), 3)}

# ------------------------------------------------------------------ B. beta / leverage
def beta(a, b):
    return float(np.cov(a, b)[0, 1] / np.var(b, ddof=1))
rr = r.loc["2021-01-01":]
up, dn = rr[rr.btc > 0], rr[rr.btc < 0]
res["beta"] = {
    "all": round(beta(rr.mstr, rr.btc), 2),
    "up_weeks": round(beta(up.mstr, up.btc), 2), "down_weeks": round(beta(dn.mstr, dn.btc), 2),
    "2021-22": round(beta(r.loc["2021":"2022"].mstr, r.loc["2021":"2022"].btc), 2),
    "2023-24": round(beta(r.loc["2023":"2024"].mstr, r.loc["2023":"2024"].btc), 2),
    "2025-26": round(beta(r.loc["2025":"2026"].mstr, r.loc["2025":"2026"].btc), 2),
    "corr": round(rr.mstr.corr(rr.btc), 2),
    "vol_mstr_ann": round(rr.mstr.std() * np.sqrt(52), 2), "vol_btc_ann": round(rr.btc.std() * np.sqrt(52), 2)}
ndx = np.log(W.nasdaq100).diff().loc["2021-01-01":]
res["beta_vs_ndx"] = {"mstr": round(beta(rr.mstr, ndx.loc[rr.index]), 2), "btc": round(beta(rr.btc, ndx.loc[rr.index]), 2),
                      "corr_btc_ndx": round(rr.btc.corr(ndx.loc[rr.index]), 2)}

# ------------------------------------------------------------------ C. lead / lag
xc = {k: round(float(rr.mstr.corr(rr.btc.shift(-k))), 3) for k in range(-6, 7)}
res["cross_corr_mstr_t_vs_btc_t_plus_k"] = xc
peaks = {"mstr_peak_2021": "2021-02-12", "btc_peak_2021": str(B.loc["2021-01-01":"2021-12-31"].idxmax().date()),
         "mstr_peak_2024": "2024-11-22", "btc_peak_2025": str(B.loc["2025-01-01":"2025-12-31"].idxmax().date()),
         "mstr_trough_2022": str(W.loc["2022"].mstr.idxmin().date()), "btc_trough_2022": str(B.loc["2022"].idxmin().date()),
         "mstr_trough_2026": str(W.loc["2026"].mstr.idxmin().date()), "btc_trough_2026": str(W.loc["2026"].btc.idxmin().date())}
pk = {k: pd.Timestamp(v) for k, v in peaks.items()}
res["turning_points"] = peaks | {
    "lead_days_top_2021": (pk["btc_peak_2021"] - pk["mstr_peak_2021"]).days,
    "lead_days_top_2025": (pk["btc_peak_2025"] - pk["mstr_peak_2024"]).days,
    "lag_days_bottom_2022": (pk["mstr_trough_2022"] - pk["btc_trough_2022"]).days,
    "lag_days_bottom_2026": (pk["mstr_trough_2026"] - pk["btc_trough_2026"]).days}
# mNAV at BTC tops vs MSTR tops (weekly)
def at(d): i = W.index.get_indexer([pd.Timestamp(d)], method="nearest")[0]; return W.iloc[i]
res["mnav_regimes"] = {name: {"date": str(at(d).name.date()), "mnav_ev": round(at(d).mnav_ev, 2), "mnav_eq": round(at(d).mnav_eq, 2),
                              "mstr": round(at(d).mstr, 2), "btc": round(at(d).btc)}
                       for name, d in [("MSTR top 2021", "2021-02-12"), ("BTC top 2021", peaks["btc_peak_2021"]),
                                       ("Trough 2022", "2022-12-30"), ("MSTR top 2024", "2024-11-22"),
                                       ("BTC top 2025", peaks["btc_peak_2025"]), ("Trough Jun 2026", "2026-06-26"),
                                       ("Trough Dec 2026", "2026-12-03"), ("Today", "2026-12-03")]}

# Does a high premium predict poor forward MSTR returns? (26w forward, non-overlap stats via block bootstrap)
f = pd.DataFrame({"lnm": np.log(W.mnav_ev), "fwd": np.log(W.mstr).shift(-26) - np.log(W.mstr),
                  "fwd_btc": np.log(W.btc).shift(-26) - np.log(W.btc)}).loc["2021-01-01":].dropna()
f["rel"] = f.fwd - f.fwd_btc
bb = np.polyfit(f.lnm, f.rel, 1)
buckets = pd.cut(np.exp(f.lnm), [0, 1.1, 1.5, 2.0, 10])
res["premium_vs_forward_26w"] = {
    "slope_rel_return_per_ln_mnav": round(bb[0], 3),
    "by_bucket_mean_rel_return": {str(k): round(v, 3) for k, v in f.groupby(buckets, observed=True).rel.mean().items()},
    "by_bucket_mean_mstr_return": {str(k): round(v, 3) for k, v in f.groupby(buckets, observed=True).fwd.mean().items()},
    "n_weeks": int(len(f))}

# ------------------------------------------------------------------ D. mNAV driver tests
D = pd.DataFrame(index=W.index)
D["y"] = np.log(W.mnav_ev)
D["btc_mom26"] = np.log(W.btc).diff(26)
D["btc_dd"] = W.btc_dd
D["btc_vol13"] = np.log(W.btc).diff().rolling(13).std() * np.sqrt(52)
D["mvrv"] = W.mvrv
D["issuance13"] = np.log(W.basic_shares_m).diff(13)
D["leverage"] = W.leverage
D["ndx_mom26"] = np.log(W.nasdaq100).diff(26)
D["btc_vs_ndx26"] = D.btc_mom26 - D.ndx_mom26
D["real_yield_chg13"] = W.dfii10.diff(13)
D["dollar_chg13"] = np.log(W.dtwexbgs).diff(13)
D["m2_yoy"] = W.m2_yoy
D["cpi_yoy"] = W.cpi_yoy
D["unrate_chg52"] = W.unrate.diff(52)
D["fed_chg26"] = W.dff.diff(26)
D["ethbtc_mom13"] = np.log(W.eth / W.btc).diff(13)
D["etf_era"] = (W.index >= "2024-01-12").astype(float)
D["pref_era"] = (W.index >= "2025-02-01").astype(float)
D = D.loc["2021-03-01":"2026-12-03"]
feats = [c for c in D.columns if c != "y"]
D.loc[D.index >= "2026-05-25", "ethbtc_mom13"] = np.nan  # ETH post-May-26 is interpolated: exclude
D["ethbtc_mom13"] = D.ethbtc_mom13.ffill()

def block_boot_p(xv, yv, nb=2000, blk=13):
    """two-sided p-value for corr != 0 using circular block bootstrap under the null (shift y)"""
    obs = np.corrcoef(xv, yv)[0, 1]; n = len(xv); null = []
    for _ in range(nb):
        s = rng.integers(blk, n - blk)
        null.append(np.corrcoef(xv, np.roll(yv, s))[0, 1])
    return obs, float((np.abs(null) >= abs(obs)).mean())

# (i) explanatory: level of ln mNAV vs each driver (univariate), BH-controlled
uni = []
for c in feats:
    z = D[["y", c]].dropna()
    if z[c].std() == 0: continue
    rho, p = block_boot_p(z[c].values, z.y.values)
    uni.append([c, round(rho, 3), p, len(z)])
uni.sort(key=lambda t: t[2])
m = len(uni)
for i, t in enumerate(uni):                      # Benjamini-Hochberg at q = 0.10
    t.append(bool(t[2] <= 0.10 * (i + 1) / m))
res["mnav_level_univariate"] = [dict(factor=a, corr=b, p_block_boot=round(c, 4), n=d, survives_BH_q10=e) for a, b, c, d, e in uni]

# (ii) predictive: does factor at t predict the 13w-ahead CHANGE in ln mNAV?  walk-forward OOS R^2
D["dy13"] = D.y.shift(-13) - D.y
def walk_forward(cols, start="2023-01-06", alpha=3.0):
    z = D[list(dict.fromkeys(cols + ["dy13"]))].dropna()
    preds, actual = [], []
    for t in z.loc[start:].index[::4]:          # refit every 4 weeks, train strictly before t-13 (no overlap leak)
        train = z.loc[: t - pd.Timedelta(weeks=14)]
        if len(train) < 60: continue
        mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
        mdl = Ridge(alpha=alpha).fit((train[cols] - mu) / sd, train.dy13)
        preds.append(float(mdl.predict(((z.loc[[t], cols] - mu) / sd))[0])); actual.append(float(z.loc[t, "dy13"]))
    p, a = np.array(preds), np.array(actual)
    return round(1 - ((a - p) ** 2).sum() / (a ** 2).sum(), 3), len(a)   # baseline = "no change"
pred_rows = []
for c in ["y"] + [f for f in feats if f not in ("etf_era", "pref_era")]:
    cols = [c] if c != "y" else []
    if c == "y": continue
    r2, n = walk_forward(["y", c])          # always include current level (mean reversion) + candidate
    pred_rows.append(dict(factor=c, oos_r2_with_level=r2, n=n))
base_r2, nb_ = walk_forward(["y"])
res["mnav_predictive"] = {"baseline_level_only_oos_r2": base_r2, "n": nb_, "with_factor": sorted(pred_rows, key=lambda d: -d["oos_r2_with_level"])}

# (iii) final parsimonious explanatory model (for the page's Driver mode): ridge on standardized drivers
final = ["btc_mom26", "btc_dd", "issuance13", "real_yield_chg13", "ndx_mom26", "pref_era"]
z = D[["y"] + final].dropna()
mu, sd = z[final].mean(), z[final].std()
mdl = Ridge(alpha=2.0).fit((z[final] - mu) / sd, z.y)
fit = mdl.predict((z[final] - mu) / sd)
r2 = 1 - ((z.y - fit) ** 2).sum() / ((z.y - z.y.mean()) ** 2).sum()
# relative importance: share of explained variance via Shapley-like averaging over orderings (6 vars -> exact over subsets)
import itertools
def r2_of(cols):
    if not cols: return 0.0
    mm = Ridge(alpha=2.0).fit((z[list(cols)] - mu[list(cols)]) / sd[list(cols)], z.y)
    ff = mm.predict((z[list(cols)] - mu[list(cols)]) / sd[list(cols)])
    return 1 - ((z.y - ff) ** 2).sum() / ((z.y - z.y.mean()) ** 2).sum()
from math import factorial
k = len(final); shap = {c: 0.0 for c in final}; cache = {}
for c in final:
    others = [o for o in final if o != c]
    for s in range(k):
        for S in itertools.combinations(others, s):
            key0, key1 = tuple(sorted(S)), tuple(sorted(S + (c,)))
            if key0 not in cache: cache[key0] = r2_of(key0)
            if key1 not in cache: cache[key1] = r2_of(key1)
            w = factorial(s) * factorial(k - s - 1) / factorial(k)
            shap[c] += w * (cache[key1] - cache[key0])
resid = z.y - fit
ar1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
res["driver_model"] = {
    "features": final, "coef_std": {c: round(float(v), 4) for c, v in zip(final, mdl.coef_)},
    "intercept": round(float(mdl.intercept_), 4), "mu": {c: float(mu[c]) for c in final}, "sd": {c: float(sd[c]) for c in final},
    "r2": round(float(r2), 3), "shapley_r2": {c: round(v, 3) for c, v in shap.items()},
    "resid_sd_weekly": round(float(resid.std()), 4), "resid_ar1": round(ar1, 3),
    "half_life_weeks": round(float(np.log(0.5) / np.log(max(ar1, 1e-6))), 1), "n": len(z),
    "current_inputs": {c: round(float(D[c].dropna().iloc[-1]), 4) for c in final}}

# ------------------------------------------------------------------ E. BTC cycles (full history)
halv = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"])
cyc = []
for i, h in enumerate(halv):
    nxt = halv[i + 1] if i + 1 < len(halv) else pd.Timestamp("2028-04-15")
    seg = B.loc[h - pd.Timedelta(days=550): nxt + pd.Timedelta(days=0)]
    top_d = B.loc[h: h + pd.Timedelta(days=730)].idxmax()
    pre_low_d = B.loc[h - pd.Timedelta(days=700): h].idxmin()
    post = B.loc[top_d: top_d + pd.Timedelta(days=500)]
    low_d = post.idxmin()
    cyc.append(dict(halving=str(h.date()), prior_low=str(pre_low_d.date()), prior_low_px=round(float(B[pre_low_d]), 2),
                    top=str(top_d.date()), top_px=round(float(B[top_d])), days_halving_to_top=int((top_d - h).days),
                    low_after_top=str(low_d.date()), low_px=round(float(B[low_d])),
                    drawdown=round(float(B[low_d] / B[top_d] - 1), 3),
                    low_to_top_x=round(float(B[top_d] / B[pre_low_d]), 1), days_top_to_low=int((low_d - top_d).days)))
res["btc_cycles"] = cyc
# ETH/BTC around BTC tops (Coin Metrics through May-26)
eth = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_eth.csv", usecols=["time", "PriceUSD"], parse_dates=["time"]).set_index("time").PriceUSD
btcd = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_btc.csv", usecols=["time", "PriceUSD"], parse_dates=["time"]).set_index("time").PriceUSD
ratio = (eth / btcd).dropna()
eb = []
for top in [pd.Timestamp("2017-12-17"), pd.Timestamp("2021-11-08"), pd.Timestamp("2025-10-06")]:
    win = ratio.loc[top - pd.Timedelta(days=365): top + pd.Timedelta(days=365)]
    eb.append(dict(btc_top=str(top.date()), ethbtc_peak=str(win.idxmax().date()), days_vs_btc_top=int((win.idxmax() - top).days),
                   ethbtc_at_top=round(float(ratio.asof(top)), 4), ethbtc_peak_val=round(float(win.max()), 4)))
res["ethbtc_vs_btc_tops"] = eb
# MSTR relative strength vs BTC as a bottom signal
rel = np.log(W.mstr / W.btc)
res["rel_strength_now"] = {"mstr_vs_btc_13w": round(float(rel.diff(13).iloc[-1]), 3), "mstr_vs_btc_4w": round(float(rel.diff(4).iloc[-1]), 3)}

json.dump(res, open(OUT / "backtest.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in ["attribution_legs", "variance_shares", "mnav_btc_link", "beta", "beta_vs_ndx", "turning_points"]}, indent=1, default=str))
