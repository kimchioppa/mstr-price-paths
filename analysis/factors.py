"""Factor scorecard, premium-model contest and top/low triangulation (Bitcoin-model weights: accuracy.py).
Writes results/factors.json.  Run from analysis/:  python factors.py

1. Scorecard: every candidate factor gets two tests against Bitcoin and against MSTR:
   - moves with:  13-week change in the factor vs 13-week log return (same window)
   - predicts:    factor signal at t vs log return over the NEXT 26 weeks
   p-values from a circular-shift block bootstrap (keeps each series' own autocorrelation), Benjamini-Hochberg
   across all prediction tests, plus a split-half sign check. Monthly series (liquidity, NFCI, S&P 500, ETF flows)
   use 3-month co-movement and 6-month-ahead prediction.
2. Premium contest: walk-forward (expanding window, refit every 4 weeks) out-of-sample RMSE of ln mNAV from 2023,
   for the current model and extensions. An extension is adopted only if it beats the current model out of sample.
3. Bitcoin-path weight: log score of realized prices under halving-cycle vs no-cycle simulations started at
   Dec 2018 and Dec 2022 (no look-ahead), mixture weight chosen by score, shrunk halfway to 50/50.
4. Triangulation of the next Bitcoin top and the cycle low from three independent methods.
"""
import json, numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from engine import fit_premium

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date")
W = W[W.index.dayofweek == 4]                     # Fridays only (drop the extra 1 Dec row) for clean weekly steps
B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ crypto market structure (Coin Metrics caps)
caps = {}
for f in sorted((ROOT / "data" / "raw" / "cm").glob("*.csv")):
    d = pd.read_csv(f, usecols=lambda c: c in ("time", "CapMrktCurUSD"), parse_dates=["time"], low_memory=False)
    if "CapMrktCurUSD" in d: caps[f.stem] = d.dropna().set_index("time").CapMrktCurUSD
d = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_btc.csv", usecols=["time", "CapMrktCurUSD"], parse_dates=["time"]).dropna()
caps["btc"] = d.set_index("time").CapMrktCurUSD
C = pd.DataFrame(caps).loc["2019-01-01":].resample("W-FRI").last()
stables = [c for c in ("usdt", "usdc", "dai", "busd") if c in C]
C["total"] = C.sum(axis=1, min_count=1)
C["stable"] = C[stables].sum(axis=1)
S = pd.DataFrame({"btc_dom": C.btc / C.total, "stable_dom": C.stable / C.total,
                  "alt_btc": (C.total - C.btc - C.stable) / C.btc, "stable_sup": C.stable}).dropna()
W = W.join(S, how="left")

# ------------------------------------------------------------------ monthly series
M = pd.read_csv(ROOT / "data" / "raw" / "fred_liquidity_monthly.csv", parse_dates=["month"], index_col="month")
F = pd.read_csv(ROOT / "data" / "raw" / "etf_flows_monthly.csv"); F.index = pd.to_datetime(F.month); M = M.join(F.net_flow_usd_m.rename("etf_flow"))
Wm = W[["btc", "mstr"]].resample("MS").last()     # month-start label = last weekly close of that month
M = M.join(Wm)
CO = pd.read_csv(ROOT / "data" / "raw" / "coin_monthly.csv"); CO.index = pd.to_datetime(CO.month); M = M.join(CO.close.rename("coin"))

def boot_p(x, y, blk, nb=3000):
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    obs = np.corrcoef(x, y)[0, 1]
    null = np.array([np.corrcoef(x, np.roll(y, rng.integers(blk, n - blk)))[0, 1] for _ in range(nb)])
    return float(obs), float((np.abs(null) >= abs(obs)).mean())

def test(sig, chg, px, h_co, h_fw, blk):
    """sig: predictive signal; chg: change used for co-movement; px: price series. Returns co/pred corr, p, halves."""
    r_co = np.log(px).diff(h_co); r_fw = np.log(px).shift(-h_fw) - np.log(px)
    zc = pd.concat([chg, r_co], axis=1).dropna(); zf = pd.concat([sig, r_fw], axis=1).dropna()
    out = {}
    if len(zc) > 3 * blk: out["co"], out["co_p"] = boot_p(zc.iloc[:, 0], zc.iloc[:, 1], blk)
    if len(zf) > 3 * blk:
        out["pr"], out["pr_p"] = boot_p(zf.iloc[:, 0], zf.iloc[:, 1], blk)
        h = len(zf) // 2
        a, b = (np.corrcoef(zf.iloc[:h, 0], zf.iloc[:h, 1])[0, 1], np.corrcoef(zf.iloc[h:, 0], zf.iloc[h:, 1])[0, 1])
        out["halves"] = [round(float(a), 2), round(float(b), 2)]
        out["n_fw"] = int(len(zf))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}

lnB, lnM = np.log(W.btc), np.log(W.mstr)
weekly = {  # name: (group, signal for prediction, change for co-movement, description)
    "Nasdaq-100":            ("Equities", np.log(W.nasdaq100).diff(13), np.log(W.nasdaq100).diff(13), "13-week return"),
    "ETH/BTC":               ("Crypto structure", np.log(W.eth / W.btc).diff(13), np.log(W.eth / W.btc).diff(13), "13-week change"),
    "Bitcoin dominance":     ("Crypto structure", W.btc_dom.diff(13), W.btc_dom.diff(13), "13-week change"),
    "Altcoins vs Bitcoin":   ("Crypto structure", np.log(W.alt_btc).diff(13), np.log(W.alt_btc).diff(13), "13-week change"),
    "Stablecoin dominance":  ("Crypto structure", W.stable_dom, W.stable_dom.diff(13), "share of crypto"),
    "Stablecoin supply":     ("Crypto structure", np.log(W.stable_sup).diff(13), np.log(W.stable_sup).diff(13), "13-week growth"),
    "10-yr real yield":      ("Rates and dollar", W.dfii10.diff(13), W.dfii10.diff(13), "13-week change"),
    "Dollar index":          ("Rates and dollar", np.log(W.dtwexbgs).diff(13), np.log(W.dtwexbgs).diff(13), "13-week change"),
    "Fed funds rate":        ("Monetary policy", W.dff.diff(26), W.dff.diff(13), "26-week change"),
    "M2 money supply":       ("Monetary policy", W.m2_yoy, W.m2_yoy.diff(13), "yearly growth"),
    "Inflation (CPI)":       ("Economy", W.cpi_yoy, W.cpi_yoy.diff(13), "yearly rate"),
    "Unemployment":          ("Economy", W.unrate.diff(52), W.unrate.diff(13), "52-week change"),
    "MVRV (on-chain value)": ("Bitcoin itself", W.mvrv, W.mvrv.diff(13), "level"),
    "Bitcoin drawdown":      ("Bitcoin itself", W.btc_dd, W.btc_dd.diff(13), "distance from high"),
    "Bitcoin momentum":      ("Bitcoin itself", lnB.diff(26), lnB.diff(13), "26-week return"),
    "MSTR premium (mNAV)":   ("Strategy", np.log(W.mnav_ev), np.log(W.mnav_ev).diff(13), "level"),
}
monthly = {
    "S&P 500":               ("Equities", np.log(M.sp500).diff(3), np.log(M.sp500).diff(3), "3-month return"),
    "Fed net liquidity":     ("Monetary policy", np.log(M.net_liq_b).diff(3), np.log(M.net_liq_b).diff(3), "3-month change"),
    "Financial conditions":  ("Monetary policy", M.nfci, M.nfci.diff(3), "NFCI level"),
    "Spot ETF flows":        ("Flows", M.etf_flow, M.etf_flow, "monthly net flow"),
    "Coinbase (COIN)":       ("Equities", np.log(M.coin).diff(3), np.log(M.coin).diff(3), "3-month return, since Dec 2024"),
}
rows = []
W21 = W.loc["2021-01-01":]
for name, (grp, sig, chg, desc) in weekly.items():
    s, c = sig.loc["2021-01-01":], chg.loc["2021-01-01":]
    rows.append(dict(factor=name, group=grp, signal=desc, freq="weekly",
                     btc=test(s, c, W21.btc, 13, 26, 13), mstr=test(s, c, W21.mstr, 13, 26, 13)))
for name, (grp, sig, chg, desc) in monthly.items():
    s, c = sig.loc["2021-01-01":], chg.loc["2021-01-01":]
    Mx = M.loc["2021-01-01":]
    rows.append(dict(factor=name, group=grp, signal=desc, freq="monthly",
                     btc=test(s, c, Mx.btc, 3, 6, 3), mstr=test(s, c, Mx.mstr, 3, 6, 3)))
# Benjamini-Hochberg over all prediction tests
ps = [(i, t, r[t]["pr_p"]) for i, r in enumerate(rows) for t in ("btc", "mstr") if "pr_p" in r[t]]
order = sorted(ps, key=lambda z: z[2]); m = len(order); q = 0.10; passed = set()
kmax = max([k for k, (_, _, p) in enumerate(order, 1) if p <= q * k / m], default=0)
for k, (i, t, p) in enumerate(order, 1):
    if k <= kmax: passed.add((i, t))
for i, r in enumerate(rows):
    for t in ("btc", "mstr"):
        x = r[t]; x["bh"] = (i, t) in passed
        x["stable"] = bool("halves" in x and np.sign(x["halves"][0]) == np.sign(x["halves"][1]) == np.sign(x.get("pr", 0)))
        x["predicts"] = bool(x["bh"] and x["stable"])
        x["moves"] = bool(x.get("co_p", 1) < 0.05)
    r["verdict"] = ("Predicts" if (r["btc"]["predicts"] or r["mstr"]["predicts"]) else
                    "Moves with" if (r["btc"]["moves"] or r["mstr"]["moves"]) else "No reliable link")
for r in rows:
    b, s = r["btc"], r["mstr"]
    print(f"{r['factor']:>24} | BTC co {b.get('co', float('nan')):+.2f} p{b.get('co_p', 1):.2f} pr {b.get('pr', float('nan')):+.2f} p{b.get('pr_p', 1):.2f} {b.get('halves')} | "
          f"MSTR co {s.get('co', float('nan')):+.2f} p{s.get('co_p', 1):.2f} pr {s.get('pr', float('nan')):+.2f} p{s.get('pr_p', 1):.2f} {s.get('halves')} -> {r['verdict']}")

# ------------------------------------------------------------------ premium contest (walk-forward)
# target: ln(market cap / Bitcoin NAV), the engine's basis. Dominance series end May 2026 (stale Coin Metrics files), so
# their specs run on that shorter window and are labeled; every other spec runs through the latest week.
P = pd.DataFrame({"y": np.log(W.mnav_eq), "dd": W.btc_dd, "pref": (W.index >= "2025-02-01").astype(float),
                  "mom": lnB.diff(26), "iss": np.log(W.basic_shares_m).diff(13), "vol": lnB.diff().rolling(13).std() * np.sqrt(52),
                  "ndx": np.log(W.nasdaq100).diff(26), "byield": np.log(W.bps).diff(26), "ylag": np.log(W.mnav_eq).shift(26),
                  "sdom": W.stable_dom, "bdom": W.btc_dom}).loc["2021-03-01":]
specs = {"Current: drawdown + regime": ["dd", "pref"], "+ BTC Yield, 26 weeks": ["dd", "pref", "byield"], "+ premium 26 weeks ago": ["dd", "pref", "ylag"],
         "+ Bitcoin momentum": ["dd", "pref", "mom"], "+ issuance pace": ["dd", "pref", "iss"], "+ Bitcoin volatility": ["dd", "pref", "vol"],
         "+ Nasdaq momentum": ["dd", "pref", "ndx"], "+ stablecoin dominance (to May 2026)": ["dd", "pref", "sdom"], "+ Bitcoin dominance (to May 2026)": ["dd", "pref", "bdom"],
         "Momentum instead of drawdown": ["mom", "pref"]}
oos_start = pd.Timestamp("2023-01-06"); contest = []
for name, xs in specs.items():
    Pq = P[["y"] + xs].dropna(); preds = []; dates = Pq.index[Pq.index >= oos_start]; beta = None
    for j, t in enumerate(dates):
        if beta is None or j % 4 == 0:
            tr = Pq.loc[:t - pd.Timedelta(days=1)]
            cols = [c for c in xs if tr[c].std() > 1e-9]
            beta = sm.OLS(tr.y, sm.add_constant(tr[cols])).fit().params
        x = Pq.loc[t]; preds.append(beta["const"] + sum(beta.get(c, 0) * x[c] for c in xs if c in beta))
    err = Pq.loc[dates, "y"].values - np.array(preds)
    full = sm.OLS(Pq.y, sm.add_constant(Pq[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": 26})
    # same window for the baseline, so dominance specs are compared fairly
    Pb = P[["y", "dd", "pref"]].loc[Pq.index]; pb = []; bb = None
    for j, t in enumerate(dates):
        if bb is None or j % 4 == 0: tr = Pb.loc[:t - pd.Timedelta(days=1)]; bb = sm.OLS(tr.y, sm.add_constant(tr[[c for c in ("dd", "pref") if tr[c].std() > 1e-9]])).fit().params
        x = Pb.loc[t]; pb.append(bb["const"] + sum(bb.get(c, 0) * x[c] for c in ("dd", "pref") if c in bb))
    eb = Pb.loc[dates, "y"].values - np.array(pb)
    contest.append(dict(spec=name, oos_rmse=round(float(np.sqrt((err ** 2).mean())), 4), oos_mae=round(float(np.abs(err).mean()), 4), through=str(dates[-1].date()),
                        r2_full=round(float(full.rsquared), 3), extra_p=None if len(xs) < 3 else round(float(full.pvalues[xs[-1]]), 3),
                        extra_coef=None if len(xs) < 3 else round(float(full.params[xs[-1]]), 3), base_rmse_same_window=round(float(np.sqrt((eb ** 2).mean())), 4)))
for c in contest:
    c["vs_current"] = round((c["oos_rmse"] / c["base_rmse_same_window"] - 1) * 100, 1)
    print(f"{c['spec']:>32}: OOS RMSE {c['oos_rmse']:.4f} ({c['vs_current']:+.1f}%) | R2 {c['r2_full']} | extra p {c['extra_p']} coef {c['extra_coef']}")

# ------------------------------------------------------------------ triangulation of the next top and the cycle low
c = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_btc.csv", usecols=["time", "PriceUSD", "CapMVRVCur"], parse_dates=["time"]).dropna(subset=["PriceUSD"]).set_index("time")
G = pd.Timestamp("2009-01-03"); dd_ = (c.index - G).days.values
bb = np.polyfit(np.log10(dd_), np.log10(c.PriceUSD.values), 1)
trend = lambda ts: float(10 ** np.polyval(bb, np.log10((pd.Timestamp(ts) - G).days)))
tops = [("2013-11-30", 1150), ("2017-12-17", 19500), ("2021-11-10", 68800), ("2025-10-06", 126198)]
ratios = [v / trend(k) for k, v in tops]
rr = [ratios[i + 1] / ratios[i] for i in range(3)]
tri_trend = [round(trend("2029-10-15") * ratios[-1] * x) for x in (min(rr), np.mean(rr), max(rr))]
_wk = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc; LOW_NOW = float(_wk.loc["2025-10-06":].min()); PX_NOW, D_NOW = float(_wk.iloc[-1]), str(_wk.index[-1].date())
lows = [0.3, 207.6, 3199, 16522, LOW_NOW]; tops_px = [1129, 17702, 64079, 122348]
gains = [np.log(tops_px[i] / lows[i]) for i in range(4)]
dec = [gains[i + 1] / gains[i] for i in range(3)]
tri_cycle = [round(LOW_NOW * np.exp(gains[-1] * x)) for x in (min(dec), np.mean(dec), max(dec))]
mv_tops = [5.06, 4.25, 2.72, 2.29]; mv_next = mv_tops[-1] * np.array([0.75, 0.84, 0.92])
rp_now = float(c.PriceUSD.iloc[-1] / c.CapMVRVCur.iloc[-1])
rp_g = (rp_now / float(c.PriceUSD.loc[:"2022-05-24"].iloc[-1] / c.CapMVRVCur.loc[:"2022-05-24"].iloc[-1])) ** (1 / 4)  # 4-yr realized-price growth
rp_2029 = rp_now * rp_g ** 3.4
tri_mvrv = [round(rp_2029 * x) for x in sorted(mv_next)]
mv_lows = [0.56, 0.69, 0.75]
low_mvrv = [round(rp_now * x) for x in (0.75, 0.82, 0.9)]
low_dd = [round(126198 * (1 + x)) for x in (-0.70, -0.62, -0.55)]
tri = dict(cycle_gain=tri_cycle, trend=tri_trend, mvrv=tri_mvrv, trend_now=round(trend(D_NOW)), trend_2029=round(trend("2029-10-15")),
           top_ratios=[round(x, 2) for x in ratios], gain_decay=[round(x, 2) for x in dec], mv_tops=mv_tops, realized_now=round(rp_now),
           realized_2029=round(rp_2029), low_mvrv=low_mvrv, low_dd=low_dd, mv_lows=mv_lows, now_vs_trend=round(PX_NOW / trend(D_NOW), 2), low_now=round(LOW_NOW))
print("triangulation", tri)

json.dump({"scorecard": rows, "premium_contest": contest,
           "triangulation": tri, "crypto_structure_last": {k: round(float(v), 4) for k, v in S.iloc[-1].items()}, "crypto_structure_asof": str(S.index[-1].date())},
          open(ROOT / "results" / "factors.json", "w"), indent=1, default=float)
print("wrote results/factors.json")
