"""Build the weekly master dataset (Fridays, Aug 2020 -> Dec 3 2026).

Every series is aligned to Friday closes. Monthly macro data is lagged
by its publication delay so no row "knows" data it could not have known.
"""
import numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = Path(__file__).resolve().parents[1] / "data"

def logi(s):  # log-linear interpolation through time
    return np.exp(np.log(s).interpolate(method="time"))

# ---------- crypto daily (Coin Metrics to May-2026, anchors after) ----------
def cm(path):
    d = pd.read_csv(path, low_memory=False, usecols=lambda c: c in
                    ["time", "PriceUSD", "ReferenceRateUSD", "CapMVRVCur", "SplyCur", "CapMrktCurUSD"])
    d["time"] = pd.to_datetime(d["time"])
    d = d.set_index("time")
    d["px"] = d["PriceUSD"].fillna(d["ReferenceRateUSD"])
    return d

btc_d, eth_d = cm(R / "coinmetrics_btc.csv"), cm(R / "coinmetrics_eth.csv")
anch = pd.read_csv(R / "crypto_gap_anchors.csv", parse_dates=["date"]).set_index("date")
days = pd.date_range("2010-07-18", "2026-12-03", freq="D")

def extend(daily, col):
    s = daily["px"].reindex(days)
    last = daily["px"].dropna().index.max()
    a = anch[col].dropna()
    a = a[a.index > last]
    s.loc[a.index] = a.values
    s = s.where(s > 0)
    s.loc[s.index > last] = np.nan
    s.loc[a.index] = a.values
    return logi(s), last

btc, btc_last = extend(btc_d, "btc")
eth, eth_last = extend(eth_d, "eth")
mvrv = btc_d["CapMVRVCur"].reindex(days).ffill()

# ---------- weekly grid ----------
fri = pd.date_range("2020-08-14", "2026-11-27", freq="W-FRI").append(pd.DatetimeIndex(["2026-12-03"]))
W = pd.DataFrame(index=fri)
W["btc"] = btc.reindex(fri).values
W["eth"] = eth.reindex(fri).values
W["mvrv"] = mvrv.reindex(fri).values
W["btc_interp"] = (fri > btc_last).astype(int)  # flag: post Coin Metrics, anchor-interpolated

# BTC full-history weekly (for cycle bootstrap)
btc_w_full = btc.resample("W-FRI").last().dropna()
btc_w_full.to_csv(OUT / "btc_weekly_full.csv", header=["btc"])

# ---------- MSTR ----------
m = pd.read_csv(R / "mstr_weekly.csv", parse_dates=["week_of"])
m["date"] = m["week_of"] + pd.Timedelta(days=4)
m.loc[m["week_of"] == "2026-11-30", "date"] = pd.Timestamp("2026-12-03")
ms = m.set_index("date")["close"]
s = pd.Series(np.nan, index=fri.union(ms.index))
s.loc[ms.index] = ms.values
s = logi(s).reindex(fri)
W["mstr"] = s.values
W["mstr_interp"] = (~W.index.isin(ms.index)).astype(int)

# ---------- equities / rates (FRED weekly, ending Friday) ----------
for f, c in [("ndx_weekly.csv", "NASDAQ100"), ("dfii10_weekly.csv", "DFII10")]:
    x = pd.read_csv(R / f, parse_dates=["date"]).set_index("date")[c]
    W[c.lower()] = x.reindex(fri).ffill().values

# ---------- monthly macro, publication-lagged ----------
mm = pd.read_csv(R / "macro_monthly.csv", parse_dates=["date"]).set_index("date")
lag = {"M2SL": 45, "UNRATE": 37, "CPIAUCSL": 45, "DFF": 31, "DTWEXBGS": 31, "HY_OAS": 31}
for c, d in lag.items():
    x = mm[c].dropna().copy()
    x.index = x.index + pd.Timedelta(days=d)
    W[c.lower()] = x.reindex(fri.union(x.index)).ffill().reindex(fri).values
W["m2_yoy"] = np.log(W["m2sl"]).diff(52)
W["cpi_yoy"] = np.log(W["cpiaucsl"]).diff(52)

# ---------- Strategy fundamentals ----------
fd = pd.read_csv(R / "strategy_fundamentals.csv", parse_dates=["date"]).set_index("date")
for c in ["btc_held", "basic_shares_m", "debt_b", "pref_b", "cash_b"]:
    x = pd.Series(np.nan, index=fri.union(fd.index))
    x.loc[fd.index] = fd[c].values
    x = x.interpolate(method="time").bfill()
    W[c] = x.reindex(fri).values

# ---------- valuation identities ----------
W["nav_b"] = W.btc_held * W.btc / 1e9
W["mcap_b"] = W.mstr * W.basic_shares_m / 1e3
W["ev_b"] = W.mcap_b + W.debt_b + W.pref_b - W.cash_b
W["mnav_eq"] = W.mcap_b / W.nav_b
W["mnav_ev"] = W.ev_b / W.nav_b
W["bps"] = W.btc_held / (W.basic_shares_m * 1e6)            # BTC per share (gross)
W["net_bps"] = (W.nav_b - W.debt_b - W.pref_b + W.cash_b) * 1e9 / W.btc / (W.basic_shares_m * 1e6)
W["leverage"] = (W.debt_b + W.pref_b - W.cash_b) / W.nav_b   # net claims / BTC NAV

# ---------- cycle clock ----------
halvings = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20", "2028-04-15"])
def wks_since_halving(d):
    h = halvings[halvings <= d].max()
    return (d - h).days / 7
W["wk_since_halving"] = [wks_since_halving(d) for d in W.index]
W["btc_ath"] = btc.cummax().reindex(fri).values
W["btc_dd"] = W.btc / W.btc_ath - 1

W.index.name = "date"
W.to_csv(OUT / "weekly.csv", float_format="%.6g")

# ---------- reconciliation vs published mNAV ----------
chk = pd.read_csv(R / "published_mnav_checks.csv", parse_dates=["date"])
rows = []
for _, r in chk.iterrows():
    i = W.index.get_indexer([r.date], method="nearest")[0]
    col = "mnav_eq" if r.metric == "equity_mnav" else "mnav_ev"
    rows.append((r.date.date(), r.metric, r.value, round(W[col].iloc[i], 3), round(W[col].iloc[i] / r.value - 1, 3)))
print("Reconciliation (published vs reconstructed):")
for x in rows: print("  ", x)
print("rows", len(W), "| BTC Coin Metrics through", btc_last.date(), "| ETH through", eth_last.date())
print("MSTR interpolated weeks:", int(W.mstr_interp.sum()), "| BTC anchor-interpolated weeks:", int(W.btc_interp.sum()))
print(W[["mstr","btc","mnav_eq","mnav_ev","net_bps","leverage"]].iloc[[0,26,60,120,170,222,230,270,300,-1]].round(3))
