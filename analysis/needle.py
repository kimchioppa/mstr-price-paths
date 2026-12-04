"""What predicts Bitcoin's downside? Each factor vs the worst price over the next 26 weeks (Spearman), cycle by cycle
(2014-17, 2018-21, 2022-26, weekly samples of daily data). A factor counts only if its sign holds in all three cycles
(|rho| > 0.15). Writes results/needle.json."""
import json, glob, os, pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
R = str(Path(__file__).resolve().parents[1])
def cm(path, cols):
    d = pd.read_csv(path, usecols=lambda x: x in ["time"] + cols, parse_dates=["time"], low_memory=False).set_index("time")
    return d
b = cm(f"{R}/data/raw/coinmetrics_btc.csv", ["PriceUSD", "CapMVRVCur", "CapMrktCurUSD"]).dropna(subset=["PriceUSD"])
e = cm(f"{R}/data/raw/coinmetrics_eth.csv", ["PriceUSD", "CapMrktCurUSD"])
caps = {}
for f in glob.glob(f"{R}/data/raw/cm/*.csv"):
    n = os.path.basename(f)[:-4]
    try: caps[n] = cm(f, ["CapMrktCurUSD"]).CapMrktCurUSD
    except Exception: pass
C = pd.DataFrame(caps)
stab = C[[k for k in ["usdt", "usdc", "dai", "busd"] if k in C]].sum(axis=1, min_count=1)
alts = C.drop(columns=[k for k in ["usdt", "usdc", "dai", "busd", "eth"] if k in C]).sum(axis=1, min_count=1)
tot = b.CapMrktCurUSD.add(e.CapMrktCurUSD, fill_value=0).add(alts, fill_value=0).add(stab, fill_value=0)
p = b.PriceUSD
X = pd.DataFrame(index=p.index)
X["MVRV"] = b.CapMVRVCur
X["Price / 200-week avg"] = p / p.rolling(1400, min_periods=1000).mean()
X["Drawdown from high"] = p / p.cummax() - 1
X["Days since high"] = p.groupby((p == p.cummax()).cumsum()).cumcount().astype(float)
X["26-week momentum"] = p / p.shift(182) - 1
X["ETH/BTC 13-week change"] = (e.PriceUSD / p) / (e.PriceUSD / p).shift(91) - 1
X["Stablecoin share of crypto"] = stab / tot
X["Stablecoin share 13-week change"] = X["Stablecoin share of crypto"] - X["Stablecoin share of crypto"].shift(91)
X["Altcoins vs Bitcoin 13-week"] = (alts / b.CapMrktCurUSD) / (alts / b.CapMrktCurUSD).shift(91) - 1
X["Bitcoin dominance"] = b.CapMrktCurUSD / tot
fmin = p[::-1].rolling(183, min_periods=183).min()[::-1]
Y = (fmin / p - 1).rename("fwd 26w worst")
D = X.join(Y).iloc[::7].dropna(subset=["fwd 26w worst"])
segs = {"2014-17": ("2014-01-01", "2017-12-31"), "2018-21": ("2018-01-01", "2021-12-31"), "2022-26": ("2022-01-01", "2026-06-30")}
out = []
for col in X.columns:
    r = {}
    for s, (a, z) in segs.items():
        d = D.loc[a:z, [col, "fwd 26w worst"]].dropna()
        r[s] = spearmanr(d[col], d["fwd 26w worst"])[0] if len(d) > 30 else np.nan
    v = [x for x in r.values() if not np.isnan(x)]
    same = len(v) >= 2 and (all(x > 0.15 for x in v) or all(x < -0.15 for x in v))
    out.append(dict(factor=col, **{k: round(x, 2) for k, x in r.items()}, consistent=same))
print(pd.DataFrame(out).set_index("factor").to_string())
json.dump(dict(rows=out, data_to=str(p.index[-1].date()), target="worst price over the next 26 weeks vs today"), open(Path(R) / "results" / "needle.json", "w"), indent=1, default=float)
