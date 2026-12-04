"""Refresh live data for the page (runs in GitHub Actions; works anywhere with internet).

  python scripts/update_data.py            -> writes data/latest.json (prices + fundamentals)
  python scripts/update_data.py --rebuild  -> also re-downloads full price/macro history into data/raw/,
                                              ready for: analysis/build_dataset.py, backtest.py, backtest6.py, run6.py, scripts/build_page.py
Sources: Yahoo Finance via yfinance (MSTR, BTC-USD, ETH-USD), FRED CSV (macro), Coin Metrics community data (GitHub).
"""
import json, sys, datetime as dt
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
now = dt.datetime.now(dt.timezone.utc)

def yf_series(ticker):
    """Most recent prices: 5-minute bars when available (market hours / 24-7 crypto), else daily closes. UTC index."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    for period, interval in (("5d", "5m"), ("10d", "1d")):
        try:
            h = t.history(period=period, interval=interval, auto_adjust=False).dropna(subset=["Close"])
        except Exception:
            continue
        if len(h):
            h.index = h.index.tz_convert("UTC") if h.index.tz is not None else h.index.tz_localize("UTC")
            return h["Close"]
    raise RuntimeError(f"no data for {ticker}")

def latest():
    """data/latest.json: fundamentals, last MSTR/BTC/ETH prices, and a matched pair (BTC at the time of the MSTR
    quote) so the page computes the premium from prices observed together, even when the stock market is closed."""
    fund = json.loads((ROOT / "data" / "fundamentals.json").read_text())
    out = {"updated": now.isoformat(timespec="minutes"), "fundamentals": fund}
    series = {}
    for key, tk in (("mstr", "MSTR"), ("btc", "BTC-USD"), ("eth", "ETH-USD")):
        try:
            s = yf_series(tk); series[key] = s
            out[key] = {"price": round(float(s.iloc[-1]), 2), "time": s.index[-1].isoformat(), "source": "Yahoo Finance"}
        except Exception as e:  # keep going: the page falls back to its snapshot
            out[key] = {"error": str(e)[:120]}
    if "mstr" in series and "btc" in series:
        m, b = series["mstr"], series["btc"]
        t = m.index[-1]
        b_at = b.loc[:t]
        if len(b_at) and (t - b_at.index[-1]).total_seconds() < 86400:
            out["pair"] = {"mstr": round(float(m.iloc[-1]), 2), "btc": round(float(b_at.iloc[-1]), 2), "time": t.isoformat()}
    (ROOT / "data" / "latest.json").write_text(json.dumps(out, indent=1))
    print("latest.json", {k: out[k].get("price") for k in ("mstr", "btc", "eth")}, "pair", out.get("pair"))

def fred(series, freq=None, start="2019-01-01"):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}"
    if freq: url += f"&fq={freq}&fam=eop"
    d = pd.read_csv(url)
    d.columns = ["date", series]
    d[series] = pd.to_numeric(d[series], errors="coerce")
    return d

def rebuild():
    import yfinance as yf
    # MSTR weekly closes (Friday), labelled by week-start Monday, split-adjusted
    m = yf.Ticker("MSTR").history(start="2020-08-01", interval="1d", auto_adjust=False)["Close"]
    m.index = m.index.tz_localize(None)
    w = m.resample("W-FRI").last().dropna()
    pd.DataFrame({"week_of": (w.index - pd.Timedelta(days=4)).date, "close": w.round(2).values}).to_csv(RAW / "mstr_weekly.csv", index=False)
    # Coin Metrics daily (GitHub) + Yahoo daily after its last date
    for a in ("btc", "eth"):
        url = f"https://raw.githubusercontent.com/coinmetrics/data/master/csv/{a}.csv"
        pd.read_csv(url, low_memory=False).to_csv(RAW / f"coinmetrics_{a}.csv", index=False)
    # market caps of large assets, for Bitcoin dominance, stablecoin dominance and altcoins vs Bitcoin (analysis/factors.py)
    (RAW / "cm").mkdir(exist_ok=True)
    for a in ("eth", "usdt", "usdc", "dai", "busd", "bnb", "xrp", "ada", "doge", "ltc", "link", "dot", "bch", "xlm", "uni", "etc", "xmr", "algo"):
        try:
            pd.read_csv(f"https://raw.githubusercontent.com/coinmetrics/data/master/csv/{a}.csv", low_memory=False).to_csv(RAW / "cm" / f"{a}.csv", index=False)
        except Exception as e:
            print("skip", a, e)
    # Fed net liquidity inputs, financial conditions and the S&P 500, monthly
    liq = None
    for sid, col, fam in (("WALCL", "walcl", "avg"), ("WTREGEN", "tga", "avg"), ("RRPONTSYD", "rrp", "avg"), ("NFCI", "nfci", "avg"), ("SP500", "sp500", "eop")):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2020-07-01&fq=Monthly&fam={fam}"
        d = pd.read_csv(url); d.columns = ["month", col]; d[col] = pd.to_numeric(d[col], errors="coerce")
        liq = d if liq is None else liq.merge(d, on="month", how="outer")
    liq["net_liq_b"] = (liq.walcl - liq.tga) / 1e3 - liq.rrp
    liq.sort_values("month").to_csv(RAW / "fred_liquidity_monthly.csv", index=False)
    # data/raw/etf_flows_monthly.csv (spot Bitcoin ETF net flows) is maintained by hand from a public flow tracker
    cm_last = pd.read_csv(RAW / "coinmetrics_btc.csv", usecols=["time", "PriceUSD"]).dropna().time.max()
    rows = []
    for col, tk in (("btc", "BTC-USD"), ("eth", "ETH-USD")):
        h = yf.Ticker(tk).history(start=cm_last, interval="1d")["Close"]
        h.index = h.index.tz_localize(None)
        rows.append(h.rename(col))
    g = pd.concat(rows, axis=1).iloc[1:]
    g.index.name = "date"; g["source"] = "Yahoo Finance daily close"
    g.round(2).to_csv(RAW / "crypto_gap_anchors.csv")
    # FRED
    for sid, fn in (("NASDAQ100", "ndx_weekly.csv"), ("DFII10", "dfii10_weekly.csv")):
        d = fred(sid, "Weekly, Ending Friday", "2020-07-31"); d.to_csv(RAW / fn, index=False)
    mm = None
    for sid in ("M2SL", "UNRATE", "CPIAUCSL", "DFF", "DTWEXBGS", "BAMLH0A0HYM2"):
        d = fred(sid, "Monthly" if sid not in ("M2SL", "UNRATE", "CPIAUCSL") else None)
        d = d.rename(columns={"BAMLH0A0HYM2": "HY_OAS"})
        mm = d if mm is None else mm.merge(d, on="date", how="outer")
    mm.sort_values("date").to_csv(RAW / "macro_monthly.csv", index=False)
    # Strategy fundamentals: append the manual snapshot if it is newer than the last anchor
    f = json.loads((ROOT / "data" / "fundamentals.json").read_text())
    fd = pd.read_csv(RAW / "strategy_fundamentals.csv")
    if f["as_of"] > fd.date.max():
        fd.loc[len(fd)] = [f["as_of"], f["btc_held"], f["basic_shares"] / 1e6, fd.debt_b.iloc[-1], f["preferred_notional"] / 1e9,
                           (f["usd_reserve"] + f["usd_cash"]) / 1e9, "fundamentals.json"]
        fd.to_csv(RAW / "strategy_fundamentals.csv", index=False)
    print("raw history rebuilt")

if __name__ == "__main__":
    latest()
    if "--rebuild" in sys.argv: rebuild()
