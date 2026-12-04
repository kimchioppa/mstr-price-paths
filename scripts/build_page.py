"""Bundle model inputs + results into the page.  python scripts/build_page.py
Reads data/, results/ (v6.json, backtest6.json, factors.json, backtest.json, accuracy.json) and page/template.html, and writes:
  index.html          full HTML document (GitHub Pages or any static host; also opens straight from disk)
  dist/artifact.html  the same page as a fragment, for hosts that supply their own <html>/<head> wrapper
  data/bundle.json    the embedded model data, for inspection"""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import sim6 as S, engine as E, policy as POL

W, B = S.W, S.B
R = lambda f: json.load(open(ROOT / "results" / f))
v6, bt6, bt, fac, acc = R("v6.json"), R("backtest6.json"), R("backtest.json"), R("factors.json"), R("accuracy.json")
trend_model = dict(now=round(float(np.exp(S.TREND["tr"][0]))), mid2030=round(float(np.exp(S.TREND["tr"][-1]))), rho=round(float(S.TREND["rho"]), 4), x0=round(float(S.TREND["x0"]), 3))
Db = pd.DataFrame({"m": W.mnav_ev, "dd": W.btc_dd, "era": np.where(W.index >= "2025-02-01", "2025-26", "2021-24")}).loc["2021-03-01":]
bk = Db.groupby(["era", pd.cut(Db.dd, [-1, -.5, -.3, -.15, -.05, 0.01])], observed=True).m.agg(["median", "min", "max", "count"]).round(2)
premium_by_drawdown = {f"{a}|{b}": v for (a, b), v in bk.to_dict("index").items()}   # descriptive, for the regime table
fund = json.load(open(ROOT / "data" / "fundamentals.json"))
r5 = lambda a, d=5: [float(f"{x:.{d}g}") for x in np.asarray(a, float)]

# cycle overlay: BTC indexed to halving-day price, weekly, weeks 0..208
overlay = []
for h in E.HALVINGS:
    s = B.loc[h:h + pd.Timedelta(weeks=208)]; base = float(B.asof(h))
    overlay.append({"halving": str(h.date()), "w": [round((d - h).days / 7, 1) for d in s.index], "v": [round(float(x / base), 4) for x in s.values]})

# Intraday cycle extremes (exchange prints, see footer): peak date, peak, low date, low
WICKS = [("2013-11-30", 1163, "2015-01-14", 152.4), ("2017-12-17", 19666, "2018-12-15", 3122),
         ("2021-11-10", 69000, "2022-11-21", 15476), ("2025-10-06", 126100, "2026-12-03", 50855)]
REALIZED = 52884.0   # Glassnode via CoinDesk, Dec 3 2026
def first_break():
    """After the first weekly close below the realized price: further fall to the weekly-close low and to the wick."""
    cm = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_btc.csv", usecols=["time", "PriceUSD", "CapMVRVCur"], parse_dates=["time"]).dropna().set_index("time")
    rp = cm.PriceUSD / cm.CapMVRVCur; out = []
    for a, z, ld, lp in [("2014-01-01", "2015-06-30", "2015-01-14", 152.4), ("2018-01-01", "2019-03-31", "2018-12-15", 3122), ("2022-01-01", "2023-03-31", "2022-11-21", 15476)]:
        ww = S.B.loc[a:z]; r = rp.reindex(ww.index, method="ffill"); f0 = ww[ww < r].index[0]; p0 = float(ww[f0])
        wl = float(ww.loc[f0: pd.Timestamp(ld) + pd.Timedelta(days=7)].min())
        out.append(dict(year=a[:4], date=str(f0.date()), price=round(p0), to_weekly=round(wl / p0 - 1, 3), to_wick=round(lp / p0 - 1, 3), weeks=(pd.Timestamp(ld) - f0).days // 7))
    tw = [o["to_weekly"] for o in out]; nxt = [round(tw[-1] * k, 3) for k in (0.55, 0.7, 0.85)]   # the leg keeps shrinking
    return dict(rows=out, next_leg=nxt, from_price=REALIZED, low=[round(REALIZED * (1 + x) * 0.95, -2) for x in nxt])

def cycle_rules():
    """Rules of thumb for the Bitcoin low, wick to wick. Log depth shrinks each cycle; each low sits above the last by a
    shrinking multiple; every past low wicked below the realized price, by less as the top's froth (MVRV) shrank."""
    cm = pd.read_csv(ROOT / "data" / "raw" / "coinmetrics_btc.csv", usecols=["time", "PriceUSD", "CapMVRVCur"], parse_dates=["time"]).dropna().set_index("time")
    rp = cm.PriceUSD / cm.CapMVRVCur; ma = S.B.rolling(200).mean()
    rows = []
    for pk, ph, lo, pl in WICKS:
        r_lo = rp.asof(pd.Timestamp(lo)) if pd.Timestamp(lo) <= cm.index[-1] else REALIZED
        mv_pk = float(cm.CapMVRVCur.loc[pd.Timestamp(pk) - pd.Timedelta(days=5): pd.Timestamp(pk) + pd.Timedelta(days=5)].max())
        rows.append(dict(peak=ph, low=pl, days=(pd.Timestamp(lo) - pd.Timestamp(pk)).days, depth=float(np.log(ph / pl)), mv_low=pl / r_lo, mv_peak=mv_pk, vs_200w=pl / float(ma.asof(pd.Timestamp(lo)))))
    d = [r["depth"] for r in rows[:3]]; lows = [r["low"] for r in rows[:3]]; m = [np.log(lows[i + 1] / lows[i]) for i in range(2)]
    fit = np.polyfit([r["mv_peak"] for r in rows[:3]], [r["mv_low"] for r in rows[:3]], 1); mv_next = float(np.polyval(fit, rows[3]["mv_peak"]))
    now = rows[3]
    return dict(depths=[round(x, 2) for x in d], depth_now=round(now["depth"], 2), low_depth=[round(now["peak"] / np.exp(k), -2) for k in (1.3, 1.15, 1.0)],
                low_t2t=[round(lows[-1] * np.exp(m[-1] * r), -2) for r in (0.5, 0.6, 0.7)], t2t=[round(float(np.exp(x)), 1) for x in m],
                low_vs_prior_peak=[round(rows[i]["low"] / rows[i - 1]["peak"], 2) for i in range(1, 4)], top_to_low_days=[r["days"] for r in rows[:3]], days_now=now["days"],
                mv_lows=[round(r["mv_low"], 2) for r in rows[:3]], mv_now=round(now["mv_low"], 2), mv_peaks=[round(r["mv_peak"], 2) for r in rows],
                mv_next=round(mv_next, 2), low_mv=round(mv_next * REALIZED, -2), vs_200w=[round(r["vs_200w"], 2) for r in rows[:3]], vs_200w_now=round(now["vs_200w"], 2),
                first_break=first_break(), wicks=[dict(peak=r["peak"], low=r["low"], days=r["days"], dd=round(r["low"] / r["peak"] - 1, 3), mv_low=round(r["mv_low"], 2)) for r in rows])


# engine parameters for the in-browser simulator (mirrors analysis/sim6.py)
P = S.PREM
eng = dict(start=S.START, H=S.H, win=list(S.WIN), hz=[[k, int(v)] for k, v in S.HZ.items()], fan_t=S.FAN_T.tolist(),
           rec=r5(S.REC), seg=[r5(S.CYC["src"][k]) for k in S.CYC["keys"]], segw=S.CYC["w"].tolist(), L_last=S.CYC["L_last"],
           L_next=[S.CYC["L_next"][k] for k in S.CYC["keys"]], decay=list(E.MACRO_DECAY),
           trend=dict(tr=r5(S.TREND["tr"], 7), rho=float(S.TREND["rho"]), e=r5(S.TREND["e"]), shift=float(S.TREND["shift"])),
           prem=dict(a=P["a"], b=P["b"], c=P["c"], phi=P["phi"], u_last=P["u_last"], share=P["share"], sig_s=P["sig_s"], phi_s=E.PHI_S, innov=r5(P["innov"])),
           policy=POL.DEFAULTS, base=dict(E.BASE), cfg={k: v for k, v in S.BASE.items() if k not in ("policy",)},
           shocks=dict(bear27=S.BEAR27, bear28=S.BEAR28, capit=__import__("run6").CAPIT, recov=__import__("run6").RECOV, qdrag=S.QDRAG, qfix=S.QFIX), market=dict(btc=S.START_BTC, mstr=S.START_MSTR, btc_ath=S.ATH),
           wick=dict(sig_b=S.SIG_B, sig_m=S.SIG_M, low_btc=S.LOW_SO_FAR["btc"], low_mstr=S.LOW_SO_FAR["mstr"]))

hist = W.loc["2020-08-14":, ["mstr", "btc", "mnav_ev", "mnav_eq"]]
last_change = lambda c: str(W[c].dropna()[W[c].dropna().diff().fillna(1).ne(0)].index[-1].date())   # forward-filled columns: when the value last moved
fresh = dict(prices=str(W.index[-1].date()), fundamentals=fund["as_of"], mvrv=last_change("mvrv"), credit=last_change("hy_oas"),
             dollar=last_change("dtwexbgs"), ctx="2026-11-30")
data = {
    "asof": S.START,
    "snap": {"btc": S.START_BTC, "mstr": S.START_MSTR, "btc_ath": S.ATH,
             "btc_held": fund["btc_held"], "shares": fund["basic_shares"], "pref": fund["preferred_notional"],
             "cash": fund["usd_reserve"] + fund["usd_cash"], "div_rate": fund["blended_pref_rate"],
             "cost_basis": fund["avg_cost_per_btc"], "etf_cost": 85600, "strc": fund["strc_price"],
             "btc_yield_ytd": fund["btc_yield_ytd"], "fed_funds": float(W.dff.iloc[-1])},
    "converts": [{"name": n, "notional": v, "conv": c, "put": d} for n, v, c, d in E.CONVERTS],
    "hist": {"d": [str(d.date()) for d in hist.index], "mstr": hist.mstr.round(2).tolist(), "btc": hist.btc.round(0).tolist(),
             "mev": hist.mnav_ev.round(3).tolist(), "meq": hist.mnav_eq.round(3).tolist()},
    "eng": eng, "v6": v6,
    "bt6": {k: bt6[k] for k in ("design", "singles", "per_cycle_best", "grid", "chosen", "mstr")},
    "overlay": overlay,
    "bt": {k: bt[k] for k in ["attribution_legs", "variance_shares", "mnav_regimes", "btc_cycles", "rel_strength_now"]},
    "acc": {"basis": acc["premium_basis"], "grid": acc["premium_grid"]["eqinc"]},
    "prem_stats": {"p_dd": P.get("p_dd"), "p_pref": P.get("p_pref"), "r2": P.get("r2")},
    "trend_model": trend_model, "premium_by_drawdown": premium_by_drawdown,
    "factors": {"scorecard": fac["scorecard"], "contest": fac["premium_contest"], "tri": {**fac["triangulation"], **cycle_rules()}},
    "fresh": fresh,
    "trendcheck": json.load(open(ROOT / "results" / "trendcheck.json")) if (ROOT / "results" / "trendcheck.json").exists() else None,
    "earlycheck": json.load(open(ROOT / "results" / "earlycheck.json")) if (ROOT / "results" / "earlycheck.json").exists() else None,
    "tailcheck": json.load(open(ROOT / "results" / "tailcheck.json")) if (ROOT / "results" / "tailcheck.json").exists() else None,
    "needle": json.load(open(ROOT / "results" / "needle.json")) if (ROOT / "results" / "needle.json").exists() else None,
    # market context from dated sources (see footer); refreshed by hand
    "ctx": {"etf_nov_b": -6.2, "etf_cum_b": 50.9, "etf_peak_b": 61.2, "btc_dom": 59.3, "btc_dom_date": "2026-11-18", "usdt_dom": 8.25,
            "stable_30d_b": -14.2, "net_liq_t": 5.82, "nfci": -0.43, "strc_bb_week_m": 227, "repo_left_m": 893,
            # cycle extremes and on-chain levels from dated public sources (footer); refreshed by hand
            "btc_peak": 126100, "btc_peak_date": "2025-10-06", "btc_low": S.LOW_SO_FAR["btc"], "btc_low_date": S.LOW_SO_FAR["btc_date"],
            "realized": REALIZED, "realized_date": "2026-12-03", "ma200w": round(float(S.B.rolling(200).mean().iloc[-1])), "ma50w": round(float(S.B.rolling(50).mean().iloc[-1])), "june_close": 58525,
            "sth_cost": 72720, "etf_cost": 85600, "supply_profit": 0.436, "btc_at_loss_m": 11.35, "onchain_date": "2026-11-23",
            "kalshi": {"date": "2026-11-18", "below55": 0.38, "below50": 0.21, "below45": 0.12}, "hike_odds": 0.95, "fomc": "2026-12-09",
            "mstr_low_intraday": S.LOW_SO_FAR["mstr"], "mstr_low_intraday_date": S.LOW_SO_FAR["mstr_date"], "mstr_low_close": round(float(W.loc["2026"].mstr.min()), 2), "mstr_low_date": str(W.loc["2026"].mstr.idxmin().date())},
}
# browser-engine parity, from tests/js6.json (written by tests/parity6.mjs)
pj = ROOT / "tests" / "js6.json"
if pj.exists():
    js6 = json.load(open(pj)); py = {"Base": v6["base"]["headline"], **{r["name"]: r["headline"] for r in v6["scenarios"]},
                                     "Cycle pattern only": next(r for r in v6["sens"]["rows"] if r["name"] == "Bitcoin model")["low"]}
    pr = [abs(j[f] / py[k][f] - 1) for k, j in js6.items() if k in py for f in ("btc_top", "mstr_top", "mstr_peak", "mstr_low", "mstr_2028", "mstr_end", "mnav_top", "btc_low")]
    pb = [abs(j[f] - py[k][f]) * 100 for k, j in js6.items() if k in py for f in ("p_half", "p_beat_end")]
    data["parity"] = dict(price=round(max(pr), 4), prob=round(max(pb), 2), n=len(js6))
js = json.dumps(data, separators=(",", ":"))
tpl = (ROOT / "page" / "template.html").read_text()
frag = tpl.replace("/*__DATA__*/null", js).replace("/*__ENGINE__*/", (ROOT / "page" / "engine6.js").read_text().replace("</script", "<\\/script"))
head, body = frag.split("</style>", 1)
h = v6["base"]["headline"]
og_desc = (f"Enter your MSTR cost and see it at any Bitcoin price and premium. Base case from 1,000,000 simulated paths: Bitcoin near "
           f"${h['btc_top'] / 1e3:,.0f}k and MSTR near ${round(h['mstr_top'], -1):,.0f} by end-2029. Back-tested, independent, not investment advice.")
og = ('<meta property="og:type" content="website">\n<meta property="og:title" content="MSTR Price Paths">\n'
      f'<meta property="og:description" content="{og_desc}">\n<meta property="og:image" content="og.jpg">\n'
      '<meta name="twitter:card" content="summary_large_image">\n<meta name="twitter:title" content="MSTR Price Paths">\n'
      f'<meta name="twitter:description" content="{og_desc}">\n<meta name="twitter:image" content="og.jpg">\n')
doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
       '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
       + og + head + "</style>\n</head>\n<body>" + body + "\n</body>\n</html>\n")
(ROOT / "index.html").write_text(doc)
(ROOT / "dist").mkdir(exist_ok=True)
(ROOT / "dist" / "artifact.html").write_text(frag)
(ROOT / "data" / "bundle.json").write_text(js)
print("index.html written:", round(len(doc) / 1024), "KB; data", round(len(js) / 1024), "KB")
