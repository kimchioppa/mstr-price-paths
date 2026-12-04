"""v6 back-tests. Every forecast uses only data available at its start. Writes results/backtest6.json.  Run from analysis/.

1. Bitcoin, 54 bear-phase starts (100-170 weeks after the 2012, 2016 and 2020 halvings, every 4 weeks), scored 26-156
   weeks ahead with 20,000 paths per model. Models: halving cycle, random walk, trend pull, plus the v5 anchor (tested,
   rejected). The weights and the narrowing are chosen TOGETHER by leave-one-cycle-out score: for each scored cycle,
   weights come from the other cycle's best weights shrunk toward equal by lambda; the pair (lambda, k) with the best
   total wins, subject to 90% ranges holding >= 90% of outcomes in both cycles.
2. MSTR full system on the actual price from the 2022-23 starts, with honest weights (fit on 2018-19 only) versus the
   weights fit on all data, and a naive random walk.
(Ported and extended from the v5 package: v5/backtest_btc.py and v5/backtest_mstr.py.)"""
import json, itertools, numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
import engine as E, btc_models as M

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date"); WF = W[W.index.dayofweek == 4]
B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
HZ = (26, 52, 78, 104, 130, 156); HMAX = 156; N = 20_000; rng = np.random.default_rng(2026)
MODELS = ["cycle", "rw", "trend"]

def kde_ls(s, x):
    bw = 1.06 * s.std() * len(s) ** -0.2 + 1e-9
    return float(np.log(np.mean(np.exp(-0.5 * ((np.log(x) - s) / bw) ** 2)) / (bw * np.sqrt(2 * np.pi)) + 1e-300))
def ramp(k, H): return np.clip(1 - (1 - k) * np.arange(H + 1) / 52, k, 1.0)
def cov(p): p = np.asarray(p); return dict(cov50=round(float(((p > .25) & (p < .75)).mean()), 2), cov90=round(float(((p > .05) & (p < .95)).mean()), 2), mean_pit=round(float(p.mean()), 2))

# ------------------------------------------------------------------ 1. Bitcoin
rows, SAMPLES = [], {}
for k in (0, 1, 2):
    for ph in range(100, 171, 4):
        t = E.HALVINGS[k] + pd.Timedelta(weeks=ph); t = B.index[B.index.get_indexer([t], method="nearest")[0]]
        if t + pd.Timedelta(weeks=HMAX) > B.index.max(): continue
        start = float(B.loc[t]); past = np.log(B.loc[:t]).diff().dropna().values[-104:]; rec = past - past.mean(); vol = float(past.std())
        P = {}
        C = M.cycle_setup(B, t, ph, HMAX, k)
        if C is not None: P["cycle"] = M.cycle_paths(C, start, HMAX, N, rng, rec, vol)
        P["rw"] = M.rw_paths(start, HMAX, N, rng, rec, vol)
        P["trend"] = M.trend_paths(M.trend_setup(B, t, HMAX, start=start), start, HMAX, N, rng)
        P["anchor"] = M.anchor_paths(M.anchor_setup(B, t), start, HMAX, N, rng)
        if C is not None: SAMPLES[(k, str(t.date()))] = {m: P[m][:, list(HZ)].astype(np.float32) for m in MODELS}
        for h in HZ:
            real = float(B.asof(t + pd.Timedelta(weeks=h))); r = dict(origin=str(t.date()), cycle=k, h=h, real=real)
            for m, L in P.items(): r["f_" + m] = np.exp(kde_ls(L[:, h], real)); r["p_" + m] = float((L[:, h] < np.log(real)).mean())
            rows.append(r)
R = pd.DataFrame(rows); R12 = R[R.cycle >= 1].dropna(subset=["f_cycle"])
def score(df, models, w): F = np.stack([df["f_" + m].values for m in models], 1); return float(np.log(F @ np.asarray(w) + 1e-300).sum())
def best_w(df, models, step=0.05):
    best = None; grid = np.arange(0, 1 + 1e-9, step)
    for c in itertools.product(grid, repeat=len(models) - 1):
        if sum(c) > 1 + 1e-9: continue
        w = np.array(list(c) + [1 - sum(c)]); s = score(df, models, w)
        if best is None or s > best[0]: best = (s, w)
    return best[1]
singles = {m: {f"cycle{k}": round(float(np.log(R[R.cycle == k]["f_" + m]).sum()), 1) for k in (0, 1, 2) if not R[R.cycle == k]["f_" + m].isna().any()} for m in ("cycle", "rw", "trend", "anchor")}
per = {k: best_w(R12[R12.cycle == k], MODELS) for k in (1, 2)}
per4 = {k: best_w(R12[R12.cycle == k], MODELS + ["anchor"], step=0.1) for k in (1, 2)}
eq = np.ones(3) / 3

def mix_score(cyc, w, k):
    ls, pits = 0.0, []
    for (cc, o), P in SAMPLES.items():
        if cc != cyc: continue
        nn = [int(round(x * N)) for x in w]; L = np.concatenate([P[m][:nn[i]] for i, m in enumerate(MODELS) if nn[i] > 0]).astype(np.float64)
        med = np.median(L, 0, keepdims=True); kt = ramp(k, HMAX)[list(HZ)][None, :]; L2 = med + kt * (L - med); t = pd.Timestamp(o)
        for j, h in enumerate(HZ):
            real = float(B.asof(t + pd.Timedelta(weeks=h))); ls += kde_ls(L2[:, j], real); pits.append((h, float((L2[:, j] < np.log(real)).mean())))
    return ls, pits
grid = []
for lam in (0.0, 0.25, 0.5, 0.75):
    for k in (0.8, 0.85, 0.9, 0.95, 1.0):
        s1, p1 = mix_score(1, (1 - lam) * per[2] + lam * eq, k); s2, p2 = mix_score(2, (1 - lam) * per[1] + lam * eq, k)
        c1, c2 = cov([p for _, p in p1]), cov([p for _, p in p2])
        grid.append(dict(lam=lam, k=k, c1=round(s1, 1), c2=round(s2, 1), total=round(s1 + s2, 1), cov90=[c1["cov90"], c2["cov90"]], cov50=[c1["cov50"], c2["cov50"]],
                         ok=bool(min(c1["cov90"], c2["cov90"]) >= 0.90), w=[round(x, 3) for x in (1 - lam) * (per[1] + per[2]) / 2 + lam * eq],
                         pit_by_h={str(h): round(float(np.mean([p for hh, p in p1 + p2 if hh == h])), 2) for h in HZ}))
ok = [g for g in grid if g["ok"]]; chosen = max(ok, key=lambda g: g["total"])
print("chosen", {k: chosen[k] for k in ("lam", "k", "c1", "c2", "total", "cov90", "w")})
for g in sorted(grid, key=lambda g: -g["total"])[:8]: print("  ", {k: g[k] for k in ("lam", "k", "total", "cov90", "ok", "w")})

# ------------------------------------------------------------------ 2. MSTR full system (2022-23 starts)
PHI_S = 0.5 ** (1 / 52); PREF = pd.Timestamp("2025-02-01"); SIG = 0.05; NM = 6000; HM = 78
def fit_layer(o):
    D = pd.DataFrame({"y": np.log(W.mnav_eq), "dd": W.btc_dd, "pref": (W.index >= PREF).astype(float)}).loc["2021-03-01":o].dropna()
    cols = ["dd"] + (["pref"] if D.pref.sum() >= 8 else []); m = sm.OLS(D.y, sm.add_constant(D[cols])).fit(); u = m.resid.values
    phi = float(np.corrcoef(u[:-1], u[1:])[0, 1]); return dict(par=m.params, cols=cols, phi=phi, inn=u[1:] - phi * u[:-1], u0=float(u[-1]), y0=float(D.y.values[-1]), rw=float(np.diff(D.y.values).std()))
def layer(L, DD, dates, n, naive):
    if naive: return L["y0"] + np.cumsum(L["rw"] * rng.standard_normal((n, len(dates))), 1)
    vf = L["inn"].var() / max(1 - L["phi"] ** 2, 1e-6); vs = SIG ** 2 / (1 - PHI_S ** 2); sh = vs / (vs + vf)
    u = np.full(n, L["u0"] * (1 - sh)); s = np.full(n, L["u0"] * sh); out = np.zeros((n, len(dates)))
    for j, d in enumerate(dates):
        u = L["phi"] * u + L["inn"][rng.integers(0, len(L["inn"]), n)]; s = PHI_S * s + SIG * rng.standard_normal(n)
        out[:, j] = L["par"]["const"] + L["par"]["dd"] * DD[:, j] + (L["par"]["pref"] * float(d >= PREF) if "pref" in L["cols"] else 0) + u + s
    return out
honest_w = 0.5 * per[1] + 0.5 * eq          # what a forecaster in 2022-23 could have known: 2018-19 only, same shrink
VERS = {"Naive random walk": (dict(rw=1.0), 1.0, True), "Weights fit on all data, no narrowing (shipped Dec 2)": (dict(cycle=.29, rw=.17, trend=.54), 1.0, False),
        "This model: weights fit on both cycles, narrowing 0.8": (dict(cycle=.29, rw=.17, trend=.54), chosen["k"], False),
        "Honest: weights from 2018-19 only, narrowing 0.8": (dict(zip(MODELS, honest_w)), chosen["k"], False)}
mrows = []
for ph in range(100, 171, 4):
    t = E.HALVINGS[2] + pd.Timedelta(weeks=ph); t = B.index[B.index.get_indexer([t], method="nearest")[0]]
    start = float(B.loc[t]); past = np.log(B.loc[:t]).diff().dropna().values[-104:]; rec = past - past.mean(); vol = float(past.std())
    C = M.cycle_setup(B, t, ph, HM, 2)
    P = dict(cycle=M.cycle_paths(C, start, HM, NM, rng, rec, vol), rw=M.rw_paths(start, HM, NM, rng, rec, vol), trend=M.trend_paths(M.trend_setup(B, t, HM, start=start), start, HM, NM, rng))
    o = WF.index[WF.index.get_indexer([t], method="nearest")[0]]; L = fit_layer(o); x0 = W.loc[o]; fd = [t + pd.Timedelta(weeks=h) for h in range(1, HM + 1)]
    for v, (mix, k, naive) in VERS.items():
        Lb = np.concatenate([P[m][:int(round(w * NM))] for m, w in mix.items() if w > 0]); med = np.median(Lb, 0, keepdims=True); Lb = med + ramp(k, HM)[None, :] * (Lb - med)
        paths = np.exp(Lb); ath = np.maximum.accumulate(np.maximum(paths, float(B.loc[:t].max())), 1); lm = layer(L, (paths / ath - 1)[:, 1:], fd, len(paths), naive)
        for h in (26, 52, 78):
            x = WF.iloc[WF.index.get_indexer([fd[h - 1]], method="nearest")[0]]
            mcap = np.exp(lm[:, h - 1]) * x.nav_b * paths[:, h] / x.btc - ((x.debt_b + x.pref_b - x.cash_b) - (x0.debt_b + x0.pref_b - x0.cash_b))
            px = np.maximum(mcap, 0.01) * 1e9 / (x.basic_shares_m * 1e6); real = float(x.mstr)
            mrows.append(dict(v=v, h=h, ls=kde_ls(np.log(px), real), pit=float((px < real).mean()), err=float(np.log(np.median(px) / real))))
MR = pd.DataFrame(mrows); mstr = {}
for v, g in MR.groupby("v", sort=False):
    mstr[v] = dict(logscore=round(float(g.ls.sum()), 1), med_miss=round(float(np.exp(np.median(g.err)) - 1), 3), **cov(g.pit.values), n=len(g),
                   by_h={str(h): dict(miss=round(float(np.exp(np.median(gg.err)) - 1), 3), pit=round(float(gg.pit.mean()), 2)) for h, gg in g.groupby("h")})
    print(v, {k: mstr[v][k] for k in ("logscore", "med_miss", "cov90", "cov50")})

out = dict(design=dict(origins=int(R.origin.nunique()), scores=len(R), paths_per_model=N, horizons=list(HZ)),
           singles=singles, per_cycle_best={str(k): [round(x, 2) for x in v] for k, v in per.items()},
           per_cycle_best_with_anchor={str(k): [round(x, 2) for x in v] for k, v in per4.items()},
           grid=grid, chosen=chosen, mstr=mstr)
json.dump(out, open(ROOT / "results" / "backtest6.json", "w"), indent=1, default=float)
print("wrote results/backtest6.json")
