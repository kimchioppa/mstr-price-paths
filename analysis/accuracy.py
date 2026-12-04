"""Accuracy contests, all out of sample: every forecast uses only data available at its start date.
Writes results/accuracy.json, which sets the model's Bitcoin weights and premium basis.  Run from analysis/.

A. Premium layer (quarterly starts 2022-25, given Bitcoin's realized path and the realized balance sheet):
   enterprise basis (EV / Bitcoin NAV, Strategy's definition) vs equity basis (market cap / Bitcoin NAV) vs equity
   basis with new net claims charged at face value (what the engine uses) vs a naive random-walk premium.
B. Bitcoin models from 36 bear-phase starts (100-170 weeks after the 2016 and 2020 halvings), scored 26-104 weeks out:
   halving-cycle analogs, a random walk, and a trend pull toward a power-law trend (flattening, and straight).
   Mixture weights by log score, shrunk halfway to equal weights (two cycles of evidence). Also: drop the 2012
   template? tighter cycle-size spread?
C. Full system from the 2022-23 starts: simulated Bitcoin + premium layer, scored on the actual MSTR price.
   New model vs the previous model (cycle/random walk 75/25, enterprise basis) vs a naive system.
"""
import json, numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from engine import simulate, fit_premium, trend_setup, HALVINGS

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date"); WF = W[W.index.dayofweek == 4]
B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
prem_now = fit_premium(W)
PHI_S = 0.5 ** (1 / 52); PREF_ERA = pd.Timestamp("2025-02-01")
GAIN = [np.log(1129 / 0.3), np.log(17702 / 207.6), np.log(64079 / 3199), np.log(122348 / 16522)]
rng = np.random.default_rng(11)

def kde_logscore(sample, x):
    s = np.log(np.maximum(sample, 1e-9)); bw = 1.06 * s.std() * len(s) ** -0.2 + 1e-9
    return float(np.log(np.mean(np.exp(-0.5 * ((np.log(x) - s) / bw) ** 2)) / (bw * np.sqrt(2 * np.pi)) + 1e-300))
def cov(p): p = np.asarray(p, float); return dict(cov50=round(float(((p > .25) & (p < .75)).mean()), 2), cov90=round(float(((p > .05) & (p < .95)).mean()), 2), mean_pit=round(float(p.mean()), 2))

# ------------------------------------------------------------------ premium layer pieces
def fit_layer(o, basis):
    y = np.log(W.mnav_ev if basis == "ev" else W.mnav_eq)
    D = pd.DataFrame({"y": y, "dd": W.btc_dd, "pref": (W.index >= PREF_ERA).astype(float)}).loc["2021-03-01":o].dropna()
    cols = ["dd"] + (["pref"] if D.pref.sum() >= 8 else [])
    m = sm.OLS(D.y, sm.add_constant(D[cols])).fit(); u = m.resid.values
    phi = float(np.corrcoef(u[:-1], u[1:])[0, 1]); inn = u[1:] - phi * u[:-1]
    return dict(par=m.params, cols=cols, phi=phi, inn=inn, u0=float(u[-1]), y0=float(D.y.values[-1]), rw_sd=float(np.diff(D.y.values).std()))
def layer_paths(L, dd_paths, dates, sig_s, n, naive=False):
    """ln premium paths (n x len(dates)) given drawdown paths (n x len(dates))."""
    if naive: return L["y0"] + np.cumsum(L["rw_sd"] * rng.standard_normal((n, len(dates))), axis=1)
    vf = L["inn"].var() / max(1 - L["phi"] ** 2, 1e-6); vs = sig_s ** 2 / (1 - PHI_S ** 2); sh = vs / (vs + vf)
    u = np.full(n, L["u0"] * (1 - sh)); s = np.full(n, L["u0"] * sh); out = np.zeros((n, len(dates)))
    for k, d in enumerate(dates):
        u = L["phi"] * u + L["inn"][rng.integers(0, len(L["inn"]), n)]; s = PHI_S * s + sig_s * rng.standard_normal(n)
        out[:, k] = L["par"]["const"] + L["par"]["dd"] * dd_paths[:, k] + (L["par"]["pref"] * float(d >= PREF_ERA) if "pref" in L["cols"] else 0.0) + u + s
    return out
def price_from(basis, lm, x, x0, nav=None):
    """MSTR price from a premium; nav defaults to the realized Bitcoin NAV."""
    m = np.exp(lm); nav = x.nav_b if nav is None else nav
    if basis == "ev": mcap = m * nav - x.debt_b - x.pref_b + x.cash_b
    elif basis == "eq": mcap = m * nav
    else: mcap = m * nav - ((x.debt_b + x.pref_b - x.cash_b) - (x0.debt_b + x0.pref_b - x0.cash_b))   # "eqinc"
    return np.maximum(mcap, 0.01) * 1e9 / (x.basic_shares_m * 1e6)

# ------------------------------------------------------------------ A. premium basis contest (realized Bitcoin)
A, GRID = {}, {}
origins = [WF.index[WF.index.get_indexer([o], method="nearest")[0]] for o in pd.date_range("2022-03-31", "2025-12-31", freq="QE")]
for basis in ("ev", "eq", "eqinc", "naive"):
    GRID[basis] = []
    for sig in ((0.0, 0.02, 0.035, 0.05, 0.065) if basis != "naive" else (0.0,)):
        ls, pits, late = 0.0, [], 0.0
        for o in origins:
            L = fit_layer(o, "eq" if basis in ("eqinc", "naive") else basis); x0 = W.loc[o]
            fut = WF.loc[o:].iloc[1:53]; dd = np.tile(fut.btc_dd.values, (3000, 1))
            lm = layer_paths(L, dd, fut.index, sig, 3000, naive=basis == "naive")
            for k in (12, 25, 51):
                if k >= len(fut): continue
                x = fut.iloc[k]; px = price_from("eqinc" if basis == "naive" else basis, lm[:, k], x, x0)
                s_ = kde_logscore(px, x.mstr); ls += s_; late += s_ if o >= pd.Timestamp("2024-06-30") else 0.0; pits.append((px < x.mstr).mean())
        GRID[basis].append(dict(sigma_s=sig, logscore=round(ls, 1), logscore_late=round(late, 1), **cov(pits)))
    A[basis] = max(GRID[basis], key=lambda r: r["logscore"]); print("A", basis, A[basis])

# ------------------------------------------------------------------ B. Bitcoin models, plus samples for C
def trend_paths(t, H, n, deg=2):
    T = trend_setup(B, t, H, deg=deg); x = np.full(n, T["x0"]); out = np.zeros((n, H + 1)); out[:, 0] = float(B.loc[t])
    for k in range(1, H + 1):
        x = T["rho"] * x + T["e"][rng.integers(0, len(T["e"]), n)]; out[:, k] = np.exp(T["tr"][k] + x)
    return out, T["rho"]
def layer_on(paths, t, basis, sig, naive=False):
    """MSTR price samples at 26/52/78 weeks for simulated Bitcoin paths, on the realized balance sheet."""
    ath = np.maximum.accumulate(np.maximum(paths, float(B.loc[:t].max())), axis=1); DD = paths / ath - 1
    o = WF.index[WF.index.get_indexer([t], method="nearest")[0]]; L = fit_layer(o, "ev" if basis == "ev" else "eq"); x0 = W.loc[o]
    fd = [t + pd.Timedelta(weeks=h) for h in range(1, 79)]
    lm = layer_paths(L, DD[:, 1:], fd, sig, len(paths), naive=naive); out = {}
    for h in (26, 52, 78):
        x = WF.iloc[WF.index.get_indexer([fd[h - 1]], method="nearest")[0]]
        out[h] = (price_from(basis, lm[:, h - 1], x, x0, nav=x.nav_b * paths[:, h] / x.btc), float(x.mstr))
    return out
rows, SYS = [], []
H = 156; HZ = (26, 52, 78, 104, 130, 156); N = 6000
for j in (1, 2):
    for ph in range(100, 171, 4):
        t = HALVINGS[j] + pd.Timedelta(weeks=ph); t = B.index[B.index.get_indexer([t], method="nearest")[0]]
        if t + pd.Timedelta(weeks=H) > B.index.max(): continue
        keys = [k for k in range(j) if HALVINGS[k] + pd.Timedelta(weeks=ph + H) <= t]
        sw = [0.2, 0.35, 0.45]; wts = tuple(sw[k] if k in keys else 0.0 for k in range(3))
        wts_no12 = tuple(0.0 if k == 0 else w for k, w in enumerate(wts))
        ratios = [GAIN[i + 1] / GAIN[i] for i in range(j)]; past = np.log(B.loc[:t]).diff().dropna().values[-104:]
        common = dict(n_paths=N, horizon=H, start_btc=float(B.loc[t]), start_ath=float(B.loc[:t].max()), start_date=str(t.date()),
                      phase_weeks=ph, decay_mean=float(np.mean(ratios)), target_vol=float(past.std()), prem=prem_now, B=B,
                      policy=False, L_last=GAIN[j], rec=past, seed=7 + ph)
        oc = simulate(cycle=True, src_weights=wts, **common)["btc"]; on = simulate(cycle=False, src_weights=wts, **common)["btc"]
        ot, rho = trend_paths(t, H, N); ot1, _ = trend_paths(t, H, N, deg=1)
        oc12 = simulate(cycle=True, src_weights=wts_no12, **common)["btc"] if sum(wts_no12) > 0 else None
        ocT = simulate(cycle=True, src_weights=wts, decay_sd=0.05, **{k: v for k, v in common.items() if k != "decay_sd"})["btc"]
        for h in HZ:
            real = float(B.asof(t + pd.Timedelta(weeks=h)))
            rows.append(dict(origin=str(t.date()), cycle=j, h=h, real=real, fc=np.exp(kde_logscore(oc[:, h], real)), fn=np.exp(kde_logscore(on[:, h], real)),
                             ft=np.exp(kde_logscore(ot[:, h], real)), ft1=np.exp(kde_logscore(ot1[:, h], real)),
                             fc12=np.exp(kde_logscore(oc12[:, h], real)) if oc12 is not None else np.nan, fcT=np.exp(kde_logscore(ocT[:, h], real)),
                             pc=(oc[:, h] < real).mean(), pn=(on[:, h] < real).mean(), pt=(ot[:, h] < real).mean(), pT=(ocT[:, h] < real).mean(), rho=rho))
        if j == 2:   # keep MSTR samples per Bitcoin model for C
            SYS.append(dict(origin=str(t.date()),
                            new={m: layer_on(p, t, "eqinc", A["eqinc"]["sigma_s"]) for m, p in (("c", oc), ("n", on), ("t", ot))},
                            old={m: layer_on(p, t, "ev", A["ev"]["sigma_s"]) for m, p in (("c", oc), ("n", on))},
                            naive=layer_on(on, t, "eqinc", 0.0, naive=True)))
R = pd.DataFrame(rows)
def best_w(df):
    best = None
    for a in np.arange(0, 1.0001, 0.05):
        for b_ in np.arange(0, 1.0001 - a, 0.05):
            c = 1 - a - b_; ls = float(np.log(a * df.fc + b_ * df.fn + c * df.ft + 1e-300).sum())
            if best is None or ls > best[0]: best = (ls, round(a, 2), round(b_, 2), round(c, 2))
    return best
best = best_w(R); per = {j: best_w(R[R.cycle == j]) for j in (1, 2)}
# Each past cycle gets one vote (its own best weights), then shrink halfway to equal weights: two cycles is thin evidence.
wb = (np.array(per[1][1:]) + np.array(per[2][1:])) / 2
w_use = np.round(0.5 * wb + 0.5 / 3, 2); w_use[2] = round(1 - w_use[0] - w_use[1], 2)
loco = {}
for j, k in ((1, 2), (2, 1)):   # leave one cycle out: weights fit on the other cycle, scored on this one
    w = per[k][1:]; d = R[R.cycle == j]; loco[str(j)] = dict(weights=list(w), score=round(float(np.log(w[0] * d.fc + w[1] * d.fn + w[2] * d.ft + 1e-300).sum()), 1),
                                                           cycle_only=round(float(np.log(d.fc).sum()), 1))
pit_new = w_use[0] * R.pc + w_use[1] * R.pn + w_use[2] * R.pt; pit_old = 0.75 * R.pc + 0.25 * R.pn
L_ = lambda s: round(float(np.log(s).sum()), 1)
res_B = dict(origins=int(R.origin.nunique()), scores=len(R),
             logscore=dict(cycle=L_(R.fc), nocycle=L_(R.fn), trend=L_(R.ft), trend_straight=L_(R.ft1),
                           old_mix=L_(0.75 * R.fc + 0.25 * R.fn), best_mix=round(best[0], 1), new_mix=L_(w_use[0] * R.fc + w_use[1] * R.fn + w_use[2] * R.ft)),
             by_cycle={str(j): dict(cycle=L_(R[R.cycle == j].fc), nocycle=L_(R[R.cycle == j].fn), trend=L_(R[R.cycle == j].ft), trend_straight=L_(R[R.cycle == j].ft1)) for j in (1, 2)},
             best_weights=dict(cycle=best[1], nocycle=best[2], trend=best[3]),
             per_cycle_weights={str(j): dict(cycle=per[j][1], nocycle=per[j][2], trend=per[j][3]) for j in (1, 2)}, leave_one_cycle_out=loco,
             w_used=dict(cycle=float(w_use[0]), nocycle=float(w_use[1]), trend=float(w_use[2])),
             cal_old=cov(pit_old), cal_new=cov(pit_new) | dict(pit_by_h={str(k): v for k, v in R.assign(p=pit_new).groupby("h").p.mean().round(2).to_dict().items()}),
             cal_trend=cov(R.pt), cal_cycle=cov(R.pc),
             drop2012=dict(keep=L_(R[R.cycle == 2].fc), drop=L_(R[R.cycle == 2].fc12)),
             decay_sd=dict(sd10=L_(R.fc), sd05=L_(R.fcT)), trend_rho_median=round(float(R.rho.median()), 4))
print("B", json.dumps(res_B))

# ------------------------------------------------------------------ C. full system
def mix(samples, w):
    """Weighted mixture of independent per-model samples (first share of each)."""
    return np.concatenate([samples[m][:int(round(wi * N))] for m, wi in w.items() if wi > 0])
sc = {"new": [], "old": [], "naive": []}
for r in SYS:
    for h in (26, 52, 78):
        real = r["new"]["c"][h][1]
        new = mix({m: r["new"][m][h][0] for m in "cnt"}, dict(c=w_use[0], n=w_use[1], t=w_use[2]))
        old = mix({m: r["old"][m][h][0] for m in "cn"}, dict(c=0.75, n=0.25))
        nv = r["naive"][h][0]
        for k, s_ in (("new", new), ("old", old), ("naive", nv)):
            sc[k].append(dict(ls=kde_logscore(s_, real), pit=float((s_ < real).mean()), err=float(np.log(np.median(s_) / real))))
res_C = {k: dict(logscore=round(sum(x["ls"] for x in v), 1), **cov([x["pit"] for x in v]), med_err=round(float(np.median([x["err"] for x in v])), 3), n=len(v)) for k, v in sc.items()}
print("C", json.dumps(res_C))
json.dump({"premium_basis": A, "premium_grid": GRID, "bitcoin": res_B, "full_system": res_C,
           "chosen": {"btc_w": [float(w) for w in w_use], "basis": "eqinc", "sigma_s": A["eqinc"]["sigma_s"]}},
          open(ROOT / "results" / "accuracy.json", "w"), indent=1, default=float)
print("wrote results/accuracy.json")
