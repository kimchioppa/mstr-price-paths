"""v6 engine and summaries.

Bitcoin: three models in exact proportions (halving-cycle analogs / random walk / trend pull = 29 / 17 / 54), weights
and narrowing chosen together out of sample (backtest6.py). Narrowing pulls log price toward the weekly median of the
whole run, easing in to k = 0.8 by week 52. Two passes: pass 1 builds the median from Bitcoin alone (cheap), pass 2 runs
the premium and the balance sheet.
Premium: ln(market cap / Bitcoin value) = a + b*drawdown + c*post-2025 regime + fast AR(1) + slow AR(1); new debt or
preferred counts at face value. Judgment shifts phase in at the slow residual's speed, so week 0 is the market price.
Policy: Strategy's 8-K behaviour, one weekly step (policy.py, unit-tested).
Common random numbers: chunk c of seed s always draws from the same six streams, so settings that do not touch Bitcoin
reuse identical Bitcoin paths, and results do not depend on how a run is split.
Lows are intraday: each week's low comes from a Brownian bridge between its closes (tail.py). A near-term calibration to the state
model in tail.py (resampling paths) was tested in tailcheck.py and rejected, so tilt=False."""
import numpy as np, pandas as pd
from pathlib import Path
import engine as E, btc_models as M, policy as POL, tail as T

ROOT = Path(__file__).resolve().parents[1]
W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date")
B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
START = str(W.index[-1].date()); H = 187; CHUNK = 25_000
DATES = pd.date_range(START, periods=H + 1, freq="7D")
START_BTC, ATH, START_MSTR = float(W.btc.iloc[-1]), float(W.btc_ath.iloc[-1]), float(W.mstr.iloc[-1])
REC = np.log(B).diff().loc["2024-04-20":].dropna().values; REC = REC - REC.mean()
PHASE = (pd.Timestamp(START) - E.HALVINGS[-1]).days / 7
PREM = E.fit_premium(W)
CYC = dict(src=E.source_paths(B, PHASE, H), keys=[0, 1, 2], w=np.array([0.2, 0.35, 0.45]), L_last=2.002, L_next=dict(E.L_NEXT))
TREND = M.trend_setup(B, START, H, start=START_BTC)
MACRO_DECAY = np.array(E.MACRO_DECAY)
SIG_B = float(REC.std())                                                        # weekly volatility for the intraday bridge
_m = np.log(W.mstr.dropna()); SIG_M = float(_m[_m.index.dayofweek == 4].diff().loc["2024-04-20":].std())
TAIL_THR = T.thresholds(T.fit(B), *T.state_now(B))                             # 10th/25th/50th pct of the 26-week worst move (log)
LOW_SO_FAR = dict(btc=50855.0, btc_date="2026-12-03", mstr=70.86, mstr_date="2026-11-25")   # Binance Dec 3 (quantum-scare flush); MSTR Nov 25   # intraday cycle lows so far

def week_of(d): return int(np.clip(np.searchsorted(DATES, pd.Timestamp(d)), 0, H))
def week_le(d): return int(np.clip(np.searchsorted(DATES, pd.Timestamp(d), side="right") - 1, 0, H))   # last week on or before d
WIN = (week_of("2028-01-01"), week_le("2029-12-31"))           # cycle-top window: every past top came 53-79 weeks after a halving
HZ = {"1 month": 4, "6 months": 26, "End-2027": week_le("2027-12-31"), "End-2028": week_le("2028-12-31"), "End-2029": week_le("2029-12-31"), "Mid-2030": H}
QDRAG = dict(start="2026-12-08", length=104, btc=0.10, prem=0.05, p=1.0)   # quantum: the upgrade drags out (trend ~10% lower through 2028)
QFIX = dict(QDRAG, btc=1 - 1 / (1 - QDRAG["btc"]), prem=-QDRAG["prem"])    # its exact mirror: the upgrade is adopted
BEAR27 = dict(start="2026-12-08", length=26, btc=0.23, prem=0.10, p=1.0)   # "tight money": the hikes and the stock correction are under way now
BEAR28 = dict(start="2028-03-01", length=26, btc=0.23, prem=0.10, p=1.0)

BASE = dict(w=(0.29, 0.17, 0.54), k=0.80, tsd=0.0, decay_mix=(0.40, 0.40, 0.20), vol=0.05, drift=0.15, decay_sd=0.10,
            shift=0.0, idx_p=0.0, idx_week=3, idx_prem=0.075, shocks=(), div=0.116, policy={}, tilt=False)   # tested in tailcheck.py, rejected


def cfg(**kw):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}; pol = kw.pop("policy", None); c.update(kw)
    if pol: c["policy"] = {**c["policy"], **pol}
    return c


def streams(seed, chunk):
    return [np.random.default_rng(s) for s in np.random.SeedSequence([seed, chunk]).spawn(8)]


def counts(w, n):
    a = int(round(w[0] * n)); b = int(round(w[1] * n)); return a, b, n - a - b


def btc_chunk(c, n, S):
    """Log Bitcoin paths (n x H+1), model ids, premium shocks (n x H+1). Uses streams 0-2 (models) and 3 (shocks)."""
    rc, rr, rt, re = S[0], S[1], S[2], S[3]
    nc, nr, nt = counts(c["w"], n)
    shock = np.zeros((n, H)); psh = np.zeros((n, H + 1)); hit_any = np.zeros(n, bool)
    for sh in c["shocks"]:
        hit = re.random(n) < sh["p"]; hit_any |= hit; w0 = week_of(sh["start"]); L = sh["length"]
        shock[hit, w0:w0 + L] += np.log(1 - sh["btc"]) / L; psh[hit, w0:w0 + L] -= sh["prem"]
    cum = lambda x: np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1)], 1)
    lnb = np.empty((n, H + 1)); model = np.repeat(np.array([0, 1, 2], np.int8), [nc, nr, nt])
    if nc:
        k = np.array([int(round(x * nc)) for x in c["decay_mix"][:2]]); k = np.append(k, nc - k.sum())
        dm = np.repeat(MACRO_DECAY, k); rc.shuffle(dm)
        lnb[:nc] = M.cycle_paths(CYC, START_BTC, H, nc, rc, REC, c["vol"], decay_draw=dm, decay_sd=c["decay_sd"]) + cum(shock[:nc])
    if nr: lnb[nc:nc + nr] = M.rw_paths(START_BTC, H, nr, rr, REC, c["vol"], c["drift"]) + cum(shock[nc:nc + nr])
    if nt: lnb[nc + nr:] = M.trend_paths(TREND, START_BTC, H, nt, rt, shock=shock[nc + nr:], tsd=c.get("tsd", 0.0))
    return lnb, model, psh, hit_any


# ---------------------------------------------------------------- pass 1: the weekly median of log Bitcoin
LB_EDGES = np.linspace(np.log(3e3), np.log(3e7), 8193)
def median_path(c, n_paths, seed):
    cnt = np.zeros((H + 1, len(LB_EDGES) - 1), np.int64)
    for ch in range(int(np.ceil(n_paths / CHUNK))):
        n = min(CHUNK, n_paths - ch * CHUNK); lnb, *_ = btc_chunk(c, n, streams(seed, ch))
        idx = np.clip(np.searchsorted(LB_EDGES, lnb) - 1, 0, len(LB_EDGES) - 2)
        for t in range(H + 1): cnt[t] += np.bincount(idx[:, t], minlength=len(LB_EDGES) - 1)
    cs = np.cumsum(cnt, 1); half = cs[:, -1:] / 2; j = (cs < half).sum(1)
    lo = LB_EDGES[j]; hi = LB_EDGES[j + 1]; prev = np.where(j > 0, cs[np.arange(H + 1), j - 1], 0); inb = cnt[np.arange(H + 1), j]
    return lo + (hi - lo) * (half[:, 0] - prev) / np.maximum(inb, 1)


def ramp(k): return np.clip(1 - (1 - k) * np.arange(H + 1) / 52, k, 1.0)


# ---------------------------------------------------------------- pass 2: premium and balance sheet
def full_chunk(c, n, seed, ch, med):
    S = streams(seed, ch); lnb, model, psh, hit = btc_chunk(c, n, S); rp, rx = S[4], S[5]
    if c["k"] < 1.0: lnb = med[None, :] + ramp(c["k"])[None, :] * (lnb - med[None, :])
    if c.get("tilt"):     # resample on the shock-free version of the same paths, so what-ifs keep their own effect
        if c["shocks"]:
            l0 = btc_chunk(dict(c, shocks=()), n, streams(seed, ch))[0]
            if c["k"] < 1.0: l0 = med[None, :] + ramp(c["k"])[None, :] * (l0 - med[None, :])
        else: l0 = lnb
        ix = T.resample_idx(l0[:, 1:27].min(1) - l0[:, 0], TAIL_THR, S[7]); lnb, model, psh, hit = lnb[ix], model[ix], psh[ix], hit[ix]
    btc = np.exp(lnb); ath = np.maximum.accumulate(np.maximum(btc, ATH), 1); dd = btc / ath - 1
    if c["idx_p"] > 0:
        iw = c["idx_week"]; ih = rx.random(n) < c["idx_p"]; psh[ih, iw:] -= c["idx_prem"] * 0.5 ** (np.arange(H + 1 - iw) / 26)
    P = PREM; sh = P["share"]; u = np.full(n, P["u_last"] * (1 - sh)); sl = np.full(n, P["u_last"] * sh)
    meq = np.empty((n, H + 1))
    for t in range(H + 1):
        if t > 0:
            u = P["phi"] * u + P["innov"][rp.integers(0, len(P["innov"]), n)]; sl = E.PHI_S * sl + P["sig_s"] * rp.standard_normal(n)
        meq[:, t] = np.exp(P["a"] + P["b"] * dd[:, t] + P["c"] + c["shift"] * (1 - E.PHI_S ** t) + u + sl + psh[:, t])
    base = dict(E.BASE); base["div_rate"] = c["div"]
    prm = dict(POL.DEFAULTS); prm.update(c["policy"]); prm["dr0"] = c["div"]
    st = POL.init_state(n, base, E.CONVERTS, auth0=prm.get("auth0", 1.12e9))
    claims0 = sum(nn for _, nn, cc, d in E.CONVERTS) + base["pref"] - base["cash"]
    f = lambda: np.empty((n, H + 1), np.float32)
    price, mnav, held, sb, pref, cash, rate = f(), f(), f(), f(), f(), f(), f(); itm = f()
    for t in range(H + 1):
        p, mn, it = POL.mark(st, btc[:, t], meq[:, t], E.CONVERTS, claims0)
        price[:, t] = p; mnav[:, t] = mn; held[:, t] = st["H"]; sb[:, t] = st["S"]; pref[:, t] = st["P"]; cash[:, t] = st["C"]; rate[:, t] = st["dr"]; itm[:, t] = it
        if t < H: POL.step(st, t, DATES[t], p, mn, btc[:, t], dd[:, t], E.CONVERTS, prm)
    u = S[6].random((n, H))                                   # one uniform per week for both, so Bitcoin's and MSTR's lows coincide
    bwick = np.exp(T.wick(np.log(btc), SIG_B, u)).astype(np.float32); pwick = np.exp(T.wick(np.log(np.maximum(price, 0.01)), SIG_M, u)).astype(np.float32)
    o = dict(btc=btc.astype(np.float32), bwick=bwick, pwick=pwick, price=price, mnav=mnav, held=held, sb=sb, pref=pref, cash=cash, rate=rate, itm=itm,
             sold=st["sold"].astype(np.float32), def_iss=st["def_iss"].astype(np.float32), put_cash=st["put_cash"].astype(np.float32))
    return o, model, hit


def four_week(x):
    cs = np.cumsum(np.pad(x.astype(np.float64), ((0, 0), (1, 0))), 1); a = (cs[:, 4:] - cs[:, :-4]) / 4   # a[:, j] = mean of weeks j..j+3
    return a


EVENTS = ("btop", "mtop", "mlow", "patb") + tuple("h" + str(i) for i in range(len(HZ)))
def features(o, model, hit, chunk_id):
    p, b, mn = o["price"], o["btc"], o["mnav"]; n = len(p); r = np.arange(n)
    w0, w1 = WIN; bt_i = b[:, w0:w1 + 1].argmax(1) + w0
    a4 = four_week(p[:, :w1 + 1]); mt_j = a4.argmax(1); mt = a4[r, mt_j]
    bw, pw = o["bwick"], o["pwick"]                         # intraday lows, weeks 1..H (column j = week j+1)
    bl_j = bw[:, :78].argmin(1); ml_j = pw[:, :78].argmin(1); ml = pw[r, ml_j]
    bps0 = E.BASE["btc_held"] / E.BASE["shares"]
    F = dict(model=model, hit=hit, chunk=np.full(n, chunk_id, np.int16),
             btop=b[r, bt_i], btop_i=bt_i.astype(np.int16), cens=(bt_i >= w1 - 7), bmax=b.max(1), bmax_i=b.argmax(1).astype(np.int16),
             blow=bw[r, bl_j], blow_i=(bl_j + 1).astype(np.int16),
             mtop=mt, mtop_i=(mt_j + 1).astype(np.int16), mpeak=p.max(1), mmin=np.minimum(pw.min(1), p[:, 0]), mlow=ml, mlow_i=(ml_j + 1).astype(np.int16),
             mscore=np.log(np.maximum(p, 0.01)).mean(1),
             p_atb=p[r, bt_i], m_atb=mn[r, bt_i], bps_atb=(o["held"][r, bt_i] / (o["sb"][r, bt_i] + o["itm"][r, bt_i])) / bps0,
             end_p=p[:, -1], end_b=b[:, -1], end_m=mn[:, -1], sold=o["sold"], def_iss=o["def_iss"], put_cash=o["put_cash"],
             sh_end=o["sb"][:, -1], pf_end=o["pref"][:, -1], cash_end=o["cash"][:, -1], bps_end=(o["held"][:, -1] / o["sb"][:, -1]) / bps0,
             rate_max=o["rate"].max(1), p0=p[:, 0], m0=mn[:, 0])
    for j, (lab, t) in enumerate(HZ.items()): F[f"p_h{j}"] = p[:, t]; F[f"b_h{j}"] = b[:, t]
    # states for coherent scenario picks: btc, price, held, basic shares, preferred, cash at each event week
    ev_idx = dict(btop=bt_i, mtop=np.clip(mt_j + 1, 0, H), mlow=np.clip(ml_j + 1, 0, H), patb=bt_i, **{f"h{j}": np.full(n, t) for j, t in enumerate(HZ.values())})
    for e, ix in ev_idx.items():
        for nm, arr in (("b", b), ("p", p), ("H", o["held"]), ("S", o["sb"]), ("P", o["pref"]), ("C", o["cash"])):
            F[f"{e}_{nm}"] = arr[r, ix]
        F[f"{e}_i"] = ix.astype(np.int16)
    F["mlow_b"] = bw[r, ml_j]                                # Bitcoin's intraday low in the week MSTR's low comes (same uniform)
    F["mtop_p4"] = mt
    return {k: np.asarray(v) for k, v in F.items()}


# ---------------------------------------------------------------- fans: weekly histograms, merged across chunks
FAN_T = np.arange(0, H + 1, 2) if H % 2 == 0 else np.append(np.arange(0, H + 1, 2), H)
FAN_EDGES = {"btc": np.linspace(np.log(3e3), np.log(3e7), 4097), "price": np.linspace(np.log(0.5), np.log(2e5), 4097), "mnav": np.linspace(np.log(0.15), np.log(12), 4097)}
def fan_add(acc, o):
    for nm, ed in FAN_EDGES.items():
        x = np.log(np.maximum(o[nm][:, FAN_T].astype(np.float64), 1e-9)); idx = np.clip(np.searchsorted(ed, x) - 1, 0, len(ed) - 2)
        for j in range(len(FAN_T)): acc[nm][j] += np.bincount(idx[:, j], minlength=len(ed) - 1)
def fan_new(): return {nm: np.zeros((len(FAN_T), len(ed) - 1), np.int64) for nm, ed in FAN_EDGES.items()}
def fan_q(acc, qs=(0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95)):
    out = {"t": FAN_T.tolist()}
    for nm, ed in FAN_EDGES.items():
        cs = np.cumsum(acc[nm], 1); tot = cs[:, -1:]; mid = (ed[:-1] + ed[1:]) / 2
        out[nm] = [[float(np.exp(mid[min(np.searchsorted(cs[j], q * tot[j, 0]), len(mid) - 1)])) for j in range(len(FAN_T))] for q in qs]
    return out


def run(c, n_paths, seed=11, med=None, keep=None, fans=True, log=None):
    """Simulate n_paths in chunks of 25k. Returns (features dict, fan accumulator, median path)."""
    if med is None: med = median_path(c, n_paths, seed) if c["k"] < 1.0 else np.zeros(H + 1)
    parts = []; acc = fan_new() if fans else None
    for ch in range(int(np.ceil(n_paths / CHUNK))):
        n = min(CHUNK, n_paths - ch * CHUNK); o, model, hit = full_chunk(c, n, seed, ch, med)
        parts.append(features(o, model, hit, ch))
        if fans: fan_add(acc, o)
        if log: log(ch)
        del o
    F = {k: np.concatenate([pp[k] for pp in parts]) for k in parts[0]}
    return F, acc, med


# ---------------------------------------------------------------- page identity (mirrors the page's valuation())
def page_price(btc, mnav, held, pref, cash, date):
    CV = [cv for cv in E.CONVERTS if pd.Timestamp(cv[3]) > pd.Timestamp(date)]; nav = held * btc; p = 0.0
    for it in range(60):
        debt = sum(nn for _, nn, cc, d in CV if p < cc); add = sum(nn / cc for _, nn, cc, d in CV if p >= cc)
        pn = max((mnav * nav - debt - pref + cash) / (E.BASE["shares"] + add), 0.0)
        if abs(pn - p) < 1e-4: p = pn; break
        p = 0.5 * p + 0.5 * pn if it > 30 else pn
    return p
def solve_mnav(btc, target, held, pref, cash, date):
    lo, hi = 0.2, 9.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if page_price(btc, mid, held, pref, cash, date) < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def state(F, ev, metric, q, label, mask=None):
    """A coherent single path: its metric sits at quantile q; among the closest 0.5% of paths, take the one whose Bitcoin
    is nearest their median. Expressed per share on today's 430M basic shares, with the premium solved so the page's
    identity reproduces the path's price exactly."""
    ix = np.arange(len(F[metric])) if mask is None else np.flatnonzero(mask)
    v = F[metric][ix].astype(np.float64); target = float(np.quantile(v, q))
    near = ix[np.argsort(np.abs(np.log(np.maximum(v, 1e-9) / target)))[:max(200, len(v) // 200)]]
    # the most typical of those paths: nearest to their median Bitcoin price, Bitcoin per share and claims (log, standardized)
    Z = np.column_stack([np.log(F[f"{ev}_b"][near].astype(np.float64)), np.log(F[f"{ev}_H"][near] / F[f"{ev}_S"][near]).astype(np.float64),
                         np.log(np.maximum(F[f"{ev}_P"][near] - F[f"{ev}_C"][near], 1e8) / F[f"{ev}_S"][near]).astype(np.float64)])
    Z = (Z - np.median(Z, 0)) / (Z.std(0) + 1e-9); i = int(near[np.argmin((Z ** 2).sum(1))])
    sc = E.BASE["shares"] / float(F[f"{ev}_S"][i]); held = float(F[f"{ev}_H"][i]) * sc; pref = float(F[f"{ev}_P"][i]) * sc; cash = float(F[f"{ev}_C"][i]) * sc
    date = DATES[int(F[f"{ev}_i"][i])]; btc = float(F[f"{ev}_b"][i]); mn = solve_mnav(btc, target, held, pref, cash, date)
    return dict(label=label, q=q, metric=metric, price=round(target, 2), btc=round(btc), mnav=round(mn, 4), bps=round(held / E.BASE["btc_held"], 5),
                pref=round(pref), cash=round(cash), date=str(date.date()), quarter=f"Q{(date.month - 1) // 3 + 1} {date.year}")


# ---------------------------------------------------------------- summaries (the page reads only these)
def qtile(x, qs=(0.10, 0.25, 0.5, 0.75, 0.90)): return [float(np.quantile(x, q)) for q in qs]
def quarters(ix, n):
    s = pd.Series(pd.DatetimeIndex(DATES[np.asarray(ix, int)]).to_period("Q").astype(str)).value_counts() / n
    return {f"Q{k[-1]} {k[:4]}": round(float(v), 4) for k, v in s.sort_index().items()}
def cdf(x, m=401): return [float(v) for v in np.quantile(x, np.linspace(0, 1, m))]
def shapley3(y, X):
    names = list(X); A = np.column_stack([X[k] for k in names]); ym = y - y.mean(); sst = (ym ** 2).sum()
    def r2(cols):
        if not cols: return 0.0
        Z = np.column_stack([np.ones(len(y))] + [A[:, names.index(k)] for k in cols]); beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        return 1 - ((y - Z @ beta) ** 2).sum() / sst
    from itertools import combinations; from math import factorial
    out = {}
    for k in names:
        o = [x for x in names if x != k]; v = 0.0
        for r_ in range(len(o) + 1):
            for Sx in combinations(o, r_): v += factorial(len(Sx)) * factorial(len(names) - len(Sx) - 1) / factorial(len(names)) * (r2(list(Sx) + [k]) - r2(list(Sx)))
        out[k] = v
    tot = sum(max(v, 0) for v in out.values()) or 1
    return {k: round(max(v, 0) / tot, 4) for k, v in out.items()}


def summarize(F, acc=None, full=True):
    n = len(F["btop"]); p0 = float(np.median(F["p0"])); m0 = float(np.median(F["m0"]))
    S = dict(n=n)
    S["btc"] = dict(top=qtile(F["btop"]), top_q=quarters(F["btop_i"], n), censored=round(float(F["cens"].mean()), 3), pathmax=qtile(F["bmax"]),
                    low=qtile(F["blow"]), low_q=quarters(F["blow_i"], n), p_low_below={str(k): round(float((F["blow"] < k * 1e3).mean()), 4) for k in (55, 50, 45, 40)},
                    p_low_already=round(float((F["blow"] >= LOW_SO_FAR["btc"]).mean()), 4))
    S["mstr"] = dict(top=qtile(F["mtop"]), top_q=quarters(F["mtop_i"], n), peak_week=qtile(F["mpeak"]), low=qtile(F["mlow"]), low_q=quarters(F["mlow_i"], n),
                     at_btc_top=qtile(F["p_atb"]), mnav_at_btc_top=qtile(F["m_atb"]), bps_at_btc_top=qtile(F["bps_atb"]),
                     p_first=round(float((F["mtop_i"] < F["btop_i"] - 4).mean()), 4), lead_weeks=float(np.median(F["btop_i"].astype(int) - F["mtop_i"].astype(int))),
                     p_half=round(float((F["mmin"] <= START_MSTR / 2).mean()), 4), p_hold_low=round(float((F["mlow"] >= LOW_SO_FAR["mstr"]).mean()), 4))
    S["horizons"] = [dict(label=lab, week=int(t), date=str(DATES[t].date()), btc=qtile(F[f"b_h{j}"]), mstr=qtile(F[f"p_h{j}"])) for j, (lab, t) in enumerate(HZ.items())]
    S["cdf"] = dict(peak=cdf(F["mpeak"]), top=cdf(F["mtop"]), min=cdf(F["mmin"]), end=cdf(F["end_p"]), **{f"h{j}": cdf(F[f"p_h{j}"]) for j in range(len(HZ))})
    lb = np.log(F["btop"] / START_BTC); lm = np.log(F["m_atb"] / m0); ls = np.log(F["bps_atb"]); lp = np.log(F["p_atb"] / p0)
    g = lambda x: round(float(np.exp(np.mean(x))), 4)
    rel = (F["end_p"] / p0) / (F["end_b"] / START_BTC)
    S["vs"] = dict(p_beat_top=round(float((lp > lb).mean()), 4), p_beat_end=round(float((rel > 1).mean()), 4), rel_end=qtile(rel),
                   m_lose_end=float(np.median(F["end_m"][rel <= 1])) if (rel <= 1).any() else None,
                   bridge=dict(mstr=g(lp), btc=g(lb), premium=g(lm), bps=g(ls), lev=g(lp - lb - lm - ls)), p0=p0, m0=m0)
    S["balance"] = dict(shares_end=qtile(F["sh_end"]), pref_end=qtile(F["pf_end"]), cash_end=qtile(F["cash_end"]), bps_end=qtile(F["bps_end"]),
                        sold=qtile(F["sold"]), p_sold_1pct=round(float((F["sold"] > 0.01 * E.BASE["btc_held"]).mean()), 4), p_any_sale=round(float((F["sold"] > 1).mean()), 4),
                        def_iss=qtile(F["def_iss"]), put_cash=qtile(F["put_cash"]), rate_max=qtile(F["rate_max"]))
    S["by_model"] = {nm: dict(share=round(float((F["model"] == k).mean()), 4), btc_top=float(np.median(F["btop"][F["model"] == k])), mstr_top=float(np.median(F["mtop"][F["model"] == k])))
                     for k, nm in enumerate(("cycle", "rw", "trend")) if (F["model"] == k).any()}
    if full:
        sub = np.random.default_rng(0).choice(n, min(n, 200_000), replace=False)
        S["attr"] = shapley3(lp[sub], {"Bitcoin": lb[sub], "Premium": lm[sub], "Bitcoin per share": ls[sub]})
        # if Bitcoin tops at X: MSTR 4-week top by Bitcoin-top bucket
        edges = np.exp(np.linspace(np.log(90e3), np.log(600e3), 25)); bi = np.digitize(F["btop"], edges); rows = []
        for j in range(1, len(edges)):
            sel = bi == j
            if sel.sum() < 2000: continue
            rows.append(dict(lo=round(edges[j - 1]), hi=round(edges[j]), n=int(sel.sum()), share=round(float(sel.mean()), 4), mstr_top=qtile(F["mtop"][sel]),
                             at_top=qtile(F["p_atb"][sel]), mnav=float(np.median(F["m_atb"][sel]))))
        S["if_top"] = rows
        # batch-means Monte Carlo error across chunks
        ch = F["chunk"]; ids = np.unique(ch)
        if len(ids) >= 8:
            def se(fn): v = np.array([fn(ch == c_) for c_ in ids]); return round(float(v.std(ddof=1) / np.sqrt(len(ids)) / np.mean(v)), 5)
            S["mc_error"] = dict(chunks=int(len(ids)), btc_top=se(lambda m: np.median(F["btop"][m])), mstr_top=se(lambda m: np.median(F["mtop"][m])),
                                 mstr_low=se(lambda m: np.median(F["mlow"][m])), p_half_pp=round(float(np.std([(F["mmin"][ch == c_] <= START_MSTR / 2).mean() for c_ in ids], ddof=1) / np.sqrt(len(ids)) * 100), 4))
    if acc is not None: S["fan"] = fan_q(acc)
    return S
