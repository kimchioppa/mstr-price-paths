"""Core engine shared by the Monte Carlo and the parity tests.

valuation(): the exact identity used by the page's sliders.
simulate():   Bitcoin paths from three scored models + premium process + Strategy policy rules.

Bitcoin: each path follows one of three models, weighted by how well each would have forecast the last two cycles
(analysis/accuracy.py): halving-cycle analogs, a trend pull toward a flattening power-law trend, and a random walk.
Premium: modeled on the equity basis (market cap / Bitcoin NAV), which beat the enterprise basis out of sample;
Bitcoin bought with new debt or preferred is charged at face value, so leverage is never free.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- capital structure (8-K of Nov 30 2026)
BASE = dict(btc_held=852_500, shares=430.0e6, pref=12.48e9, cash=4.52e9, entry=80.0,
            div_rate=0.116)  # blended preferred dividend rate (STRC 12%, STRF/STRD 10%, STRK 8%, STRE 10%)
CONVERTS = [  # name, notional $, conversion price, put date (holder can demand cash)
    ("2028", 1.010e9, 183.19, "2027-09-15"), ("2030B", 2.000e9, 433.43, "2028-03-01"),
    ("2029", 1.500e9, 672.40, "2028-06-01"), ("2030A", 0.800e9, 149.77, "2028-09-15"),
    ("2031", 0.604e9, 232.72, "2028-09-15"), ("2032", 0.800e9, 204.33, "2029-06-15")]

def valuation(btc_price, mnav, btc_held=BASE["btc_held"], shares=BASE["shares"], pref=BASE["pref"],
              cash=BASE["cash"], carry=0.0, converts=CONVERTS):
    """Share price implied by an enterprise-value mNAV:
       EV = mNAV x BTC NAV ;  equity = EV - debt - preferred + cash - carry
       Converts that are in the money are treated as shares (no debt); others as debt. Solved by iteration."""
    nav = btc_held * btc_price
    p = 0.0
    for _ in range(60):
        debt = sum(n for _, n, c, _ in converts if p < c)
        s = shares + sum(n / c for _, n, c, _ in converts if p >= c)
        p_new = max((mnav * nav - debt - pref + cash - carry) / s, 0.0)
        if abs(p_new - p) < 1e-4: break
        p = 0.5 * p + 0.5 * p_new if _ > 30 else p_new
    return p

# ---------------------------------------------------------------- premium model (fit in backtest, HAC-robust)
# Slow component: an AR(1) with a one-year half-life, sized out of sample (analysis/accuracy.py, contest A). It carries
# premium-regime uncertainty; without it the MSTR layer's 90% ranges held only 68% of outcomes in back-tests.
SIG_S, PHI_S = 0.05, 0.5 ** (1 / 52)
MACRO_DECAY = (0.50, 0.63, 0.74)          # cycle-size ratio under tightening / neutral / easing
MACRO_W = (0.40, 0.40, 0.20)              # base-case weights: hikes priced into 2027, first cuts H2 2027 at the earliest
# ln mNAV_eq = a + b*BTC_drawdown + c*regime + u,  u ~ AR(1)  (residuals bootstrapped)
def fit_premium(W, basis="eq"):
    import statsmodels.api as sm
    D = pd.DataFrame({"y": np.log(W.mnav_eq if basis == "eq" else W.mnav_ev), "dd": W.btc_dd,
                      "pref": (W.index >= "2025-02-01").astype(float)}).loc["2021-03-01":].dropna()
    m = sm.OLS(D.y, sm.add_constant(D[["dd", "pref"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 26})
    u = m.resid.values
    phi = float(np.corrcoef(u[:-1], u[1:])[0, 1])
    innov = u[1:] - phi * u[:-1]
    vf = innov.var() / max(1 - phi ** 2, 1e-6); vs = SIG_S ** 2 / (1 - PHI_S ** 2)
    return dict(basis=basis, share=float(vs / (vs + vf)), sig_s=SIG_S, phi_s=PHI_S, a=float(m.params["const"]), b=float(m.params["dd"]), c=float(m.params["pref"]),
                p_dd=float(m.pvalues["dd"]), p_pref=float(m.pvalues["pref"]), r2=float(m.rsquared),
                phi=phi, innov=innov, u_last=float(u[-1]), resid_sd=float(u.std()))

# ---------------------------------------------------------------- Bitcoin cycle source paths
HALVINGS = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"])
L_NEXT = {0: 4.446, 1: 2.996, 2: 2.002}   # ln(low->top) of the cycle that FOLLOWS source cycle k (85.3x, 20.0x, 7.4x)

def source_paths(B, phase_weeks, horizon, sources=(0, 1, 2)):
    """Weekly log-return segments from each past cycle starting at the same weeks-since-halving."""
    lr = np.log(B).diff()
    out = {}
    for k in sources:
        start = HALVINGS[k] + pd.Timedelta(weeks=phase_weeks)
        seg = lr.loc[start:].iloc[1:horizon + 1].values
        if len(seg) == horizon: out[k] = seg
    return out

G0 = pd.Timestamp("2009-01-03")
def trend_setup(B, start_date, horizon, deg=2, start_btc=None):
    """Trend pull: ln price = power-law trend in ln(days since genesis) (deg 2 lets it flatten) + an AR(1) deviation
    with residuals from the last five years. Fitted only on data up to start_date."""
    hist = B.loc[:pd.Timestamp(start_date)]; d = (hist.index - G0).days.values; lp = np.log(hist.values)
    bb = np.polyfit(np.log(d), lp, deg); dev = lp - np.polyval(bb, np.log(d))
    dw = dev[-260:]; rho = float(min(np.polyfit(dw[:-1], dw[1:], 1)[0], 0.995)); e = dw[1:] - rho * dw[:-1]; e = e - e.mean()
    days = (pd.Timestamp(start_date) - G0).days + 7 * np.arange(horizon + 1)
    tr = np.polyval(bb, np.log(days))
    x0 = (np.log(start_btc) - tr[0]) if start_btc else float(dev[-1])
    return dict(tr=tr, rho=rho, e=e, x0=float(x0), coef=bb)

def simulate(n_paths=100_000, horizon=187, start_btc=60_269.0, start_ath=126_198.0, start_date="2026-12-01",
             phase_weeks=136.7, decay_mean=0.63, decay_sd=0.10, target_vol=0.050, src_weights=(0.2, 0.35, 0.45),
             prem=None, regime_shift=0.0, policy=True, seed=11, base=BASE, B=None, cycle=True, nocycle_drift=0.15,
             L_last=2.002, record_paths=0, iss_mult=1.0, strc_mult=1.0, div_rate=None, rec=None,
             eq_shock=None, decay_mix=None, model_w=None, trend=None):
    """model_w = (cycle, random walk, trend pull) weights; without it, cycle is True/False or a probability (0..1)
    that a path follows the halving cycle, the rest being random walks."""
    rng = np.random.default_rng(seed)
    if B is None:
        B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
    src = source_paths(B, phase_weeks, horizon)
    keys = [k for k in (0, 1, 2) if k in src]
    w = np.array([src_weights[k] for k in keys]); w = w / w.sum()
    # recent-era residual returns for extra noise / no-cycle mode
    if rec is None:
        rec = np.log(B).diff().loc["2024-04-20":].dropna().values
    rec = np.asarray(rec) - np.mean(rec)
    dates = pd.date_range(start_date, periods=horizon + 1, freq="7D")

    # ---- BTC log paths
    if model_w is None:
        p_cyc = float(cycle) if not isinstance(cycle, bool) else (1.0 if cycle else 0.0); model_w = (p_cyc, 1 - p_cyc, 0.0)
    ur = rng.random(n_paths)
    cyc_mask = ur < model_w[0]; tr_mask = ur >= model_w[0] + model_w[1]
    R = np.zeros((n_paths, horizon))
    if cyc_mask.any():
        pick = np.where(cyc_mask, rng.choice(len(keys), size=n_paths, p=w), -1)
        dm = np.asarray(MACRO_DECAY)[rng.choice(3, size=n_paths, p=decay_mix)] if decay_mix is not None else decay_mean
        ratio = np.clip(rng.normal(dm, decay_sd, n_paths), 0.30, 0.95)
        L5 = L_last * ratio                                   # next cycle ln(low->top)
        for j, k in enumerate(keys):
            idx = pick == j
            s = (L5[idx] / L_NEXT[k])[:, None]                # amplitude scaling vs the cycle that followed source k
            base_r = src[k][None, :] * s
            src_vol = src[k].std()
            extra = np.sqrt(np.maximum(target_vol ** 2 - (s[:, 0] * src_vol) ** 2, 0.0))[:, None]
            boot = rec[rng.integers(0, len(rec), size=(idx.sum(), horizon))]
            R[idx] = base_r + boot / rec.std() * extra
    nc = ~cyc_mask & ~tr_mask
    if nc.any():
        boot = rec[rng.integers(0, len(rec), size=(nc.sum(), horizon))]
        R[nc] = boot / rec.std() * target_vol + np.log(1 + nocycle_drift) / 52
    if eq_shock:   # equity bear market: Nasdaq drawdown passed to Bitcoin at the measured beta, spread over its length
        w0, ln_ = eq_shock["week"], eq_shock["length"]; R[:, w0:w0 + ln_] += np.log(1 - eq_shock["btc"]) / ln_
    lnb = np.log(start_btc) + np.concatenate([np.zeros((n_paths, 1)), np.cumsum(R, axis=1)], axis=1)
    if tr_mask.any():
        T = trend if trend is not None else trend_setup(B, start_date, horizon, start_btc=start_btc)
        m_ = int(tr_mask.sum()); x = np.full(m_, T["x0"]); L = np.zeros((m_, horizon + 1)); L[:, 0] = np.log(start_btc)
        for t in range(1, horizon + 1):
            x = T["rho"] * x + T["e"][rng.integers(0, len(T["e"]), m_)]
            if eq_shock and eq_shock["week"] <= t - 1 < eq_shock["week"] + eq_shock["length"]: x += np.log(1 - eq_shock["btc"]) / eq_shock["length"]
            L[:, t] = T["tr"][t] + x
        lnb[tr_mask] = L
    btc = np.exp(lnb)
    ath = np.maximum.accumulate(np.maximum(btc, start_ath), axis=1)
    dd = btc / ath - 1

    # ---- premium process
    if prem is None:
        W = pd.read_csv(ROOT / "data" / "weekly.csv", parse_dates=["date"], index_col="date")
        prem = fit_premium(W)
    sh = prem.get("share", 0.0); sig_s = prem.get("sig_s", 0.0)
    u = np.full(n_paths, prem["u_last"] * (1 - sh)); sl = np.full(n_paths, prem["u_last"] * sh)
    psh = np.zeros(horizon + 1)
    if eq_shock: psh[eq_shock["week"]:eq_shock["week"] + eq_shock["length"]] = -eq_shock["prem"]
    lnm = np.zeros((n_paths, horizon + 1))
    for t in range(horizon + 1):
        if t > 0:
            u = prem["phi"] * u + prem["innov"][rng.integers(0, len(prem["innov"]), n_paths)]
            sl = PHI_S * sl + sig_s * rng.standard_normal(n_paths)
        lnm[:, t] = prem["a"] + prem["b"] * dd[:, t] + prem["c"] + regime_shift + u + sl + psh[t]
    meq = np.exp(lnm)

    # ---- balance sheet policy engine
    dr = base["div_rate"] if div_rate is None else div_rate
    H = np.full(n_paths, float(base["btc_held"])); S = np.full(n_paths, base["shares"])
    P_ = np.full(n_paths, base["pref"]); C = np.full(n_paths, base["cash"])
    conv = [(nm, n, c, pd.Timestamp(d)) for nm, n, c, d in CONVERTS]
    live = {nm: np.ones(n_paths, bool) for nm, *_ in conv}       # still outstanding as debt
    claims0 = sum(n for _, n, c, d in conv) + base["pref"] - base["cash"]
    price = np.zeros((n_paths, horizon + 1)); mnav = np.zeros((n_paths, horizon + 1))
    shares_path = np.zeros((n_paths, horizon + 1)); held_path = np.zeros((n_paths, horizon + 1)); pref_path = np.zeros((n_paths, horizon + 1)); cash_path = np.zeros((n_paths, horizon + 1))
    sold_btc = np.zeros(n_paths)
    for t in range(horizon + 1):
        debt = sum(np.where(live[nm], n, 0.0) for nm, n, c, d in conv)
        nav = H * btc[:, t]
        # equity premium on today's capital structure; any change in net claims since today counts at face value
        p = np.maximum(meq[:, t] * nav - (debt + P_ - C - claims0), 1e7) / S
        # Strategy's enterprise mNAV for the policy rules and the page, with in-the-money converts counted as shares
        itm_sh = sum(np.where(live[nm] & (p >= c), n / c, 0.0) for nm, n, c, d in conv)
        itm_debt = sum(np.where(live[nm] & (p >= c), n, 0.0) for nm, n, c, d in conv)
        mnav[:, t] = (p * (S + itm_sh) + (debt - itm_debt) + P_ - C) / nav
        price[:, t] = p; shares_path[:, t] = S + itm_sh; held_path[:, t] = H; pref_path[:, t] = P_; cash_path[:, t] = C
        if not policy or t == horizon: continue
        mcap = p * S
        # 1) preferred dividends (weekly) from cash
        C -= P_ * dr / 52
        # 2) common ATM when premium is accretive (calibrated to 2024-26 issuance pace)
        iss = np.where(mnav[:, t] > 1.2, np.minimum(0.006 * iss_mult * (mnav[:, t] - 1.1), 0.025 * max(iss_mult, 1e-9)) * mcap, 0.0)
        S += iss / p; H += 0.95 * iss / btc[:, t]; C += 0.05 * iss
        # 3) digital credit (STRC) open when BTC is within 25% of its high and premium >= 1
        credit_open = (dd[:, t] > -0.25) & (mnav[:, t] >= 1.0)
        strc = np.where(credit_open, 0.25e9 * strc_mult, 0.0)
        P_ += strc; H += 0.85 * strc / btc[:, t]; C += 0.15 * strc
        # 3b) STRC defense (Strategy's 2026 practice): while the credit window is shut, retire STRC near par
        #     with cash held above the 12-month dividend floor, up to $0.2B a week
        bb = np.where(~credit_open, np.minimum(np.minimum(0.2e9 * strc_mult, np.maximum(C - P_ * dr, 0.0)), P_), 0.0)
        P_ -= bb; C -= bb
        # 4) cash floor = 12 months of dividends: top up with stock if premium>1 else sell BTC
        floor = P_ * dr
        gap = np.maximum(floor - C, 0.0)
        use_eq = mnav[:, t] > 1.0
        S += np.where(use_eq, gap / p, 0.0)
        sell = np.where(~use_eq, gap / btc[:, t], 0.0); H -= sell; sold_btc += sell; C += gap
        # 5) convert put dates
        d = dates[t]
        for nm, n, c, pd_ in conv:
            if pd_ <= d < pd_ + pd.Timedelta(days=7):
                conv_now = live[nm] & (p >= c)
                put_now = live[nm] & (p < c)
                S += np.where(conv_now, n / c, 0.0)
                need = np.where(put_now, n, 0.0)
                eq_ok = mnav[:, t] > 1.0
                S += np.where(put_now & eq_ok, need / p, 0.0)
                sell = np.where(put_now & ~eq_ok, need / btc[:, t], 0.0); H -= sell; sold_btc += sell
                live[nm] = live[nm] & ~(conv_now | put_now)
    out = dict(dates=dates, btc=btc, mnav=mnav, mnav_eq=meq, price=price, dd=dd, shares=shares_path, held=held_path, pref=pref_path, cash=cash_path, sold_btc=sold_btc)
    return out
