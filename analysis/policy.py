"""(Ported from the v5 package; v6 adds atm_mult and the refit STRC pace.) Strategy's balance-sheet rules as one pure weekly step, vectorized over paths, so each rule can be unit-tested.

State (dict of float arrays, one entry per path): H btc held, S basic shares, P preferred notional, C cash,
dr blended preferred rate, auth remaining STRC buyback authorization, last_reload week, sold cumulative BTC sold,
def_iss cumulative defensive ATM $, live {convert name: bool array}.

Rules, in order each week (v5 defaults; v3 = flags off):
 1 dividends   C -= P * dr / 52
 2 ATM         mNAV > 1.2: issue min(0.6% x (mNAV - 1.1), 2.5%) of market cap; 95% to BTC, 5% to cash
 3 STRC        credit window open (BTC within 25% of its high and mNAV >= 1): issue $0.25B; 85% to BTC, 15% cash
 4 defense     window shut: retire STRC up to $0.2B a week, bounded by the authorization (B3), which the board
               reloads by $1B when less than a week's buyback is left, at most once per 13 weeks;
               70% funded by new common when 0.9 <= mNAV <= 1.2 (B1), the rest from cash above the floor
 5 rate        B4 (v5 fix): the rate steps up 25bp a month only when the defense is capacity-constrained
               (bought less than wanted, so STRC slips below par); it steps back down while the window is open
 6 floor       keep 12 months of dividends in cash: top up with stock if mNAV > eq_floor, else sell BTC (B2)
 7 puts        on each convert's put date, if MSTR < conversion price: pay from cash above the floor first
               (v5), then stock if mNAV > eq_floor, then BTC. In the money: converts to shares."""
import numpy as np, pandas as pd

DEFAULTS = dict(atm_share=0.70, atm_floor=0.90, eq_floor=0.90, auth_reload=1.0e9, auth_cooldown=13, def_atm=True,
                rate_mode="constrained", rate_step=0.0025 / 4.33, rate_cap=0.13, puts_cash_first=True,
                bb_week=0.20e9, strc_week=0.17e9, dr0=0.116, atm_mult=1.0)   # v6: STRC pace refit to 2025-26 open-window weeks (8-Ks)
V3_POLICY = dict(def_atm=False, eq_floor=1.0, auth0=1e15, auth_cooldown=10 ** 9, rate_mode="off", puts_cash_first=False)


def init_state(n, base, converts, auth0=1.12e9):
    return dict(H=np.full(n, float(base["btc_held"])), S=np.full(n, float(base["shares"])), P=np.full(n, float(base["pref"])),
                C=np.full(n, float(base["cash"])), dr=np.full(n, float(base["div_rate"])), auth=np.full(n, float(auth0)),
                last_reload=np.full(n, -10 ** 6), sold=np.zeros(n), def_iss=np.zeros(n), put_cash=np.zeros(n),
                live={nm: np.ones(n, bool) for nm, *_ in converts})


def mark(st, btc, meq, converts, claims0):
    """MSTR price (equity basis, new claims at face value) and Strategy's enterprise mNAV, today's capital structure."""
    debt = sum(np.where(st["live"][nm], n, 0.0) for nm, n, c, d in converts)
    nav = st["H"] * btc
    p = np.maximum(meq * nav - (debt + st["P"] - st["C"] - claims0), 1e7) / st["S"]
    itm_s = sum(np.where(st["live"][nm] & (p >= c), n / c, 0.0) for nm, n, c, d in converts)
    itm_d = sum(np.where(st["live"][nm] & (p >= c), n, 0.0) for nm, n, c, d in converts)
    mn = (p * (st["S"] + itm_s) + (debt - itm_d) + st["P"] - st["C"]) / nav
    return p, mn, itm_s


def step(st, t, date, p, mn, btc, dd, converts, prm):
    """Advance one week in place. prm = DEFAULTS updated with any overrides. Returns diagnostics for this week."""
    S0 = st["S"].copy()
    mcap = p * st["S"]
    st["C"] -= st["P"] * st["dr"] / 52
    iss = np.where(mn > 1.2, np.minimum(0.006 * (mn - 1.1), 0.025) * mcap, 0.0) * prm.get("atm_mult", 1.0)
    st["S"] += iss / p; st["H"] += 0.95 * iss / btc; st["C"] += 0.05 * iss
    open_ = (dd > -0.25) & (mn >= 1.0)
    strc = np.where(open_, prm["strc_week"], 0.0)
    st["P"] += strc; st["H"] += 0.85 * strc / btc; st["C"] += 0.15 * strc
    reload = (st["auth"] < (prm.get("reload_below") or prm["bb_week"])) & (t - st["last_reload"] >= prm["auth_cooldown"]) & ~open_   # board reloads before it runs dry (Nov 23: ~$120M left)
    st["auth"] = np.where(reload, st["auth"] + prm["auth_reload"], st["auth"]); st["last_reload"] = np.where(reload, t, st["last_reload"])
    want = np.where(~open_, np.minimum(prm["bb_week"], st["P"]), 0.0)
    can = np.minimum(want, st["auth"])
    atm_ok = prm["def_atm"] & (mn >= prm["atm_floor"]) & (mn <= 1.2)
    from_atm = np.where(atm_ok, prm["atm_share"] * can, 0.0)
    from_cash = np.minimum(can - from_atm, np.maximum(st["C"] - st["P"] * st["dr"], 0.0))
    bb = from_atm + from_cash
    st["S"] += from_atm / p; st["def_iss"] += from_atm
    st["P"] -= bb; st["C"] -= from_cash; st["auth"] -= bb
    if prm["rate_mode"] == "constrained":
        short = (~open_) & (bb < want - 1e3)
        st["dr"] = np.where(short, np.minimum(st["dr"] + prm["rate_step"], prm["rate_cap"]),
                            np.where(open_, np.maximum(st["dr"] - prm["rate_step"], prm["dr0"]), st["dr"]))
    elif prm["rate_mode"] == "always":   # v4 behaviour, kept for replication
        st["dr"] = np.where(open_, np.maximum(st["dr"] - prm["rate_step"], prm["dr0"]), np.minimum(st["dr"] + prm["rate_step"], prm["rate_cap"]))
    floor = st["P"] * st["dr"]; gap = np.maximum(floor - st["C"], 0.0); use_eq = mn > prm["eq_floor"]
    st["S"] += np.where(use_eq, gap / p, 0.0)
    sell = np.where(~use_eq, gap / btc, 0.0); st["H"] -= sell; st["sold"] += sell; st["C"] += gap
    d = pd.Timestamp(date)
    for nm, n, c, pdt in converts:
        pdt = pd.Timestamp(pdt)
        if pdt <= d < pdt + pd.Timedelta(days=7):
            live = st["live"][nm]; conv = live & (p >= c); put = live & (p < c)
            st["S"] += np.where(conv, n / c, 0.0)
            need = np.where(put, n, 0.0)
            if prm["puts_cash_first"]:
                cash_use = np.minimum(need, np.maximum(st["C"] - st["P"] * st["dr"], 0.0)); st["C"] -= cash_use; st["put_cash"] += cash_use; need = need - cash_use
            eq_ok = mn > prm["eq_floor"]
            st["S"] += np.where(put & eq_ok, need / p, 0.0)
            sell = np.where(put & ~eq_ok, need / btc, 0.0); st["H"] -= sell; st["sold"] += sell
            st["live"][nm] = live & ~(conv | put)
    return dict(open=open_, bb=bb, from_atm=from_atm, iss=iss, dS=st["S"] - S0)
