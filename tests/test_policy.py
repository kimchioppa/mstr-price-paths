"""Deterministic unit tests for the weekly policy step (analysis/policy.py), ported from the v5 package. Run: python tests/test_policy.py  (or pytest)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import engine as E
import policy as POL

CONV = E.CONVERTS
BASE = dict(E.BASE)
CLAIMS0 = sum(n for _, n, c, d in CONV) + BASE["pref"] - BASE["cash"]


def prm(**kw):
    p = dict(POL.DEFAULTS); p.update(kw); return p


def st1(**kw):
    s = POL.init_state(1, BASE, CONV, auth0=kw.pop("auth0", 1.12e9))
    for k, v in kw.items(): s[k] = np.array([float(v)])
    return s


def test_valuation_identity():
    p = E.valuation(60269.0, 1.00)
    assert abs(p - 85.36) < 0.50, p          # (51.38B - 6.71B - 12.48B + 4.52B) / 430M


def test_mark_matches_market_at_start():
    nav = BASE["btc_held"] * 60269.0; meq = 85.39 * BASE["shares"] / nav
    p, mn, _ = POL.mark(st1(), np.array([60269.0]), np.array([meq]), CONV, CLAIMS0)
    assert abs(p[0] - 85.39) < 0.01 and abs(mn[0] - 1.00) < 0.02, (p, mn)


def test_defensive_atm_split():
    s = st1(); S0 = s["S"][0]; px = 80.0
    d = POL.step(s, 0, "2026-12-01", np.array([px]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm())
    assert abs(d["bb"][0] - 0.20e9) < 1, d["bb"]
    assert abs(d["from_atm"][0] - 0.14e9) < 1, d["from_atm"]
    assert abs((s["S"][0] - S0) - 0.14e9 / px) < 1, s["S"][0] - S0


def test_no_defensive_atm_outside_band():
    for mn in (0.85, 1.25):
        s = st1(); POL.step(s, 0, "2026-12-01", np.array([80.0]), np.array([mn]), np.array([60000.0]), np.array([-0.5]), CONV, prm())
        assert s["def_iss"][0] == 0.0, mn


def test_authorization_exhausts_and_reloads():
    s = st1(auth0=0.30e9); bought = []
    for t in range(20):
        d = POL.step(s, t, "2026-12-01", np.array([80.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm())
        bought.append(d["bb"][0])
    assert all(abs(b - 0.20e9) < 1 for b in bought[:6])          # $0.1B left after week 0 -> $1B reload -> full size continues
    total = sum(bought); assert total <= 0.30e9 + 2 * 1.0e9 + 1, total   # first reload immediate, then at most one per 13 weeks
    s = st1(auth0=0.30e9); s["last_reload"] = np.array([0.0]); got = []
    for t in range(1, 4):
        got.append(POL.step(s, t, "2026-12-01", np.array([80.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm())["bb"][0])
    assert abs(got[0] - 0.20e9) < 1 and abs(got[1] - 0.10e9) < 1 and got[2] == 0.0, got   # inside the cooldown: no reload


def test_no_buyback_while_window_open():
    s = st1(); d = POL.step(s, 0, "2026-12-01", np.array([150.0]), np.array([1.10]), np.array([110000.0]), np.array([-0.10]), CONV, prm())
    assert d["bb"][0] == 0.0 and d["open"][0]


def test_equity_floor():
    for mn, expect_sale in ((0.95, False), (0.85, True)):
        s = st1(C=0.5e9); POL.step(s, 0, "2026-12-01", np.array([80.0]), np.array([mn]), np.array([60000.0]), np.array([-0.5]), CONV, prm(def_atm=False))
        assert (s["sold"][0] > 0) == expect_sale, (mn, s["sold"])
        assert s["C"][0] >= s["P"][0] * s["dr"][0] - 1, "cash below the 12-month floor"


def test_convert_put_cash_first_then_stock_then_btc():
    put_week = "2027-09-15"
    s = st1(C=6.0e9)   # plenty of cash above the floor: the $1.01B put is paid in cash
    POL.step(s, 41, put_week, np.array([100.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm(def_atm=False, bb_week=0.0))
    assert abs(s["put_cash"][0] - 1.01e9) < 1 and s["sold"][0] == 0 and not s["live"]["2028"][0]
    s = st1(C=1.4e9); S0 = s["S"][0]
    POL.step(s, 41, put_week, np.array([100.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm(def_atm=False, bb_week=0.0))
    assert s["S"][0] > S0 + 9e6 and s["sold"][0] < 1e3                              # little spare cash: mostly stock
    s = st1(C=1.4e9)
    POL.step(s, 41, put_week, np.array([100.0]), np.array([0.85]), np.array([60000.0]), np.array([-0.5]), CONV, prm(def_atm=False, bb_week=0.0))
    assert s["sold"][0] > 1.0e9 / 60000.0 * 0.9                                     # below the equity floor: BTC sales


def test_convert_in_the_money_becomes_shares():
    s = st1(); S0 = s["S"][0]
    POL.step(s, 41, "2027-09-15", np.array([200.0]), np.array([1.5]), np.array([150000.0]), np.array([0.0]), CONV, prm())
    assert not s["live"]["2028"][0] and s["S"][0] - S0 >= 1.01e9 / 183.19 - 1


def test_rate_reset_only_when_constrained():
    s = st1()                                                  # defended at full size: rate unchanged
    for t in range(8): POL.step(s, t, "2026-12-01", np.array([80.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm())
    assert abs(s["dr"][0] - 0.116) < 1e-9, s["dr"]
    s = st1(auth0=0.0, C=1.5e9)                                # no authorization left and no reload yet allowed: constrained
    s["last_reload"] = np.array([0.0])
    for t in range(1, 9): POL.step(s, t, "2026-12-01", np.array([80.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm())
    assert s["dr"][0] > 0.116 + 7 * 0.0025 / 4.33 - 1e-9, s["dr"]


def test_v4_rate_mode_reaches_cap_in_about_24_weeks():
    s = st1()
    for t in range(30): POL.step(s, t, "2026-12-01", np.array([80.0]), np.array([0.95]), np.array([60000.0]), np.array([-0.5]), CONV, prm(rate_mode="always"))
    assert abs(s["dr"][0] - 0.13) < 1e-9


def test_strc_pace_and_atm_multiplier():
    assert abs(POL.DEFAULTS["strc_week"] - 0.17e9) < 1, POL.DEFAULTS["strc_week"]
    s = st1(); POL.step(s, 0, "2026-12-01", np.array([300.0]), np.array([1.5]), np.array([150000.0]), np.array([-0.05]), CONV, prm(atm_mult=2.0))
    s1 = st1(); POL.step(s1, 0, "2026-12-01", np.array([300.0]), np.array([1.5]), np.array([150000.0]), np.array([-0.05]), CONV, prm())
    assert s["S"][0] - BASE["shares"] > 1.9 * (s1["S"][0] - BASE["shares"]), "atm_mult should double issuance"


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k)
            except AssertionError as e: fails += 1; print("FAIL", k, e)
    print("all passed" if not fails else f"{fails} failed"); sys.exit(1 if fails else 0)
