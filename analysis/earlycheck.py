"""Pre-registered check: does slower trend reversion in the first months fix the short-horizon optimism the back-test shows
(6-month forecasts ran high)? Rule: rerun the whole Bitcoin back-test for each variant; adopt one only if its chosen setting
scores more than 1 log point better than today's, with 90% coverage >= 0.90 in both cycles."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
src = Path(__file__).with_name("backtest6.py").read_text().split("# ------------------------------------------------------------------ 2. MSTR")[0]
src = src.replace('M.trend_paths(M.trend_setup(B, t, HMAX, start=start), start, HMAX, N, rng)', 'M.trend_paths(M.trend_setup(B, t, HMAX, start=start), start, HMAX, N, rng, rho_early=RE, rho_weeks=RW)')
assert "rho_early=RE" in src
out = {}
for name, re_, rw in (("today", None, 26), ("half-life 1 yr, first 6 months", 0.5 ** (1 / 52), 26), ("half-life 1 yr, first year", 0.5 ** (1 / 52), 52)):
    g = {"__name__": "bt", "RE": re_, "RW": rw, "__file__": str(Path(__file__).with_name("backtest6.py"))}; exec(compile(src, "backtest6_bitcoin", "exec"), g)
    ch = g["chosen"]; out[name] = dict(chosen={k: ch[k] for k in ("lam", "k", "c1", "c2", "total", "cov90", "pit_by_h", "w")}, trend_single=g["singles"]["trend"])
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(Path(__file__).parents[1] / "results" / "earlycheck.json", "w"), indent=1)
