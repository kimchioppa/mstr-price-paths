"""Pre-registered check: does uncertainty in the trend's growth rate (tsd, log points a year) improve the Bitcoin back-test?
Rule: rerun the whole Bitcoin back-test (weights, shrink, narrowing grid) for tsd in {0, 0.05, 0.10}; adopt the tsd whose chosen
setting (best total with 90% coverage >= 0.90 in both cycles) scores best. Ties within 1 log point go to the simpler (smaller tsd)."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
src = open(__import__("pathlib").Path(__file__).with_name("backtest6.py")).read().split("# ------------------------------------------------------------------ 2. MSTR")[0]
src = src.replace('M.trend_paths(M.trend_setup(B, t, HMAX, start=start), start, HMAX, N, rng)', 'M.trend_paths(M.trend_setup(B, t, HMAX, start=start), start, HMAX, N, rng, tsd=TSD)')
assert "tsd=TSD" in src
out = {}
for tsd in (0.0, 0.05, 0.10):
    g = {"__name__": "bt", "TSD": tsd, "__file__": str(__import__("pathlib").Path(__file__).with_name("backtest6.py"))}; exec(compile(src, "backtest6_bitcoin", "exec"), g)
    ch = g["chosen"]; out[str(tsd)] = dict(chosen={k: ch[k] for k in ("lam", "k", "c1", "c2", "total", "cov90", "cov50", "w", "pit_by_h")}, trend_single=g["singles"]["trend"])
    print("TSD", tsd, json.dumps(out[str(tsd)]), flush=True)
json.dump(out, open(__import__("pathlib").Path(__file__).parents[1] / "results" / "trendcheck.json", "w"), indent=1)
