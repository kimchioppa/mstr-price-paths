"""Pre-registered check for the near-term downside calibration in tail.py. Rule: rerun the whole Bitcoin back-test with
the paths resampled at every origin to that origin's own state-model quantiles (fit only on data whose 26-week window
had closed by then). Adopt only if the chosen setting scores no worse than today's, 90% coverage stays >= 0.90, and the 26-week bias
(PIT distance from 0.5) does not grow."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
src = Path(__file__).with_name("backtest6.py").read_text().split("# ------------------------------------------------------------------ 2. MSTR")[0]
a = 'if C is not None: SAMPLES[(k, str(t.date()))] = {m: P[m][:, list(HZ)].astype(np.float32) for m in MODELS}'
b = a + '\n        if C is not None and TILT and k >= 1: SAMPLES[(k, str(t.date()))].update({"w_" + m: P[m][:, :27].astype(np.float32) for m in MODELS})'
assert a in src; src = src.replace(a, b)
a = "        med = np.median(L, 0, keepdims=True); kt = ramp(k, HMAX)[list(HZ)][None, :]; L2 = med + kt * (L - med); t = pd.Timestamp(o)\n"
b = a + """        if TILT:
            L26 = np.concatenate([P["w_" + m][:nn[i]] for i, m in enumerate(MODELS) if nn[i] > 0]).astype(np.float64)
            md = np.median(L26, 0, keepdims=True); L26 = md + ramp(k, HMAX)[:27][None, :] * (L26 - md)
            thr = T.thresholds(FITS[o], *STATE[o]); L2 = L2[T.resample_idx(L26[:, 1:].min(1) - L26[:, 0], thr, TRNG)]
"""
assert a in src; src = src.replace(a, b)
pre = """import tail as T
TRNG = np.random.default_rng(7)
_B = pd.read_csv(ROOT / "data" / "btc_weekly_full.csv", parse_dates=[0], index_col=0).btc
FITS, STATE = {}, {}
def _prep():
    for (cc, o) in SAMPLES:
        if cc >= 1 and o not in FITS:
            Bt = _B.loc[:o]; FITS[o] = T.fit(_B, o); STATE[o] = T.state_now(Bt)
"""
src = src.replace("grid = []\n", pre + "if TILT: _prep()\ngrid = []\n", 1)
out = {}
for name, tilt in (("today", False), ("near-term downside calibrated", True)):
    g = {"__name__": "bt", "TILT": tilt, "__file__": str(Path(__file__).with_name("backtest6.py"))}; exec(compile(src, "backtest6_bitcoin", "exec"), g)
    ch = g["chosen"]; out[name] = dict(chosen={k: ch[k] for k in ("lam", "k", "c1", "c2", "total", "cov90", "pit_by_h", "w")})
    print(name, json.dumps(out[name]), flush=True)
t0, t1 = out["today"]["chosen"], out["near-term downside calibrated"]["chosen"]
out["adopt"] = bool(t1["total"] >= t0["total"] and min(t1["cov90"]) >= 0.90 and abs(t1["pit_by_h"]["26"] - 0.5) <= abs(t0["pit_by_h"]["26"] - 0.5))
print("adopt", out["adopt"])
json.dump(out, open(Path(__file__).parents[1] / "results" / "tailcheck.json", "w"), indent=1)
