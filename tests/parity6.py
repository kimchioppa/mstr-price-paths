"""Compare the page's engine (tests/js6.json, 50k paths) with the Python production run (results/v6.json, 50k-1M paths).
Pass: medians within 3% (Monte Carlo noise at 50k is ~1%), probabilities within 1.5 points.   python tests/parity6.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
js = json.load(open(ROOT / "tests" / "js6.json")); v6 = json.load(open(ROOT / "results" / "v6.json"))
py = {"Base": v6["base"]["headline"], **{r["name"]: r["headline"] for r in v6["scenarios"] if r["name"] != "Base"},
      "Cycle pattern only": next(r for r in v6["sens"]["rows"] if r["name"] == "Bitcoin model")["low"]}
PRICES = ["btc_top", "mstr_top", "mstr_peak", "mstr_low", "mstr_2028", "mstr_end", "mnav_top", "btc_low"]; PROBS = ["p_half", "p_beat_end"]
bad = 0
for k, j in js.items():
    if k not in py: continue
    p = py[k]; msg = []
    for f in PRICES:
        d = j[f] / p[f] - 1; ok = abs(d) <= 0.03; bad += not ok; msg.append(f"{f} {d:+.1%}{'' if ok else ' FAIL'}")
    for f in PROBS:
        d = (j[f] - p[f]) * 100; ok = abs(d) <= 1.5; bad += not ok; msg.append(f"{f} {d:+.1f}pt{'' if ok else ' FAIL'}")
    print(f"{k:20s} " + " | ".join(msg))
# the three paths (bear / base / bull x five moments), base settings only
pj, pp = js["Base"]["p3"], [[c["mstr"] for c in r["cells"]] for r in v6["base"]["paths3"]["rows"]]
d3 = max(abs(a / b - 1) for ra, rb in zip(pj, pp) for a, b in zip(ra, rb)); ok3 = d3 <= 0.04; bad += not ok3
print(f"Three paths, 15 cells: largest gap {d3:.1%}{'' if ok3 else ' FAIL'}")
print("PASS" if bad == 0 else f"{bad} checks outside tolerance"); sys.exit(1 if bad else 0)
