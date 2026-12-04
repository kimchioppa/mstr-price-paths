"""v6 production run.
  base   1,000,000 paths of the tested model: summary, fans, Monte Carlo error, coherent states for the page
  scen   six named scenarios on their own chunks (common random numbers with the base) and the weighted 1,000,000-path mix
  sens   one-at-a-time swings, 200k paths each, common random numbers
  seeds  four independent 250k runs, to show the headline does not depend on the seed
  assemble  merge everything into results/v6.json
Usage: python run6.py base scen sens seeds assemble      (2 worker processes; about 6 minutes in all)"""
import sys, json, time, numpy as np, multiprocessing as mp
from pathlib import Path
import sim6 as S, engine as E

OUT = S.ROOT / "results" / "v6_parts"; OUT.mkdir(parents=True, exist_ok=True)
SCR = S.ROOT / ".cache"            # intermediate arrays between stages (not committed)
SCR.mkdir(parents=True, exist_ok=True)
N = 1_000_000; SEED = 11; NPROC = 2; CH = S.CHUNK

# ---------------------------------------------------------------- scenarios: (name, weight, config, first chunk, plain description)
CREDIT = dict(start="2026-12-29", length=26, btc=0.40, prem=0.20, p=1.0)
CAPIT = dict(start="2026-12-08", length=16, btc=0.32, prem=0.10, p=1.0)    # one more leg, sized to the shrinking first-break rule (intraday low ~$43k)
RECOV = dict(start="2026-12-08", length=16, btc=-0.32, prem=-0.10, p=1.0)   # its exact mirror: the flush was the low
RISKON = dict(S.BEAR27, btc=1 - 1 / (1 - S.BEAR27["btc"]), prem=-S.BEAR27["prem"])   # the exact mirror of the equity bear
# The tested base keeps 40%; six what-ifs get 10% each, in matched up/down pairs, so they widen the range without tilting the middle.
SCEN = [("Base", 0.40, S.cfg(), 0, "The tested model as it stands."),
        ("Easy money, risk-on", 0.10, S.cfg(shocks=(RISKON,), decay_mix=(0.0, 0.30, 0.70)), 16, "The Fed pivots in 2027 and stocks rally."),
        ("Tight money, equity bear", 0.10, S.cfg(shocks=(S.BEAR27,), decay_mix=(0.80, 0.20, 0.0)), 20, "The Fed keeps hiking and stocks fall."),
        ("Premium reset", 0.10, S.cfg(shift=0.258), 24, "Investors pay 2020-24 premiums again."),
        ("Premium impaired", 0.10, S.cfg(shift=-0.258, idx_p=1.0), 28, "The premium stays about 23% lower for good."),
        ("Early recovery", 0.10, S.cfg(shocks=(RECOV,)), 32, "The flush was the low; Bitcoin rebounds fast."),
        ("Capitulation first", 0.10, S.cfg(shocks=(CAPIT,)), 36, "One more leg down first.")]
BASE_CH = int(round(SCEN[0][1] * N / CH))       # the base's share of the weighted mix, in 25k chunks (chunks 0..BASE_CH-1)

GROUPS = [("Base", ["Base"], "The tested model, nothing added.", ""),
          ("Easy money, risk-on", ["Easy money, risk-on"], "The Fed pivots early in 2027, as it did in 2019: stocks rally, Bitcoin rises about 30% with them over six months and the cycle runs bigger.", "Macro and liquidity"),
          ("Tight money, equity bear", ["Tight money, equity bear"], "The Fed keeps hiking and the stock correction becomes a bear market over the next six months; Bitcoin falls 23% with it and the cycle runs smaller.", "Macro and liquidity"),
          ("Premium reset", ["Premium reset"], "Investors pay 2020–24 premiums again: about 30% more for the same Bitcoin.", "The premium"),
          ("Premium impaired", ["Premium impaired"], "Index exits and copycat treasuries keep the premium about 23% lower for good.", "The premium"),
          ("Early recovery", ["Early recovery"], "December's $51k flush was the low: Bitcoin is back near $__REC__ by Q2 2027, as after March 2020.", "Bitcoin's low"),
          ("Capitulation first", ["Capitulation first"], "Every past first break of the realized price led to one more leg, smaller each cycle (−38%, −25%, −19%). Here Bitcoin wicks to about $__CAP__ within months, then the cycle resumes.", "Bitcoin's low")]

# ---------------------------------------------------------------- swings: (name, low config, high config, what each side means)
SWINGS = [("Bitcoin model", S.cfg(w=(1.0, 0, 0)), S.cfg(w=(0, 0, 1.0)), "Cycle pattern only", "Trend pull only"),
          ("Premium level", S.cfg(shift=-0.258), S.cfg(shift=0.258), "23% lower for good", "Back to the 2020-24 level"),
          ("Cycle size", S.cfg(decay_mix=(1.0, 0, 0)), S.cfg(decay_mix=(0, 0, 1.0)), "Shrinks fast", "Shrinks slowly"),
          ("Narrowing", S.cfg(k=0.70), S.cfg(k=1.0), "Tighter (k 0.7)", "None (k 1.0)"),
          ("Random-walk drift", S.cfg(drift=0.05), S.cfg(drift=0.25), "+5% a year", "+25% a year"),
          ("Bitcoin volatility", S.cfg(vol=0.06), S.cfg(vol=0.04), "6% a week", "4% a week"),
          ("Stock issuance", S.cfg(policy=dict(atm_mult=2.0)), S.cfg(policy=dict(atm_mult=0.5)), "Twice the pace", "Half the pace"),
          ("STRC pace", S.cfg(policy=dict(strc_week=0.085e9)), S.cfg(policy=dict(strc_week=0.34e9)), "$85M a week", "$340M a week"),
          ("Preferred dividend", S.cfg(div=0.13), S.cfg(div=0.10), "13%", "10%"),
          ("Equity bear market", S.cfg(shocks=(S.BEAR27,)), None, "Happens", ""),
          ("Nasdaq-100 exit", S.cfg(idx_p=1.0), None, "Happens", ""),
          ("Quantum upgrade", S.cfg(shocks=(S.QDRAG,)), S.cfg(shocks=(S.QFIX,)), "Drags out", "Adopted"),
          ("Defensive stock sales", S.cfg(policy=dict(def_atm=False)), None, "Off", "")]


# ---------------------------------------------------------------- parallel runner
def _cnt(args):
    c, n, seed, ch = args; lnb, *_ = S.btc_chunk(c, n, S.streams(seed, ch))
    idx = np.clip(np.searchsorted(S.LB_EDGES, lnb) - 1, 0, len(S.LB_EDGES) - 2); out = np.zeros((S.H + 1, len(S.LB_EDGES) - 1), np.int64)
    for t in range(S.H + 1): out[t] = np.bincount(idx[:, t], minlength=len(S.LB_EDGES) - 1)
    return out


def med_from_counts(cnt):
    cs = np.cumsum(cnt, 1); half = cs[:, -1:] / 2; j = (cs < half).sum(1); r = np.arange(S.H + 1)
    lo = S.LB_EDGES[j]; hi = S.LB_EDGES[j + 1]; prev = np.where(j > 0, cs[r, np.maximum(j - 1, 0)], 0); inb = cnt[r, j]
    return lo + (hi - lo) * (half[:, 0] - prev) / np.maximum(inb, 1)


def _full(args):
    c, n, seed, ch, med, fans = args[:6]; th = args[6] if len(args) > 6 else None
    o, model, hit = S.full_chunk(c, n, seed, ch, med); f = S.features(o, model, hit, ch); acc = None
    if th is not None:            # weekly histograms per path group: bear (top below th[0]), base (all), bull (above th[1])
        acc = {}
        for g, m in (("bear", f["mscore"] < th[0]), ("base", np.ones(n, bool)), ("bull", f["mscore"] > th[1])):
            acc[g] = S.fan_new(); S.fan_add(acc[g], {k: v[m] for k, v in o.items() if k in S.FAN_EDGES})
        return ch, {}, acc
    if fans: acc = S.fan_new(); S.fan_add(acc, o)
    return ch, f, acc


def prun(pool, c, n_paths, seed=SEED, ch0=0, fans=True, split=None, drop_events=False):
    nch = int(np.ceil(n_paths / CH)); jobs = [(c, min(CH, n_paths - i * CH), seed, ch0 + i) for i in range(nch)]
    med = np.zeros(S.H + 1)
    if c["k"] < 1.0:
        cnt = None
        for x in pool.imap_unordered(_cnt, jobs): cnt = x if cnt is None else cnt + x
        med = med_from_counts(cnt)
    parts = {}; acc = S.fan_new() if fans else None; acc_s = S.fan_new() if (fans and split) else None
    for ch, f, a in pool.imap_unordered(_full, [j + (med, fans) for j in jobs]):
        if drop_events: f = {k: v for k, v in f.items() if k in KEEP}
        parts[ch] = f
        if fans:
            for nm in acc: acc[nm] += a[nm]
            if split and ch < split:
                for nm in acc_s: acc_s[nm] += a[nm]
    keys = list(parts[ch0]); F = {k: np.concatenate([parts[ch0 + i][k] for i in range(nch)]) for k in keys}
    return F, acc, med, acc_s


KEEP = {"model", "hit", "chunk", "btop", "btop_i", "cens", "bmax", "bmax_i", "blow", "blow_i", "mtop", "mtop_i", "mpeak", "mmin", "mlow", "mlow_i", "mscore",
        "p_atb", "m_atb", "bps_atb", "end_p", "end_b", "end_m", "sold", "def_iss", "put_cash", "sh_end", "pf_end", "cash_end", "bps_end", "rate_max", "p0", "m0"} | \
       {f"{a}_h{j}" for a in ("p", "b") for j in range(len(S.HZ))} | {f"mtop_{x}" for x in ("b", "p", "H", "S", "P", "C", "i")}


def sig(x, d=5):
    """Round floats to d significant figures for a compact JSON."""
    if isinstance(x, dict): return {k: sig(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [sig(v, d) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x); return 0.0 if x == 0 or not np.isfinite(x) else float(f"{x:.{d}g}")
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, np.ndarray): return sig(x.tolist(), d)
    return x


def save(name, obj): (OUT / f"{name}.json").write_text(json.dumps(sig(obj)))
def load(name): return json.loads((OUT / f"{name}.json").read_text())
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def group_fans(pool, c, n_paths, med, th, seed=SEED):
    """Second pass over the same chunks (same random numbers): weekly medians of the bear / base / bull path groups."""
    nch = int(np.ceil(n_paths / CH)); acc = {g: S.fan_new() for g in ("bear", "base", "bull")}
    for _, _, a in pool.imap_unordered(_full, [(c, min(CH, n_paths - i * CH), seed, i, med, False, th) for i in range(nch)]):
        for g in acc:
            for nm in acc[g]: acc[g][nm] += a[g][nm]
    return {g: S.fan_q(acc[g], qs=(0.25, 0.5, 0.75)) for g in acc}


MOM = [("Low", "mlow", "mlow", "mlow_i", "blow"), ("End-2027", "h2", "p_h2", None, "b_h2"), ("End-2028", "h3", "p_h3", None, "b_h3"),
       ("Top", "mtop", "mtop", "mtop_i", "btop"), ("Mid-2030", "h5", "p_h5", None, "b_h5")]
def paths3(F):
    """Three chronological paths. Bear = the weakest fifth of paths by MSTR's whole path (average log price, so a deep low
    counts as much as a weak top), bull = the strongest fifth, base = all paths (the medians quoted everywhere else).
    Each cell: medians within the group plus a coherent state to load."""
    mt = F["mscore"]; lo, hi = np.quantile(mt, [0.2, 0.8]); out = dict(th=[float(lo), float(hi)], rows=[])
    for g, m in (("Bear", mt < lo), ("Base", None), ("Bull", mt > hi)):
        mm = np.ones(len(mt), bool) if m is None else m; cells = []
        for lab, ev, met, ix, bk in MOM:
            st_ = S.state(F, ev, met, 0.5, f"{g} · {lab}", mask=m)
            when = S.DATES[int(np.median(F[ix][mm]))] if ix else S.DATES[int(F[ev + "_i"][0])]
            cells.append(dict(moment=lab, mstr=float(np.median(F[met][mm])), btc=float(np.median(F[bk][mm])), when=str(when.date()), state=st_))
        cells[3]["btc_when"] = str(S.DATES[int(np.median(F["btop_i"][mm]))].date()); cells[3]["mnav_btc_top"] = float(np.median(F["m_atb"][mm]))
        cells[0]["btc_when"] = str(S.DATES[int(np.median(F["blow_i"][mm]))].date())
        out["rows"].append(dict(name=g, share=float(mm.mean()), cells=cells, p_half=float((F["mmin"][mm] <= S.START_MSTR / 2).mean()),
                                beat_end=float(((F["end_p"][mm] / np.median(F["p0"])) > (F["end_b"][mm] / S.START_BTC)).mean()),
                                models=[float((F["model"][mm] == k).mean()) for k in range(3)]))
    return out


def headline(F):
    """The handful of numbers each comparison table needs."""
    return dict(btc_top=float(np.median(F["btop"])), mstr_top=float(np.median(F["mtop"])), mstr_peak=float(np.median(F["mpeak"])),
                mstr_low=float(np.median(F["mlow"])), mstr_2028=float(np.median(F["p_h3"])), mstr_end=float(np.median(F["end_p"])),
                mnav_top=float(np.median(F["m_atb"])), p_half=float((F["mmin"] <= S.START_MSTR / 2).mean()),
                p_beat_end=float(((F["end_p"] / np.median(F["p0"])) > (F["end_b"] / S.START_BTC)).mean()), btc_low=float(np.median(F["blow"])))


# ---------------------------------------------------------------- stages
def stage_base(pool):
    t = time.time(); F, acc, med, acc_first = prun(pool, S.BASE, N, split=BASE_CH)
    log("base simulated", round(time.time() - t, 1), "s")
    out = S.summarize(F, acc, full=True); out["seconds"] = round(time.time() - t, 1); out["median_path"] = np.exp(med).tolist()
    out["states"] = [S.state(F, "mlow", "mlow", 0.5, "Cycle low"), S.state(F, "mlow", "mlow", 0.10, "Bear low"),
                     S.state(F, "mtop", "mtop", 0.10, "Bear top"), S.state(F, "mtop", "mtop", 0.5, "Base top"), S.state(F, "mtop", "mtop", 0.90, "Bull top")]
    out["chips"] = [S.state(F, f"h{j}", f"p_h{j}", 0.5, lab) for j, lab in enumerate(S.HZ)]
    out["at_top_state"] = S.state(F, "patb", "p_atb", 0.5, "At the Bitcoin top")
    out["paths3"] = paths3(F); out["paths3"]["lines"] = group_fans(pool, S.BASE, N, med, out["paths3"]["th"])
    log("three paths", [round(r["cells"][3]["mstr"]) for r in out["paths3"]["rows"]])
    out["headline"] = headline(F)
    save("base", out)
    np.savez(SCR / "base_first.npz", **{k: v[:BASE_CH * CH] for k, v in F.items() if k in KEEP})
    np.savez(SCR / "base_fans_first.npz", **acc_first)
    np.savez(SCR / "base_all_head.npz", **{k: F[k] for k in ("btop", "mtop", "mlow", "p_h3", "end_p", "end_b", "mmin", "m_atb", "chunk")})
    log("base saved", out["headline"])
    return F


def stage_scen(pool, Fb=None):
    t = time.time()
    if Fb is None: Fb = dict(np.load(SCR / "base_all_head.npz"))
    first = dict(np.load(SCR / "base_first.npz")); accm = {k: v.copy() for k, v in np.load(SCR / "base_fans_first.npz").items()}
    parts = [first]; rows = []
    for name, w, c, ch0, desc in SCEN:
        n = int(round(w * N))
        if name == "Base":
            Fj = first
        else:
            Fj, a, _, _ = prun(pool, c, n, ch0=ch0, drop_events=True)
            for k in accm: accm[k] += a[k]
            parts.append(Fj)
        sm = S.summarize(Fj, None, full=False)
        # common random numbers: the base on the very same chunks
        sel = (Fb["chunk"] >= ch0) & (Fb["chunk"] < ch0 + int(np.ceil(n / CH)))
        hb = dict(btc_top=float(np.median(Fb["btop"][sel])), mstr_top=float(np.median(Fb["mtop"][sel])), mstr_2028=float(np.median(Fb["p_h3"][sel])))
        top = S.state({**Fj}, "mtop", "mtop", 0.5, name) if "mtop_H" in Fj else None
        rows.append(dict(name=name, weight=w, n=n, desc=desc, headline=headline(Fj), base_same_chunks=hb, top_state=top,
                         btc=dict(top=sm["btc"]["top"], low=sm["btc"]["low"], top_q=sm["btc"]["top_q"], p_low_below=sm["btc"]["p_low_below"]),
                         mstr=dict(top=sm["mstr"]["top"], low=sm["mstr"]["low"], at_btc_top=sm["mstr"]["at_btc_top"], mnav_at_btc_top=sm["mstr"]["mnav_at_btc_top"],
                                   p_half=sm["mstr"]["p_half"], top_q=sm["mstr"]["top_q"]),
                         horizons=[dict(label=h["label"], btc=h["btc"], mstr=h["mstr"]) for h in sm["horizons"]], vs=dict(p_beat_end=sm["vs"]["p_beat_end"])))
        log("scenario", name, n, rows[-1]["headline"]["mstr_top"])
    keys = set.intersection(*[set(p) for p in parts]); Fm = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    groups = []; FS = {"Base": first, **{r: p for r, p in zip([x[0] for x in SCEN if x[0] != "Base"], parts[1:])}}
    for gname, members, gdesc, gpair in GROUPS:
        Fg = {k: np.concatenate([FS[mn][k] for mn in members]) for k in keys}; sm = S.summarize(Fg, None, full=False)
        groups.append(dict(name=gname, pair=gpair, weight=sum(x[1] for x in SCEN if x[0] in members), desc=gdesc, parts=[dict(name=r["name"], weight=r["weight"], headline=r["headline"]) for r in rows if r["name"] in members],
                           headline=headline(Fg), mstr_low_q10=float(np.quantile(Fg["mlow"], 0.1)), btc_low=float(np.median(Fg["blow"]))))
        k_ = lambda x: f"{float(f'{x:.2g}') / 1e3:.0f}k"          # two significant figures, as on the page
        groups[-1]["desc"] = gdesc.replace("__CAP__", k_(groups[-1]["btc_low"])).replace("__REC__", k_(sm["horizons"][1]["btc"][2]))
    mix = S.summarize(Fm, accm, full=True); mix.pop("mc_error", None); mix["headline"] = headline(Fm); mix["n"] = int(len(Fm["btop"]))
    save("scen", dict(rows=rows, groups=groups, mix=mix, seconds=round(time.time() - t, 1)))
    log("mix", mix["headline"])


def stage_sens(pool):
    t = time.time(); n = 200_000
    F0, *_ = prun(pool, S.BASE, n, fans=False, drop_events=True); h0 = headline(F0); rows = []; reset = None
    for name, lo, hi, l_lab, h_lab in SWINGS:
        r = dict(name=name, low_label=l_lab, high_label=h_lab)
        for side, c in (("low", lo), ("high", hi)):
            if c is None: continue
            Fs, *_ = prun(pool, c, n, fans=False, drop_events=(name != "Premium level" or side != "high")); r[side] = headline(Fs)
            if name == "Premium level" and side == "high": reset = S.state(Fs, "mtop", "mtop", 0.5, "Premium reset")
        rows.append(r); log("swing", name, {k: round(r[k]["mstr_top"]) for k in ("low", "high") if k in r})
    save("sens", dict(n=n, base=h0, rows=rows, premium_reset=reset, seconds=round(time.time() - t, 1)))


def stage_seeds(pool):
    t = time.time(); rows = []
    for sd in (101, 202, 303, 404):
        Fs, *_ = prun(pool, S.BASE, 250_000, seed=sd, fans=False, drop_events=True); rows.append(dict(seed=sd, **headline(Fs))); log("seed", sd, round(rows[-1]["mstr_top"]))
    save("seeds", dict(n=250_000, rows=rows, seconds=round(time.time() - t, 1)))


def stage_assemble():
    b = load("base"); sc = load("scen"); se = load("sens"); sd = load("seeds")
    meta = dict(start=S.START, start_btc=S.START_BTC, start_mstr=S.START_MSTR, btc_ath=S.ATH, horizon_weeks=S.H, end=str(S.DATES[-1].date()),
                window=[str(S.DATES[S.WIN[0]].date()), str(S.DATES[S.WIN[1]].date())], horizons={k: str(S.DATES[v].date()) for k, v in S.HZ.items()},
                config={k: v for k, v in S.BASE.items() if k not in ("shocks", "policy")}, policy=__import__("policy").DEFAULTS, prem=dict(a=S.PREM["a"], b=S.PREM["b"], c=S.PREM["c"], phi=S.PREM["phi"], u_last=S.PREM["u_last"]),
                n_total=int(b["n"] + sum(r["n"] for r in sc["rows"] if r["name"] != "Base") + se["n"] * (1 + sum(2 if r.get("high") else 1 for r in se["rows"])) + sd["n"] * len(sd["rows"])),
                seconds=round(b["seconds"] + sc["seconds"] + se["seconds"] + sd["seconds"], 1))
    out = dict(meta=meta, base=b, scenarios=sc["rows"], groups=sc["groups"], mix=sc["mix"], sens=se, seeds=sd)
    (S.ROOT / "results" / "v6.json").write_text(json.dumps(sig(out)))
    log("v6.json", round((S.ROOT / "results" / "v6.json").stat().st_size / 1e3), "KB; total paths", meta["n_total"])


if __name__ == "__main__":
    stages = sys.argv[1:] or ["base", "scen", "sens", "seeds", "assemble"]
    Fb = None
    with mp.get_context("fork").Pool(NPROC) as pool:
        for s in stages:
            log("stage", s)
            if s == "base": Fb = stage_base(pool)
            elif s == "scen": stage_scen(pool, Fb); Fb = None
            elif s == "sens": stage_sens(pool)
            elif s == "seeds": stage_seeds(pool)
    if "assemble" in stages: stage_assemble()
