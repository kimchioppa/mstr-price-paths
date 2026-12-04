"""The four Bitcoin path models. Every setup function uses only data up to `origin` (point in time).

  cycle   halving-cycle analogs: past cycles' weekly returns from the same weeks-since-halving, scaled to a
          shrinking cycle size (v3 logic, re-implemented so the decay mix can be drawn per path)
  rw      random walk: bootstrapped recent returns with a fixed drift
  trend   power-law trend (deg 2 in ln days since genesis) with an AR(1) deviation (v3), plus the v4 options
          to revert to the trailing mean deviation (A2) and to revert more slowly early on (A3)
  anchor  NEW in v5: valuation anchor. y = ln(price / 200-week average) follows an AR(1) toward a target equal to
          the last cycle's mean y, shrunk by the last cycle-to-cycle ratio. The 200-week average is recomputed from
          each simulated path, so growth comes from the path itself. Price / 200-week average is the only factor
          that kept its sign with meaningful strength in all four cycles (v5 audit)."""
import numpy as np, pandas as pd
import engine as E

GAIN = [np.log(1129 / 0.3), np.log(17702 / 207.6), np.log(64079 / 3199), np.log(122348 / 16522)]   # ln(low->top) per cycle


def cycle_setup(B, origin, phase, H, k_cycle, src_weights=(0.2, 0.35, 0.45)):
    """k_cycle = index of the halving that started the current cycle. Sources: earlier cycles with H weeks of data."""
    origin = pd.Timestamp(origin)
    keys = [k for k in range(k_cycle) if E.HALVINGS[k] + pd.Timedelta(weeks=phase + H) <= origin]
    if not keys: return None
    src = E.source_paths(B.loc[:origin], phase, H, sources=tuple(keys))
    keys = [k for k in keys if k in src]
    if not keys: return None
    w = np.array([src_weights[k] for k in keys]); w = w / w.sum()
    L_last = GAIN[k_cycle] if k_cycle < len(GAIN) else GAIN[-1]
    ratios = [GAIN[i + 1] / GAIN[i] for i in range(min(k_cycle, len(GAIN) - 1))]
    L_next = {k: GAIN[k + 1] for k in keys}
    return dict(src=src, keys=keys, w=w, L_last=L_last, decay_mean=float(np.mean(ratios)) if ratios else 0.6, L_next=L_next)


def cycle_paths(C, start, H, n, rng, rec, target_vol, decay_draw=None, decay_sd=0.10):
    """decay_draw: per-path mean cycle-size ratio (n,) or None for C['decay_mean']."""
    pick = rng.choice(len(C["keys"]), size=n, p=C["w"])
    dm = C["decay_mean"] if decay_draw is None else decay_draw
    ratio = np.clip(rng.normal(dm, decay_sd, n), 0.30, 0.95); L5 = C["L_last"] * ratio
    R = np.zeros((n, H)); rs = rec.std()
    for j, k in enumerate(C["keys"]):
        idx = pick == j
        if not idx.any(): continue
        s = (L5[idx] / C["L_next"][k])[:, None]; seg = C["src"][k]
        extra = np.sqrt(np.maximum(target_vol ** 2 - (s[:, 0] * seg.std()) ** 2, 0.0))[:, None]
        R[idx] = seg[None, :] * s + rec[rng.integers(0, len(rec), (idx.sum(), H))] / rs * extra
    return np.log(start) + np.concatenate([np.zeros((n, 1)), np.cumsum(R, 1)], 1)


def rw_paths(start, H, n, rng, rec, vol, drift=0.15):
    R = rec[rng.integers(0, len(rec), (n, H))] / rec.std() * vol + np.log(1 + drift) / 52
    return np.log(start) + np.concatenate([np.zeros((n, 1)), np.cumsum(R, 1)], 1)


def trend_setup(B, origin, H, start=None, shift_mean_weeks=0):
    """v3 trend; shift_mean_weeks > 0 makes the deviation revert to its trailing mean over that many weeks (v4 A2)."""
    T = E.trend_setup(B, str(pd.Timestamp(origin).date()), H, start_btc=start)
    T = dict(T); T["shift"] = 0.0
    if shift_mean_weeks:
        h = B.loc[:pd.Timestamp(origin)]; d = (h.index - E.G0).days.values
        dev = np.log(h.values) - np.polyval(T["coef"], np.log(d)); T["shift"] = float(dev[-shift_mean_weeks:].mean())
    return T


def trend_paths(T, start, H, n, rng, rho_early=None, rho_weeks=26, shock=None, tsd=0.0):
    """tsd: per-path uncertainty in the trend's growth rate (log points per year), so the trend itself is not taken as known."""
    x = np.full(n, np.log(start) - T["tr"][0] - T["shift"]); L = np.zeros((n, H + 1)); L[:, 0] = np.log(start)
    d = rng.normal(0.0, tsd, n) if tsd > 0 else None
    for t in range(1, H + 1):
        rho = rho_early if (rho_early is not None and t <= rho_weeks) else T["rho"]
        x = rho * x + T["e"][rng.integers(0, len(T["e"]), n)] + (shock[:, t - 1] if shock is not None else 0.0)
        L[:, t] = T["tr"][t] + T["shift"] + x + (d * t / 52 if d is not None else 0.0)
    return L


def anchor_setup(B, origin, ratio_clip=(0.4, 1.0), cycle_weeks=208):
    """Pre-registered rule (not tuned): target = mean y over the last 208 weeks x clip(last/prior cycle mean, 0.4, 1)."""
    h = B.loc[:pd.Timestamp(origin)].astype(float)
    ma = h.rolling(200).mean(); y = np.log(h / ma).dropna()
    m1 = float(y.iloc[-cycle_weeks:].mean()); prior = y.iloc[-2 * cycle_weeks:-cycle_weeks]
    m2 = float(prior.mean()) if len(prior) >= cycle_weeks // 2 else np.nan
    ratio = float(np.clip(m1 / m2, *ratio_clip)) if (np.isfinite(m2) and m2 > 0 and m1 > 0) else 1.0
    mu = m1 * ratio
    yy = y.iloc[-260:].values - mu
    phi = float(np.clip(np.polyfit(yy[:-1], yy[1:], 1)[0], 0.90, 0.995))
    e = yy[1:] - phi * yy[:-1]; e = e - e.mean()
    return dict(mu=mu, phi=phi, e=e, last200=h.values[-200:].copy(), y0=float(y.iloc[-1]), m1=m1, m2=m2, ratio=ratio)


def anchor_paths(A, start, H, n, rng, shock=None):
    """Exact update: P' = e^y' (S - oldest) / (200 - e^y'), where S is the running 200-week sum including P'."""
    buf = np.tile(A["last200"], (n, 1)); buf[:, -1] = start
    S = buf.sum(1); ptr = 0
    y = np.log(start / (S / 200)); L = np.zeros((n, H + 1)); L[:, 0] = np.log(start)
    for t in range(1, H + 1):
        y = A["mu"] + A["phi"] * (y - A["mu"]) + A["e"][rng.integers(0, len(A["e"]), n)] + (shock[:, t - 1] if shock is not None else 0.0)
        y = np.minimum(y, 4.0)
        old = buf[:, ptr]; ey = np.exp(y)
        P = ey * (S - old) / (200 - ey)
        S = S - old + P; buf[:, ptr] = P; ptr = (ptr + 1) % 200
        L[:, t] = np.log(P)
    return L
