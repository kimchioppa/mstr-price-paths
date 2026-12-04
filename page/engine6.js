"use strict";
/* In-browser simulator. Mirrors analysis/sim6.py and analysis/policy.py; tests/parity6.mjs + tests/parity6.py check the match.
   Each path: one Bitcoin model (stratified counts), optional shocks, narrowing toward the weekly median, then the premium
   (equity basis, fast + slow residual) and Strategy's weekly balance-sheet rules. Returns the same summary schema as sim6.summarize. */
function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function makeEngine(D) {
  const E = D.eng, H = E.H, N1 = H + 1, DAY = 864e5, T0 = Date.parse(E.start + "T00:00:00Z");
  const WK = E.wick;   // intraday-low bridge scales and the cycle lows so far
  const dates = Array.from({length: N1}, (_, t) => T0 + t * 7 * DAY);
  const weekOf = s => { const x = Date.parse(s + "T00:00:00Z"); for (let t = 0; t <= H; t++) if (dates[t] >= x) return t; return H; };
  const sdOf = a => { let m = 0; for (const x of a) m += x; m /= a.length; let v = 0; for (const x of a) v += (x - m) ** 2; return Math.sqrt(v / a.length); };
  const rec = Float64Array.from(E.rec), nrec = rec.length, recSd = sdOf(rec), seg = E.seg.map(a => Float64Array.from(a)), segSd = seg.map(sdOf);
  const P = E.prem, TR = E.trend, B0 = E.base, w0 = E.win[0], w1 = E.win[1], HZ = E.hz, FT = E.fan_t;
  const conv = D.converts.map(c => ({...c, t0: Date.parse(c.put + "T00:00:00Z")}));
  const putW = conv.map(c => { for (let t = 0; t < H; t++) if (c.t0 <= dates[t] && dates[t] < c.t0 + 7 * DAY) return t; return -1; });
  const claims0 = conv.reduce((s, c) => s + c.notional, 0) + B0.pref - B0.cash, bps0 = B0.btc_held / B0.shares;
  const quant = (s, p) => { const i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };
  const QS = [0.10, 0.25, 0.5, 0.75, 0.90], FQ = [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95];
  const sorted = a => Float64Array.from(a).sort(), qt = (a, qs = QS) => { const s = sorted(a); return qs.map(q => quant(s, q)); };
  const qLab = t => { const d = new Date(dates[t]); return `Q${Math.floor(d.getUTCMonth() / 3) + 1} ${d.getUTCFullYear()}`; };

  function simulate(cfg, n, seed, mk) {
    const t0 = Date.now(), rng = mulberry32(seed >>> 0), M = mk || E.market;
    const gauss = () => { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); };
    const ri = m => (rng() * m) | 0;
    const ws = cfg.w[0] + cfg.w[1] + cfg.w[2], nc = Math.round(cfg.w[0] / ws * n), nr = Math.round(cfg.w[1] / ws * n);
    const dmx = cfg.decay_mix, vol = cfg.vol, drift = Math.log(1 + cfg.drift) / 52, dsd = cfg.decay_sd ?? 0.10;
    const lnS = Math.log(M.btc), ath0 = Math.max(M.btc_ath, M.btc);
    const wins = (cfg.shocks || []).map(s => ({a: weekOf(s.start), L: s.length, b: Math.log(1 - s.btc) / s.length, pr: s.prem, p: s.p ?? 1}));
    const LB = new Float32Array(n * N1), hits = new Uint8Array(n), model = new Uint8Array(n);
    const shockB = (k, t) => { let s = 0; for (let i = 0; i < wins.length; i++) if ((hits[k] >> i) & 1 && t >= wins[i].a && t < wins[i].a + wins[i].L) s += wins[i].b; return s; };
    const shockP = (k, t) => { let s = 0; for (let i = 0; i < wins.length; i++) if ((hits[k] >> i) & 1 && t >= wins[i].a && t < wins[i].a + wins[i].L) s += wins[i].pr; return s; };
    // ---- Bitcoin paths
    for (let k = 0; k < n; k++) {
      const m = k < nc ? 0 : k < nc + nr ? 1 : 2; model[k] = m;
      for (let i = 0; i < wins.length; i++) if (rng() < wins[i].p) hits[k] |= 1 << i;
      const o = k * N1; LB[o] = lnS; let lb = lnS;
      if (m === 0) {
        const r = rng(), src = r < E.segw[0] ? 0 : r < E.segw[0] + E.segw[1] ? 1 : 2, r2 = rng();
        const dm = r2 < dmx[0] ? E.decay[0] : r2 < dmx[0] + dmx[1] ? E.decay[1] : E.decay[2];
        const ratio = Math.min(0.95, Math.max(0.30, dm + dsd * gauss())), s = E.L_last * ratio / E.L_next[src];
        const extra = Math.sqrt(Math.max(vol * vol - (s * segSd[src]) ** 2, 0)), sg = seg[src];
        for (let t = 1; t <= H; t++) { lb += sg[t - 1] * s + rec[ri(nrec)] / recSd * extra + shockB(k, t - 1); LB[o + t] = lb; }
      } else if (m === 1) {
        for (let t = 1; t <= H; t++) { lb += rec[ri(nrec)] / recSd * vol + drift + shockB(k, t - 1); LB[o + t] = lb; }
      } else {
        let x = lnS - TR.tr[0] - TR.shift; const ne = TR.e.length, dT = (cfg.tsd || 0) > 0 ? cfg.tsd * gauss() : 0;
        for (let t = 1; t <= H; t++) { x = TR.rho * x + TR.e[ri(ne)] + shockB(k, t - 1); LB[o + t] = TR.tr[t] + TR.shift + x + dT * t / 52; }
      }
    }
    // ---- narrowing toward the weekly median, eased in over the first year
    const kc = cfg.k ?? 1, col = new Float32Array(n);
    if (kc < 1) for (let t = 1; t <= H; t++) {
      const kt = Math.min(1, Math.max(kc, 1 - (1 - kc) * t / 52)); for (let k = 0; k < n; k++) col[k] = LB[k * N1 + t];
      const med = quant(Float32Array.from(col).sort(), 0.5); for (let k = 0; k < n; k++) LB[k * N1 + t] = med + kt * (LB[k * N1 + t] - med);
    }
    // ---- premium and balance sheet
    const pol = Object.assign({}, E.policy, cfg.policy || {}), div = cfg.div ?? B0.div_rate; pol.dr0 = div;
    const shift = cfg.shift || 0, pidx = cfg.idx_p || 0, iw = cfg.idx_week ?? 3, ip = cfg.idx_prem ?? 0.075, step = pol.rate_step, atmM = pol.atm_mult ?? 1;
    const u_now = Math.log(M.meq ?? E.market.meq ?? Math.exp(P.a + P.b * (M.btc / ath0 - 1) + P.c + P.u_last)) - (P.a + P.b * (M.btc / ath0 - 1) + P.c);
    const F = () => new Float32Array(n), I = () => new Int16Array(n), nF = FT.length;
    const R = {btop: F(), btop_i: I(), bmax: F(), blow: F(), blow_i: I(), mtop: F(), mtop_i: I(), mpeak: F(), mmin: F(), mlow: F(), mlow_i: I(), mscore: F(),
      p_atb: F(), m_atb: F(), bps_atb: F(), end_p: F(), end_b: F(), end_m: F(), sold: F(), sh_end: F(), pf_end: F(), cash_end: F(), bps_end: F(), rate_max: F(), p0: F(), m0: F()};
    const RH = HZ.map(() => [F(), F()]), FB = new Float32Array(n * nF), FP = new Float32Array(n * nF), FM = new Float32Array(n * nF);
    const px = new Float64Array(N1), mnv = new Float64Array(N1), hb = new Float64Array(N1), sb = new Float64Array(N1), itv = new Float64Array(N1), live = new Uint8Array(conv.length);
    for (let k = 0; k < n; k++) {
      const o = k * N1, idxHit = rng() < pidx;
      let ath = ath0, u = u_now * (1 - P.share), sl = u_now * P.share;
      let Hb = B0.btc_held, Sh = B0.shares, Pf = B0.pref, C = B0.cash, dr = div, auth = pol.auth0 ?? 1.12e9, lastR = -1e6, sold = 0, rmax = dr; live.fill(1);
      let bt = -1, bti = w0, bmax = 0, blow = Infinity, blowi = 0, mlow = Infinity, mlowi = 1, mm = Infinity, msc = 0;
      for (let t = 0; t <= H; t++) {
        if (t > 0) { u = P.phi * u + P.innov[ri(P.innov.length)]; sl = P.phi_s * sl + P.sig_s * gauss(); }
        const b = Math.exp(LB[o + t]); if (b > ath) ath = b; const dd = b / ath - 1;
        let psh = -shockP(k, t); if (idxHit && t >= iw) psh -= ip * Math.pow(0.5, (t - iw) / 26);
        const meq = Math.exp(P.a + P.b * dd + P.c + shift * (1 - Math.pow(P.phi_s, t)) + u + sl + psh);
        let debt = 0; for (let i = 0; i < conv.length; i++) if (live[i]) debt += conv[i].notional;
        const nav = Hb * b, p = Math.max(meq * nav - (debt + Pf - C - claims0), 1e7) / Sh;
        let itmS = 0, itmD = 0; for (let i = 0; i < conv.length; i++) if (live[i] && p >= conv[i].conv) { itmS += conv[i].notional / conv[i].conv; itmD += conv[i].notional; }
        const mn = (p * (Sh + itmS) + (debt - itmD) + Pf - C) / nav;
        px[t] = p; mnv[t] = mn; hb[t] = Hb; sb[t] = Sh; itv[t] = itmS; msc += Math.log(p);
        if (t >= w0 && t <= w1 && b > bt) { bt = b; bti = t; } if (b > bmax) bmax = b;
        if (t === 0) mm = p; else {   // intraday lows: Brownian bridge between the two weekly closes, one uniform for both
          const lu = Math.log(1 - rng()), x0 = LB[o + t - 1], x1 = LB[o + t], y0 = Math.log(px[t - 1]), y1 = Math.log(p);
          const bw = Math.exp((x0 + x1 - Math.sqrt((x1 - x0) ** 2 - 2 * WK.sig_b ** 2 * lu)) / 2), pw = Math.exp((y0 + y1 - Math.sqrt((y1 - y0) ** 2 - 2 * WK.sig_m ** 2 * lu)) / 2);
          if (t <= 78 && bw < blow) { blow = bw; blowi = t; } if (t <= 78 && pw < mlow) { mlow = pw; mlowi = t; } if (pw < mm) mm = pw; }
        if (t === H) { R.sh_end[k] = Sh; R.pf_end[k] = Pf; R.cash_end[k] = C; R.bps_end[k] = Hb / Sh / bps0; break; }
        // ---- weekly policy step (mirrors analysis/policy.py step)
        const mcap = p * Sh; C -= Pf * dr / 52;
        if (mn > 1.2) { const q = Math.min(0.006 * (mn - 1.1), 0.025) * mcap * atmM; Sh += q / p; Hb += 0.95 * q / b; C += 0.05 * q; }
        const open = dd > -0.25 && mn >= 1.0;
        if (open) { Pf += pol.strc_week; Hb += 0.85 * pol.strc_week / b; C += 0.15 * pol.strc_week; }
        if (auth < (pol.reload_below || pol.bb_week) && t - lastR >= pol.auth_cooldown && !open) { auth += pol.auth_reload; lastR = t; }
        const want = open ? 0 : Math.min(pol.bb_week, Pf), can = Math.min(want, auth);
        const fa = (pol.def_atm && mn >= pol.atm_floor && mn <= 1.2) ? pol.atm_share * can : 0;
        const fc = Math.min(can - fa, Math.max(C - Pf * dr, 0)), bb = fa + fc;
        Sh += fa / p; Pf -= bb; C -= fc; auth -= bb;
        if (pol.rate_mode === "constrained") { if (!open && bb < want - 1e3) dr = Math.min(dr + step, pol.rate_cap); else if (open) dr = Math.max(dr - step, pol.dr0); }
        if (dr > rmax) rmax = dr;
        const gap = Math.max(Pf * dr - C, 0); if (gap > 0) { if (mn > pol.eq_floor) Sh += gap / p; else { Hb -= gap / b; sold += gap / b; } C += gap; }
        for (let i = 0; i < conv.length; i++) if (live[i] && putW[i] === t) {
          const c = conv[i];
          if (p >= c.conv) Sh += c.notional / c.conv;
          else { let need = c.notional; if (pol.puts_cash_first) { const use = Math.min(need, Math.max(C - Pf * dr, 0)); C -= use; need -= use; }
            if (mn > pol.eq_floor) Sh += need / p; else { Hb -= need / b; sold += need / b; } }
          live[i] = 0;
        }
      }
      // MSTR's top as a 4-week average through the window's end; lows are intraday (above)
      let s4 = px[0] + px[1] + px[2] + px[3], best = s4, bj = 0;
      for (let j = 1; j + 3 <= w1; j++) { s4 += px[j + 3] - px[j - 1]; if (s4 > best) { best = s4; bj = j; } }
      let mp = 0; for (let t = 0; t <= H; t++) if (px[t] > mp) mp = px[t];
      R.btop[k] = bt; R.btop_i[k] = bti; R.bmax[k] = bmax; R.blow[k] = blow; R.blow_i[k] = blowi;
      R.mtop[k] = best / 4; R.mtop_i[k] = bj + 1; R.mlow[k] = mlow; R.mlow_i[k] = mlowi; R.mpeak[k] = mp; R.mmin[k] = mm; R.mscore[k] = msc / (H + 1);
      R.p_atb[k] = px[bti]; R.m_atb[k] = mnv[bti]; R.bps_atb[k] = hb[bti] / (sb[bti] + itv[bti]) / bps0;
      R.end_p[k] = px[H]; R.end_b[k] = Math.exp(LB[o + H]); R.end_m[k] = mnv[H]; R.sold[k] = sold; R.rate_max[k] = rmax; R.p0[k] = px[0]; R.m0[k] = mnv[0];
      HZ.forEach(([, w], j) => { RH[j][0][k] = px[w]; RH[j][1][k] = Math.exp(LB[o + w]); });
      for (let j = 0; j < nF; j++) { const w = FT[j]; FB[k * nF + j] = Math.exp(LB[o + w]); FP[k * nF + j] = px[w]; FM[k * nF + j] = mnv[w]; }
    }
    return summarize(R, RH, {FB, FP, FM}, model, n, M, Date.now() - t0);
  }

  function summarize(R, RH, FN, model, n, M, ms) {
    const frac = (a, f) => { let c = 0; for (let i = 0; i < a.length; i++) if (f(a[i], i)) c++; return c / a.length; };
    const quarters = ix => { const c = {}; for (let i = 0; i < ix.length; i++) { const q = qLab(ix[i]); c[q] = (c[q] || 0) + 1 / n; } return c; };
    const cdf = (a, m = 201) => { const s = sorted(a); return Array.from({length: m}, (_, i) => quant(s, i / (m - 1))); };
    const med = a => quant(sorted(a), 0.5), p0 = med(R.p0), m0 = med(R.m0);
    const S = {n, ms, start_btc: M.btc};
    S.btc = {top: qt(R.btop), top_q: quarters(R.btop_i), censored: frac(R.btop_i, x => x >= w1 - 7), pathmax: qt(R.bmax), low: qt(R.blow), low_q: quarters(R.blow_i),
      p_low_below: Object.fromEntries([55, 50, 45, 40].map(k => [String(k), frac(R.blow, x => x < k * 1e3)])), p_low_already: frac(R.blow, x => x >= WK.low_btc)};
    let lead = new Float64Array(n); for (let k = 0; k < n; k++) lead[k] = R.btop_i[k] - R.mtop_i[k];
    S.mstr = {top: qt(R.mtop), top_q: quarters(R.mtop_i), peak_week: qt(R.mpeak), low: qt(R.mlow), low_q: quarters(R.mlow_i), at_btc_top: qt(R.p_atb),
      mnav_at_btc_top: qt(R.m_atb), bps_at_btc_top: qt(R.bps_atb), p_first: frac(R.mtop_i, (x, k) => x < R.btop_i[k] - 4), lead_weeks: med(lead), p_half: frac(R.mmin, x => x <= (M.mstr ?? E.market.mstr) / 2), p_hold_low: frac(R.mlow, x => x >= WK.low_mstr)};
    S.horizons = HZ.map(([lab, w], j) => ({label: lab, week: w, date: new Date(dates[w]).toISOString().slice(0, 10), btc: qt(RH[j][1]), mstr: qt(RH[j][0])}));
    S.cdf = {peak: cdf(R.mpeak), top: cdf(R.mtop), min: cdf(R.mmin), end: cdf(R.end_p)}; HZ.forEach((_, j) => S.cdf["h" + j] = cdf(RH[j][0]));
    const lb = new Float64Array(n), lm = new Float64Array(n), ls = new Float64Array(n), lp = new Float64Array(n), rel = new Float64Array(n), lose = [];
    let s = [0, 0, 0, 0, 0], beatTop = 0, beatEnd = 0;
    for (let k = 0; k < n; k++) {
      lb[k] = Math.log(R.btop[k] / M.btc); lm[k] = Math.log(R.m_atb[k] / m0); ls[k] = Math.log(R.bps_atb[k]); lp[k] = Math.log(R.p_atb[k] / p0);
      s[0] += lp[k]; s[1] += lb[k]; s[2] += lm[k]; s[3] += ls[k]; s[4] += lp[k] - lb[k] - lm[k] - ls[k]; if (lp[k] > lb[k]) beatTop++;
      rel[k] = (R.end_p[k] / p0) / (R.end_b[k] / M.btc); if (rel[k] > 1) beatEnd++; else lose.push(R.end_m[k]);
    }
    const g = i => Math.exp(s[i] / n);
    S.vs = {p_beat_top: beatTop / n, p_beat_end: beatEnd / n, rel_end: qt(rel), m_lose_end: lose.length ? med(lose) : null,
      bridge: {mstr: g(0), btc: g(1), premium: g(2), bps: g(3), lev: g(4)}, p0, m0};
    S.balance = {shares_end: qt(R.sh_end), pref_end: qt(R.pf_end), cash_end: qt(R.cash_end), bps_end: qt(R.bps_end), sold: qt(R.sold),
      p_sold_1pct: frac(R.sold, x => x > 0.01 * B0.btc_held), p_any_sale: frac(R.sold, x => x > 1), rate_max: qt(R.rate_max)};
    S.by_model = {}; ["cycle", "rw", "trend"].forEach((nm, m) => { const ix = []; for (let k = 0; k < n; k++) if (model[k] === m) ix.push(k);
      if (ix.length) S.by_model[nm] = {share: ix.length / n, btc_top: med(ix.map(k => R.btop[k])), mstr_top: med(ix.map(k => R.mtop[k]))}; });
    S.attr = shapley3(lp, {"Bitcoin": lb, "Premium": lm, "Bitcoin per share": ls});
    const edges = Array.from({length: 25}, (_, i) => Math.exp(Math.log(90e3) + i / 24 * (Math.log(600e3) - Math.log(90e3)))), rows = [], minN = Math.max(300, Math.round(n * 0.002));
    for (let j = 1; j < edges.length; j++) { const ix = []; for (let k = 0; k < n; k++) if (R.btop[k] >= edges[j - 1] && R.btop[k] < edges[j]) ix.push(k);
      if (ix.length >= minN) rows.push({lo: edges[j - 1], hi: edges[j], n: ix.length, share: ix.length / n, mstr_top: qt(ix.map(k => R.mtop[k])), at_top: qt(ix.map(k => R.p_atb[k])), mnav: med(ix.map(k => R.m_atb[k]))}); }
    S.if_top = rows;
    const nF = FT.length, fan = {t: FT, btc: [], price: [], mnav: []}, colv = new Float32Array(n);
    for (const [nm, A] of [["btc", FN.FB], ["price", FN.FP], ["mnav", FN.FM]]) {
      const out = FQ.map(() => []);
      for (let j = 0; j < nF; j++) { for (let k = 0; k < n; k++) colv[k] = A[k * nF + j]; const so = Float32Array.from(colv).sort(); FQ.forEach((q, i) => out[i].push(quant(so, q))); }
      fan[nm] = out;
    }
    S.fan = fan;
    // three chronological paths: bear = weakest fifth by MSTR's whole path (average log price), bull = strongest fifth, base = all
    const st_ = sorted(R.mscore), th = [quant(st_, 0.2), quant(st_, 0.8)], G = {bear: [], base: [], bull: []};
    for (let k = 0; k < n; k++) { G.base.push(k); if (R.mscore[k] < th[0]) G.bear.push(k); else if (R.mscore[k] > th[1]) G.bull.push(k); }
    const iso = t => new Date(dates[Math.round(t)]).toISOString().slice(0, 10), mi = (ix, A) => med(ix.map(k => A[k]));
    const prow = [["Bear", G.bear], ["Base", G.base], ["Bull", G.bull]].map(([name, ix]) => ({name, share: ix.length / n,
      cells: [{moment: "Low", mstr: mi(ix, R.mlow), btc: mi(ix, R.blow), when: iso(mi(ix, R.mlow_i)), btc_when: iso(mi(ix, R.blow_i))},
        {moment: "End-2027", mstr: mi(ix, RH[2][0]), btc: mi(ix, RH[2][1]), when: iso(HZ[2][1])}, {moment: "End-2028", mstr: mi(ix, RH[3][0]), btc: mi(ix, RH[3][1]), when: iso(HZ[3][1])},
        {moment: "Top", mstr: mi(ix, R.mtop), btc: mi(ix, R.btop), when: iso(mi(ix, R.mtop_i)), btc_when: iso(mi(ix, R.btop_i)), mnav_btc_top: mi(ix, R.m_atb)},
        {moment: "Mid-2030", mstr: mi(ix, RH[5][0]), btc: mi(ix, RH[5][1]), when: iso(HZ[5][1])}],
      p_half: ix.filter(k => R.mmin[k] <= (M.mstr ?? E.market.mstr) / 2).length / ix.length}));
    const lines = {};
    for (const [g, ix] of Object.entries(G)) { const L = {t: FT, btc: [[], [], []], price: [[], [], []]}, cv = new Float32Array(ix.length);
      for (const [nm, A] of [["btc", FN.FB], ["price", FN.FP]]) for (let j = 0; j < nF; j++) { ix.forEach((k, i) => cv[i] = A[k * nF + j]); const so = Float32Array.from(cv).sort(); [0.25, 0.5, 0.75].forEach((q, i) => L[nm][i].push(quant(so, q))); }
      lines[g] = L; }
    S.paths3 = {th, rows: prow, lines};
    S.headline = {btc_top: S.btc.top[2], mstr_top: S.mstr.top[2], mstr_peak: S.mstr.peak_week[2], mstr_low: S.mstr.low[2], mstr_2028: S.horizons[3].mstr[2], mstr_end: med(R.end_p),
      mnav_top: S.mstr.mnav_at_btc_top[2], p_half: S.mstr.p_half, p_beat_end: S.vs.p_beat_end, btc_low: S.btc.low[2]};
    return S;
  }

  function shapley3(y, X) {
    const names = Object.keys(X), n = y.length, step = Math.max(1, Math.floor(n / 20000)), idx = []; for (let i = 0; i < n; i += step) idx.push(i);
    const r2 = cols => { if (!cols.length) return 0; const p = cols.length + 1, A = idx.map(i => [1, ...cols.map(c => X[c][i])]), yy = idx.map(i => y[i]);
      const XtX = Array.from({length: p}, () => new Float64Array(p)), Xty = new Float64Array(p);
      for (let r = 0; r < A.length; r++) for (let a = 0; a < p; a++) { Xty[a] += A[r][a] * yy[r]; for (let b = 0; b < p; b++) XtX[a][b] += A[r][a] * A[r][b]; }
      for (let a = 0; a < p; a++) { let piv = a; for (let r = a + 1; r < p; r++) if (Math.abs(XtX[r][a]) > Math.abs(XtX[piv][a])) piv = r;
        [XtX[a], XtX[piv]] = [XtX[piv], XtX[a]]; [Xty[a], Xty[piv]] = [Xty[piv], Xty[a]];
        for (let r = 0; r < p; r++) if (r !== a) { const f = XtX[r][a] / XtX[a][a]; for (let b = a; b < p; b++) XtX[r][b] -= f * XtX[a][b]; Xty[r] -= f * Xty[a]; } }
      const beta = Array.from(Xty, (v, a) => v / XtX[a][a]); let ym = 0; for (const v of yy) ym += v; ym /= yy.length; let sst = 0, sse = 0;
      for (let r = 0; r < A.length; r++) { let f = 0; for (let a = 0; a < p; a++) f += beta[a] * A[r][a]; sse += (yy[r] - f) ** 2; sst += (yy[r] - ym) ** 2; }
      return 1 - sse / sst; };
    const fact = k => k <= 1 ? 1 : k * fact(k - 1), out = {}, m = names.length;
    for (const k of names) { const o = names.filter(x => x !== k); let v = 0;
      for (let mask = 0; mask < 1 << o.length; mask++) { const Sx = o.filter((_, i) => mask >> i & 1); v += fact(Sx.length) * fact(m - Sx.length - 1) / fact(m) * (r2([...Sx, k]) - r2(Sx)); }
      out[k] = v; }
    const tot = Object.values(out).reduce((a, b) => a + Math.max(b, 0), 0) || 1;
    return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, Math.max(v, 0) / tot]));
  }
  return {simulate, weekOf, dates};
}
if (typeof self !== "undefined" && typeof window === "undefined" && typeof module === "undefined") {
  let ENG = null;
  self.onmessage = e => { const m = e.data;
    if (m.type === "init") { ENG = makeEngine(m.D); self.postMessage({type: "ready"}); }
    else if (m.type === "run") { try { self.postMessage({type: "done", id: m.id, r: ENG.simulate(m.cfg, m.n, m.seed, m.market)}); } catch (err) { self.postMessage({type: "error", id: m.id, msg: String(err)}); } } };
}
if (typeof module !== "undefined") module.exports = {makeEngine};
