// Runs the page's in-browser engine (page/engine6.js) on the base case and five scenario/swing settings, 50k paths each,
// and writes tests/js6.json for tests/parity6.py.   Run from the repo root after scripts/build_page.py: node tests/parity6.mjs
import fs from "fs";
import {createRequire} from "module";
const require = createRequire(import.meta.url);
const {makeEngine} = require("../page/engine6.js");
const D = JSON.parse(fs.readFileSync("data/bundle.json", "utf8"));
const ENG = makeEngine(D), base = D.eng.cfg, SH = D.eng.shocks;
const cfg = o => ({...base, ...o, policy: {...(base.policy || {}), ...(o.policy || {})}});
const B27 = SH.bear27, RISKON = {...B27, btc: 1 - 1 / (1 - B27.btc), prem: -B27.prem};
const CF = {
  "Base": cfg({}),
  "Easy money, risk-on": cfg({shocks: [RISKON], decay_mix: [0, 0.3, 0.7]}),
  "Tight money, equity bear": cfg({shocks: [B27], decay_mix: [0.8, 0.2, 0]}),
  "Premium impaired": cfg({shift: -0.258, idx_p: 1.0}),
  "Early recovery": cfg({shocks: [SH.recov]}),
  "Capitulation first": cfg({shocks: [SH.capit]}),
  "Cycle pattern only": cfg({w: [1, 0, 0]}),
};
const out = {};
for (const [k, c] of Object.entries(CF)) {
  const r = ENG.simulate(c, 50000, 17);
  out[k] = {...r.headline, btc_q: r.btc.top, mstr_q: r.mstr.top, p_first: r.mstr.p_first, p_beat_top: r.vs.p_beat_top, ms: r.ms,
            p3: r.paths3.rows.map(q => q.cells.map(c => c.mstr))};
  console.log(k.padEnd(20), "BTC top", Math.round(r.headline.btc_top), "MSTR top", Math.round(r.headline.mstr_top), "end-28", Math.round(r.headline.mstr_2028), "P(half)", r.headline.p_half.toFixed(3), r.ms + " ms");
}
fs.writeFileSync("tests/js6.json", JSON.stringify(out, null, 1));
