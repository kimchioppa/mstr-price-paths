// Tie-out: reads numbers back off the built page (index.html) and checks them against the data bundle it was built from.
// Also loads every moment and date preset and checks the hero price reproduces each coherent state's price.
// Run from the repo root after scripts/build_page.py: node tests/tieout6.mjs   (needs Playwright with Chromium)
import fs from "fs";
import {createRequire} from "module";
const require = createRequire(import.meta.url);
const {chromium} = require("playwright");
const D = JSON.parse(fs.readFileSync("data/bundle.json", "utf8")), B = D.v6.base;
const num = s => { const m = String(s).replace(/,/g, "").match(/(-?[\d.]+)\s*(k|M)?/); return m ? +m[1] * (m[2] === "k" ? 1e3 : m[2] === "M" ? 1e6 : 1) : NaN; };
const sig2 = v => { const q = Math.pow(10, Math.floor(Math.log10(Math.abs(v))) - 1); return +(Math.round(v / q) * q).toPrecision(2); };   // the page shows model outputs to 2 significant figures
let fails = 0; const ok = (c, msg) => { if (!c) { fails++; console.log("FAIL", msg); } };
const near = (a, b, tol, msg) => ok(Math.abs(a / b - 1) <= tol, `${msg}: page ${a} vs data ${b}`);
const b = await chromium.launch(), p = await b.newPage({viewport: {width: 1440, height: 900}});
const errs = []; p.on("pageerror", e => errs.push(e.message));
await p.goto("file://" + process.cwd() + "/index.html"); await p.waitForTimeout(700);
// headline
const h3 = await p.$eval("#thesis h3", e => [...e.querySelectorAll("b")].map(x => x.textContent));
const bc = B.paths3.rows[1].cells; near(num(h3[0]), bc[2].mstr, 0.05, "forecast headline, MSTR Q4 2028"); near(num(h3[1]), bc[3].mstr, 0.05, "forecast headline, MSTR peak");
const gl = await p.$eval("#brief-h b", e => e.textContent), bst = await p.$$eval("#brief-stats .v", es => es.map(e => e.dataset.v));
ok(num(gl) === sig2(bc[3].mstr), `hero headline, MSTR peak ${gl}`); ok(num(bst[0]) === sig2(bc[3].mstr), `hero tile, base peak ${bst[0]}`); ok(num(bst[1]) === sig2(B.headline.mstr_low), `hero tile, low ahead ${bst[1]}`);
// the three-path grid: every cell's MSTR median
const P3 = B.paths3.rows, g = await p.$$eval("#p3 tr", rs => rs.slice(1).map(r => [...r.children].slice(2).map(c => c.querySelector("b").textContent)));
P3.forEach((r, i) => r.cells.forEach((c, j) => ok(num(g[i][j]) === sig2(c.mstr), `grid ${r.name} ${c.moment}: page ${g[i][j]} vs data ${c.mstr}`)));
// scenarios table (five groups + weighted)
const sc = await p.$$eval("#scen tr:not(.grp)", rs => rs.slice(1).map(r => [...r.children].map(c => c.textContent)));
D.v6.groups.forEach((r, i) => { ok(num(sc[i][3]) === sig2(r.headline.mstr_top), `scenario ${r.name} MSTR peak ${sc[i][3]}`); ok(num(sc[i][2]) === sig2(r.headline.btc_top), `scenario ${r.name} Bitcoin peak ${sc[i][2]}`); });
ok(num(sc[D.v6.groups.length][3]) === sig2(D.v6.mix.headline.mstr_top), "weighted MSTR peak");
// tornado base, vs tiles, proof diagnostics
ok(num(await p.$eval("#tor-base", e => e.textContent)) === sig2(D.v6.sens.base.mstr_top), "tornado base");
const vt = await p.$$eval("#vs-tiles .v", es => es.map(e => e.textContent));
ok(vt[0] === Math.round(B.vs.p_beat_top * 100) + "%", "vs tile beat-at-peak " + vt[0]);
const diag = await p.$eval("#mcdiag", e => e.textContent); ok(diag.includes(D.v6.meta.n_total.toLocaleString("en-US")), "total paths in proof");
// default view: the base case at its peak
const bTop = P3.find(r => r.name === "Base").cells.find(c => c.moment === "Top");
ok(num((await p.$eval("#h-price", e => e.textContent)).replace(/\s/g, "")) === sig2(bTop.state.price), "default view is Base · Peak");
// every path cell, loaded from the picker, reproduces its coherent state's price
let nCells = 0;
for (const r of P3) { await p.click(`#p-case button[data-v="${r.name}"]`); await p.waitForTimeout(200);
  for (const c of r.cells) { await p.click(`#p-steps button[data-m="${c.moment}"]`); await p.waitForTimeout(450); nCells++;
    ok(num((await p.$eval("#h-price", e => e.textContent)).replace(/\s/g, "")) === sig2(c.state.price), `picker ${r.name} · ${c.moment}`); } }
// unrounded check: the identity behind each loaded state reproduces the state's exact price
await p.click(`#p-case button[data-v="Base"]`); await p.click(`#p-steps button[data-m="Top"]`); await p.waitForTimeout(250);
near(num(await p.$eval("#formula b", e => e.textContent)), P3[1].cells[3].state.price, 0.001, "build-up formula, base peak");
ok(!errs.length, "page errors: " + errs.join("; "));
await b.close();
console.log(fails ? `${fails} tie-out checks failed` : `PASS: headline, 15 grid cells, ${D.v6.groups.length + 1} scenario rows, tornado, tiles, diagnostics and ${nCells} picker states tie out`);
process.exit(fails ? 1 : 0);
