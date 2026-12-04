# MSTR Price Paths

An independent, back-tested model of Strategy (MSTR): what your shares are worth at any Bitcoin price and premium, the forecast to mid-2030 from 1,000,000 simulated paths, the tested base plus six what-ifs in matched pairs, and whether MSTR beats owning Bitcoin.

Not affiliated with Strategy Inc. Not investment advice.

## What's here

| Path | What it is |
|---|---|
| `index.html` | The page. Self-contained; open it directly or host it. |
| `dist/artifact.html` | The same page without the `<html>`/`<head>` wrapper, for hosts that add their own. |
| `page/template.html` | Page source. `scripts/build_page.py` injects the model data into it to produce `index.html`. |
| `analysis/build_dataset.py` | Builds the weekly dataset (Aug 2020 → today) and reconciles mNAV against published figures. |
| `analysis/backtest.py` | Attribution, beta, lead/lag, 17-factor premium tests, cycle statistics. |
| `analysis/engine.py` | Valuation identity, premium model, the three Bitcoin models, balance-sheet rules. |
| `analysis/accuracy.py` | Premium-basis contest (enterprise vs equity basis vs a random walk). |
| `analysis/btc_models.py`, `analysis/policy.py` | The three Bitcoin models and Strategy's weekly balance-sheet rules (dividends, stock and STRC issuance, buybacks, cash floor, convertible puts). |
| `analysis/backtest6.py` | Out-of-sample back-tests: each Bitcoin model on 54 bear-phase starts, the pre-registered choice of weights and narrowing, and the full system on MSTR (including the "honest" version with weights from the earlier cycle only). |
| `analysis/sim6.py` | The simulator: stratified model counts, narrowing toward the weekly median, premium, policy, per-path features, coherent scenario states, summaries. |
| `analysis/run6.py` | The production run: 1,000,000-path headline; the three paths (bear = weakest fifth by MSTR's whole path, base = all paths, bull = strongest fifth) at five moments, each with a coherent state the page can load; the tested base (40%) plus six what-ifs in matched up/down pairs (10% each: macro and liquidity, the premium, Bitcoin's low) and their weighted mix; 21 one-at-a-time swings (200k paths each); four seed checks. Writes `results/v6.json` (about 6 minutes on 2 cores). |
| `analysis/earlycheck.py` | Pre-registered check of slower trend recovery in the first months (aimed at the short-horizon optimism). It scored worse, so it is off; the deeper-low risk is the "Capitulation first" what-if instead, paired with "Early recovery" at the same weight. |
| `analysis/tailcheck.py` | Pre-registered check of a near-term downside calibration (`tail.py`: resample paths so the next 26 weeks match a quantile model of price vs 200-week average and time since the peak). It scored better overall but made the 6-month bias worse, so by the rule it is off. |
| `analysis/tail.py` | That state model, plus the intraday-low bridge every simulated week uses. |
| Quantum swing | `sim6.QDRAG` / `QFIX`: the post-quantum upgrade drags out (Bitcoin's trend ~10% lower through 2028, premium −5%) or is adopted (the exact mirror). Shown in the swing chart only, not in the base. |
| `analysis/needle.py` | What predicts Bitcoin's downside: each factor vs the worst price over the next 26 weeks, cycle by cycle. Writes `results/needle.json`. |
| `analysis/trendcheck.py` | Pre-registered check of extra uncertainty in the long-run trend (5% and 10% a year). It did not improve the back-test, so it is off. |
| `analysis/factors.py` | Factor scorecard (21 factors vs Bitcoin and MSTR), premium formula contest, Bitcoin top and low cross-checks. |
| `page/engine6.js` | The in-browser simulator (same model), used when you change assumptions or prices move more than 2%. |
| `tests/parity6.mjs`, `tests/parity6.py` | The browser engine against the Python run on six settings (within 1.3% on medians). |
| `tests/test_policy.py` | Unit tests for the balance-sheet rules. |
| `tests/tieout6.mjs` | Reads the built page back and checks the headline, all 15 path cells, the scenario rows and every picker state against the data bundle. |
| `page/og.jpg` | Share-card image for X and other sites (the workflow makes its URL absolute). |
| `data/raw/` | Source data. `data/fundamentals.json` is the hand-maintained Strategy snapshot. |
| `scripts/update_data.py` | Pulls latest prices (and, with `--rebuild`, full history) from Yahoo Finance, FRED and Coin Metrics. |
| `.github/workflows/update-data.yml` | Pulls prices every 15 minutes in market hours (every 3 hours otherwise), deploys the site, and rebuilds the model weekly. |

## Publish on GitHub Pages

1. Unzip the folder. Install GitHub Desktop and sign in to your GitHub account.
2. In GitHub Desktop: **File → Add local repository →** pick this folder → **create a repository** here → **Commit to main** → **Publish repository**, with "Keep this code private" unticked. (GitHub Desktop includes the hidden `.github` folder; the website's drag-and-drop upload can miss it.)
3. On github.com, in the repository: **Settings → Pages → Build and deployment → Source: GitHub Actions.**
4. **Settings → Actions → General → Workflow permissions → Read and write permissions → Save**, so the weekly rebuild can commit its results.
5. **Actions →** enable workflows if asked **→ Update data and deploy → Run workflow.** Leave "Rebuild" unticked for the first run; it goes live in about two minutes. The full rebuild then runs by itself every Tuesday.
6. The site is at `https://<your-username>.github.io/<repo-name>/`. Any edit you commit to `main` redeploys it.

## Live data on the page

- **Bitcoin**: fetched in the browser every 60 seconds while the tab is visible, from whichever answers first of Coinbase, Coinbase Exchange, CoinGecko, Kraken and Binance. No key needed.
- **MSTR and fundamentals**: `data/latest.json`, written by the workflow from Yahoo Finance. It includes a matched pair (Bitcoin's price at the time of the MSTR quote), so the premium is computed from prices observed together, even when the stock market is closed.
- **Live MSTR (optional)**: paste a free Finnhub key in Settings. It is stored only in that browser and used only while the quote is fresh (market hours).
- **Refresh** pulls all of the above at once, reprices the model and reruns the simulation. Auto-refresh (off by default; turn it on in Settings) reruns the simulation only when Bitcoin has moved more than 2%.
- In sandboxed previews that block network requests, the page says so and keeps its built-in snapshot.

## Keeping inputs current

- `data/fundamentals.json`: Strategy's holdings, shares, preferred and cash. Update after each Monday 8-K.
- `data/raw/etf_flows_monthly.csv`: spot Bitcoin ETF net flows by month, from a public tracker.
- `ctx` in `scripts/build_page.py`: dated market context shown in Signals (ETF flows, dominance, STRC buybacks).

## Keeping fundamentals current

Strategy reports holdings most Mondays in an 8-K. After each one, update `data/fundamentals.json` (BTC held, shares, preferred, USD reserve and cash, STRC price). The weekly rebuild folds it into the history.

## Run locally

```
pip install -r requirements.txt
python scripts/update_data.py --rebuild     # first run: downloads Coin Metrics, Yahoo and FRED history into data/raw
python analysis/build_dataset.py
python analysis/backtest.py
cd analysis && python factors.py && python accuracy.py && python backtest6.py && python run6.py && cd ..
python scripts/build_page.py
node tests/parity6.mjs && python tests/parity6.py && python tests/test_policy.py
python scripts/build_page.py              # again, to fold the parity figures into the page
node tests/tieout6.mjs                    # needs Playwright
```

## Method in one paragraph

MSTR price = (mNAV × BTC held × BTC price − debt − preferred + cash) ÷ shares, with convertibles counted as shares when in the money. The premium is modeled on the equity basis, ln(market cap ÷ Bitcoin NAV) = a + b·BTC drawdown + c·post-2025 regime + a fast and a slow residual, with any new debt or preferred charged at face value. Bitcoin paths come from three models in fixed shares (halving-cycle analogs 29%, random walk 17%, a flattening power-law trend pull 54%), weighted by how well each forecast the 2018–19 and 2022–23 cycles and shrunk halfway to equal weights; after the first year each path is pulled 20% of the way toward the middle path. Both choices came from a rule set before the test ran: the best score whose 90% ranges held at least 90% of the time in both cycles. Balance-sheet rules follow Strategy's stated framework. On 2022–23 starts the full system's median miss on MSTR was −18% (−22% with weights from the earlier cycle only), against −44% for a naive random walk. Headline figures are medians of 1,000,000 paths; Monte Carlo error is under ±0.1%. The page shows three paths through five moments (the low, end-2027, end-2028, the top, mid-2030): base is the middle of all paths, bear and bull the typical journeys of the weakest and strongest fifth, ranked by each path's average log price. Lows are intraday: each simulated week's low is drawn from a Brownian bridge between its closes with that week's volatility, which reproduces the median gap between past cycle wicks and the lowest weekly close. MSTR's peak stays a 4-week average. Scenario weights are a judgment and are labeled as such.
