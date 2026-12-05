# Football ML Prediction System — v2 (SStats.net edition)

**Read this first:** no model can guarantee profit. Bookmakers add a margin of roughly 4–8%
to every price, so even a *perfect* probability model loses money if you simply bet on what it
thinks will happen. **Only bet money you can afford to lose completely — never savings, rent or debt money.**

## Bugs found in the previous version (all fixed)

| Bug | Effect |
|---|---|
| `normalize_team_name` had a typo (`schanged = True`) and crashed on every call | **Every prediction failed**; `main.py` swallowed the error and skipped every league — the `predictions/` folder was empty |
| Downloader called SStats without a `from` date, so the API returned the **oldest** matches (often 2010–2014), and pagination stopped early on the misleading `count` field | Models trained on ancient team strengths and then failed the staleness gate → empty predictions. **Fixed:** always request a recent `from`/`to` window, paginate until the last page, then keep the newest N matches |
| Fuzzy team matching accepted anything ≥ 0.55 similarity | Wrong team could be silently matched → wrong prediction |
| Training/prediction feature mismatch, 250 trees on a few hundred rows, sigmoid calibration on tiny samples | Overfit, unreliable probabilities |
| "Fallback pools" mixed other divisions' data into a league's model | Ratings from different divisions aren't comparable → noise |
| Output was "predicted winner + confidence" with no prices | Backing favourites at bad odds loses to the margin |

## What v2 does

- **Dixon-Coles goal model** per league (time-weighted, ridge-regularised). One scoreline distribution
  gives all markets consistently: 1X2, Over/Under, BTTS, team totals.
- **Walk-forward validation** per league and per market. If the model can't beat a naive league
  base-rate predictor on matches it never saw, that league/market is not approved for bets.
- **Staleness gate:** refuses to train/predict if the newest match in the data is older than
  `max_stale_days` (default 150).
- **Value-bet filter** (needs real bookmaker odds): margin removed, model blended with market
  (weight 0.3), ≥ 6% edge, odds 1.40–4.00, capped 20%-Kelly stakes (max 1.5% per bet, 5% per day),
  one bet per match. Unknown/unmatched teams are never bet on.

Most days the correct output is **"no value bets"**. That is the system working, not failing.

## How to run

```bash
pip install -r requirements.txt
export SSTATS_API_KEY="your_key"      # Windows PowerShell: $env:SSTATS_API_KEY="your_key"
python main.py                        # today's leagues, fresh download (scan takes a few minutes)
python main.py --no-download          # reuse data/raw CSVs (only if they are fresh!)
python main.py --date 2026-12-01
python main.py --all-enabled
```

**First run:** the old `data/raw` CSVs and `models/*.pkl` were removed on purpose — they were
stale/incompatible. The first run downloads fresh data for every league that has matches that day.

Outputs in `data/predictions/`: `latest_predictions.csv` (probabilities, xG, **Fair_\*** odds,
`ModelQuality`, `ApprovedMarkets`) and `latest_value_bets.csv` (bets that passed every gate).

## Bookmaker odds

The SStats odds schema isn't known to this code, so odds extraction is best-effort. The reliable
route: copy `data/odds_template.csv` → `data/odds.csv` and fill in decimal odds
(`Market` ∈ H, D, A, Over15, Over25, Under25, Under35, HomeOver15, AwayOver15, BTTS_Yes, BTTS_No).
Give **both sides** of a market so the margin can be removed.

No odds? Use the `Fair_*` columns by hand: only consider a bet if the bookmaker's odds are at least
~10% **above** fair odds and the market is in `ApprovedMarkets`.

## Settings

`config/leagues.yaml`: `settings:` (history, staleness) and `betting:` (bankroll, edge, Kelly, caps).
Set `bankroll` to a small amount you can afford to lose entirely.

## Tests (no API needed)

```bash
python tests/test_regressions.py     # the bugs above can't come back
python tests/synthetic_check.py      # model quality + full pipeline on simulated data
```

## Honest limitations

- Verified offline: simulated leagues, plus your real CSVs for validation. I could not reach the live API.
- Validation numbers per league are slightly optimistic (settings were chosen on the same hold-out data).
- Beating a naive base-rate predictor does **not** mean beating bookmaker prices. Track real results
  (or paper-trade) over hundreds of bets before trusting any edge.
- Obscure leagues have thin data, low liquidity, low betting limits and higher match-fixing risk.
- Friendlies, cups and youth competitions usually fail the gate; that is intended.
- The API key is still in `src/utils.py` as a fallback; prefer the environment variable and remove it before sharing.
