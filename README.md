# F1 2026 race-prediction pipeline

A refactor of [EzzTheAnalyst/f1_2026_predictions](https://github.com/EzzTheAnalyst/f1_2026_predictions).
The original is 22 near-identical scripts, one per Grand Prix, each with hardcoded qualifying
times and an XGBoost model. This version is a staged, config-driven pipeline. It also has a
generated dashboard and a simulated CI/CD deployment.

```
 configs/races/*.yaml ─┐
                       ▼
 ┌─────────┐  ┌──────────┐  ┌───────────┐  ┌───────┐  ┌─────────┐  ┌────────┐
 │ EXTRACT │→ │ VALIDATE │→ │ TRANSFORM │→ │ TRAIN │→ │ PREDICT │→ │ REPORT │→ dashboard.html
 └─────────┘  └──────────┘  └───────────┘  └───────┘  └─────────┘  └────────┘
  FastF1 /      schema,       quick laps,    XGBoost,    rank,        report.json
  snapshot,     107% rule,    session bests, 5-fold CV,  wet factor,  per race
  weather       penalties     long-run pace  baseline    hard gates
                       │
                       ▼
 PACKAGE → GATE → IMAGE → STAGING (smoke tests) → PROD blue/green → VERIFY   (deploy/)
```

## Quick start

```bash
make install
make run          # all races, offline → runs/<run_id>/dashboard.html
make test
make deploy       # full simulated CI/CD, serves http://127.0.0.1:8080
make deploy-bad   # a broken build; staging rejects it and prod is untouched
make rollback     # flip prod back to the previous blue/green slot
make down         # stop the simulated services
```

Live data (needs network access and a [WeatherAPI](https://www.weatherapi.com/) key):

```bash
export WEATHERAPI_KEY=...
PYTHONPATH=src python -m f1pipe run --mode live --race abu_dhabi
```

## Layout

| Path | What it is |
|---|---|
| `scripts/migrate_legacy_scripts.py` | One-off migration. Lifts event, sessions, qualifying times, penalties, weather location and hyper-parameters from each legacy script into `configs/races/*.yaml`, and the README's results table into `data/reference/season_podiums.csv` |
| `scripts/build_snapshots.py` | Builds the offline snapshots (see *Data provenance*) |
| `src/f1pipe/stages/` | One module per stage, each writing its own artifacts |
| `src/f1pipe/pipeline.py` | Orchestrator: stage timing, per-race error isolation, `manifest.json` lineage |
| `templates/dashboard.html.j2` | Self-contained dashboard (no external JS), light and dark mode |
| `deploy/` | Packaging, serving app, smoke tests, router, deploy simulator, real `deploy.sh` |
| `Dockerfile`, `.github/workflows/ci-cd.yml` | How this would ship in real life |
| `docs/deployment_simulation_log.txt` | Captured output of a full deploy, a rejected build and a rollback |

Every run writes `runs/<run_id>/<race>/01_raw … 05_report/` plus `dashboard.html` and `manifest.json`.

## Dashboard (5 visuals + table)

1. **Starting grid → predicted finish.** A slope chart showing places gained and lost (penalties included).
2. **Weekend pace by session.** A heatmap of each driver's gap to the session-fastest lap, for every session.
3. **Qualifying gap to pole.** Bars. Laps outside the 107% rule are cut at the axis edge and labelled.
4. **One-lap speed vs predicted race pace.** A scatter with a trend line. Points below the line are drivers expected to race better than they qualified.
5. **Season scorecard.** How the original scripts' podium calls did against real results in all 22 races. This is real data from the source README.

There is also a KPI row (podium, cross-validated error vs baseline, weather, gates), a race selector, tooltips, and a full classification table.

## Fixes vs the legacy scripts

* **Weather bug.** The scripts compared a percentage with `0.70` and applied the 1.3 "heavy rain" factor
  to *dry* forecasts. The wet factor is now banded (≤25% → 1.00 … >70% → 1.30) and applied to
  every driver's predicted lap. Before, it was applied to the qualifying feature only.
* **Target leakage.** The target (`fp_mean_best_lap`) included the qualifying lap that was also a feature.
  The target is now long-run race pace (median quick lap in practice and sprint sessions).
* **Evaluation.** The scripts measured error on a test split of 3 drivers. The pipeline uses 5-fold CV over
  drivers and compares against a naive "quali + typical gap" baseline (reported as advisory).
* **Data bugs caught by validation:**
  * Brazil: LAW qualifying `28.289 s`, probably a typo. The race is rejected and listed as skipped.
  * Malaysia: a grid penalty for HAD, who isn't in that qualifying list. A warning; the penalty is ignored.
  * Four races have qualifying laps outside the 107% rule (Melbourne, Madrid, Las Vegas, Abu Dhabi). These are flagged.
* The API key is read from `WEATHERAPI_KEY`, not hardcoded.

## Data provenance

The FastF1 timing servers and WeatherAPI weren't reachable from the build environment. So the
**offline snapshots use synthetic practice laps**, simulated around each race's **real**
qualifying times, with assumed race-day weather. Every snapshot has a `provenance.json`, and
the dashboard shows a banner for offline runs. Run `--mode live` for real practice data.
The season scorecard is real, taken from the source repo's results table.
