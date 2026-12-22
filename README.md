# F1 2026 podium prediction pipeline

A staged rebuild of [f1_2026_predictions](https://github.com/EzzTheAnalyst/f1_2026_predictions):
22 separate race scripts became one pipeline with data checks, tests, a dashboard and a
simulated deployment.

```bash
pip install -r requirements.txt
python -m f1pipeline run        # build data, model and dashboard
python -m f1pipeline deploy     # package, check, stage, promote
python -m f1pipeline serve      # open http://127.0.0.1:8000
python -m f1pipeline rehearse   # deployment drill with deliberate failures
```

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## Stages

| Stage | Module | Reads | Writes |
|---|---|---|---|
| Load | `extract.py` | original scripts, README, `data/incoming/*.csv` | `data/bronze/` |
| Validate | `validate.py` | bronze, `data/raw/corrections.csv` | `data/silver/`, with `repairs.csv` |
| Transform | `transform.py` | silver | `data/gold/features.csv` |
| Train | `train.py` | gold | `build/model.pkl`, `predictions.csv`, `metrics.json` |
| Publish | `publish.py` | gold, predictions | `build/dashboard.html`, `predictions.json` |
| Deploy | `deploy.py`, `serve.py` | build | `deploy/site/` |

Settings are in `f1pipeline/config.py`.

## Problems found in the original scripts

1. **Drivers and times out of step in 8 scripts** (Italy, Azerbaijan, Malaysia, Singapore,
   Mexico, Brazil, Las Vegas, Qatar). 85 times went to the wrong driver. In Singapore, Piastri
   was given Perez's time and so P22. The `#VER` comment beside each time is used instead.
2. **Singapore contained Malaysia's qualifying times.** Replaced with the official ones.
3. **Leclerc's Brazil time was typed as 28.289.** The official time is 1:28.289.
4. **The error figure (MAE) did not measure race predictions.** The target was the average of
   laps that were also inputs. The target is now "finished on the podium".
5. **The rain rule almost always fired.** `chance_of_rain >= 0.70` compares a 0-100 percentage
   with 0.70, so a 1% chance multiplied times by up to 1.3. Las Vegas shows it: 94 s laps
   became 122 s predictions. The rule is dropped, because multiplying everyone by the
   same number cannot change the order.

## Results

Each race from round 6 on is predicted by a model trained only on earlier races (17 races, 51 picks).
Rounds 1-5 are training only: the dashboard shows their grids and podiums, with no model prediction.

| Method | Correct podium picks | Winners |
|---|---|---|
| Logistic regression (deployed) | 33 | 11 |
| Front three on the grid | 30 | 10 |
| Original scripts, as published | 29 | 9 |
| XGBoost | 28 | 9 |

The lead is small. The deployed model was also chosen after comparing both on these same
races, which flatters it slightly.

## Limits

- Practice laps are not in the default run. `run --with-practice` loads them through FastF1
  (`pip install -r requirements-practice.txt`). That path is tested only against a stand-in,
  not the live service.
- Grid slots are qualifying order plus the penalties in the scripts, not the official grid.
- The original repository has no script for round 18 (United States).
- Hadjar set no time in Singapore, so 107% of pole is used.

## Predict a new race

Add a CSV to `data/incoming/` with columns `round,race,driver_listed,quali_s`, then run and
deploy again. Penalties are not read from this file. The dashboard shows the race as not yet run.

## Deployment

`deploy` packages the build under a content hash, refuses it if it does worse than copying the
grid, smoke-tests it in a separate staging process, promotes it, then tests production and rolls
back if that fails. `rehearse` proves this with three bad releases.

For a real host:
- `docker compose up --build` runs the same steps while building the image.
- `.github/workflows/pipeline.yml` tests, builds and publishes the dashboard to GitHub Pages.
  Put this folder at the repository root and set Settings > Pages > Source to GitHub Actions.

Neither has been run yet.
