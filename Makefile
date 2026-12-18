PY ?= python
export PYTHONPATH := src

.PHONY: install migrate snapshots run run-live test deploy deploy-bad rollback down clean

install:      ## install dependencies
	$(PY) -m pip install -r requirements.txt pytest
migrate:      ## one-off: legacy scripts -> configs/races/*.yaml + README table -> CSV
	$(PY) scripts/migrate_legacy_scripts.py ../f1_2026_predictions configs/races ../f1_2026_predictions/README.md data/reference/season_podiums.csv
snapshots:    ## build offline snapshots (synthetic practice laps)
	$(PY) scripts/build_snapshots.py
run:          ## run every race offline -> runs/<id>/dashboard.html
	$(PY) -m f1pipe run
run-live:     ## real FastF1 + WeatherAPI data (needs network + WEATHERAPI_KEY)
	$(PY) -m f1pipe run --mode live --race abu_dhabi
test:
	$(PY) -m pytest -q tests
deploy:       ## simulated CI/CD: test, build, package, gate, staging, blue/green prod
	$(PY) deploy/simulate_deploy.py
deploy-bad:   ## a broken release that staging must reject
	$(PY) deploy/simulate_deploy.py --bad-release
rollback:
	$(PY) deploy/simulate_deploy.py --rollback
down:
	$(PY) deploy/simulate_deploy.py --down
clean:
	rm -rf runs .deploy .cache
