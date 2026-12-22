"""Stage 1 - data loading. Raw sources -> data/bronze, with no corrections applied.

Sources
  scripts   qualifying times and grid penalties, parsed (never executed) from the
            original race scripts
  README    published predictions and actual podiums
  incoming  optional CSVs for new races, same columns as bronze/qualifying.csv
  fastf1    optional practice laps (--with-practice); needs internet access
"""
import ast
import json
import re

import pandas as pd

# README spelling -> name used everywhere else
README_NAMES = {"China": "China", "Montreal": "Canada", "Nehterlands": "Netherlands",
                "Malasyia": "Malaysia"}


def parse_script(path):
    """Read one race script's inputs from its syntax tree."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    drivers = times = None
    penalties = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if not (isinstance(key, ast.Constant) and isinstance(value, ast.List)):
                    continue
                if key.value == "Driver":
                    drivers = [e.value for e in value.elts]
                elif str(key.value).startswith("QualifyingTime"):
                    times = value.elts
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "grid_penalties":
            penalties = ast.literal_eval(node.value)
    if drivers is None or times is None or len(drivers) != len(times):
        raise ValueError(f"{path.name}: driver and qualifying lists missing or unequal")

    comment = lambda e: re.search(r"#\s*([A-Z]{3})\b", lines[e.lineno - 1])
    date = re.search(r'date_of_race = "([\d-]+)"', text)
    race = {
        "round": int(path.name.split("_")[0]),
        "race": re.search(r'get_session\(2026, *"(.+?)"', text).group(1),
        "date": date.group(1) if date else None,
        "sessions": re.search(r"for session_name in (\[.*?\])", text).group(1),
    }
    rows = [{**{k: race[k] for k in ("round", "race")}, "position_in_list": i,
             "driver_listed": d, "driver_commented": (m.group(1) if (m := comment(t)) else None),
             "quali_s": float(t.value)}
            for i, (d, t) in enumerate(zip(drivers, times))]
    pens = [{"round": race["round"], "driver": d, "places": p} for d, p in penalties.items()]
    return race, rows, pens


def parse_readme(path):
    """Read predicted and actual podiums from the README results table."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        predicted, actual = (re.findall(r"\d\.\s*([A-Z]{3})", c) for c in cells[1:3])
        if len(predicted) == len(actual) == 3:
            race = README_NAMES.get(cells[0], cells[0])
            rows += [{"race": race, "position": i + 1, "predicted": p, "actual": a}
                     for i, (p, a) in enumerate(zip(predicted, actual))]
    return pd.DataFrame(rows)


def load_practice(races, cache_dir, season):
    """Best and median quick lap per driver and session, from FastF1."""
    import fastf1
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    frames = []
    for race in races.itertuples():
        for name in json.loads(race.sessions):
            if name == "Q":          # qualifying already comes from the scripts
                continue
            session = fastf1.get_session(season, race.race, name)
            session.load(telemetry=False, weather=False, messages=False)
            laps = session.laps.pick_quicklaps()
            seconds = laps["LapTime"].dt.total_seconds()
            out = seconds.groupby(laps["Driver"]).agg(best_s="min", median_s="median").reset_index()
            frames.append(out.rename(columns={"Driver": "driver"}).assign(round=race.round, session=name))
    return pd.concat(frames, ignore_index=True)


def run(cfg, with_practice=False):
    cfg.bronze.mkdir(parents=True, exist_ok=True)
    races, quali, pens = [], [], []
    for path in sorted((cfg.raw / "scripts").glob("*_prediction.py")):
        race, rows, p = parse_script(path)
        races.append(race); quali += rows; pens += p
    quali = pd.DataFrame(quali)
    extra = [pd.read_csv(p) for p in sorted(cfg.incoming.glob("*.csv"))]
    for new in extra:
        missing = {"round", "race", "driver_listed", "quali_s"} - set(new.columns)
        if missing:
            raise ValueError(f"incoming file is missing columns: {sorted(missing)}")
        races += [{"round": r, "race": n, "date": None, "sessions": '["FP1", "FP2", "FP3", "Q"]'}
                  for r, n in new[["round", "race"]].drop_duplicates().itertuples(index=False)]
    quali = pd.concat([quali, *extra], ignore_index=True)

    races = pd.DataFrame(races).sort_values("round")
    races.to_csv(cfg.bronze / "races.csv", index=False)
    quali.sort_values("round", kind="stable").to_csv(cfg.bronze / "qualifying.csv", index=False)
    pd.DataFrame(pens, columns=["round", "driver", "places"]).to_csv(cfg.bronze / "penalties.csv", index=False)
    podiums = parse_readme(cfg.raw / "README.md")
    podiums.to_csv(cfg.bronze / "podiums.csv", index=False)
    practice = cfg.bronze / "practice.csv"
    practice.unlink(missing_ok=True)
    if with_practice:
        load_practice(races, cfg.raw / "fastf1_cache", cfg.season).to_csv(practice, index=False)
    return {"races": len(races), "qualifying_rows": len(quali), "penalties": len(pens),
            "podium_rows": len(podiums), "practice_loaded": with_practice}
