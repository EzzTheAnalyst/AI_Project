"""Stage 2 - data quality. Bronze -> repaired rows in data/silver plus a repair log.

The main defect: in several scripts the driver list and the time list are out of
step. Every time carries a "#VER"-style comment naming its driver, so where the
two disagree the comment, which sits on the same line as the number, wins.

Values that are wrong at source are fixed from data/raw/corrections.csv, where each
row gives a reason and the official page it came from.
"""
import pandas as pd


class DataQualityError(ValueError):
    pass


def realign(quali):
    """Resolve each lap time to a driver. Returns (clean rows, repaired rows)."""
    q = quali.copy()
    if "driver_commented" not in q:
        q["driver_commented"] = None
    q["driver"] = q["driver_commented"].fillna(q["driver_listed"])
    q["repaired"] = q["driver"] != q["driver_listed"]
    return q, q[q["repaired"]]


def apply_corrections(quali, corrections):
    """Overwrite wrong times. A correction that matches no row is an error."""
    q = quali.set_index(["round", "driver"])
    fixes = corrections.set_index(["round", "driver"])["quali_s"]
    unknown = [k for k in fixes.index if k not in q.index]
    if unknown:
        raise DataQualityError(f"correction for an unknown entry: {unknown}")
    q["corrected"] = q.index.isin(fixes.index)
    q.loc[fixes.index, "quali_s"] = fixes
    return q.reset_index()


def copied_races(quali):
    """Pairs of rounds sharing most of their lap times: a paste that was never updated."""
    times = {r: set(g["quali_s"]) for r, g in quali.groupby("round")}
    rounds = sorted(times)
    return [(a, b) for i, a in enumerate(rounds) for b in rounds[i + 1:]
            if len(times[a] & times[b]) > len(times[a]) / 2]


def check(quali, races, penalties, podiums):
    """Hard rules. Any failure stops the run before a model sees the data."""
    problems = []
    dup = quali[quali.duplicated(["round", "driver"], keep=False)]
    if len(dup):
        problems.append(f"driver listed twice: {dup[['round', 'driver']].values.tolist()}")
    if quali["quali_s"].isna().any() or not quali["quali_s"].between(50, 150).all():
        problems.append("qualifying time missing or outside 50-150 s")
    if copies := copied_races(quali):
        problems.append(f"rounds with the same qualifying times: {copies}")
    counts = quali.groupby("round").size()
    if not counts.between(18, 24).all():
        problems.append(f"unexpected field size: {counts[~counts.between(18, 24)].to_dict()}")
    entered = set(zip(quali["round"], quali["driver"]))
    lost = [k for k in zip(penalties["round"], penalties["driver"]) if k not in entered]
    if lost:
        problems.append(f"penalty for a driver who did not enter: {lost}")
    by_name = dict(zip(races["race"], races["round"]))
    for p in podiums.itertuples():
        if p.race not in by_name:
            problems.append(f"podium for unknown race {p.race}")
        elif (by_name[p.race], p.actual) not in entered:
            problems.append(f"{p.race}: podium driver {p.actual} has no qualifying time")
    if not (podiums.groupby("race")["actual"].nunique() == 3).all():
        problems.append("a race does not have three distinct podium drivers")
    if problems:
        raise DataQualityError("; ".join(problems))


def run(cfg):
    read = lambda n: pd.read_csv(cfg.bronze / f"{n}.csv")
    races, podiums, penalties = read("races"), read("podiums"), read("penalties")
    quali, repaired = realign(read("qualifying"))
    quali = apply_corrections(quali, pd.read_csv(cfg.raw / "corrections.csv"))
    check(quali, races, penalties, podiums)
    cfg.silver.mkdir(parents=True, exist_ok=True)
    quali.to_csv(cfg.silver / "qualifying.csv", index=False)
    repaired[["round", "race", "driver_listed", "driver", "quali_s"]].to_csv(
        cfg.silver / "repairs.csv", index=False)
    return {"rows_checked": len(quali), "rows_repaired": len(repaired),
            "races_repaired": int(repaired["round"].nunique()),
            "times_corrected": int(quali["corrected"].sum())}
