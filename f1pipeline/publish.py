"""Stage 5 - publishing. Turns model output into predictions.json and dashboard.html."""
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("dashboard.template.html")


def podium(df, col):
    """Drivers holding places 1-3 in a ranking column, in order."""
    d = df[df[col].notna() & (df[col] <= 3)].sort_values(col)
    return d["driver"].tolist()


def payload(cfg):
    ints = {"podium_pos": "Int64", "original_pick": "Int64"}
    gold = pd.read_csv(cfg.gold / "features.csv", dtype=ints)
    pred = pd.read_csv(cfg.build / "predictions.csv", dtype=ints)
    repairs = pd.read_csv(cfg.silver / "repairs.csv")
    silver = pd.read_csv(cfg.silver / "qualifying.csv")

    # The first races only train the model: show them, but without a prediction.
    early = gold[gold["round"] < pred["round"].min()].assign(prob=float("nan"), rank=float("nan"))
    races = []
    for (number, name), g in pd.concat([early, pred]).groupby(["round", "race"]):
        races.append({
            "round": int(number), "race": name, "scored": bool(g["prob"].notna().all()),
            "actual": podium(g, "podium_pos"), "model": podium(g, "rank"),
            "original": podium(g, "original_pick"), "front": podium(g, "grid"),
            "grid": [{"driver": r.driver, "slot": int(r.grid), "prob": None if pd.isna(r.prob) else round(float(r.prob), 4),
                      "rank": None if pd.isna(r.rank) else int(r.rank), "penalty": int(r.penalty), "gap": round(float(r.gap_pct), 3)}
                     for r in g.sort_values("grid").itertuples()]})

    raced = gold[gold["podium"].notna()]
    tally = (raced[raced["podium"] == 1].groupby(["driver", "podium_pos"]).size()
             .unstack(fill_value=0).reindex(columns=[1, 2, 3], fill_value=0))
    slots = raced.groupby("grid")["podium"].agg(["sum", "count"])
    return {
        "season": cfg.season,
        "metrics": json.loads((cfg.build / "metrics.json").read_text()),
        "races": races,
        "tally": [{"driver": d, "p1": int(r[1]), "p2": int(r[2]), "p3": int(r[3])}
                  for d, r in tally.iterrows()],
        "slots": [{"slot": int(s), "podiums": int(r["sum"]), "races": int(r["count"])}
                  for s, r in slots.iterrows()],
        "rounds": [{"round": int(r), "race": n} for r, n in
                   gold[["round", "race"]].drop_duplicates().sort_values("round").itertuples(index=False)],
        "gaps": [{"driver": r.driver, "round": int(r.round), "gap": round(float(r.gap_pct), 2),
                  "podium": None if pd.isna(r.podium_pos) else int(r.podium_pos)} for r in gold.itertuples()],
        "quality": {"rows": len(silver), "realigned": len(repairs),
                    "realigned_races": int(repairs["round"].nunique()),
                    "corrected": int(silver["corrected"].sum())},
    }


def run(cfg):
    data = payload(cfg)
    text = json.dumps(data, separators=(",", ":"))
    (cfg.build / "predictions.json").write_text(text)
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count("__DATA__") != 1:
        raise ValueError("dashboard template must contain __DATA__ exactly once")
    # "<" is escaped so no value can close the <script> tag that holds the data
    (cfg.build / "dashboard.html").write_text(
        page.replace("__DATA__", text.replace("<", "\\u003c")), encoding="utf-8")
    return {"races_published": len(data["races"]), "page_kb": round((cfg.build / "dashboard.html").stat().st_size / 1024)}
