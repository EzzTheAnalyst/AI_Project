"""One-off migration: turn the 23 hardcoded legacy scripts into per-race YAML configs.

The legacy repo had one copy-pasted script per Grand Prix whose only real
differences were: event name, sessions, qualifying times, weather location,
grid penalties and a few model hyper-parameters. This script lifts those values
out so the pipeline can run any race from config.

Usage: python scripts/migrate_legacy_scripts.py <legacy_repo_dir> configs/races
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import yaml


def _first(pattern: str, text: str, cast=str, default=None):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else default


def parse_script(path: Path) -> dict:
    src = path.read_text(encoding="utf-8")
    round_no = int(path.name.split("_", 1)[0])

    event = _first(r'get_session\(2026,\s*"([^"]+)"', src)
    sessions = ast.literal_eval(_first(r"for session_name in (\[[^\]]+\])", src))

    drivers = ast.literal_eval(re.search(r'"Driver"\s*:\s*(\[[^\]]+\])', src, re.S).group(1))
    times_block = re.search(r'"QualifyingTime \(s\)":\s*\[(.*?)\]', src, re.S).group(1)
    times = [float(x) for x in re.findall(r"(\d+\.\d+)", times_block)]
    if len(times) != len(drivers):
        raise ValueError(f"{path.name}: {len(drivers)} drivers vs {len(times)} times")

    penalties = {}
    pen_block = re.search(r"grid_penalties\s*=\s*\{(.*?)\}", src, re.S)
    if pen_block:
        for drv, places in re.findall(r'"([A-Z]{3})"\s*:\s*(\d+)', pen_block.group(1)):
            penalties[drv] = int(places)

    return {
        "round": round_no,
        "slug": path.stem.split("_", 1)[1].replace("_prediction", ""),
        "event_name": event,
        "season": 2026,
        "sessions": sessions,
        "qualifying": {d: t for d, t in zip(drivers, times)},
        "grid_penalties": penalties,
        "weather": {
            "city": _first(r'City\s*=\s*"([^"]+)"', src),
            "race_date": _first(r'date_of_race\s*=\s*"([^"]+)"', src),
            "race_time": _first(r'race_time\s*=\s*"([^"]+)"', src),
        },
        "model": {
            "n_estimators": _first(r"n_estimators=(\d+)", src, int, 100),
            "learning_rate": _first(r"learning_rate=([\d.]+)", src, float, 0.05),
            "max_depth": _first(r"max_depth=(\d+)", src, int, 3),
        },
        "legacy_script": path.name,
    }


def main(legacy_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scripts = sorted(Path(legacy_dir).glob("*_prediction.py"), key=lambda p: int(p.name.split("_")[0]))
    for script in scripts:
        cfg = parse_script(script)
        target = out / f"{cfg['round']:02d}_{cfg['slug']}.yaml"
        target.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"  {script.name:32s} -> {target.name}  ({len(cfg['qualifying'])} drivers, "
              f"sessions={cfg['sessions']}, penalties={len(cfg['grid_penalties'])})")


if __name__ == "__main__":
    main(*sys.argv[1:3])


def migrate_podium_table(readme_path: str, out_csv: str) -> None:
    """Lift the README's 'Do the predictions actually work?' table into a CSV."""
    import csv
    rows = []
    for line in Path(readme_path).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4 or not re.match(r"1\.[A-Z]{3}", cells[1]):
            continue
        pred = re.findall(r"\d\.([A-Z]{3})", cells[1])
        act = re.findall(r"\d\.([A-Z]{3})", cells[2])
        rows.append({
            "race": cells[0].replace("Nehterlands", "Netherlands").replace("Malasyia", "Malaysia"),
            "pred_p1": pred[0], "pred_p2": pred[1], "pred_p3": pred[2],
            "act_p1": act[0], "act_p2": act[1], "act_p3": act[2],
            "podium_hits": len(set(pred) & set(act)),
            "exact_positions": sum(p == a for p, a in zip(pred, act)),
            "winner_correct": int(pred[0] == act[0]),
        })
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  README podium table -> {out_csv} ({len(rows)} races)")


if __name__ == "__main__" and len(sys.argv) > 3:
    migrate_podium_table(sys.argv[3], sys.argv[4])
