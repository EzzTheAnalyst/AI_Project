"""CLI.

  python -m f1pipe run                       # every race, offline snapshots
  python -m f1pipe run --race abu_dhabi      # one race
  python -m f1pipe run --mode live --race abu_dhabi   # FastF1 + WeatherAPI
  python -m f1pipe list
"""
import argparse
import logging
import sys

from .config import list_races, load_settings
from .pipeline import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="f1pipe")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline")
    r.add_argument("--race", action="append", help="race key or slug (repeatable); default = all")
    r.add_argument("--mode", choices=["offline", "live"])
    r.add_argument("--featured", default="abu_dhabi", help="race the dashboard opens on")
    sub.add_parser("list", help="list race configs")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    if args.cmd == "list":
        print("\n".join(list_races(load_settings())))
        return 0
    settings = load_settings()
    races = None
    if args.race:
        from .config import load_race
        races = [load_race(k, settings).key for k in args.race]
    run(races, args.mode, args.featured)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
