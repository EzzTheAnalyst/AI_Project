"""Command line: python -m f1pipeline run | serve | deploy | rehearse"""
import argparse
import json
import sys
import time

from . import deploy, extract, publish, serve, train, transform, validate
from .config import Config

STAGES = [("extract", extract.run), ("validate", validate.run), ("transform", transform.run),
          ("train", train.run), ("publish", publish.run)]


def run(cfg, with_practice):
    report = []
    for name, stage in STAGES:
        start = time.perf_counter()
        try:
            info = stage(cfg, with_practice) if name == "extract" else stage(cfg)
        except Exception as error:
            print(f"{name:<10} FAILED  {type(error).__name__}: {error}")
            sys.exit(1)
        report.append({"stage": name, "seconds": round(time.perf_counter() - start, 2), **info})
        print(f"{name:<10} {report[-1]['seconds']:>5.2f}s  " + "  ".join(f"{k}={v}" for k, v in info.items()))
    (cfg.build / "run_report.json").write_text(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(prog="f1pipeline")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run all stages")
    r.add_argument("--with-practice", action="store_true", help="also load practice laps from FastF1 (online)")
    s = sub.add_parser("serve", help="serve a release")
    s.add_argument("--release", default=None)
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    sub.add_parser("deploy", help="simulated deployment of the current build")
    sub.add_parser("rehearse", help="deployment drill, including failures and rollback")
    a = p.parse_args()
    cfg = Config()
    if a.command == "run":
        run(cfg, a.with_practice)
    elif a.command == "serve":
        serve.serve(a.release or cfg.root / "deploy" / "site", a.port, a.host)
    elif a.command == "deploy":
        try:
            deploy.deploy(cfg)
        except deploy.DeployError as e:
            sys.exit(f"  stopped     {e}")
    else:
        deploy.rehearse(cfg)


if __name__ == "__main__":
    main()
