"""Command line interface: python -m momofraud.cli <command>"""
from __future__ import annotations

import argparse
import json

from .config import load_config, resolve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="momofraud", description="Mobile money fraud detection toolkit")
    ap.add_argument("command", choices=["prepare", "analyze", "train", "simulate", "dashboard", "all", "serve"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="override data.paysim_path")
    ap.add_argument("--quick", action="store_true", help="fewer trees / rows for a fast smoke test")
    ap.add_argument("--host", default="0.0.0.0"); ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.data:
        cfg["data"]["paysim_path"] = a.data

    def do(cmd):
        if cmd == "prepare":
            from .data import load_paysim, hourly_aggregates
            df = load_paysim(cfg, use_cache=False); hourly_aggregates(cfg)
            print(f"prepared {len(df):,} transactions ({int(df.isFraud.sum()):,} fraud)")
        elif cmd == "analyze":
            from .analysis import make_figures
            res = make_figures(cfg, resolve(cfg["paths"]["report_dir"]) / "figures")
            (resolve(cfg["paths"]["report_dir"]) / "timeseries_stats.json").write_text(json.dumps(res["stats"], indent=2))
            print(json.dumps(res["stats"], indent=2))
        elif cmd == "train":
            from .pipeline import run_training
            out = run_training(cfg, quick=a.quick)
            print(json.dumps({k: v["pr_auc"] for k, v in out["models"].items()}, indent=2))
        elif cmd == "simulate":
            from .stream import run_simulation
            print(json.dumps(run_simulation(cfg, max_rows=20000 if a.quick else None), indent=2))
        elif cmd == "dashboard":
            from .dashboard import build_dashboard
            print("dashboard written to", build_dashboard(cfg))
        elif cmd == "serve":
            import uvicorn
            uvicorn.run("momofraud.api:app", host=a.host, port=a.port)

    for c in (["prepare", "analyze", "train", "simulate", "dashboard"] if a.command == "all" else [a.command]):
        print(f"\n=== {c} ===")
        do(c)


if __name__ == "__main__":
    main()
