#!/usr/bin/env python3
"""Run pool x window LESR experiments with a shared results root."""
import argparse
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POOLS = ["tech_refined", "healthcare", "energy"]
DEFAULT_WINDOWS = [f"W{i}" for i in range(1, 8)]


def default_results_root() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_DIR / f"results_pools_{stamp}_{uuid.uuid4().hex[:6]}"


def main():
    parser = argparse.ArgumentParser(description="Run pool x window LESR experiments")
    parser.add_argument("--pools", nargs="+", default=DEFAULT_POOLS)
    parser.add_argument("--windows", nargs="+", default=DEFAULT_WINDOWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_root", type=str, default=None)
    args = parser.parse_args()

    results_root = Path(args.results_root) if args.results_root else default_results_root()
    if not results_root.is_absolute():
        results_root = PROJECT_DIR / results_root
    results_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if getattr(__import__("torch").backends, "mps", None):
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    failed = False
    for pool in args.pools:
        for window in args.windows:
            name = f"{pool}_{window}"
            config = PROJECT_DIR / "configs" / "pools" / f"config_{pool}_{window}.yaml"
            log_path = results_root / f"{name}.log"
            cmd = [
                sys.executable,
                "-u",
                str(PROJECT_DIR / "main.py"),
                "--config", str(config),
                "--experiment_name", name,
                "--results_root", str(results_root),
                "--seed", str(args.seed),
            ]
            print(f"Running {name} -> {log_path}")
            with open(log_path, "w") as log_file:
                rc = subprocess.call(cmd, cwd=PROJECT_DIR, env=env,
                                     stdout=log_file, stderr=subprocess.STDOUT)
            if rc != 0:
                print(f"  FAIL {name}: rc={rc}")
                failed = True
            else:
                print(f"  OK {name}")

    print(f"Results root: {results_root}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
