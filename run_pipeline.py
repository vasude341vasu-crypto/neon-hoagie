"""
Neon Hoagie Regression ML — One-Command Retrain & Zero-Recompile Deploy Pipeline (`run_pipeline.py`).

Usage:
  python run_pipeline.py                 # Refresh MT5 history -> Train Live+OOS -> Export ONNX -> Verify Parity
  python run_pipeline.py --cached        # Reuse local cache -> Train -> Export ONNX (no MT5 download)
  python run_pipeline.py --compile       # Also compile `.mq5` -> `.ex5` via MetaEditor64
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(f"Step failed with exit code {res.returncode}: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="Reuse cached H1/M5 dataset")
    ap.add_argument("--skip-wf", action="store_true", help="Skip 4-fold walk-forward replay during train.py")
    ap.add_argument("--end-date", default="", help="Optional cutoff date for live model (YYYY-MM-DD)")
    ap.add_argument("--compile", action="store_true", help="Recompile MQL5 Expert Advisors")
    args = ap.parse_args()

    py = sys.executable
    train_cmd = [py, "train.py"]
    if not args.cached:
        train_cmd.append("--refresh")
    if args.skip_wf:
        train_cmd.append("--skip-wf")
    if args.end_date:
        train_cmd.extend(["--end-date", args.end_date])
    run_step(train_cmd)

    onnx_cmd = [py, "to_onnx.py"]
    if args.compile:
        onnx_cmd.append("--compile")
    run_step(onnx_cmd)

    run_step([py, "compare_parity.py"])
    print("\n=== NEON HOAGIE REGRESSION PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
