#!/usr/bin/env python3
"""Separate launcher for the original MRI-automask exploratory pilot in real Slicer."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--case-dir", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--timeout-minutes", type=float, default=45)
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("--threads must be >=1")
    if args.timeout_minutes <= 0:
        ap.error("--timeout-minutes must be >0")
    if not args.preflight and (args.case_dir is None or args.model is None):
        ap.error("Case mode requires --case-dir and --model")
    if args.out.exists() and any(args.out.iterdir()): ap.error("Output must be new or empty")
    runtime = json.loads(args.runtime.read_text())
    if runtime.get("status") != "BOOTSTRAPPED_PENDING_REAL_APP_PREFLIGHT":
        ap.error("Expected a checksum-verified runtime receipt")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"preflight": args.preflight, "out": str(args.out.resolve()),
              "case_dir": str(args.case_dir.resolve()) if args.case_dir else None,
              "model": str(args.model.resolve()) if args.model else None,
              "extension_root": runtime["extension_root"], "threads": args.threads,
              "runtime_receipt": str(args.runtime.resolve()), "harness_root": str(HERE.parent)}
    config_path = args.out/"launch_config.json"
    config_path.write_text(json.dumps(config, indent=2)+"\n")
    env = os.environ.copy()
    env.update(FEDSYNTH_SLICER_CONFIG=str(config_path.resolve()), ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(args.threads),
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
               LIBGL_ALWAYS_SOFTWARE="1", QT_XCB_GL_INTEGRATION="xcb_glx")
    cmd = ["xvfb-run", "--auto-servernum", "--server-args=-screen 0 1280x1024x24 -nolisten tcp",
           runtime["slicer_executable"], "--no-splash", "--testing",
           "--additional-module-paths", str(Path(runtime["extension_root"])/"ModalityConverter"),
           "--python-script", str(HERE/"slicer_automask_entry.py")]
    with (args.out/"slicer_stdout_stderr.log").open("w") as log:
        # Kill the whole Xvfb/Slicer process group on timeout, so partial arrays
        # cannot keep changing while the workflow hashes and uploads them.
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=args.timeout_minutes*60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            (args.out/"launch_failure.json").write_text(json.dumps({
                "status": "REAL_SLICER_PROCESS_GROUP_TIMED_OUT", "success": False,
                "timeout_minutes": args.timeout_minutes, "partial_traces_are_not_complete": True}, indent=2)+"\n")
            raise SystemExit("Real Slicer timed out; whole process group stopped. Preserve partial stages for diagnosis.")
    receipt = args.out/"application_result.json"
    if returncode or not receipt.exists():
        raise SystemExit(f"Real Slicer failed or produced no completion receipt: code={returncode}; inspect log")
    record = json.loads(receipt.read_text())
    if not record.get("success"):
        print(record.get("error", json.dumps(record)), file=sys.stderr, flush=True)
        raise SystemExit("Real Slicer reported failure; inspect application_result.json")
    print(json.dumps(record, indent=2))


if __name__ == "__main__": main()
