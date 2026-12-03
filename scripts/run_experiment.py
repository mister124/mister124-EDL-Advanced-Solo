"""Run training in a terminal with durable combined logs and recovery snapshots.

For long experiments, run this in normal PowerShell outside the managed chat
session and keep that terminal open. No execution-policy change is needed.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--reward", choices=("baseline", "improved"), default="baseline")
    parser.add_argument("--controller", choices=("default", "bounded"), help="Opt in to bounded IK; omitted on resume to inherit the parent")
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-frequency", type=int, default=1000)
    parser.add_argument("--validation-frequency", type=int)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be a single directory name")
    if args.steps < 1 or args.checkpoint_frequency < 1 or args.seed < 10:
        parser.error("Use positive steps/checkpoint-frequency and a training seed >=10")
    if args.validation_frequency is not None and args.validation_frequency < 0:
        parser.error("validation-frequency must be nonnegative")
    python = ROOT / (".venv/Scripts/python.exe" if sys.platform == "win32" else ".venv/bin/python")
    if not python.is_file():
        parser.error("Project .venv is missing")
    run = ROOT / "runs" / args.run_name
    logs = ROOT / "runs/process_logs"
    record = logs / f"{args.run_name}.json"
    output = logs / f"{args.run_name}.combined.log"
    if run.exists() or record.exists() or output.exists():
        parser.error("Run or logs already exist; choose a new run-name")
    command = [str(python), "-u", "-m", "edl_advanced.train", "--reward", args.reward,
               "--steps", str(args.steps), "--seed", str(args.seed), "--run-name", args.run_name,
               "--checkpoint-frequency", str(args.checkpoint_frequency)]
    if args.smoke: command.append("--smoke")
    if args.controller is not None: command += ["--controller", args.controller]
    if args.validation_frequency is not None: command += ["--validation-frequency", str(args.validation_frequency)]
    if args.resume_from: command += ["--resume-from", str(args.resume_from.resolve())]
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        print("DRY RUN: no process launched or artifacts created.")
        return 0
    logs.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        metadata = {"run_name": args.run_name, "pid": process.pid, "execution_mode": "foreground_terminal",
                    "launched_at_utc": datetime.now(timezone.utc).isoformat(), "requested_steps": args.steps,
                    "seed": args.seed, "reward": args.reward, "controller_request": args.controller,
                    "stdout": str(output), "stderr": str(output),
                    "combined_output": True, "exit_code": None}
        record.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line); stream.flush()
            code = process.wait()
        except KeyboardInterrupt:
            print("Stopping; the last completed recovery snapshot is retained.", flush=True)
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate(); code = process.wait()
        metadata.update(exit_code=code, ended_at_utc=datetime.now(timezone.utc).isoformat())
        record.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
