"""Read training artifacts and the Windows process state without changing a run."""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def process_running(pid):
    if sys.platform != "win32":
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False if ctypes.get_last_error() == 87 else None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            return None
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


def read_json(path):
    if not path.exists(): return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        # The trainer may be replacing a report while this read takes place.
        return None


def status(run_name):
    if Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("run-name must be one directory name")
    run = ROOT / "runs" / run_name
    launcher = read_json(ROOT / "runs/process_logs" / f"{run_name}.json")
    progress = read_json(run / "progress.json")
    metrics = read_json(run / "metrics.json")
    error = read_json(run / "run_error.json")
    pid = (progress or {}).get("pid") or (launcher or {}).get("pid")
    alive = process_running(pid) if pid else None
    exit_code = (launcher or {}).get("exit_code")
    phase = "completed" if metrics else "failed" if error or exit_code not in (None, 0) else "running" if alive is True else "process_exited_without_metrics" if alive is False or exit_code == 0 else "progress_recorded_process_unverified" if progress else "unknown"
    result = {"run_name": run_name, "status": phase, "pid": pid, "process_running": alive,
              "progress": progress, "metrics": metrics, "error": error}
    if progress:
        result["progress_age_seconds"] = max(0., time.time() - (run / "progress.json").stat().st_mtime)
    monitor = run / "training.monitor.csv"
    if monitor.exists():
        with monitor.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
        rows = [row for row in rows if row.get("l") and row.get("is_success") is not None]
        count = {"success": 0, "no_grasp_recorded": 0, "grasped_without_lift": 0, "lifted_without_success": 0}
        reasons = {}
        truth = lambda value: str(value).lower() in ("true", "1")
        for row in rows:
            if truth(row["is_success"]): count["success"] += 1
            elif truth(row.get("lifted")): count["lifted_without_success"] += 1
            elif truth(row.get("grasped")): count["grasped_without_lift"] += 1
            else: count["no_grasp_recorded"] += 1
            reason = row.get("termination_reason", "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
        result["completed_training_episodes"] = len(rows)
        result["episode_outcomes"] = count
        result["termination_reasons"] = reasons
        result["completed_episode_steps"] = sum(int(row["l"]) for row in rows)
    result["validation"] = read_json(run / "validation_history.json")
    if launcher:
        result["stdout"] = launcher["stdout"]
        result["stderr"] = launcher["stderr"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    print(json.dumps(status(args.run_name), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
