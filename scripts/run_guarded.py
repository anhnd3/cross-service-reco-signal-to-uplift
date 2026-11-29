#!/usr/bin/env python3
"""Run a command and kill its whole process tree if the summed RSS exceeds a limit (no swap: an OOM freezes WSL).

    python scripts/run_guarded.py --limit-gb 28 -- uv run csr adoption features --tier S3

Exit code 137 and a message on stderr when the guard fires; otherwise the command's exit code.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def tree_rss_gb(sid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "--sid", str(sid)], capture_output=True, text=True).stdout.split()
    return sum(int(x) for x in out) / 1024 / 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-gb", type=float, default=28.0)
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    p = subprocess.Popen(cmd, start_new_session=True)
    peak = 0.0
    while p.poll() is None:
        peak = max(peak, tree_rss_gb(p.pid))
        if peak > a.limit_gb:
            os.killpg(p.pid, signal.SIGKILL)
            print(f"run_guarded: killed at {peak:.1f} GB > {a.limit_gb} GB", file=sys.stderr)
            return 137
        time.sleep(a.poll)
    print(f"run_guarded: peak summed RSS {peak:.2f} GB (polled), exit {p.returncode}", file=sys.stderr)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
