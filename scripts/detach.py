"""Run a long job in a session of its own, so it survives the launching shell.

Detector training runs for hours. `nohup cmd &` is not enough: the job stays in
the launching shell's process group, so when that shell's session ends the whole
group gets signalled and training dies mid-epoch. macOS ships no `setsid(1)`, so
this does the same job in three lines of Python — `os.setsid()` puts the child in
a brand-new session with no controlling terminal, which nothing upstream can
signal by accident.

Usage
-----
    python scripts/detach.py --log reports/train.log -- python -m src.train_detector
    python scripts/detach.py --log reports/train.log -- python -m src.train_detector --resume

Prints the PID so the job can be watched or stopped:
    kill <pid>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log", required=True, help="file to receive stdout and stderr"
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="the command to run, after a literal --",
    )
    args = parser.parse_args()

    command = [c for c in args.command if c != "--"]
    if not command:
        raise SystemExit("No command given. Put it after a literal --")

    log_path = Path(args.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # First fork: the parent returns to the shell immediately so the caller is
    # not blocked for the lifetime of the job.
    if os.fork() > 0:
        return

    # New session: no controlling terminal and a fresh process group, so a signal
    # sent to the original shell's group never reaches this child.
    os.setsid()

    # Second fork: the intermediate process is not the session leader, which
    # means it can never re-acquire a controlling terminal later.
    if os.fork() > 0:
        os._exit(0)

    with open(os.devnull, "rb", 0) as devnull:
        os.dup2(devnull.fileno(), sys.stdin.fileno())
    with open(log_path, "ab", 0) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())

    # Write the PID beside the log so the job can be found again without ps.
    pid_path = log_path.with_suffix(log_path.suffix + ".pid")
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
