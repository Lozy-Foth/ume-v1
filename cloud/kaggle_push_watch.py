"""Push the Ume v1 kernel to Kaggle and wait for the account to unlock.

A fresh Kaggle account cannot run notebooks right away, the API answers
"Your account is too new to run notebooks".  The wait is a property of the
account, not of the kernel, so the push is retried with a growing pause until
the platform accepts it.  When the kernel runs, the finished checkpoint is
downloaded into the output directory.

    python cloud/kaggle_push_watch.py --owner <kaggle-user> [--slug <slug>]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / "cloud" / "kaggle_kernel"

NEW_ACCOUNT_MARKERS = (
    "too new to run notebooks",
    "account is too new",
)


def run(command, capture=True):
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=str(ROOT), capture_output=capture, text=True)
    return result


def push(kernel_id: str):
    """Try to push once. Returns True when the platform accepted it."""
    result = run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(KERNEL_DIR)])
    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode == 0:
        print("push accepted for", kernel_id, flush=True)
        return True
    if any(marker in output.lower() for marker in NEW_ACCOUNT_MARKERS):
        print("the account is still too new for notebooks", flush=True)
        return False
    print(output[-2000:], file=sys.stderr, flush=True)
    raise SystemExit(f"kernel push failed with exit code {result.returncode}")


def status(kernel_id: str) -> str:
    result = run([sys.executable, "-m", "kaggle", "kernels", "status", kernel_id])
    return ((result.stdout or "") + (result.stderr or "")).strip().lower()


def logs(kernel_id: str, limit: int = 120) -> str:
    result = run([sys.executable, "-m", "kaggle", "kernels", "logs", kernel_id])
    lines = (result.stdout or "").splitlines()
    return "\n".join(lines[-limit:])


def download(kernel_id: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", str(destination)])
    for item in sorted(destination.rglob("*")):
        if item.is_file():
            print("downloaded", item, item.stat().st_size, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    parser.add_argument("--slug", default="ume-v1-360m")
    parser.add_argument("--max-wait-minutes", type=float, default=2880.0)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "kaggle"))
    args = parser.parse_args()

    kernel_id = f"{args.owner}/{args.slug}"
    deadline = time.time() + args.max_wait_minutes * 60
    pause = 600

    while time.time() < deadline:
        if push(kernel_id):
            break
        print(f"retrying in {pause // 60} minutes", flush=True)
        time.sleep(pause)
        pause = min(3600, int(pause * 1.5))

    while True:
        state = status(kernel_id)
        print(f"[{time.strftime('%H:%M:%S')}] status={state}", flush=True)
        if "complete" in state or "error" in state or "fail" in state:
            print(logs(kernel_id), flush=True)
            break
        time.sleep(args.poll_seconds)

    download(kernel_id, Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
