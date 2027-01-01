"""Drive the Ume v1 training on Kaggle from start to finish.

A fresh Kaggle account cannot run notebooks right away, the API answers
"Your account is too new to run notebooks".  The wait is a property of the
account, not of the kernel, so the push is retried with a growing pause until
the platform accepts it.

Two kernels are pushed in order.  The first one is a short smoke run that
proves the GPU, the precision and the distributed path on the real machines.
The second one is the real training run.  The smoke run is not optional,
the GPU path of this project was never exercised before.

    python cloud/kaggle_push_watch.py --owner <kaggle-user>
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

STAGES = [
    {
        "slug": "ume-v1-smoke",
        "title": "ume-v1-smoke",
        "params": {
            "config": "configs/ume-135m.yaml",
            "init": "hf:HuggingFaceTB/SmolLM2-135M",
            "shards": "1",
            "minutes": "12",
            "run_name": "ume-smoke-gpu",
            "precision": "bf16",
            "reuse_data": "0",
            "nproc": "2",
            "gradient_checkpointing": "0",
        },
    },
    {
        "slug": "ume-v1-360m",
        "title": "ume-v1-360m",
        "params": {
            "config": "configs/ume-360m.yaml",
            "init": "hf:HuggingFaceTB/SmolLM2-360M",
            "shards": "2",
            "minutes": "600",
            "run_name": "ume-360m",
            "precision": "bf16",
            "reuse_data": "0",
            "nproc": "2",
            "gradient_checkpointing": "1",
        },
    },
]


def run(command):
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)


def write_stage(stage, owner):
    """Write the parameters and the metadata of one stage."""
    params = {
        "repo": "https://github.com/Lozy-Foth/ume-v1.git",
        "branch": "main",
        "local_tokenizer": "",
        "local_data": "",
    }
    params.update(stage["params"])
    (KERNEL_DIR / "params.json").write_text(
        json.dumps(params, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "id": f"{owner}/{stage['slug']}",
        "title": stage["title"],
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=1) + "\n", encoding="utf-8"
    )


def push():
    """Try to push once. True when the platform accepted it."""
    result = run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(KERNEL_DIR)])
    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode == 0:
        print("push accepted", flush=True)
        return True
    if any(marker in output.lower() for marker in NEW_ACCOUNT_MARKERS):
        print("the account is still too new for notebooks", flush=True)
        return False
    print(output[-2000:], file=sys.stderr, flush=True)
    raise SystemExit(f"kernel push failed with exit code {result.returncode}")


def status(kernel_id):
    result = run([sys.executable, "-m", "kaggle", "kernels", "status", kernel_id])
    return ((result.stdout or "") + (result.stderr or "")).strip().lower()


def logs(kernel_id, limit=200):
    result = run([sys.executable, "-m", "kaggle", "kernels", "logs", kernel_id])
    lines = (result.stdout or "").splitlines()
    return "\n".join(lines[-limit:])


def download(kernel_id, destination):
    destination.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", str(destination)])
    for item in sorted(destination.rglob("*")):
        if item.is_file():
            print("downloaded", item, item.stat().st_size, flush=True)


def wait_for_push(owner, deadline):
    """Retry the push until the account may run notebooks."""
    pause = 600
    while time.time() < deadline:
        if push():
            return True
        print(f"retrying in {pause // 60} minutes", flush=True)
        time.sleep(pause)
        pause = min(3600, int(pause * 1.5))
    return False


def run_stage(stage, owner, poll_seconds, output_dir):
    kernel_id = f"{owner}/{stage['slug']}"
    write_stage(stage, owner)
    print("=== stage", stage["slug"], "===", flush=True)

    while True:
        state = status(kernel_id)
        print(f"[{time.strftime('%H:%M:%S')}] status={state}", flush=True)
        if "complete" in state:
            print(logs(kernel_id), flush=True)
            break
        if "error" in state or "fail" in state:
            print(logs(kernel_id), flush=True)
            print("stage failed", flush=True)
            return False
        time.sleep(poll_seconds)

    download(kernel_id, Path(output_dir) / stage["slug"])
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    parser.add_argument("--max-wait-minutes", type=float, default=4320.0)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "kaggle"))
    parser.add_argument("--only-stage", type=int, default=0, help="0 = both stages")
    args = parser.parse_args()

    stages = STAGES if args.only_stage == 0 else [STAGES[args.only_stage - 1]]
    deadline = time.time() + args.max_wait_minutes * 60

    for index, stage in enumerate(stages):
        if index == 0 and not wait_for_push(args.owner, deadline):
            print("the account did not unlock in time", flush=True)
            return 1
        if not run_stage(stage, args.owner, args.poll_seconds, args.output_dir):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
