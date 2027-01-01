"""Drive a Kaggle GPU kernel end to end.

    python cloud/kaggle_run.py --owner <kaggle-user> --push --watch --download

The kernel itself lives in cloud/kaggle_kernel.  This script writes the
parameters into the kernel folder, pushes the kernel, waits for it and
downloads the finished checkpoint.

Authentication uses the Kaggle CLI, so `kaggle auth login` has to be done
once.  The credential is cached by the CLI and never passes through the
conversation.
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
DEFAULT_SLUG = "ume-v1-360m"


def run(command, capture=True):
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=str(ROOT), capture_output=capture, text=True)
    if result.returncode != 0:
        if capture:
            print(result.stdout or "")
            print(result.stderr or "", file=sys.stderr)
        raise SystemExit(f"command failed with exit code {result.returncode}")
    return result.stdout or ""


def write_params(args) -> None:
    params = {
        "repo": args.repo,
        "branch": args.branch,
        "config": args.config,
        "init": args.init,
        "shards": str(args.shards),
        "minutes": str(args.minutes),
        "run_name": args.run_name,
        "precision": args.precision,
    }
    path = KERNEL_DIR / "params.json"
    path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)


def write_metadata(owner: str, slug: str) -> None:
    metadata = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    path = KERNEL_DIR / "kernel-metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("wrote", path, "->", metadata["id"])


def kernel_status(kernel_id: str) -> str:
    output = run([sys.executable, "-m", "kaggle", "kernels", "status", kernel_id])
    return output.strip().lower()


def kernel_logs(kernel_id: str, limit: int = 60) -> str:
    output = run([sys.executable, "-m", "kaggle", "kernels", "logs", kernel_id])
    lines = output.splitlines()
    return "\n".join(lines[-limit:])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True, help="kaggle user name")
    parser.add_argument("--slug", default=DEFAULT_SLUG)
    parser.add_argument("--repo", default="https://github.com/Lozy-Foth/ume-v1.git")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--config", default="configs/ume-360m.yaml")
    parser.add_argument("--init", default="hf:HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--minutes", type=int, default=600)
    parser.add_argument("--run-name", default="ume-360m")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "kaggle"))
    args = parser.parse_args()

    kernel_id = f"{args.owner}/{args.slug}"
    write_params(args)
    write_metadata(args.owner, args.slug)

    if args.push:
        run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(KERNEL_DIR)])
        print("pushed", kernel_id)

    if args.watch:
        while True:
            state = kernel_status(kernel_id)
            print(f"[{time.strftime('%H:%M:%S')}] status={state}", flush=True)
            if "complete" in state or "error" in state or "fail" in state:
                print(kernel_logs(kernel_id))
                break
            time.sleep(args.poll_seconds)

    if args.logs:
        print(kernel_logs(kernel_id, limit=200))

    if args.download:
        destination = Path(args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "kernels",
                "output",
                kernel_id,
                "-p",
                str(destination),
            ]
        )
        for item in sorted(destination.rglob("*")):
            if item.is_file():
                print("downloaded", item, item.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())