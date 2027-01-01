"""Push a Ume v1 checkpoint to a HuggingFace model repository.

    python cloud/upload_to_hf.py --repo <your-account>/ume-v1 --run cloud

The HuggingFace token is read from the HF_TOKEN environment variable.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HuggingFace model repo id")
    parser.add_argument("--run", required=True, help="run name under artifacts/checkpoints")
    parser.add_argument("--local", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    source = Path(args.local) / args.run / "latest"
    if not source.exists():
        print(f"checkpoint not found: {source}", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(
        repo_id=args.repo,
        repo_type="model",
        private=args.private,
        exist_ok=True,
        token=token,
    )
    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(source),
        repo_type="model",
        token=token,
    )
    print(f"uploaded {source} -> {args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
