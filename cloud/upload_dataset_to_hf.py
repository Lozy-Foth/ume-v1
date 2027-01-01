"""Publish the packed token shards to a HuggingFace dataset repository.

A free GPU session should not spend its time downloading 12 GB of Wikipedia
parquet and re-tokenising it. Pack the corpus once, publish it, and let every
session pull a ready made shard set.

    export HF_TOKEN=hf_xxx
    python cloud/upload_dataset_to_hf.py --repo <your-account>/ume-wiki-en

The uploaded bundle contains the token shards, the manifest and the tokenizer
that produced them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HuggingFace dataset repo id")
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data-smol135m"))
    parser.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer" / "tokenizer.json"))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}, run 'ume data prepare' first", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(
        repo_id=args.repo,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
        token=token,
    )

    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir(parents=True)
        shutil.copyfile(manifest, bundle / "manifest.json")
        tokenizer = Path(args.tokenizer)
        if tokenizer.exists():
            shutil.copyfile(tokenizer, bundle / "tokenizer.json")
        for shard in sorted(data_dir.glob("*.bin")):
            shutil.copyfile(shard, bundle / shard.name)
        api.upload_folder(
            repo_id=args.repo,
            folder_path=str(bundle),
            repo_type="dataset",
            token=token,
        )
    print(f"uploaded {data_dir} -> {args.repo} (dataset)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
