"""Kaggle notebook bootstrap for Ume v1.

Kaggle gives 30 GPU hours per week on two T4 devices. A notebook can be run
as an interactive session or as a background kernel, and the kernel is killed
when it goes idle, so the training has to be resumable.

Use it from a notebook cell after setting the environment variables, the same
way as cloud/colab_bootstrap.py. The extra Kaggle specific part is that the
dataset and the model output live on the mounted /kaggle/working directory,
which survives between sessions.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = os.environ.get("UME_REPO", "")
BRANCH = os.environ.get("UME_BRANCH", "main")
CONFIG = os.environ.get("UME_CONFIG", "configs/ume-360m.yaml")
INIT = os.environ.get("UME_INIT", "hf:HuggingFaceTB/SmolLM2-360M")
DATA_DIR = os.environ.get("UME_DATA_DIR", "artifacts/data")
SHARDS = os.environ.get("UME_SHARDS", "2")
HF_DATASET = os.environ.get("UME_HF_DATASET", "")
MINUTES = os.environ.get("UME_MINUTES", "600")
RUN_NAME = os.environ.get("UME_RUN_NAME", "ume-360m")
PRECISION = os.environ.get("UME_PRECISION", "bf16")
WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def repo_is_ready() -> bool:
    return (Path("ume") / "__main__.py").exists()


def fetch_base_tokenizer(repo_id: str) -> Path:
    """Download the tokenizer of a HuggingFace base model.

    The corpus has to be encoded with the very same vocabulary as the model.
    """
    from huggingface_hub import snapshot_download

    target = Path("artifacts") / "tokenizer" / "base"
    target.mkdir(parents=True, exist_ok=True)
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=["tokenizer.json"],
            local_dir=str(target),
        )
    )
    path = snapshot / "tokenizer.json"
    if not path.exists():
        raise SystemExit(f"tokenizer.json not found in {repo_id}")
    return path


def prepare_corpus(data_path: Path) -> None:
    """Download the Wikipedia parquet shards and pack them into token shards."""
    run([sys.executable, "-m", "ume", "data", "download", "--shards", str(SHARDS)])
    command = [
        sys.executable,
        "-m",
        "ume",
        "data",
        "prepare",
        "--shards",
        str(SHARDS),
        "--out-dir",
        str(data_path),
    ]
    if INIT.startswith("hf:"):
        command += ["--tokenizer", str(fetch_base_tokenizer(INIT[3:]))]
    run(command)


if repo_is_ready():
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
else:
    if not REPO:
        raise SystemExit("set UME_REPO to the git url of your repository first")
    run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO])
    os.chdir(REPO.rstrip("/").split("/")[-1].removesuffix(".git"))
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

data_path = Path(DATA_DIR)
if HF_DATASET:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=HF_DATASET,
            repo_type="dataset",
            local_dir=str(data_path),
        )
    )
    data_path = snapshot
    tokenizer_source = snapshot / "tokenizer.json"
    if tokenizer_source.exists():
        (Path("artifacts") / "tokenizer").mkdir(parents=True, exist_ok=True)
        (Path("artifacts") / "tokenizer" / "tokenizer.json").write_bytes(
            tokenizer_source.read_bytes()
        )
elif not (data_path / "manifest.json").exists():
    prepare_corpus(data_path)

# The checkpoint survives a kernel restart, so resume instead of starting over.
checkpoint = Path("artifacts") / "checkpoints" / RUN_NAME / "latest"
resume = ["--resume", str(checkpoint)] if (checkpoint / "model.safetensors").exists() else []

run(
    [
        sys.executable,
        "-m",
        "ume",
        "train",
        "--config",
        CONFIG,
        "--init",
        INIT,
        "--data-dir",
        str(data_path),
        "--precision",
        PRECISION,
        "--max-minutes",
        MINUTES,
        "--run-name",
        RUN_NAME,
    ]
    + resume
)

# Keep the weights next to the notebook output so the next session finds them.
destination = WORKING / RUN_NAME
if WORKING.exists():
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(checkpoint, destination, dirs_exist_ok=True)
    print("checkpoint copied to", destination)