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
DATA_DIR = os.environ.get("UME_DATA_DIR", "artifacts/data-smol135m")
HF_DATASET = os.environ.get("UME_HF_DATASET", "")
MINUTES = os.environ.get("UME_MINUTES", "600")
RUN_NAME = os.environ.get("UME_RUN_NAME", "ume-360m")
WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))

if not REPO:
    raise SystemExit("set UME_REPO to the git url of your repository first")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO])
repo_dir = REPO.rstrip("/").split("/")[-1].removesuffix(".git")
os.chdir(repo_dir)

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
    run([sys.executable, "-m", "ume", "data", "download", "--shards", "2"])
    run([sys.executable, "-m", "ume", "data", "prepare", "--shards", "2"])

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
        "bf16",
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
