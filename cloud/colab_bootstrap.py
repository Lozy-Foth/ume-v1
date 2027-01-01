"""One cell bootstrap for Google Colab (or any notebook with a GPU).

Set the environment variables first, then run this file:

    UME_REPO          https://github.com/Lozy-Foth/ume-v1.git
    UME_BRANCH        main
    UME_CONFIG        configs/ume-360m.yaml
    UME_INIT          hf:HuggingFaceTB/SmolLM2-360M
    UME_DATA_DIR      artifacts/data
    UME_SHARDS        2
    UME_HF_DATASET    <your-account>/ume-wiki-en   (optional)
    UME_MINUTES       600
    UME_RUN_NAME      ume-360m
    UME_PRECISION     bf16

The script clones the repository, installs the dependencies, prepares the token
shards and resumes training from the newest checkpoint it can find.  Colab and
Kaggle both kill idle sessions, so the run has to be resumable.

The tokenizer always has to match the vocabulary of the model that is trained.
When the run continues from a HuggingFace base model, the tokenizer of that
base model is downloaded and used to pack the corpus.  Packing with a
different vocabulary produces token ids the base model has never seen, and the
run would train on noise.
"""

import os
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def repo_is_ready() -> bool:
    return (Path("ume") / "__main__.py").exists()


def fetch_base_tokenizer(repo_id: str) -> Path:
    """Download the tokenizer of a HuggingFace base model.

    The corpus has to be encoded with the very same vocabulary as the model,
    otherwise the token ids carry no meaning for that model.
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
    # A ready made shard set: pull it instead of rebuilding it on the GPU.
    from huggingface_hub import snapshot_download

    print("fetching the token shard set", flush=True)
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

# Resume from the newest checkpoint when one is already in the workspace.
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
print("training finished, checkpoint in", checkpoint)