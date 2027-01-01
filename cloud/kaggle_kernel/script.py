"""Ume v1 training kernel for Kaggle.

The kernel clones the repository, packs the Wikipedia corpus with the tokenizer
of the base model, trains and writes the finished checkpoint into the kernel
output.  It is pushed with `kaggle kernels push`, watched with
`kaggle kernels status` and collected with `kaggle kernels output`.

The parameters live in params.json next to this file and are written by
cloud/kaggle_run.py.
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("UME_WORK_DIR", "/tmp/ume"))
OUTPUT = Path(os.environ.get("UME_OUTPUT_DIR", "/kaggle/working"))

PARAMS = {
    "repo": "https://github.com/Lozy-Foth/ume-v1.git",
    "branch": "main",
    "config": "configs/ume-360m.yaml",
    "init": "hf:HuggingFaceTB/SmolLM2-360M",
    "shards": "2",
    "minutes": "600",
    "run_name": "ume-360m",
    "precision": "bf16",
}
params_file = HERE / "params.json"
if params_file.exists():
    PARAMS.update(json.loads(params_file.read_text(encoding="utf-8")))


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def pick_hub_endpoint():
    """Use a reachable HuggingFace endpoint, the direct one may be blocked."""
    repo = PARAMS["init"].split(":", 1)[-1]
    for endpoint in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            url = endpoint + "/api/models/" + repo
            with urllib.request.urlopen(url, timeout=20) as response:
                if response.status == 200:
                    os.environ["HF_ENDPOINT"] = endpoint
                    print("hub endpoint:", endpoint, flush=True)
                    return
        except Exception as error:
            print("endpoint", endpoint, "unreachable:", error, flush=True)
    raise SystemExit("no HuggingFace endpoint reachable")


def install_dependencies():
    """Install the requirements but keep the preinstalled CUDA torch."""
    requirements = []
    for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("torch"):
            requirements.append(line)
    run([sys.executable, "-m", "pip", "install", "-q"] + requirements)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)

    repo_dir = PARAMS["repo"].rstrip("/").split("/")[-1].removesuffix(".git")
    repo_path = WORK / repo_dir
    if (repo_path / "ume" / "__main__.py").exists():
        print("repository already present, reusing it", flush=True)
    else:
        # A half finished clone from an earlier attempt would break the clone.
        if repo_path.exists():
            shutil.rmtree(repo_path)
        run(["git", "clone", "--depth", "1", "-b", PARAMS["branch"], PARAMS["repo"]])
    os.chdir(repo_path)
    install_dependencies()
    pick_hub_endpoint()

    # The corpus has to be encoded with the tokenizer of the base model,
    # otherwise the token ids carry no meaning for that model.
    from huggingface_hub import snapshot_download

    tokenizer_dir = Path("artifacts") / "tokenizer" / "base"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=PARAMS["init"].split(":", 1)[-1],
        allow_patterns=["tokenizer.json"],
        local_dir=str(tokenizer_dir),
    )
    tokenizer = tokenizer_dir / "tokenizer.json"

    run([sys.executable, "-m", "ume", "data", "download", "--shards", PARAMS["shards"]])
    run(
        [
            sys.executable,
            "-m",
            "ume",
            "data",
            "prepare",
            "--shards",
            PARAMS["shards"],
            "--out-dir",
            "artifacts/data",
            "--tokenizer",
            str(tokenizer),
        ]
    )

    run(
        [
            sys.executable,
            "-m",
            "ume",
            "train",
            "--config",
            PARAMS["config"],
            "--init",
            PARAMS["init"],
            "--data-dir",
            "artifacts/data",
            "--precision",
            PARAMS["precision"],
            "--max-minutes",
            PARAMS["minutes"],
            "--run-name",
            PARAMS["run_name"],
        ]
    )

    source = Path("artifacts") / "checkpoints" / PARAMS["run_name"]
    destination = OUTPUT / PARAMS["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "latest/model.safetensors",
        "latest/checkpoint.json",
        "tokenizer.json",
        "metrics.jsonl",
    ):
        candidate = source / name
        if candidate.exists():
            target = destination / name.replace("/", "-")
            shutil.copyfile(candidate, target)
            print("exported", target, flush=True)
    print("kernel finished", flush=True)


if __name__ == "__main__":
    main()