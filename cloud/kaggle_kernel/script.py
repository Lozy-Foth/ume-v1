"""Ume v1 training kernel for Kaggle.

The kernel obtains the source, packs the Wikipedia corpus with the tokenizer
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
import tarfile
import time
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
    "force_archive": "0",
    "reuse_data": "1",
    "local_tokenizer": "",
    "local_data": "",
    "nproc": "1",
    "gradient_checkpointing": "0",
}
params_file = HERE / "params.json"
if params_file.exists():
    PARAMS.update(json.loads(params_file.read_text(encoding="utf-8")))


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def download(url: str, target: Path, attempts: int = 3) -> None:
    """Fetch a file, the network in the cloud is not always reliable."""
    for attempt in range(1, attempts + 1):
        try:
            urllib.request.urlretrieve(url, target)
            return
        except Exception as error:
            print(f"download attempt {attempt} failed: {error}", flush=True)
            time.sleep(5 * attempt)
    raise SystemExit(f"could not download {url}")


def fetch_source(repo_dir: str) -> Path:
    """Get the repository, with the source archive as a fallback.

    A git clone is the normal path.  Some kernel images have no git and the
    network sometimes drops a clone half way, so the archive of the branch is
    used as a second option.
    """
    repo_path = WORK / repo_dir
    if (repo_path / "ume" / "__main__.py").exists():
        print("source already present, reusing it", flush=True)
        return repo_path
    if repo_path.exists():
        shutil.rmtree(repo_path)

    if PARAMS.get("force_archive") != "1" and shutil.which("git"):
        for attempt in range(1, 4):
            try:
                run(["git", "clone", "--depth", "1", "-b", PARAMS["branch"], PARAMS["repo"]])
                return repo_path
            except (subprocess.CalledProcessError, SystemExit):
                if repo_path.exists():
                    shutil.rmtree(repo_path)
                print(f"git clone attempt {attempt} failed", flush=True)
                time.sleep(5 * attempt)
        print("falling back to the source archive", flush=True)

    archive = WORK / "source.tar.gz"
    url = PARAMS["repo"].removesuffix(".git") + f"/archive/refs/heads/{PARAMS['branch']}.tar.gz"
    download(url, archive)
    with tarfile.open(archive) as handle:
        try:
            handle.extractall(WORK, filter="data")
        except TypeError:
            handle.extractall(WORK)
    for item in WORK.iterdir():
        if item.is_dir() and (item / "ume" / "__main__.py").exists():
            shutil.move(str(item), str(repo_path))
            break
    if not (repo_path / "ume" / "__main__.py").exists():
        raise SystemExit("could not obtain the repository source")
    print("source archive unpacked", flush=True)
    return repo_path


def resolve_tokenizer() -> Path:
    """Find the tokenizer of the base model.

    A local copy wins over the hub, it lets the kernel run without the
    network and keeps the token ids of the corpus and of the model equal.
    """
    local = PARAMS.get("local_tokenizer")
    if local:
        path = Path(local)
        if path.exists():
            print("using the local tokenizer", path, flush=True)
            return path
        raise SystemExit(f"local tokenizer not found: {path}")

    from huggingface_hub import snapshot_download

    tokenizer_dir = Path("artifacts") / "tokenizer" / "base"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=PARAMS["init"].split(":", 1)[-1],
        allow_patterns=["tokenizer.json"],
        local_dir=str(tokenizer_dir),
    )
    return tokenizer_dir / "tokenizer.json"


def prepare_corpus(data_dir: Path, tokenizer: Path) -> None:
    """Pack the Wikipedia shards into token shards.

    A packed corpus is kept when it is there already, so a restarted
    kernel does not download and tokenize everything a second time.
    """
    if PARAMS.get("reuse_data") == "1" and (data_dir / "manifest.json").exists():
        print("reusing the packed corpus in", data_dir, flush=True)
        return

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
            str(data_dir),
            "--tokenizer",
            str(tokenizer),
        ]
    )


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
    os.chdir(fetch_source(repo_dir))
    install_dependencies()
    if PARAMS["init"].startswith("hf:"):
        pick_hub_endpoint()

    # The corpus has to be encoded with the tokenizer of the base model,
    # otherwise the token ids carry no meaning for that model.
    tokenizer = resolve_tokenizer()
    data_dir = Path(PARAMS.get("local_data") or "artifacts/data")
    prepare_corpus(data_dir, tokenizer)

    try:
        import torch

        if torch.cuda.is_available():
            names = [
                torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            ]
            print("[ume] visible devices:", names, flush=True)
        else:
            print("[ume] no cuda device visible", flush=True)
    except Exception as error:
        print("[ume] device probe failed:", error, flush=True)

    train_command = [
        sys.executable,
        "-m",
        "ume",
        "train",
        "--config",
        PARAMS["config"],
        "--init",
        PARAMS["init"],
        "--data-dir",
        str(data_dir),
        "--precision",
        PARAMS["precision"],
        "--max-minutes",
        PARAMS["minutes"],
        "--run-name",
        PARAMS["run_name"],
    ]
    if PARAMS.get("gradient_checkpointing") == "1":
        train_command.append("--gradient-checkpointing")

    # Every visible device is used when more than one is asked for.
    nproc = int(PARAMS.get("nproc", "1"))
    if nproc > 1:
        launch = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(nproc),
            "-m",
            "ume",
        ]
        train_command = train_command[2:]
    else:
        launch = [sys.executable]
    run(launch + train_command)

    source = Path("artifacts") / "checkpoints" / PARAMS["run_name"]
    destination = OUTPUT / PARAMS["run_name"]
    destination.mkdir(parents=True, exist_ok=True)
    # The layout of a checkpoint directory is kept, the project CLI reads
    # <checkpoint>/model.safetensors and <checkpoint>/checkpoint.json.
    for name in (
        "latest/model.safetensors",
        "latest/checkpoint.json",
        "tokenizer.json",
        "metrics.jsonl",
    ):
        candidate = source / name
        if not candidate.exists():
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, target)
        print("exported", target, flush=True)
    print("kernel finished", flush=True)


if __name__ == "__main__":
    main()