# Running Ume v1 in the cloud

Everything below is shell only. There is no dashboard and nothing to click.

## What moves where

| Artifact | Where it goes | Why |
|---|---|---|
| source, configs, workflows | the git repository | small, versioned, reviewable |
| Wikipedia parquet shards | re-downloaded at run time | 12 GB, never belongs in git |
| token shards | rebuilt at run time or cached | 1.5 GB per shard set |
| checkpoints | HuggingFace model repo | git hard blocks files over 100 MB |

Git is not a model registry. A 0.5B checkpoint is 1 GB in bf16 and 2 GB in
fp32, so the weights go to HuggingFace and the code goes to GitHub.

## Option 1: GitHub Actions, free CPU runners

Public repositories get the standard runners for free, with a 6 hour limit per
job. This is enough for the small models and for CI.

```bash
# in the Actions tab: run the "train" workflow
# runner: ubuntu-latest
# config: configs/ume-42m.yaml
# shards: 6
# max_minutes: 300
```

The workflow caches the token shards so the second run skips the download.

## Option 2: GitHub Actions with GitHub's own GPU

GitHub sells larger runners with one NVIDIA T4 (16 GB VRAM), 4 cores and
28 GB of RAM, at roughly $0.052 per minute on Linux. They are only available
on the Team and Enterprise Cloud plans, and every job still stops at 6 hours.

```yaml
runs-on: gpu-linux-t4
```

Budget for the full 0.5B run of 10.5B tokens on a T4: roughly 13 days of GPU
time, which is about 55 chained jobs and around $1000. The 6 hour job limit is
the real obstacle, not the money. Use the `--resume` flag of the trainer to
chain jobs.

## Option 3: a rented GPU, GitHub as the code home

This is the cheapest way to reach a real 0.5B model. Providers such as
Vast.ai, RunPod, Modal or Lambda Cloud rent an RTX 4090 for well under a
dollar per hour, and a 4090 finishes the 10.5B token run in about 6.3 days,
which is roughly $45 to $75.

```bash
git clone https://github.com/<your-account>/ume-v1.git
cd ume-v1
python -m pip install -r requirements.txt
bash cloud/train.sh configs/ume-0.5b.yaml 400 41 random
```

For a multi GPU box:

```bash
UME_NPROC=4 UME_PRECISION=bf16 UME_GRAD_CHECKPOINTING=1 \
  bash cloud/train.sh configs/ume-0.5b.yaml 400 41 random
```

## Option 4: a free notebook GPU (Colab)

Colab hands out T4 time without a credit card. `cloud/colab_ume_v1.ipynb` is
ready to open: it clones the repository, checks the GPU, prepares the corpus,
starts the run and can publish the finished checkpoint to HuggingFace.

1. `Runtime` -> `Change runtime type` -> **T4 GPU**
2. `Tools` -> `Settings` -> `Secrets` -> add `HF_TOKEN` (only the upload cell needs it)
3. Run the cells in order

The same thing works as a plain script:

```bash
git clone --depth 1 https://github.com/Lozy-Foth/ume-v1.git
cd ume-v1
pip install -r requirements.txt

UME_REPO=https://github.com/Lozy-Foth/ume-v1.git \
UME_CONFIG=configs/ume-360m.yaml \
UME_INIT=hf:HuggingFaceTB/SmolLM2-360M \
UME_SHARDS=2 \
UME_MINUTES=600 \
python cloud/colab_bootstrap.py
```

**The tokenizer has to match the model.** When the run continues from a
HuggingFace base model, the corpus is packed with the tokenizer of that base
model, because a token id only carries meaning inside the vocabulary the model
was pretrained with. Packing with a different vocabulary trains on noise and
raises no error at all, which makes it the most dangerous mistake in this
pipeline.

One Wikipedia parquet file is worth roughly 110M to 180M tokens depending on
its size, so `UME_SHARDS=2` already gives the 360M model more data than it
needs for a first run. Rerunning the training cell resumes from the newest
checkpoint, because Colab kills idle sessions.

Behind a firewall set `HF_ENDPOINT=https://hf-mirror.com`.

## Option 5: Kaggle from the command line

Kaggle hands out 30 GPU hours per week on two T4 devices, and it can be driven
entirely from the command line. That is the most convenient option when the
Google endpoints are unreachable from the local network.

```bash
kaggle auth login                      # once, opens a browser to authorise the CLI
python cloud/kaggle_run.py --owner <kaggle-user> --push --watch --download
```

`cloud/kaggle_run.py` writes the parameters into `cloud/kaggle_kernel`, pushes
the GPU kernel, waits for it and downloads the finished checkpoint into
`artifacts/kaggle`. The kernel does the same work as the notebook: clone,
install, pack the corpus with the tokenizer of the base model, train, export.
The credential is cached by the Kaggle CLI and never passes through a chat.

## Publishing the result

```bash
export HF_TOKEN=hf_xxx
python cloud/upload_to_hf.py --repo <your-account>/ume-v1 --run cloud
```

## Running many GPUs from one repository

The trainer supports `torchrun` out of the box. Every rank reads its own
slice of the token shards and only rank 0 writes checkpoints.

```bash
torchrun --nproc_per_node=4 -m ume train --config configs/ume-0.5b.yaml
```
