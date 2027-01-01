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

## Option 4: a free notebook GPU

Colab and Kaggle both hand out T4 time without a credit card. Kaggle gives
30 GPU hours per week. Paste `cloud/colab_bootstrap.py` into a cell after
setting `UME_REPO`.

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
