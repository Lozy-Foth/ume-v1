# Ume v1

A pure neural, English-only language model trained on English Wikipedia. It
ships as a command line tool: no GUI, no web app, no memory network.

* **Decoder-only transformer** - RMSNorm, rotary position embeddings, SwiGLU
  feed forward blocks, grouped query attention, tied embeddings, no biases.
* **English Wikipedia only** - every article is cleaned, deduplicated and
  filtered so that the corpus is genuinely English (ASCII ratio >= 0.90).
* **No memory network** - no retrieval layer, no vector store, no external
  memory module, no cross session memory. Context is the attention window.
* **Shell only** - every capability is reachable through the `ume` command.

## Install

```bash
python -m pip install -r requirements.txt
```

Python 3.11+ and PyTorch 2.16+ are required. `tokenizers` is pinned below 1.0
because the 1.x release removed the trainer API this project relies on.

## Prepare the corpus

```bash
ume data download --shards 6      # English Wikipedia parquet shards
ume data prepare                  # clean, train the tokenizer, pack tokens
```

`ume data prepare` writes the tokenizer to `artifacts/tokenizer/tokenizer.json`
and the packed token shards plus `artifacts/data/manifest.json`.

For continued pretraining the corpus must be re-packed with the base model's
tokenizer:

```bash
ume data prepare --tokenizer path/to/base/tokenizer.json \
                 --out-dir artifacts/data-smol135m --limit-files 2
```

## Train

```bash
# from scratch
ume train --config configs/ume-42m.yaml --init random

# continue pretraining from a Llama style checkpoint
ume train --config configs/ume-135m.yaml \
          --init hf:HuggingFaceTB/SmolLM2-135M \
          --data-dir artifacts/data-smol135m

# the 0.5B target recipe (needs a GPU)
torchrun --nproc_per_node=4 -m ume train --config configs/ume-0.5b.yaml
```

Useful flags: `--max-minutes` (wall clock budget, the learning rate schedule
follows the clock), `--warmup-steps`, `--micro-batch-size`,
`--grad-accum-steps`, `--max-seq-len`, `--save-interval`, `--resume`,
`--num-threads`, `--tokenizer`.

Every run keeps its own `tokenizer.json` next to the checkpoint, so runs with
different vocabularies never overwrite each other. A from-scratch run reads the
tokenizer from `artifacts/tokenizer/tokenizer.json` unless `--tokenizer` points
at another file; a clean clone has no tokenizer in the tree, so pass one
explicitly. Checkpoints and the tokenizer copy are written to the `out_dir` of
the config (`artifacts/checkpoints/<run_name>` by default).

## Talk to it

```bash
ume run --checkpoint artifacts/checkpoints/ume-smol135m/latest "The history of"
ume chat --checkpoint artifacts/checkpoints/ume-smol135m/latest
ume eval --checkpoint artifacts/checkpoints/ume-smol135m/latest \
         --data-dir artifacts/data-smol135m
ume info
```

Chat commands: `/help`, `/reset`, `/temp`, `/topk`, `/topp`, `/ctx`, `/stats`,
`/quit`. `/reset` drops the in-process context - there is nothing else to drop,
because no memory is ever written to disk.

## Train in the cloud

Code goes to git, weights go to the HuggingFace Hub - git hard blocks files
over 100 MB and a 0.5B checkpoint is 1 to 2 GB.

A free T4 is enough to start. `cloud/colab_ume_v1.ipynb` is ready to open
in Google Colab: it clones this repository, checks the GPU, packs the corpus
with the tokenizer of the base model, trains, and can upload the finished
checkpoint to the HuggingFace Hub.

```bash
# a rented GPU box (the cheapest way to a real 0.5B model)
git clone https://github.com/Lozy-Foth/ume-v1.git
cd ume-v1
python -m pip install -r requirements.txt
bash cloud/train.sh configs/ume-0.5b.yaml 400 41 random

# four GPUs
UME_NPROC=4 UME_PRECISION=bf16 UME_GRAD_CHECKPOINTING=1 \
  bash cloud/train.sh configs/ume-0.5b.yaml 400 41 random
```

GitHub Actions ships two workflows: `ci.yml` runs the health checks on the
free CPU runners, `train.yml` is manually triggered and can train on any
runner label. GitHub's own GPU runner is a T4 that needs a paid plan and
caps every job at 6 hours, which makes it a poor fit for a 0.5B run - see
`cloud/README.md` for the full cost comparison.

Health checks run anywhere:

```bash
python cloud/ci_checks.py --train
```

## Checkpoints shipped with this build

| run | parameters | init | val perplexity | notes |
|---|---|---|---|---|
| `ume-42m` | 38.9M | random | 725.7 | 30 min on CPU, loss 10.45 -> 6.48 |
| `ume-smol135m` | 134.5M | SmolLM2-135M | 17.6 | 25 min on CPU, loss 2.81 -> 2.71 |

`ume-42m` was trained from random weights on Wikipedia and has learned the
English lexicon and Wikipedia document structure, but 1.5M tokens is far below
the ~20 tokens per parameter a model of that size needs. `ume-smol135m`
continues pretraining a released checkpoint and produces fluent English.

## Layout

```
ume/                 the package, the only entry point is the CLI
configs/             model and training recipes
cloud/               data prep, training, HF upload, Colab bootstrap, checks
.github/workflows/   ci.yml and train.yml
artifacts/           data, tokenizer, checkpoints, logs
```

## Requirements

Python 3.11+, PyTorch 2.16+, about 20 GB of disk for the full corpus. Training
the 0.5B model needs a CUDA GPU with at least 8 GB of memory; use
`torchrun --nproc_per_node=N -m ume train ...` to scale out.
