"""Training loop for Ume v1.

The loop is deliberately boring and explicit: token windows, gradient
accumulation, cosine schedule with warmup, gradient clipping, periodic
evaluation and checkpointing.  It runs unchanged on CPU and on GPU, and it can
be launched under ``torchrun`` for distributed training.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ume.config import TrainConfig
from ume.data import TokenShardDataset
from ume.model import UmeModel


def setup_distributed():
    """Initialise the process group when the job was launched with torchrun.

    Returns the tuple (distributed, rank, local_rank). A single process run
    needs no setup and behaves exactly like a plain local run.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0
    import torch.distributed as dist

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank


def shard_for_rank(paths, rank: int, world_size: int):
    """Give every rank its own slice of the token shards."""
    if world_size <= 1:
        return list(paths)
    return list(paths)[rank::world_size]


def learning_rate_for(
    progress: float, step: int, warmup_steps: int, base_lr: float, min_ratio: float
) -> float:
    """Linear warmup followed by cosine decay over progress in the 0..1 range."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def learning_rate_at(
    step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float
) -> float:
    """Step based schedule: warmup then cosine decay down to min_ratio."""
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return learning_rate_for(progress, step, warmup_steps, base_lr, min_ratio)


def build_optimizer(model: UmeModel, config: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay disabled for 1D parameters (norms and biases)."""
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps
    )


def save_checkpoint(
    directory: Path,
    model: UmeModel,
    config: TrainConfig,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    tokens: int,
    extra: Optional[Dict] = None,
) -> Path:
    """Write a resumable checkpoint directory."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict_for_saving(), str(directory / "model.safetensors"))
    payload = {
        "config": config.to_dict(),
        "step": step,
        "tokens": tokens,
    }
    if extra:
        payload.update(extra)
    with open(directory / "checkpoint.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), directory / "optimizer.pt")
    torch.save(
        {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
        },
        directory / "rng.pt",
    )
    return directory


def load_checkpoint(
    directory: Path,
    model: UmeModel,
    map_location: str = "cpu",
) -> Dict:
    """Load weights (and metadata) written by :func:`save_checkpoint`."""
    from safetensors.torch import load_file

    directory = Path(directory)
    state = load_file(str(directory / "model.safetensors"), device=map_location)
    model.load_state_dict_from(state)
    metadata = {}
    meta_path = directory / "checkpoint.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    return metadata


def autocast_context(config: TrainConfig, device: torch.device):
    """Return the right autocast context for the requested precision."""
    if config.precision == "bf16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if config.precision == "fp16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def evaluate_loss(
    model,
    dataset: TokenShardDataset,
    batch_size: int,
    batches: int,
    device: torch.device,
    config: TrainConfig,
    seed: int = 7,
) -> float:
    """Mean loss over a fixed set of validation windows."""
    generator = np.random.default_rng(seed)
    model.eval()
    total = 0.0
    for _ in range(batches):
        window = dataset.batch(batch_size, generator)
        x = torch.from_numpy(window[:, :-1]).to(device)
        y = torch.from_numpy(window[:, 1:]).to(device)
        with autocast_context(config, device):
            _, loss = model(x, y)
        total += float(loss.item())
    return total / max(1, batches)


def train(
    config: TrainConfig,
    model: UmeModel,
    dataset: TokenShardDataset,
    val_dataset: Optional[TokenShardDataset] = None,
    out_root: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    log_path: Optional[Path] = None,
) -> Dict:
    """Run the training loop and return a summary dictionary."""
    if config.num_threads:
        torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    distributed, rank, local_rank = setup_distributed()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = (not distributed) or rank == 0

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    model.gradient_checkpointing = config.gradient_checkpointing
    model.to(device)
    raw_model = model
    if distributed:
        from torch.nn.parallel import DistributedDataParallel

        model = DistributedDataParallel(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
        )

    out_root = Path(out_root or config.out_dir) / config.run_name
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path or (out_root / "metrics.jsonl"))

    optimizer = build_optimizer(model, config)
    start_step = 0
    tokens_seen = 0

    if resume_from is not None:
        resume_from = Path(resume_from)
        metadata = load_checkpoint(resume_from, model, map_location=str(device))
        start_step = int(metadata.get("step", 0))
        tokens_seen = int(metadata.get("tokens", 0))
        opt_path = resume_from / "optimizer.pt"
        if opt_path.exists():
            optimizer.load_state_dict(torch.load(opt_path, map_location=str(device)))
        print(f"[ume] resumed from {resume_from} at step {start_step}", flush=True)

    warmup_steps = config.warmup_steps or int(config.warmup_ratio * config.max_steps)
    budget_seconds = config.max_minutes * 60.0 if config.max_minutes > 0 else 0.0
    generator = np.random.default_rng(config.seed + 1000)
    model.train()

    total_steps = config.max_steps
    micro = config.micro_batch_size
    accum = config.grad_accum_steps
    window = dataset.batch(micro, generator)
    started = time.time()
    completed_steps = start_step

    for step in range(start_step, total_steps):
        completed_steps = step + 1
        if budget_seconds > 0:
            progress = min(1.0, (time.time() - started) / budget_seconds)
            lr = learning_rate_for(progress, step, warmup_steps, config.lr, config.min_lr_ratio)
        else:
            lr = learning_rate_at(step, total_steps, warmup_steps, config.lr, config.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(accum):
            x = torch.from_numpy(window[:, :-1]).to(device)
            y = torch.from_numpy(window[:, 1:]).to(device)
            with autocast_context(config, device):
                _, loss = model(x, y)
            (loss / accum).backward()
            loss_sum += float(loss.item())
            window = dataset.batch(micro, generator)

        if config.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        tokens_seen += micro * accum * config.model.max_seq_len
        step_loss = loss_sum / accum

        if budget_seconds > 0 and (time.time() - started) >= budget_seconds:
            print(f"[ume] wall clock budget of {config.max_minutes:.1f} min reached", flush=True)
            break

        if (step + 1) % config.log_interval == 0 or step == 0:
            elapsed = max(1e-6, time.time() - started)
            tokens_per_sec = (step + 1 - start_step) * micro * accum * config.model.max_seq_len / elapsed
            record = {
                "step": step + 1,
                "loss": round(step_loss, 4),
                "lr": round(lr, 6),
                "tokens": tokens_seen,
                "tokens_per_sec": round(tokens_per_sec, 1),
                "elapsed_s": round(elapsed, 1),
            }
            if is_main:
                print(
                    f"[ume] step {step + 1}/{total_steps} loss {record['loss']:.4f} "
                    f"lr {record['lr']:.2e} {record['tokens_per_sec']:.0f} tok/s",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")

        if val_dataset is not None and config.eval_interval and (step + 1) % config.eval_interval == 0:
            val_loss = evaluate_loss(
                model, val_dataset, micro, max(1, min(16, config.grad_accum_steps * 2)),
                device, config,
            )
            record = {"step": step + 1, "val_loss": round(val_loss, 4)}
            if is_main:
                print(f"[ume] step {step + 1} val_loss {val_loss:.4f}", flush=True)
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            model.train()

        if config.save_interval and (step + 1) % config.save_interval == 0 and is_main:
            save_checkpoint(
                out_root / f"step_{step + 1:06d}",
                raw_model, config, optimizer, step + 1, tokens_seen,
            )
            save_checkpoint(out_root / "latest", raw_model, config, optimizer, step + 1, tokens_seen)
            print(f"[ume] checkpoint written to {out_root}", flush=True)

    if is_main:
        save_checkpoint(
            out_root / "latest",
            raw_model, config, optimizer, completed_steps, tokens_seen,
        )
    summary = {
        "run_name": config.run_name,
        "steps": completed_steps,
        "planned_steps": total_steps,
        "tokens": tokens_seen,
        "seconds": round(time.time() - started, 1),
        "checkpoint": str(out_root / "latest"),
    }
    if is_main:
        print(f"[ume] finished: {summary}", flush=True)
    if distributed:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
    return summary
