"""Command line interface for Ume v1.

This is the only user facing surface of the project: no GUI, no web server,
no desktop app.  Everything is reachable from cmd, PowerShell or a POSIX
shell.

    ume info
    ume data download --shards 6
    ume data prepare
    ume train --config configs/ume-42m.yaml
    ume run --checkpoint artifacts/checkpoints/ume-42m/latest "Hello"
    ume chat --checkpoint artifacts/checkpoints/ume-42m/latest
    ume eval --checkpoint artifacts/checkpoints/ume-42m/latest
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ume.config import (  # noqa: E402
    ARTIFACTS_DIR,
    REPO_ROOT as CONFIG_REPO_ROOT,
    DataConfig,
    ModelConfig,
    TrainConfig,
    load_train_config,
    save_json,
)

DEFAULT_RAW_DIR = ARTIFACTS_DIR / "wiki_raw"
DEFAULT_TOKENIZER_DIR = ARTIFACTS_DIR / "tokenizer"
DEFAULT_DATA_DIR = ARTIFACTS_DIR / "data"
DEFAULT_CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - older interpreters
            pass


def _default_tokenizer_path() -> Path:
    return DEFAULT_TOKENIZER_DIR / "tokenizer.json"


def _resolve_tokenizer(checkpoint: Path) -> Path:
    """Prefer the tokenizer stored next to a checkpoint over the default one.

    Every run keeps its own tokenizer so that a continue-pretraining run on a
    foreign vocabulary never overwrites the tokenizer of a from-scratch run.
    """
    for candidate in (Path(checkpoint) / "tokenizer.json", Path(checkpoint).parent / "tokenizer.json"):
        if candidate.exists():
            return candidate
    return _default_tokenizer_path()


def _resolve_checkpoint(value: Optional[str]) -> Path:
    if value:
        return Path(value)
    candidates = sorted(DEFAULT_CHECKPOINT_DIR.glob("*/latest"))
    if not candidates:
        raise SystemExit(
            "no checkpoint found. Train one with 'ume train --config <file>' or pass --checkpoint."
        )
    return candidates[-1]


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


def cmd_info(args: argparse.Namespace) -> int:
    import torch

    print("Ume v1 - pure neural English language model")
    print(f"  python          : {sys.version.split()[0]}")
    print(f"  torch           : {torch.__version__}")
    print(f"  device          : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"  threads         : {torch.get_num_threads()}")
    print(f"  repository root : {REPO_ROOT}")

    print("\nmodel configurations:")
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        raw = {}
        try:
            from ume.config import load_yaml

            raw = load_yaml(path)
            model_cfg = ModelConfig.from_dict(raw.get("model", {}))
            params = _count_parameters(model_cfg)
            print(
                f"  {path.name:<24} d_model={model_cfg.d_model:<5} layers={model_cfg.n_layers:<3} "
                f"heads={model_cfg.n_heads}/{model_cfg.n_kv_heads} ctx={model_cfg.max_seq_len:<5} "
                f"params={params / 1e6:8.1f}M"
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(f"  {path.name:<24} <unreadable: {exc}>")

    print("\nartifacts:")
    for label, path in (
        ("wiki raw", DEFAULT_RAW_DIR),
        ("tokenizer", DEFAULT_TOKENIZER_DIR),
        ("data", DEFAULT_DATA_DIR),
        ("checkpoints", DEFAULT_CHECKPOINT_DIR),
    ):
        exists = path.exists()
        size = 0
        if exists:
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"  {label:<12} {path}  [{'present' if exists else 'missing'}, {size / 1e6:.1f} MB]")

    runs = sorted(DEFAULT_CHECKPOINT_DIR.glob("*")) if DEFAULT_CHECKPOINT_DIR.exists() else []
    if runs:
        print("\nruns:")
        for run in runs:
            if not run.is_dir():
                continue
            steps = sorted(run.glob("step_*"))
            print(f"  {run.name:<20} snapshots={len(steps)} latest={run / 'latest'}")
    return 0


def _count_parameters(model_cfg: ModelConfig) -> int:
    from ume.model import UmeModel

    return UmeModel(model_cfg).num_parameters()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def cmd_data_download(args: argparse.Namespace) -> int:
    from ume.data import download_wikipedia

    data_config = DataConfig(num_shards=args.shards)
    print(f"[ume] downloading {args.shards} English Wikipedia shard(s) into {DEFAULT_RAW_DIR}")
    paths = download_wikipedia(
        data_config,
        DEFAULT_RAW_DIR,
        endpoint=args.endpoint,
        max_workers=args.workers,
    )
    total = sum(p.stat().st_size for p in paths)
    print(f"[ume] {len(paths)} shard(s), {total / 1e6:.1f} MB")
    return 0


def cmd_data_prepare(args: argparse.Namespace) -> int:
    from ume.data import iter_articles, pack_token_shards, train_tokenizer_from_wikipedia

    parquet_paths = sorted(DEFAULT_RAW_DIR.glob("**/*.parquet"))
    if not parquet_paths:
        raise SystemExit(f"no parquet shards found under {DEFAULT_RAW_DIR}")
    if args.limit_files:
        parquet_paths = parquet_paths[: args.limit_files]

    data_config = DataConfig(
        num_shards=args.shards,
        tokenizer_vocab_size=args.vocab_size,
        tokens_per_shard=args.tokens_per_shard,
        val_tokens=args.val_tokens,
    )

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_DATA_DIR

    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
        if not tokenizer_path.exists():
            raise SystemExit(f"tokenizer not found at {tokenizer_path}")
        print(f"[ume] using existing tokenizer {tokenizer_path}")
    elif not args.skip_tokenizer:
        tokenizer_path = _default_tokenizer_path()
        print(f"[ume] training byte level BPE tokenizer (vocab={args.vocab_size})")
        train_tokenizer_from_wikipedia(
            parquet_paths,
            data_config,
            tokenizer_path,
            max_bytes=args.tokenizer_bytes,
        )
        print(f"[ume] tokenizer written to {tokenizer_path}")
    else:
        tokenizer_path = _default_tokenizer_path()
        if not tokenizer_path.exists():
            raise SystemExit(f"tokenizer not found at {tokenizer_path}")

    print(f"[ume] packing token shards into {out_dir}")
    manifest = pack_token_shards(
        parquet_paths,
        tokenizer_path,
        data_config,
        out_dir,
    )
    print(
        f"[ume] {manifest['articles']} articles -> {manifest['tokens']:,} tokens "
        f"in {len(manifest['shards'])} shard(s) ({manifest['seconds']}s)"
    )
    print(f"[ume] manifest: {out_dir / 'manifest.json'}")
    return 0


def cmd_tokenize_train(args: argparse.Namespace) -> int:
    from ume.data import train_tokenizer_from_wikipedia

    parquet_paths = sorted(DEFAULT_RAW_DIR.glob("**/*.parquet"))
    if not parquet_paths:
        raise SystemExit(f"no parquet shards found under {DEFAULT_RAW_DIR}")
    data_config = DataConfig(tokenizer_vocab_size=args.vocab_size)
    tokenizer_path = _default_tokenizer_path()
    train_tokenizer_from_wikipedia(
        parquet_paths, data_config, tokenizer_path, max_bytes=args.tokenizer_bytes
    )
    print(f"[ume] tokenizer written to {tokenizer_path}")
    return 0


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def _load_hf_checkpoint(repo_id: str, cache_dir: Path):
    """Fetch a HuggingFace checkpoint and return (config, state dict, tokenizer path)."""
    from huggingface_hub import snapshot_download

    if os.environ.get("HF_ENDPOINT") is None:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "*.safetensors",
            ],
            ignore_patterns=["*.bin", "*.pth", "*.msgpack", "*.h5"],
            cache_dir=str(cache_dir),
        )
    )

    with open(snapshot / "config.json", "r", encoding="utf-8") as handle:
        hf_config = json.load(handle)

    model_config = ModelConfig(
        name=repo_id.split("/")[-1],
        vocab_size=hf_config["vocab_size"],
        d_model=hf_config["hidden_size"],
        n_layers=hf_config["num_hidden_layers"],
        n_heads=hf_config["num_attention_heads"],
        n_kv_heads=hf_config.get("num_key_value_heads", hf_config["num_attention_heads"]),
        d_ff=hf_config["intermediate_size"],
        max_seq_len=hf_config.get("max_position_embeddings", 2048),
        rope_theta=hf_config.get("rope_theta", 10000.0),
        tie_embeddings=hf_config.get("tie_word_embeddings", False),
        rms_norm_eps=hf_config.get("rms_norm_eps", 1e-6),
    )

    from safetensors.torch import load_file

    state: dict = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        state.update(load_file(str(shard), device="cpu"))
    return model_config, state, snapshot / "tokenizer.json"


def cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from ume.data import TokenShardDataset, load_manifest, manifest_shards, manifest_val_shards
    from ume.model import UmeModel
    from ume.trainer import train

    overrides = {}
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.micro_batch_size is not None:
        overrides["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        overrides["grad_accum_steps"] = args.grad_accum_steps
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.precision:
        overrides["precision"] = args.precision
    if args.num_threads is not None:
        overrides["num_threads"] = args.num_threads
    if args.gradient_checkpointing:
        overrides["gradient_checkpointing"] = True
    if args.max_minutes is not None:
        overrides["max_minutes"] = args.max_minutes
    if args.warmup_steps is not None:
        overrides["warmup_steps"] = args.warmup_steps
    if args.max_seq_len is not None:
        overrides["model"] = {"max_seq_len": args.max_seq_len}
    if args.save_interval is not None:
        overrides["save_interval"] = args.save_interval
    if args.eval_interval is not None:
        overrides["eval_interval"] = args.eval_interval

    config = load_train_config(Path(args.config), overrides)

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    manifest = load_manifest(data_dir)
    shard_paths = manifest_shards(data_dir, manifest)
    val_paths = manifest_val_shards(data_dir, manifest)
    dtype = np.dtype(manifest.get("dtype", "uint16"))
    print(
        f"[ume] corpus: {manifest['articles']} articles, {manifest['tokens']:,} tokens, "
        f"{len(shard_paths)} shards"
    )

    init = args.init or config.init
    if init.startswith("hf:"):
        repo_id = init[3:]
        print(f"[ume] continuing pretraining from {repo_id}")
        model_config, state, tokenizer_path = _load_hf_checkpoint(
            repo_id, DEFAULT_TOKENIZER_DIR / "hf"
        )
        model_config.max_seq_len = min(model_config.max_seq_len, config.model.max_seq_len)
        config.model = model_config
        model = UmeModel.from_hf_state_dict(model_config, state)
        source_tokenizer = tokenizer_path
        if args.tokenizer:
            print(
                "[ume] note: --tokenizer is ignored for hf: initialisation, "
                "the base model tokenizer is used"
            )
    elif init not in ("random", ""):
        source = Path(init)
        from ume.generate import load_checkpoint_model

        model, _ = load_checkpoint_model(source)
        config.model = model.config
        source_tokenizer = _resolve_tokenizer(source)
        print(f"[ume] continuing from local checkpoint {source}")
    else:
        model = UmeModel(config.model)
        source_tokenizer = Path(args.tokenizer) if args.tokenizer else _default_tokenizer_path()
        if args.tokenizer:
            print(f"[ume] tokenizer for this run: {source_tokenizer}")

    print(
        f"[ume] model '{config.model.name}': {model.num_parameters() / 1e6:.1f}M parameters "
        f"({model.num_parameters(non_embedding=True) / 1e6:.1f}M non-embedding)"
    )

    # Every rank reads its own slice of the shards when running distributed.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        from ume.trainer import shard_for_rank

        shard_paths = shard_for_rank(shard_paths, rank, world_size)
        print(f"[ume] rank {rank}/{world_size} owns {len(shard_paths)} token shard(s)")

    # The window length is only final once the model is known.
    seq_len = config.model.max_seq_len
    dataset = TokenShardDataset(shard_paths, seq_len, dtype, config.seed)
    val_dataset = (
        TokenShardDataset(val_paths, seq_len, dtype, config.seed + 1)
        if val_paths
        else None
    )

    # Checkpoints and the tokenizer copy live under the configured output root.
    out_root = Path(config.out_dir) if config.out_dir else DEFAULT_CHECKPOINT_DIR
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    run_root = out_root / config.run_name

    # Every run keeps the tokenizer it was trained with.
    run_root.mkdir(parents=True, exist_ok=True)
    if Path(source_tokenizer).exists():
        shutil.copyfile(source_tokenizer, run_root / "tokenizer.json")
        print(f"[ume] tokenizer for this run: {run_root / 'tokenizer.json'}")
    else:
        raise SystemExit(
            f"tokenizer not found at {source_tokenizer}\n"
            "[ume] pass --tokenizer <path/to/tokenizer.json>, or build one with "
            "'ume tokenize train' / 'ume data prepare'"
        )

    summary = train(
        config,
        model,
        dataset,
        val_dataset,
        out_root=out_root,
        resume_from=Path(args.resume) if args.resume else None,
    )
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# run / chat / eval
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    from ume.generate import generate_text, load_checkpoint_model
    from ume.tokenizer import load_tokenizer

    checkpoint = _resolve_checkpoint(args.checkpoint)
    tokenizer = load_tokenizer(_resolve_tokenizer(checkpoint))
    model, _ = load_checkpoint_model(checkpoint)
    print(
        f"[ume] loaded {checkpoint} ({model.num_parameters() / 1e6:.1f}M parameters)",
        file=sys.stderr,
    )
    text = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    print(text)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from ume.generate import load_checkpoint_model
    from ume.tokenizer import load_tokenizer

    checkpoint = _resolve_checkpoint(args.checkpoint)
    tokenizer = load_tokenizer(_resolve_tokenizer(checkpoint))
    model, model_config = load_checkpoint_model(checkpoint)
    bos = model_config.bos_token_id
    eos = model_config.eos_token_id

    print(f"[ume] Ume v1 chat - checkpoint {checkpoint}")
    print("[ume] commands: /help /reset /temp /topk /topp /ctx /stats /quit")

    history: List[int] = [bos]
    temperature = args.temperature
    top_k = args.top_k
    top_p = args.top_p

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            parts = line.split()
            command = parts[0].lower()
            if command in ("/quit", "/exit"):
                break
            if command == "/help":
                print(
                    "  /reset    clear the conversation context\n"
                    "  /temp N   set sampling temperature\n"
                    "  /topk N   set top-k\n"
                    "  /topp N   set top-p (0..1)\n"
                    "  /ctx      show the context usage\n"
                    "  /stats    show generation settings\n"
                    "  /quit     leave the chat"
                )
                continue
            if command == "/reset":
                history = [bos]
                print("[ume] context cleared")
                continue
            if command == "/temp" and len(parts) > 1:
                temperature = float(parts[1])
                print(f"[ume] temperature = {temperature}")
                continue
            if command == "/topk" and len(parts) > 1:
                top_k = int(parts[1])
                print(f"[ume] top_k = {top_k}")
                continue
            if command == "/topp" and len(parts) > 1:
                top_p = float(parts[1])
                print(f"[ume] top_p = {top_p}")
                continue
            if command == "/ctx":
                print(f"[ume] context tokens: {len(history)} / {model_config.max_seq_len}")
                continue
            if command == "/stats":
                print(
                    f"[ume] temperature={temperature} top_k={top_k} top_p={top_p} "
                    f"ctx={len(history)}/{model_config.max_seq_len}"
                )
                continue
            print("[ume] unknown command, try /help")
            continue

        import torch

        device = next(model.parameters()).device
        prompt_ids = tokenizer.encode(line, add_special_tokens=False).ids
        context = history + prompt_ids
        if len(context) > model_config.max_seq_len - 16:
            context = [bos] + context[-(model_config.max_seq_len - 32) :]

        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed if args.seed is not None else int(time.time()))
        with torch.no_grad():
            new_ids = model.generate(
                torch.tensor([context], dtype=torch.long, device=device),
                max_new_tokens=args.max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=args.repetition_penalty,
                generator=generator,
                stop_token_id=eos,
            ).tolist()

        reply = tokenizer.decode(new_ids, skip_special_tokens=True)
        print(reply)
        history = context + new_ids
        if len(history) > model_config.max_seq_len:
            history = [bos] + history[-model_config.max_seq_len :]

    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import numpy as np

    from ume.data import TokenShardDataset, load_manifest, manifest_shards, manifest_val_shards
    from ume.evaluate import perplexity, sample_texts
    from ume.generate import load_checkpoint_model
    from ume.tokenizer import load_tokenizer

    checkpoint = _resolve_checkpoint(args.checkpoint)
    tokenizer = load_tokenizer(_resolve_tokenizer(checkpoint))
    model, model_config = load_checkpoint_model(checkpoint)

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    manifest = load_manifest(data_dir)
    val_paths = manifest_val_shards(data_dir, manifest)
    if not val_paths:
        print("[ume] no validation shards found")
        return 1

    dataset = TokenShardDataset(
        val_paths, model_config.max_seq_len, np.dtype(manifest.get("dtype", "uint16"))
    )
    ppl = perplexity(model, dataset, batch_size=args.batch_size, batches=args.batches)
    print(f"[ume] validation perplexity: {ppl:.3f}")

    print("\n[ume] samples:")
    for item in sample_texts(model, tokenizer, seed=args.seed):
        print(f"  prompt    : {item['prompt']}")
        print(f"  completion: {item['completion'].strip()[:400]}")
        print()
    return 0


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ume",
        description="Ume v1 - pure neural English language model trained on Wikipedia.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="show environment, configs and artifacts")
    p_info.set_defaults(func=cmd_info)

    p_data = sub.add_parser("data", help="Wikipedia data pipeline")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)

    p_dl = data_sub.add_parser("download", help="download English Wikipedia parquet shards")
    p_dl.add_argument("--shards", type=int, default=6)
    p_dl.add_argument("--workers", type=int, default=4)
    p_dl.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p_dl.set_defaults(func=cmd_data_download)

    p_prep = data_sub.add_parser("prepare", help="clean, tokenise and pack the corpus")
    p_prep.add_argument("--shards", type=int, default=6)
    p_prep.add_argument("--vocab-size", type=int, default=32768)
    p_prep.add_argument("--tokens-per-shard", type=int, default=1_048_576)
    p_prep.add_argument("--val-tokens", type=int, default=1_048_576)
    p_prep.add_argument("--tokenizer-bytes", type=int, default=400_000_000)
    p_prep.add_argument("--tokenizer", default=None, help="use an existing tokenizer.json")
    p_prep.add_argument("--out-dir", default=None, help="where the token shards go")
    p_prep.add_argument("--skip-tokenizer", action="store_true")
    p_prep.add_argument("--limit-files", type=int, default=0, help="use only the first N parquet shards")
    p_prep.set_defaults(func=cmd_data_prepare)

    p_tok = sub.add_parser("tokenize", help="tokenizer utilities")
    tok_sub = p_tok.add_subparsers(dest="tokenize_command", required=True)
    p_tok_train = tok_sub.add_parser("train", help="train the byte level BPE tokenizer")
    p_tok_train.add_argument("--vocab-size", type=int, default=32768)
    p_tok_train.add_argument("--tokenizer-bytes", type=int, default=400_000_000)
    p_tok_train.set_defaults(func=cmd_tokenize_train)

    p_train = sub.add_parser("train", help="train a model")
    p_train.add_argument("--config", required=True, help="path to a YAML config")
    p_train.add_argument("--init", default=None, help="random | hf:<repo> | <checkpoint dir>")
    p_train.add_argument("--resume", default=None, help="checkpoint directory to resume from")
    p_train.add_argument("--run-name", default=None)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--micro-batch-size", type=int, default=None)
    p_train.add_argument("--grad-accum-steps", type=int, default=None)
    p_train.add_argument("--precision", default=None, choices=[None, "fp32", "bf16", "fp16"])
    p_train.add_argument("--num-threads", type=int, default=None)
    p_train.add_argument("--gradient-checkpointing", action="store_true")
    p_train.add_argument("--max-minutes", type=float, default=None, help="wall clock training budget")
    p_train.add_argument("--warmup-steps", type=int, default=None, help="explicit warmup length")
    p_train.add_argument("--max-seq-len", type=int, default=None, help="override the context length")
    p_train.add_argument("--save-interval", type=int, default=None, help="checkpoint every N steps")
    p_train.add_argument("--eval-interval", type=int, default=None, help="validation every N steps")
    p_train.add_argument("--data-dir", default=None, help="directory holding manifest.json")
    p_train.add_argument(
        "--tokenizer",
        default=None,
        help="tokenizer.json to store with the run (from-scratch runs)",
    )
    p_train.set_defaults(func=cmd_train)

    p_run = sub.add_parser("run", help="generate a single completion")
    p_run.add_argument("prompt")
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--max-new-tokens", type=int, default=200)
    p_run.add_argument("--temperature", type=float, default=0.8)
    p_run.add_argument("--top-k", type=int, default=40)
    p_run.add_argument("--top-p", type=float, default=0.95)
    p_run.add_argument("--repetition-penalty", type=float, default=1.1)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="interactive shell session")
    p_chat.add_argument("--checkpoint", default=None)
    p_chat.add_argument("--max-new-tokens", type=int, default=200)
    p_chat.add_argument("--temperature", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=40)
    p_chat.add_argument("--top-p", type=float, default=0.95)
    p_chat.add_argument("--repetition-penalty", type=float, default=1.1)
    p_chat.add_argument("--seed", type=int, default=None)
    p_chat.set_defaults(func=cmd_chat)

    p_eval = sub.add_parser("eval", help="perplexity and sample generation")
    p_eval.add_argument("--checkpoint", default=None)
    p_eval.add_argument("--batch-size", type=int, default=4)
    p_eval.add_argument("--batches", type=int, default=16)
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--data-dir", default=None, help="directory holding manifest.json")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
