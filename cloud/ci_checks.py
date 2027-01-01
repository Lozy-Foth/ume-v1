"""Repository health checks.

Fast, dataset free checks that prove the package still works.  They run in CI
and can be run locally with:

    python cloud/ci_checks.py
    python cloud/ci_checks.py --train
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ume.config import ModelConfig, TrainConfig  # noqa: E402
from ume.data import TokenShardDataset  # noqa: E402
from ume.model import UmeModel  # noqa: E402
from ume.tokenizer import decode, train_byte_level_bpe  # noqa: E402

FAILURES: list = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
    if not condition:
        FAILURES.append(name)


def check_architecture() -> None:
    model = UmeModel(
        ModelConfig(
            name="ume-0.5b",
            vocab_size=32768,
            d_model=1280,
            n_layers=24,
            n_heads=20,
            n_kv_heads=4,
            d_ff=4096,
            max_seq_len=2048,
        )
    )
    check(
        "0.5b parameter count",
        model.num_parameters() == 513_864_960,
        f"{model.num_parameters():,}",
    )
    del model


def check_forward() -> None:
    config = ModelConfig(
        name="ci",
        vocab_size=512,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=344,
        max_seq_len=64,
    )
    model = UmeModel(config).eval()
    ids = torch.randint(0, 512, (2, 16))
    with torch.no_grad():
        logits, loss = model(ids, ids)
    check(
        "forward pass",
        tuple(logits.shape) == (2, 16, 512) and bool(torch.isfinite(loss)),
        f"loss={loss.item():.4f}",
    )

    full = torch.randint(0, 512, (1, 12))
    with torch.no_grad():
        reference, _ = model(full)
    cache = [None] * config.n_layers
    with torch.no_grad():
        model(full[:, :5], cache=cache)
        cached, _ = model(full[:, 5:], cache=cache)
    diff = (cached[0, -1] - reference[0, -1]).abs().max().item()
    check("kv cache matches full forward", diff < 1e-4, f"max|diff|={diff:.2e}")

    stable = True
    for temperature, top_p in ((0.1, 0.5), (0.7, 0.95), (1.2, 1.0)):
        with torch.no_grad():
            out = model.generate(
                torch.randint(0, 512, (1, 5)),
                max_new_tokens=10,
                temperature=temperature,
                top_k=40,
                top_p=top_p,
                repetition_penalty=1.1,
                generator=torch.Generator().manual_seed(0),
            )
        stable = stable and out.numel() > 0 and bool(torch.isfinite(out.float()).all())
    check("sampling is numerically stable", stable)


def check_tokenizer() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tokenizer.json"
        corpus = ["the quick brown fox jumps over the lazy dog"] * 50 + [
            "English Wikipedia is a free encyclopedia written by volunteers."
        ] * 20
        tokenizer = train_byte_level_bpe(corpus, vocab_size=300, output_path=path)
        sentence = "English Wikipedia is a free encyclopedia written by volunteers."
        ids = tokenizer.encode(sentence, add_special_tokens=False).ids
        text = decode(tokenizer, ids)
        check("tokenizer round trip", text == sentence, repr(text[:60]))
        check(
            "special tokens present",
            tokenizer.token_to_id("<|endoftext|>") is not None
            and tokenizer.token_to_id("<|pad|>") is not None,
        )


def check_training_loop() -> None:
    from ume.trainer import build_optimizer, learning_rate_for

    with tempfile.TemporaryDirectory() as tmp:
        shard = Path(tmp) / "train-00000.bin"
        np.random.default_rng(0).integers(0, 512, size=4096, dtype=np.uint16).tofile(shard)
        config = ModelConfig(
            name="ci",
            vocab_size=512,
            d_model=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=344,
            max_seq_len=32,
        )
        model = UmeModel(config)
        dataset = TokenShardDataset([shard], 32, np.dtype(np.uint16))
        optimizer = build_optimizer(model, TrainConfig(model=config))
        generator = np.random.default_rng(1)
        losses = []
        for _ in range(3):
            window = dataset.batch(2, generator)
            x = torch.from_numpy(window[:, :-1])
            y = torch.from_numpy(window[:, 1:])
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        check(
            "three optimizer steps run",
            all(math.isfinite(value) for value in losses),
            " -> ".join(f"{value:.3f}" for value in losses),
        )
        dataset.close()

    start = learning_rate_for(0.0, 0, 20, 6e-4, 0.1)
    end = learning_rate_for(1.0, 1000, 20, 6e-4, 0.1)
    check("lr warmup start", abs(start - 6e-4 / 20) < 1e-9, f"{start:.3e}")
    check("lr cosine floor", abs(end - 6e-5) < 1e-9, f"{end:.3e}")


def check_cli() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ume", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    check(
        "cli entry point",
        result.returncode == 0 and "train" in result.stdout,
        "" if result.returncode == 0 else result.stderr[-200:],
    )


def check_cli_training() -> None:
    """Run the real command line trainer for three steps on a synthetic corpus."""
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        data_dir.mkdir(parents=True)
        shard = data_dir / "train-00000.bin"
        np.random.default_rng(0).integers(0, 512, size=8192, dtype=np.uint16).tofile(shard)
        manifest = {
            "articles": 4,
            "tokens": 8192,
            "shards": [{"path": str(shard), "tokens": 8192}],
            "val_shards": [],
            "dtype": "uint16",
        }
        with open(data_dir / "manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)

        tokenizer_path = Path(tmp) / "tokenizer.json"
        train_byte_level_bpe(
            ["the quick brown fox jumps over the lazy dog"] * 50
            + ["English Wikipedia is a free encyclopedia written by volunteers."] * 20,
            vocab_size=300,
            output_path=tokenizer_path,
        )

        config_path = Path(tmp) / "ci.yaml"
        config_path.write_text(
            "run_name: ci-check\n"
            "model:\n"
            "  name: ci-check\n"
            "  vocab_size: 512\n"
            "  d_model: 128\n"
            "  n_layers: 2\n"
            "  n_heads: 4\n"
            "  n_kv_heads: 2\n"
            "  d_ff: 344\n"
            "  max_seq_len: 32\n"
            "  tie_embeddings: true\n"
            "out_dir: " + str(Path(tmp) / "checkpoints") + "\n"
            "max_steps: 3\n"
            "micro_batch_size: 2\n"
            "grad_accum_steps: 1\n"
            "precision: fp32\n"
            "log_interval: 1\n"
            "save_interval: 0\n",
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ume",
                "train",
                "--config",
                str(config_path),
                "--data-dir",
                str(data_dir),
                "--max-steps",
                "3",
                "--tokenizer",
                str(tokenizer_path),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        ok = result.returncode == 0 and "finished" in result.stdout
        check("cli training run", ok, "" if ok else result.stdout[-300:] + result.stderr[-300:])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="also run the CLI training check")
    args = parser.parse_args()

    print("== architecture ==")
    check_architecture()
    print("== forward and sampling ==")
    check_forward()
    print("== tokenizer ==")
    check_tokenizer()
    print("== training loop ==")
    check_training_loop()
    print("== cli ==")
    check_cli()
    if args.train:
        print("== cli training ==")
        check_cli_training()

    print()
    if FAILURES:
        print("FAILURES:", ", ".join(FAILURES))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
