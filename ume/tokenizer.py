"""Byte level BPE tokenizer for Ume v1.

The tokenizer is deliberately plain: byte level pre-tokenisation, byte level
decoding and a BPE vocabulary learned from English Wikipedia.  English only
means the vocabulary contains no dedicated language tokens - every other script
falls back to raw bytes.

When continuing pretraining from an external checkpoint the very same code
loads that checkpoint's ``tokenizer.json`` instead of training a new one, so the
vocabulary always matches the weights.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

END_OF_TEXT = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
SPECIAL_TOKENS = [END_OF_TEXT, PAD_TOKEN]


def train_byte_level_bpe(
    texts: Iterable[str],
    vocab_size: int,
    output_path: Path,
    min_frequency: int = 2,
    show_progress: bool = False,
) -> Tokenizer:
    """Train a byte level BPE vocabulary and persist it as ``tokenizer.json``."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer


def load_tokenizer(path: Path) -> Tokenizer:
    """Load a tokenizer from a ``tokenizer.json`` file."""
    return Tokenizer.from_file(str(Path(path)))


def load_tokenizer_from_hub(repo_id: str, cache_dir: Optional[Path] = None) -> Tokenizer:
    """Fetch ``tokenizer.json`` from a HuggingFace repository and load it."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=repo_id,
        filename="tokenizer.json",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Tokenizer.from_file(path)


def tokenizer_fingerprint(path: Path) -> str:
    """SHA-256 of the tokenizer file, stored in the dataset manifest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def special_token_ids(tokenizer: Tokenizer) -> dict:
    """Resolve the id of every special token used by the pipeline."""
    ids = {}
    for name in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(name)
        if token_id is None:
            raise ValueError(f"tokenizer is missing the special token {name}")
        ids[name] = token_id
    return ids


def encode_batch(tokenizer: Tokenizer, batch: List[str]) -> List[List[int]]:
    """Encode a batch of strings without adding special tokens."""
    encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
    return [encoding.ids for encoding in encodings]


def decode(tokenizer: Tokenizer, ids: List[int], skip_special: bool = True) -> str:
    """Decode token ids back into text."""
    return tokenizer.decode(ids, skip_special_tokens=skip_special)
