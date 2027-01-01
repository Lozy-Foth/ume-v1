"""Wikipedia ingestion pipeline for Ume v1.

The pipeline is: download parquet shards -> clean and filter articles ->
tokenise with the byte level BPE -> pack the token stream into fixed size
shards.  Only English Wikipedia is used and a hard ASCII ratio filter keeps
non-English text out of the corpus.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from ume.config import DataConfig
from ume.tokenizer import (
    END_OF_TEXT,
    PAD_TOKEN,
    encode_batch,
    load_tokenizer,
    tokenizer_fingerprint,
    train_byte_level_bpe,
)

# --------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FILE_RE = re.compile(r"\[\[(?:File|Image|Category|Media):[^\]]*\]\]", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
_EXTERNAL_LINK_RE = re.compile(r"\[(?:https?|ftp)://\S+\s*([^\]]*)\]")
_EDIT_MARK_RE = re.compile(
    r"\[(edit|citation needed|clarification needed|who|when|where|why|how|whom)\]", re.IGNORECASE
)
_REF_MARK_RE = re.compile(r"\[\s*\d{1,4}\s*\]")
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_HEADING_RE = re.compile(r"^\s*=+\s*[^=\n]+?\s*=+\s*$", re.MULTILINE)
_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
_LIST_BULLET_RE = re.compile(r"^\s*[*:;#]+\s*", re.MULTILINE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SPACE_RE = re.compile(r"[ \t]{2,}")

_TAIL_SECTION_RE = re.compile(
    r"^\s*=+\s*(references|external links|bibliography|sources|notes)\s*=+\s*$",
    re.IGNORECASE | re.MULTILINE,
)

#: Sections that only contain link lists and add no language signal.
_TAIL_SECTIONS = {"references", "external links", "bibliography", "sources"}


def _strip_tail_sections(text: str) -> str:
    """Drop the link-list tail sections of an article."""
    cut = len(text)
    for match in _TAIL_SECTION_RE.finditer(text):
        heading = re.sub(r"[^a-z]", "", match.group(0).lower())
        if any(name in heading for name in _TAIL_SECTIONS):
            cut = min(cut, match.start())
    return text[:cut]


def _replace_wiki_links(match: re.Match) -> str:
    target = match.group(1) or ""
    label = match.group(2)
    if label:
        return label
    return target.split("#")[0]


def clean_article(title: str, text: str) -> Optional[str]:
    """Clean one Wikipedia article.

    Returns the cleaned body or ``None`` when the article is rejected by the
    length or language filters.
    """
    if not text:
        return None
    text = _COMMENT_RE.sub(" ", text)
    text = _TABLE_RE.sub(" ", text)
    text = _strip_tail_sections(text)
    text = _FILE_RE.sub(" ", text)
    text = _WIKI_LINK_RE.sub(_replace_wiki_links, text)
    text = _EXTERNAL_LINK_RE.sub(r"\1", text)
    text = _EDIT_MARK_RE.sub(" ", text)
    text = _REF_MARK_RE.sub(" ", text)
    text = _BOLD_ITALIC_RE.sub("", text)
    text = _HEADING_RE.sub(" ", text)
    text = _LIST_BULLET_RE.sub("", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", '"')
    text = _SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()

    if len(text) < 200:
        return None
    return text


def ascii_ratio(text: str) -> float:
    """Fraction of characters that are plain ASCII."""
    if not text:
        return 0.0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return ascii_chars / len(text)


def is_english(text: str, threshold: float = 0.90) -> bool:
    """Hard language gate: only predominantly ASCII articles survive."""
    return ascii_ratio(text) >= threshold


# --------------------------------------------------------------------------
# Reading parquet shards
# --------------------------------------------------------------------------


def download_wikipedia(
    config: DataConfig,
    raw_dir: Path,
    endpoint: Optional[str] = None,
    max_workers: int = 4,
) -> List[Path]:
    """Download English Wikipedia parquet shards from the HuggingFace hub."""
    from huggingface_hub import snapshot_download

    if endpoint:
        os.environ.setdefault("HF_ENDPOINT", endpoint)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    patterns = [
        f"{config.dataset_config}/train-{index:05d}-of-041.parquet"
        for index in range(config.num_shards)
    ]
    snapshot_download(
        repo_id=config.repo_id,
        repo_type=config.repo_type,
        allow_patterns=patterns,
        local_dir=str(raw_dir),
        max_workers=max_workers,
    )
    return sorted(raw_dir.glob(f"{config.dataset_config}/*.parquet"))


def iter_articles(
    parquet_paths: Sequence[Path],
    min_chars: int = 200,
    ascii_ratio_min: float = 0.90,
    max_articles: int = 0,
    seen: Optional[set] = None,
) -> Iterator[Tuple[str, str]]:
    """Yield ``(title, body)`` pairs from the cleaned, filtered article stream."""
    seen = seen if seen is not None else set()
    produced = 0
    for path in parquet_paths:
        handle = pq.ParquetFile(path)
        for batch in handle.iter_batches(batch_size=512, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, raw_text in zip(titles, texts):
                body = clean_article(title or "", raw_text or "")
                if body is None or len(body) < min_chars:
                    continue
                if not is_english(body, ascii_ratio_min):
                    continue
                key = hash(title or "")
                if key in seen:
                    continue
                seen.add(key)
                yield (title or "Untitled", body)
                produced += 1
                if max_articles and produced >= max_articles:
                    return


def article_to_document(title: str, body: str) -> str:
    """Format one article for the language model.

    The title is kept as a prefix: it is free supervision and it anchors the
    document topic.
    """
    return f"{title}\n\n{body}"


# --------------------------------------------------------------------------
# Tokenizer training
# --------------------------------------------------------------------------


def train_tokenizer_from_wikipedia(
    parquet_paths: Sequence[Path],
    config: DataConfig,
    output_path: Path,
    max_bytes: Optional[int] = None,
) -> Path:
    """Train the byte level BPE vocabulary on a sample of Wikipedia text."""
    max_bytes = max_bytes or config.tokenizer_train_bytes
    budget = max_bytes

    def corpus() -> Iterator[str]:
        nonlocal budget
        for title, body in iter_articles(
            parquet_paths,
            min_chars=config.min_chars,
            ascii_ratio_min=config.ascii_ratio_min,
        ):
            document = article_to_document(title, body)
            yield document
            budget -= len(document)
            if budget <= 0:
                return

    tokenizer = train_byte_level_bpe(
        corpus(),
        vocab_size=config.tokenizer_vocab_size,
        output_path=output_path,
    )
    return output_path


# --------------------------------------------------------------------------
# Token shard packing
# --------------------------------------------------------------------------


@dataclass
class ShardInfo:
    path: str
    tokens: int


def pack_token_shards(
    parquet_paths: Sequence[Path],
    tokenizer_path: Path,
    config: DataConfig,
    out_dir: Path,
    val_tokens: Optional[int] = None,
) -> Dict:
    """Tokenise the corpus and pack it into fixed length uint16 shards."""
    tokenizer = load_tokenizer(tokenizer_path)
    eos_id = tokenizer.token_to_id(END_OF_TEXT)
    bos_id = eos_id
    dtype = np.uint16 if tokenizer.get_vocab_size() < 65536 else np.uint32

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_per_shard = config.tokens_per_shard
    val_tokens = config.val_tokens if val_tokens is None else val_tokens

    buffer: List[np.ndarray] = []
    buffered = 0
    shards: List[ShardInfo] = []
    val_shards: List[ShardInfo] = []
    total_tokens = 0
    total_articles = 0
    started = time.time()

    def flush(target: List[ShardInfo], prefix: str) -> None:
        nonlocal buffer, buffered
        if buffered == 0:
            return
        blob = np.concatenate(buffer)
        path = out_dir / f"{prefix}-{len(target):05d}.bin"
        blob.tofile(path)
        target.append(ShardInfo(path=str(path), tokens=int(blob.size)))
        buffer = []
        buffered = 0

    pending: List[str] = []

    def drain_shards() -> None:
        """Write complete shards out of the rolling buffer."""
        nonlocal buffer, buffered
        while buffered >= tokens_per_shard:
            blob = np.concatenate(buffer)
            head, rest = blob[:tokens_per_shard], blob[tokens_per_shard:]
            path = out_dir / f"train-{len(shards):05d}.bin"
            head.tofile(path)
            shards.append(ShardInfo(path=str(path), tokens=int(head.size)))
            buffer = [rest] if rest.size else []
            buffered = int(rest.size)

    def flush_batch() -> None:
        """Tokenise a batch of documents and append them to the stream."""
        nonlocal buffer, buffered, total_tokens, total_articles
        if not pending:
            return
        for ids in encode_batch(tokenizer, pending):
            array = np.array([bos_id] + ids + [eos_id], dtype=dtype)
            buffer.append(array)
            buffered += array.size
            total_tokens += int(array.size)
            total_articles += 1
        pending.clear()
        drain_shards()

    for title, body in iter_articles(
        parquet_paths,
        min_chars=config.min_chars,
        ascii_ratio_min=config.ascii_ratio_min,
        max_articles=config.max_articles,
    ):
        pending.append(article_to_document(title, body))
        if len(pending) >= 512:
            flush_batch()

    flush_batch()

    # The tail of the stream becomes the validation split.
    if buffer and buffered:
        blob = np.concatenate(buffer)
        take = min(val_tokens, blob.size)
        if take:
            val_path = out_dir / "val-00000.bin"
            blob[:take].tofile(val_path)
            val_shards.append(ShardInfo(path=str(val_path), tokens=int(take)))
        rest = blob[take:]
        if rest.size:
            tail_path = out_dir / f"train-{len(shards):05d}.bin"
            rest.tofile(tail_path)
            shards.append(ShardInfo(path=str(tail_path), tokens=int(rest.size)))
        buffer = []
        buffered = 0

    manifest = {
        "dataset": "wikimedia/wikipedia",
        "dataset_config": config.dataset_config,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "articles": total_articles,
        "tokens": total_tokens,
        "tokens_per_shard": tokens_per_shard,
        "dtype": np.dtype(dtype).name,
        "tokenizer": str(Path(tokenizer_path).resolve()),
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "ascii_ratio_min": config.ascii_ratio_min,
        "min_chars": config.min_chars,
        "shards": [
            {"path": str(Path(s.path).relative_to(out_dir)), "tokens": s.tokens} for s in shards
        ],
        "val_shards": [
            {"path": str(Path(s.path).relative_to(out_dir)), "tokens": s.tokens}
            for s in val_shards
        ],
        "seconds": round(time.time() - started, 1),
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return manifest


def document_ids(tokenizer, document: str) -> List[int]:
    """Encode a single document."""
    return tokenizer.encode(document, add_special_tokens=False).ids


# --------------------------------------------------------------------------
# Training dataset
# --------------------------------------------------------------------------


class TokenShardDataset:
    """Random fixed length windows over the packed token shards."""

    def __init__(
        self,
        shard_paths: Sequence[Path],
        seq_len: int,
        dtype: np.dtype = np.dtype(np.uint16),
        seed: int = 1337,
    ) -> None:
        self.seq_len = seq_len
        self.dtype = dtype
        self.seed = seed
        self.shards: List[np.ndarray] = []
        for path in shard_paths:
            self.shards.append(np.memmap(path, dtype=dtype, mode="r"))
        if not self.shards:
            raise ValueError("no token shards found")

    @property
    def num_tokens(self) -> int:
        return int(sum(int(s.size) for s in self.shards))

    def close(self) -> None:
        """Release the memory mapped shards.

        Windows refuses to delete a file that is still mapped, so the shards
        have to be closed explicitly before a temporary directory can go away.
        """
        for shard in self.shards:
            handle = getattr(shard, "_mmap", None)
            if handle is not None:
                handle.close()
        self.shards = []

    def batch(self, batch_size: int, generator: np.random.Generator) -> np.ndarray:
        """Return a ``(batch_size, seq_len + 1)`` window of token ids."""
        window = self.seq_len + 1
        out = np.empty((batch_size, window), dtype=np.int64)
        for index in range(batch_size):
            shard = self.shards[int(generator.integers(len(self.shards)))]
            limit = int(shard.size) - window
            if limit <= 0:
                raise ValueError("token shard is smaller than the requested window")
            start = int(generator.integers(limit))
            out[index] = np.asarray(shard[start : start + window], dtype=np.int64)
        return out


def load_manifest(data_dir: Path) -> Dict:
    with open(Path(data_dir) / "manifest.json", "r", encoding="utf-8") as handle:
        return json.load(handle)


def manifest_shards(data_dir: Path, manifest: Optional[Dict] = None) -> List[Path]:
    """Resolve the shard paths of a manifest against its own directory.

    The manifest stores relative paths so that a corpus packed on one machine
    can be unpacked and used on another one.
    """
    manifest = manifest or load_manifest(data_dir)
    base = Path(data_dir)
    resolved = []
    for entry in manifest["shards"]:
        path = Path(entry["path"])
        if not path.is_absolute():
            path = base / path
        resolved.append(path)
    return resolved


def manifest_val_shards(data_dir: Path, manifest: Optional[Dict] = None) -> List[Path]:
    """Resolve the validation shard paths of a manifest."""
    manifest = manifest or load_manifest(data_dir)
    base = Path(data_dir)
    resolved = []
    for entry in manifest.get("val_shards", []):
        path = Path(entry["path"])
        if not path.is_absolute():
            path = base / path
        resolved.append(path)
    return resolved
