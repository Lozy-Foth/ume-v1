"""Ume v1 - a pure-neural English language model trained on Wikipedia.

The package is intentionally small and explicit:

* ``config``     - dataclass schemas plus YAML loading
* ``layers``     - RMSNorm / RoPE / GQA attention / SwiGLU
* ``model``      - the decoder-only transformer
* ``tokenizer``  - byte-level BPE
* ``data``       - Wikipedia ingestion and token shard packing
* ``trainer``    - training loop, checkpointing, distributed setup
* ``generate``   - KV-cached sampling
* ``evaluate``   - perplexity and sample generation
* ``cli``        - the only user facing entry point (cmd / shell)

There is deliberately no memory network, no retrieval layer and no GUI.
"""

__version__ = "1.0.0"
