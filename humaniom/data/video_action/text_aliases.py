"""Sample-side text embedding aliases for Wan video-action datasets.

The executable batch contract and collator key order live in
`humaniom.data.contracts`. This module only keeps aliases accepted while
reading historical sample dictionaries.
"""

TEXT_EMBEDDING_KEYS: tuple[str, ...] = (
    "text_emb",
    "t5_text_embeddings",
    "t5_text_embedding",
)
