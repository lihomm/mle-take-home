"""What text we embed for a company, and the model that embeds it (DESIGN.md §3.4)."""

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from similar.events import Upsert

if TYPE_CHECKING:
    from fastembed import TextEmbedding

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # chosen by eval/bakeoff.py
DIMENSIONS = 384
# fastembed's default cache is in the system temp dir, which gets cleared; keep the model next to the project.
CACHE_DIR = Path(
    os.environ.get("FASTEMBED_CACHE_PATH", Path(__file__).resolve().parent.parent / ".cache" / "fastembed")
)


def embedding_text(event: Upsert) -> tuple[str, str]:
    """Return (text, source). Source is 'description', or 'fallback' when the company has no business description."""
    if event.nature_of_business:
        return event.nature_of_business, "description"
    if event.industry:
        return f"{event.industry}. {event.company_name}", "fallback"
    return event.company_name, "fallback"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Embedder:
    """Loads the model lazily, so importing this module (e.g. in the API) costs nothing."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model: TextEmbedding | None = None

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Unit-length float32 vectors, one per text, in order."""
        if not texts:
            return []
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.model_name, cache_dir=str(CACHE_DIR))
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return list(vectors / np.where(norms == 0, 1, norms))
