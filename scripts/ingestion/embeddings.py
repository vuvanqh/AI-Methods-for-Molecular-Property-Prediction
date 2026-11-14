import numpy as np

from backend.app.src.rag.embeddings.unimol_embeddings import (
    unimol_embeddings as _embedder,
)

# the app's own embedder, so stored vectors always match what retrieval queries with
# (same weights and version key; UNIMOL_CHECKPOINT in .env switches both to a fine-tuned model)
EMBEDDING_MODEL = _embedder.name
EMBEDDING_MODEL_VERSION = _embedder.version


def unimol_embeddings(smiles: list[str]) -> np.ndarray:
    """
    Shape (len(smiles), 512) for unimolv1.
    """
    return _embedder.embedd_batch(smiles)


if __name__ == "__main__":
    vectors = unimol_embeddings(["CCO", "c1ccccc1"])
    assert vectors.shape == (2, 512), vectors.shape
    assert not np.allclose(vectors[0], vectors[1])
    print("embeddings self-check passed")
