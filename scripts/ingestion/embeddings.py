"""Which embedder ingestion stores vectors with, chosen per run.

The app's own embedder classes, so stored vectors always match what retrieval queries with: same
weights and, crucially, the same `version` key, which `SemanticRetrieval` filters on. A mismatch is
silent --- the query finds no rows of that version and retrieval returns nothing.

Each (model, version) pair is its own set of rows in `molecule_embeddings`, so ingesting a second
model adds to the table rather than replacing anything, and the column is an unconstrained pgvector
`Vector`, so 300-dimensional GIN, 512-dimensional Uni-Mol and 2048-dimensional CheMeleon coexist.

Batch jobs embed a whole corpus, so this asks for the GPU; the classes themselves default to the CPU
for the app, where a request-sized batch does not justify holding VRAM.
"""

from pathlib import Path

import numpy as np

from backend.app.src.rag.embeddings.base_embeddings import BaseEmbeddings, default_device

MODELS = ("unimol", "gin", "chemeleon")


def gin_pretrained(checkpoint: str) -> str | None:
    """The released start encoded in a GIN checkpoint's slug directory, or None if it is not one.

    `models/gin/gin_supervised_contextpred_lr3e-05_head3e-05_bs32_wd0.01/model.pt` -> that start. It is
    part of the stored version string, and getting it wrong is silent: retrieval asks for a version
    nothing was written under and returns no rows, which looks like a bad model rather than a typo.
    """
    slug = Path(checkpoint).parent.name
    if not slug.startswith("gin_"):
        return None
    return slug.removeprefix("gin_").split("_lr")[0] or None


def build_embedder(
    model: str, checkpoint: str | None = None, pretrained: str | None = None
) -> BaseEmbeddings:
    """The embedder named by `model`, optionally a fine-tuned checkpoint of it.

    `pretrained` is the GIN's released starting weights (contextpred, supervised_contextpred, ...). It
    is part of that embedder's version string, so a fine-tune of supervised_contextpred ingested as a
    fine-tune of contextpred would be stored under a version retrieval never asks for.
    """
    # heavy imports, only the one being used
    if model == "unimol":
        from backend.app.src.rag.embeddings.unimol_embeddings import UniMolEmbeddings

        return UniMolEmbeddings(device=default_device(), checkpoint=checkpoint)
    if model == "gin":
        from backend.app.src.rag.embeddings.gin_embeddings import GINEmbeddings

        from_slug = gin_pretrained(checkpoint) if checkpoint else None
        if pretrained and from_slug and pretrained != from_slug:
            raise ValueError(
                f"--pretrained {pretrained!r} contradicts the checkpoint's slug ({from_slug!r}); "
                "the slug is what the run was trained from"
            )
        start = pretrained or from_slug
        kwargs = {"pretrained": start} if start else {}
        return GINEmbeddings(device=default_device(), checkpoint=checkpoint, **kwargs)
    if model == "chemeleon":
        from backend.app.src.rag.embeddings.chemeleon_embeddings import ChemeleonEmbeddings

        return ChemeleonEmbeddings(device=default_device(), checkpoint=checkpoint)
    raise ValueError(f"unknown embedding model {model!r}; expected one of {MODELS}")


if __name__ == "__main__":
    for name, dim in (("gin", 300), ("chemeleon", 2048), ("unimol", 512)):
        embedder = build_embedder(name)
        vectors = embedder.embedd_batch(["CCO", "c1ccccc1"])
        assert vectors.shape == (2, dim), (name, vectors.shape)
        assert not np.allclose(vectors[0], vectors[1]), name
        print(f"{name}: {embedder.name}/{embedder.version} {vectors.shape} ok")
    # the slug supplies the start, so a forgotten --pretrained cannot store the wrong version
    ckpt = "models/gin/gin_supervised_contextpred_lr3e-05_head3e-05_bs32_wd0.01/model.pt"
    version = build_embedder("gin", checkpoint=ckpt).version
    assert version == (
        "supervised_contextpred-ft-gin_supervised_contextpred_lr3e-05_head3e-05_bs32_wd0.01"
    ), version
    assert gin_pretrained("models/gin/gin_contextpred_lr0.0001_head0.0001_bs16_wd0.01/x.pt") == "contextpred"
    assert gin_pretrained("models/chemeleon/chemeleon_lr1e-05_head1e-05_bs32_wd0.01/x.pt") is None
    try:
        build_embedder("gin", checkpoint=ckpt, pretrained="masking")
    except ValueError as error:
        assert "contradicts" in str(error), error
    else:
        raise AssertionError("a contradicting --pretrained must be refused")
    print("embeddings self-check passed")
