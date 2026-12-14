from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy.dialects import postgresql

from src.rag import Retriever
from src.rag.embeddings import unimol_embeddings as unimol_module
from src.rag.embeddings.base_embeddings import BaseEmbeddings
from src.rag.embeddings.unimol_embeddings import UniMolEmbeddings
from src.rag.result_types.retrieved_molecules import RetrievedMolecule
from src.rag.retrieval import (
    FingerprintRetrieval,
    HybridRetrieval,
    Retrieval,
    SemanticRetrieval,
    hybrid_retrieval,
)
from src.rag.retrieval_type import RetrievalType


def mol(mol_id: str, smiles: str = "CC") -> SimpleNamespace:
    return SimpleNamespace(id=mol_id, standardized_smiles=smiles)


def fake_db(rows: list[tuple]) -> MagicMock:
    db = MagicMock()
    db.execute.return_value.all.return_value = rows
    return db


class FakeRetrieval(Retrieval):
    def __init__(self, results: list[RetrievedMolecule]):
        self.results = results
        self.requested_k = None

    def retrieve(self, smiles: str, top_k: int) -> list[RetrievedMolecule]:
        self.requested_k = top_k
        return self.results[:top_k]


class FakeEmbeddings(BaseEmbeddings):
    name = "fake"
    version = "1"

    def load(self):
        pass

    def unload(self):
        pass

    def embedd(self, smiles: str) -> np.ndarray:
        return np.zeros(512, dtype=np.float32)


@pytest.fixture
def fake_unimol(monkeypatch):
    model = MagicMock()
    model.get_repr.return_value = [[0.0] * 512]
    monkeypatch.setattr(unimol_module, "UniMolRepr", MagicMock(return_value=model))
    monkeypatch.setattr(
        unimol_module,
        "unimolSettings",
        SimpleNamespace(
            model_name="unimolv1",
            remove_hydrogens=False,
            batch_size=32,
            idle_unload_seconds=0.01,
        ),
    )


def test_hybrid_stratifies_both_channels_deduplicates_and_tags_both():
    a = mol("a", "c1ccccc1C")
    b = mol("b", "c1ccccc1CC")
    c = mol("c", "C1CCCCC1O")
    d = mol("d", "C1CCCCC1CO")
    fingerprint = FakeRetrieval([RetrievedMolecule(a, 0.9), RetrievedMolecule(b, 0.8)])
    semantic = FakeRetrieval(
        [
            RetrievedMolecule(b, 0.95),  # overlaps structural top-2 -> tagged 'both'
            RetrievedMolecule(c, 0.85),  # distinct scaffold -> semantic slot 1
            RetrievedMolecule(d, 0.80),  # distinct scaffold -> semantic slot 2 (backfilled)
        ]
    )

    results = HybridRetrieval(fingerprint, semantic).retrieve("c1ccccc1CCC", 2)

    # Interleaved: [fp1(a), sem1(c), fp2(b, both), sem2(d)] -> 2 structural + 2 distinct semantic
    assert [r.molecule.id for r in results] == ["a", "c", "b", "d"]
    assert [r.match_type for r in results] == ["structural", "semantic", "both", "semantic"]
    # Overlap molecule 'b' carries both scores without halving
    assert results[2].fingerprint_score == pytest.approx(0.8)
    assert results[2].semantic_score == pytest.approx(0.95)
    assert results[2].score == pytest.approx(0.95)
    # Semantic-only hits compute exact RDKit Tanimoto against query
    assert results[1].semantic_score == pytest.approx(0.85)
    assert results[1].fingerprint_score is not None and 0.0 <= results[1].fingerprint_score <= 1.0


def test_hybrid_prefers_distinct_scaffold_semantic_hits_with_fallback():
    q = "c1ccccc1CCC"
    fp1 = mol("fp1", "c1ccccc1C")  # benzene scaffold (same as query)
    sem_same_scaf = mol("same", "c1ccccc1CCCC")  # benzene scaffold
    sem_diff_scaf = mol("hop", "C1CCCCC1O")  # cyclohexane scaffold (scaffold hop)
    fingerprint = FakeRetrieval([RetrievedMolecule(fp1, 0.9)])
    semantic = FakeRetrieval(
        [RetrievedMolecule(sem_same_scaf, 0.95), RetrievedMolecule(sem_diff_scaf, 0.80)]
    )

    results = HybridRetrieval(fingerprint, semantic).retrieve(q, 1)

    assert [r.molecule.id for r in results] == ["fp1", "hop"]
    assert results[1].match_type == "semantic"
    assert fingerprint.requested_k == 1
    assert semantic.requested_k >= 3


@pytest.mark.parametrize(
    "make_retriever",
    [
        FingerprintRetrieval,
        lambda db: SemanticRetrieval(db, FakeEmbeddings()),
    ],
    ids=["fingerprint", "semantic"],
)
def test_retrievers_exclude_the_input_molecule(make_retriever):
    db = fake_db([(mol("b", "CCC"), 0.4)])

    results = make_retriever(db).retrieve("OCC", 5)

    compiled = db.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "molecules.standardized_smiles !=" in str(compiled)
    assert "CCO" in [v for v in compiled.params.values() if isinstance(v, str)]
    assert results[0].score == 0.4


def test_create_retriever_fingerprint_needs_no_model():
    retriever = Retriever(RetrievalType.FINGERPRINT).create_retriever(MagicMock())

    assert isinstance(retriever, FingerprintRetrieval)


@pytest.mark.parametrize(
    "retrieval_type", [RetrievalType.SEMANTIC, RetrievalType.FUSION]
)
def test_retriever_requires_model(retrieval_type):
    with pytest.raises(ValueError):
        Retriever(retrieval_type)


@pytest.mark.parametrize(
    ("retrieval_type", "expected"),
    [
        (RetrievalType.SEMANTIC, SemanticRetrieval),
        (RetrievalType.FUSION, HybridRetrieval),
    ],
)
def test_create_retriever_returns_matching_strategy(retrieval_type, expected):
    retriever = Retriever(retrieval_type, FakeEmbeddings()).create_retriever(
        MagicMock()
    )

    assert isinstance(retriever, expected)


@pytest.mark.usefixtures("fake_unimol")
def test_embedd_returns_flat_vector_and_unloads_when_idle():
    embeddings = UniMolEmbeddings(device="cpu")

    vector = embeddings.embedd("CCO")
    assert vector.shape == (512,)

    embeddings._unload_timer.join()
    assert embeddings.model is None


@pytest.mark.usefixtures("fake_unimol")
def test_new_embedding_cancels_previous_unload_timer():
    embeddings = UniMolEmbeddings(device="cpu")

    embeddings.embedd("CCO")
    first_timer = embeddings._unload_timer
    embeddings.embedd("CCC")

    assert embeddings._unload_timer is not first_timer
    assert first_timer.finished.is_set()
    embeddings._unload_timer.join()
