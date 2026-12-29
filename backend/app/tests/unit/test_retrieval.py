from types import SimpleNamespace

import numpy as np
import pytest

from src.rag import RetrievalType, Retriever
from src.rag.embeddings import unimol_embeddings as unimol_module
from src.rag.embeddings.base_embeddings import BaseEmbeddings
from src.rag.embeddings.unimol_embeddings import UniMolEmbeddings
from src.rag.result_types.retrieved_molecules import RetrievedMolecule
from src.rag.retrieval import (
    FingerprintRetrieval,
    HybridRetrieval,
    SemanticRetrieval,
)
from tests.unit.conftest import FakeRetrieval, make_molecule


class _FakeEmbeddings(BaseEmbeddings):
    name, version = "fake-encoder", "v1"

    def __init__(self) -> None:
        super().__init__(device="cpu")
        self.embedded_smiles: list[str] = []

    def load(self) -> None:
        self.model = object()

    def unload(self) -> None:
        self.model = None

    def embedd(self, smiles: str) -> np.ndarray:
        self.embedded_smiles.append(smiles)
        return np.array([0.25] * 8, dtype=np.float32)


class _SentinelDB:
    def execute(self, *_args, **_kwargs) -> None:
        raise AssertionError("DB must not be queried for invalid SMILES")


class _FakeUniMolRepr:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs

    def get_repr(self, batch: list[str]) -> list[list[float]]:
        return [[float(i) for i in range(512)] for _ in batch]


class _FakeTimer:
    def __init__(self, interval: float, callback) -> None:
        self.interval, self.callback = interval, callback
        self.daemon = self.started = self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        if not self.cancelled:
            self.callback()


def _cands(*pairs: tuple[str, float]) -> FakeRetrieval:
    return FakeRetrieval([RetrievedMolecule(make_molecule(i), s) for i, s in pairs])


@pytest.fixture
def fake_unimol_env(monkeypatch: pytest.MonkeyPatch):
    models: list[_FakeUniMolRepr] = []
    timers: list[_FakeTimer] = []
    cuda = {"available": False}

    monkeypatch.setattr(
        unimol_module,
        "UniMolRepr",
        lambda **kw: models.append(_FakeUniMolRepr(**kw)) or models[-1],
    )
    monkeypatch.setattr(
        unimol_module.threading,
        "Timer",
        lambda iv, cb: timers.append(_FakeTimer(iv, cb)) or timers[-1],
    )
    monkeypatch.setattr(
        unimol_module.torch.cuda, "is_available", lambda: cuda["available"]
    )
    monkeypatch.setattr(
        unimol_module,
        "unimolSettings",
        SimpleNamespace(
            model_name="unimolv1",
            remove_hydrogens=False,
            batch_size=32,
            idle_unload_seconds=600.0,
        ),
    )
    return SimpleNamespace(models=models, timers=timers, cuda=cuda)


@pytest.mark.parametrize(
    ("retrieval_type", "with_model", "expected_cls"),
    [
        (RetrievalType.FINGERPRINT, False, FingerprintRetrieval),
        (RetrievalType.SEMANTIC, True, SemanticRetrieval),
        (RetrievalType.FUSION, True, HybridRetrieval),
    ],
)
def test_retriever_factory_creates_expected_strategy(
    retrieval_type: RetrievalType, with_model: bool, expected_cls: type
) -> None:
    model = _FakeEmbeddings() if with_model else None
    strategy = Retriever(retrieval_type, model).create_retriever(_SentinelDB())  # type: ignore[arg-type]
    assert isinstance(strategy, expected_cls)


@pytest.mark.parametrize(
    "retrieval_type", [RetrievalType.SEMANTIC, RetrievalType.FUSION]
)
def test_retriever_factory_requires_embedding_model(
    retrieval_type: RetrievalType,
) -> None:
    with pytest.raises(ValueError, match="Embedding model must be provided"):
        Retriever(retrieval_type, None)


def test_retrievers_reject_invalid_smiles_before_embedding_or_db() -> None:
    db, embeddings = _SentinelDB(), _FakeEmbeddings()
    with pytest.raises(ValueError):
        FingerprintRetrieval(db).retrieve("not_a_smiles", top_k=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SemanticRetrieval(db, embeddings).retrieve("not_a_smiles", top_k=5)  # type: ignore[arg-type]
    assert embeddings.embedded_smiles == []


def test_hybrid_stratifies_both_channels_deduplicates_and_tags_both() -> None:
    a = make_molecule("a", "c1ccccc1C")
    b = make_molecule("b", "c1ccccc1CC")
    c = make_molecule("c", "C1CCCCC1O")
    d = make_molecule("d", "C1CCCCC1CO")
    fingerprint = FakeRetrieval(
        [RetrievedMolecule(a, 0.9), RetrievedMolecule(b, 0.8)]
    )
    semantic = FakeRetrieval(
        [
            RetrievedMolecule(b, 0.95),  # overlaps structural top-2 -> tagged 'both'
            RetrievedMolecule(c, 0.85),  # distinct scaffold -> semantic slot 1
            RetrievedMolecule(d, 0.80),  # distinct scaffold -> semantic slot 2
        ]
    )

    results = HybridRetrieval(fingerprint, semantic).retrieve("c1ccccc1CCC", 2)

    assert [r.molecule.id for r in results] == ["a", "c", "b", "d"]
    assert [r.match_type for r in results] == [
        "structural",
        "semantic",
        "both",
        "semantic",
    ]
    assert results[2].fingerprint_score == pytest.approx(0.8)
    assert results[2].semantic_score == pytest.approx(0.95)
    assert results[2].score == pytest.approx(0.95)
    assert results[1].semantic_score == pytest.approx(0.85)
    assert results[1].fingerprint_score is not None and 0.0 <= results[1].fingerprint_score <= 1.0


def test_hybrid_prefers_distinct_scaffold_semantic_hits_with_fallback() -> None:
    q = "c1ccccc1CCC"
    fp1 = make_molecule("fp1", "c1ccccc1C")
    sem_same_scaf = make_molecule("same", "c1ccccc1CCCC")
    sem_diff_scaf = make_molecule("hop", "C1CCCCC1O")
    fingerprint = FakeRetrieval([RetrievedMolecule(fp1, 0.9)])
    semantic = FakeRetrieval(
        [RetrievedMolecule(sem_same_scaf, 0.95), RetrievedMolecule(sem_diff_scaf, 0.80)]
    )

    results = HybridRetrieval(fingerprint, semantic).retrieve(q, 1)

    assert [r.molecule.id for r in results] == ["fp1", "hop"]
    assert results[1].match_type == "semantic"
    assert fingerprint.calls == [(q, 1)]
    assert semantic.calls[0][1] >= 3


def test_hybrid_handles_zero_top_k_and_empty_channel_lists() -> None:
    assert HybridRetrieval(_cands(("a", 0.9)), _cands(("b", 0.8))).retrieve("CC", 0) == []
    assert HybridRetrieval(_cands(), _cands()).retrieve("CCO", top_k=5) == []
    assert [
        (r.molecule.id, r.match_type)
        for r in HybridRetrieval(_cands(("a", 0.7), ("b", 0.6)), _cands()).retrieve(
            "CCO", 5
        )
    ] == [("a", "structural"), ("b", "structural")]
    assert [
        (r.molecule.id, r.match_type)
        for r in HybridRetrieval(_cands(), _cands(("c", 0.7), ("d", 0.6))).retrieve(
            "CCO", 5
        )
    ] == [("c", "semantic"), ("d", "semantic")]


@pytest.mark.parametrize(
    ("device", "cuda_available", "expected_use_cuda"),
    [("cuda", True, True), ("cuda", False, False), ("cpu", True, False)],
)
def test_unimol_load_selects_cuda_only_when_requested_and_available(
    fake_unimol_env, device: str, cuda_available: bool, expected_use_cuda: bool
) -> None:
    fake_unimol_env.cuda["available"] = cuda_available
    model = UniMolEmbeddings(device=device).load()
    assert model is fake_unimol_env.models[0]
    assert model.init_kwargs["use_cuda"] is expected_use_cuda


def test_unimol_unload_noop_and_lazy_load_idle_reload_lifecycle(
    fake_unimol_env,
) -> None:
    embeddings = UniMolEmbeddings(device="cpu")
    embeddings.unload()
    assert embeddings.model is None and fake_unimol_env.models == []

    vec = embeddings.embedd("CCO")
    assert vec.shape == (512,) and vec.dtype == np.float32
    assert len(fake_unimol_env.models) == 1
    t1 = fake_unimol_env.timers[0]
    assert t1.daemon and t1.started and t1.interval == 600.0

    embeddings.embedd("CCC")
    assert len(fake_unimol_env.models) == 1 and t1.cancelled is True
    t2 = fake_unimol_env.timers[1]
    assert t2.started and not t2.cancelled

    t2.fire()
    assert embeddings.model is None

    embeddings.embedd("c1ccccc1")
    assert (
        len(fake_unimol_env.models) == 2
        and embeddings.model is fake_unimol_env.models[1]
    )
