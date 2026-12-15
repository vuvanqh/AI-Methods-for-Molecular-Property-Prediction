"""Unit tests for `CheMeleon` predictor contract, threshold boundaries, gradients, and invariant guards."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from src.config import (
    BINARY_PREDICTION_THRESHOLDS,
    CHECKPOINT_PATH,
    TASKS,
    TASKS_NUMBER,
)
from src.exceptions import ModelInferenceError
from src.gnn_models.chemeleon import CheMeleon, load_train_mean_baselines
from src.xai.gradient_utils import make_input_forward_func


@pytest.fixture(scope="module")
def gnn_predictor() -> CheMeleon:
    return CheMeleon(
        n_tasks=TASKS_NUMBER,
        device=torch.device("cpu"),
        thresholds=[BINARY_PREDICTION_THRESHOLDS[task] for task in TASKS],
        checkpoint_path=CHECKPOINT_PATH,
    )


@pytest.fixture
def isolated_predictor() -> CheMeleon:
    """Freshly initialized 18-task `CheMeleon` (no checkpoint load) for mutation/guard tests."""
    torch.manual_seed(7)
    return CheMeleon(
        n_tasks=TASKS_NUMBER,
        device=torch.device("cpu"),
        thresholds=[0.5] * TASKS_NUMBER,
        checkpoint_path=None,
    )


def test_binary_thresholds_cover_exact_tasks_in_unit_interval() -> None:
    assert set(BINARY_PREDICTION_THRESHOLDS.keys()) == set(TASKS)
    for task, threshold in BINARY_PREDICTION_THRESHOLDS.items():
        assert isinstance(threshold, float), f"Threshold for {task} must be float"
        assert math.isfinite(threshold), f"Threshold for {task} must be finite"
        assert 0.0 <= threshold <= 1.0, (
            f"Threshold for {task} out of [0, 1]: {threshold}"
        )


def test_train_mean_baselines_have_expected_feature_dimensions() -> None:
    atom_mean, bond_mean = load_train_mean_baselines()
    assert atom_mean.shape == (72,) and torch.isfinite(atom_mean).all()
    assert bond_mean.shape == (14,) and torch.isfinite(bond_mean).all()


@pytest.mark.parametrize(
    ("smiles", "expected_atoms"),
    [
        ("CC", 2),
        ("CCO.[Na+]", 4),
        ("O=P(O)(O)c1ccc(Br)cc1", 11),
        ("FC(F)(F)S(=O)(=O)NCC[NH3+].[Cl-]", 12),
    ],
)
def test_predict_and_build_mol_graph_return_valid_contract(
    gnn_predictor: CheMeleon, smiles: str, expected_atoms: int
) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert gnn_predictor.model.training is False

    mol_graph = gnn_predictor.build_mol_graph(mol)
    assert mol_graph.V.shape == (expected_atoms, 72)
    assert mol_graph.E.ndim == 2 and mol_graph.E.shape[1] == 14
    assert mol_graph.edge_index.shape == (2, mol_graph.E.shape[0])
    assert np.isfinite(mol_graph.V).all() and np.isfinite(mol_graph.E).all()

    result = gnn_predictor.predict(mol)

    assert set(result.keys()) == {"probabilities", "predictions"}
    probs, preds = result["probabilities"], result["predictions"]
    thresholds = torch.tensor(
        [BINARY_PREDICTION_THRESHOLDS[task] for task in TASKS],
        dtype=probs.dtype,
        device=probs.device,
    )
    assert probs.shape == (TASKS_NUMBER,) and preds.shape == (TASKS_NUMBER,)
    assert torch.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
    assert torch.equal(preds, (probs > thresholds).int())


def test_threshold_uses_strict_greater_than_at_exact_boundaries() -> None:
    """Verify `prob < t -> 0`, `prob == t -> 0`, `prob > t -> 1`, and `0.0`/`1.0` thresholds unmocked."""
    thresholds = [0.5, 0.5, 0.5, 0.0, 1.0] + [0.5] * (TASKS_NUMBER - 5)
    predictor = CheMeleon(
        n_tasks=TASKS_NUMBER,
        device=torch.device("cpu"),
        thresholds=thresholds,
        checkpoint_path=None,
    )
    tox21_final_linear = predictor.model.predictor.ffn.branches[0][-1]
    assert isinstance(tox21_final_linear, torch.nn.Linear)
    with torch.no_grad():
        tox21_final_linear.weight.zero_()
        tox21_final_linear.bias.zero_()
        tox21_final_linear.bias[:5].copy_(
            torch.tensor([-1e-4, 0.0, 1e-4, -100.0, 100.0], dtype=torch.float32)
        )
    mol = Chem.MolFromSmiles("CC")
    assert mol is not None

    result = predictor.predict(mol)
    probs = result["probabilities"]

    assert probs[0].item() < 0.5
    assert probs[1].item() == 0.5
    assert probs[2].item() > 0.5
    assert probs[3].item() == 0.0
    assert probs[4].item() == 1.0
    assert torch.equal(
        result["predictions"][:5].cpu(),
        torch.tensor([0, 0, 1, 0, 0], dtype=torch.int32),
    )


def test_predict_is_deterministic(gnn_predictor: CheMeleon) -> None:
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    assert mol is not None

    first, second = gnn_predictor.predict(mol), gnn_predictor.predict(mol)

    torch.testing.assert_close(first["probabilities"], second["probabilities"])
    torch.testing.assert_close(first["predictions"], second["predictions"])


def test_predict_returns_outputs_without_autograd_graph(
    gnn_predictor: CheMeleon,
) -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None

    result = gnn_predictor.predict(mol)

    assert result["probabilities"].requires_grad is False
    assert result["predictions"].requires_grad is False


@pytest.mark.parametrize(
    ("n_tasks", "thresholds"),
    [
        (0, []),
        (-1, [0.5]),
        (TASKS_NUMBER, [0.5]),
        (TASKS_NUMBER, [0.5] * (TASKS_NUMBER + 1)),
        (5, [0.5] * 5),
    ],
)
def test_rejects_invalid_n_tasks_or_mismatched_thresholds(
    n_tasks: int,
    thresholds: list[float],
) -> None:
    with pytest.raises(ValueError):
        CheMeleon(
            n_tasks=n_tasks,
            device=torch.device("cpu"),
            thresholds=thresholds,
            checkpoint_path=None,
        )


def test_input_forward_func_matches_predict_and_supports_gradients(
    gnn_predictor: CheMeleon,
) -> None:
    mol = Chem.MolFromSmiles("CC(C)O")
    assert mol is not None

    prediction = gnn_predictor.predict(mol)
    mol_graph = gnn_predictor.build_mol_graph(mol)
    v_with_grad = (
        torch.as_tensor(mol_graph.V, dtype=torch.float32, device=gnn_predictor.device)
        .unsqueeze(0)
        .requires_grad_(True)
    )
    e_with_grad = (
        torch.as_tensor(mol_graph.E, dtype=torch.float32, device=gnn_predictor.device)
        .unsqueeze(0)
        .requires_grad_(True)
    )

    forward_func = make_input_forward_func(gnn_predictor, mol_graph)
    logits = forward_func(v_with_grad, e_with_grad)

    assert logits.shape == (1, TASKS_NUMBER)
    assert torch.isfinite(logits).all() and logits.requires_grad is True
    torch.testing.assert_close(
        logits.sigmoid().squeeze(0), prediction["probabilities"], rtol=1e-5, atol=1e-6
    )

    logits.sum().backward()
    assert v_with_grad.grad is not None and e_with_grad.grad is not None
    assert v_with_grad.grad.shape == v_with_grad.shape
    assert e_with_grad.grad.shape == e_with_grad.shape
    assert torch.isfinite(v_with_grad.grad).all()
    assert torch.isfinite(e_with_grad.grad).all()
    assert v_with_grad.grad.abs().sum() > 0
    assert e_with_grad.grad.abs().sum() > 0


def test_rejects_none_and_empty_molecules(gnn_predictor: CheMeleon) -> None:
    with pytest.raises(ModelInferenceError):
        gnn_predictor.predict(None)  # type: ignore[arg-type]
    with pytest.raises(ModelInferenceError):
        gnn_predictor.predict(Chem.Mol())


def test_raises_when_featurizer_returns_none(
    monkeypatch: pytest.MonkeyPatch, isolated_predictor: CheMeleon
) -> None:
    monkeypatch.setattr(isolated_predictor, "featurizer", lambda _mol: None)
    mol = Chem.MolFromSmiles("CC")
    assert mol is not None

    with pytest.raises(ModelInferenceError):
        isolated_predictor.predict(mol)


@pytest.mark.parametrize(
    "bad_mol_graph",
    [
        SimpleNamespace(
            V=np.ones((3,), dtype=np.float32),
            E=np.ones((2, 14), dtype=np.float32),
            edge_index=np.zeros((2, 2), dtype=np.int64),
        ),
        SimpleNamespace(
            V=np.ones((2, 72), dtype=np.float32),
            E=np.ones((2, 14), dtype=np.float32),
            edge_index=np.zeros((2, 2), dtype=np.int64),
        ),
        SimpleNamespace(
            V=np.array([[np.nan] * 72, [1.0] * 72, [1.0] * 72], dtype=np.float32),
            E=np.ones((4, 14), dtype=np.float32),
            edge_index=np.zeros((2, 4), dtype=np.int64),
        ),
        SimpleNamespace(
            V=np.ones((3, 72), dtype=np.float32),
            E=np.array([[np.inf] * 14], dtype=np.float32),
            edge_index=np.zeros((2, 1), dtype=np.int64),
        ),
    ],
)
def test_rejects_invalid_featurized_tensors(
    monkeypatch: pytest.MonkeyPatch,
    isolated_predictor: CheMeleon,
    bad_mol_graph: SimpleNamespace,
) -> None:
    monkeypatch.setattr(isolated_predictor, "featurizer", lambda _mol: bad_mol_graph)
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None

    with pytest.raises(ModelInferenceError):
        isolated_predictor.predict(mol)


@pytest.mark.parametrize(
    "bad_logits",
    [
        torch.zeros((TASKS_NUMBER,)),
        torch.zeros((2, TASKS_NUMBER)),
        torch.zeros((1, TASKS_NUMBER - 1)),
        torch.cat(
            [torch.tensor([[float("nan")]]), torch.zeros((1, TASKS_NUMBER - 1))], dim=1
        ),
        torch.cat(
            [torch.tensor([[float("inf")]]), torch.zeros((1, TASKS_NUMBER - 1))], dim=1
        ),
    ],
)
def test_rejects_invalid_logits(
    monkeypatch: pytest.MonkeyPatch,
    isolated_predictor: CheMeleon,
    bad_logits: torch.Tensor,
) -> None:
    monkeypatch.setattr(
        isolated_predictor.model.predictor.ffn,
        "forward",
        lambda *_a, **_kw: bad_logits,
    )
    mol = Chem.MolFromSmiles("CC")
    assert mol is not None

    with pytest.raises(ModelInferenceError):
        isolated_predictor.predict(mol)
