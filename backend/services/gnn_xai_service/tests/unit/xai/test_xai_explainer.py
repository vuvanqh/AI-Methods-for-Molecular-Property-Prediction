"""Unit tests for input-level `IntegratedGradientsExplainer` axioms, edge projection, step convergence, and guards."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from rdkit import Chem

from src.exceptions import ModelInferenceError
from src.gnn_models.gnn_interface import GNNPredictor
from src.xai.gradient_utils import make_input_forward_func
from src.xai.integrated_gradients import IntegratedGradientsExplainer


class _BaseStubPredictor(GNNPredictor):
    """Shared `build_mol_graph` and `build_batch_mol_graph` plumbing for stub predictors."""

    def __init__(
        self,
        atom_features: torch.Tensor,
        bond_features: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self._atom_features = atom_features
        self._bond_features = (
            bond_features
            if bond_features is not None
            else torch.zeros((0, 2), dtype=torch.float32)
        )
        self._edge_index = (
            edge_index
            if edge_index is not None
            else torch.zeros((2, 0), dtype=torch.long)
        )

    def predict(self, mol: Chem.Mol) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def build_mol_graph(self, mol: Chem.Mol) -> Any:
        return SimpleNamespace(
            V=self._atom_features,
            E=self._bond_features,
            edge_index=self._edge_index,
        )

    def build_batch_mol_graph(self, mol_graphs: Sequence[Any]) -> Any:
        return SimpleNamespace(
            batch_size=len(mol_graphs),
            n_atoms=self._atom_features.shape[0],
            n_edges=self._bond_features.shape[0],
            V=None,
            E=None,
        )


class _LinearPredictorStub(_BaseStubPredictor):
    """Differentiable linear predictor over atom and bond features with 50/50 edge projection."""

    def __init__(
        self,
        atom_features: torch.Tensor,
        bond_features: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        num_targets: int = 2,
    ) -> None:
        super().__init__(atom_features, bond_features, edge_index)
        self.num_targets = num_targets

    def forward(self, batch_graph: Any) -> torch.Tensor:
        v = batch_graph.V.reshape(
            batch_graph.batch_size, batch_graph.n_atoms, batch_graph.V.shape[-1]
        )
        e = batch_graph.E.reshape(
            batch_graph.batch_size, batch_graph.n_edges, batch_graph.E.shape[-1]
        )
        total = v.sum(dim=(1, 2)) + e.sum(dim=(1, 2))
        return torch.stack(
            [((-1.0) ** k) * (k + 1.0) * total for k in range(self.num_targets)], dim=-1
        )


class _NonlinearPredictorStub(_BaseStubPredictor):
    """Differentiable non-polynomial predictor for completeness, dummy-atom, and step convergence."""

    def forward(self, batch_graph: Any) -> torch.Tensor:
        v = batch_graph.V.reshape(
            batch_graph.batch_size, batch_graph.n_atoms, batch_graph.V.shape[-1]
        )
        e = batch_graph.E.reshape(
            batch_graph.batch_size, batch_graph.n_edges, batch_graph.E.shape[-1]
        )
        t0 = (torch.exp(v[:, :, 0]) + torch.tanh(2.5 * v[:, :, 1])).sum(
            dim=1
        ) + torch.sin(e[:, :, 0]).sum(dim=1)
        t1 = (torch.sigmoid(4.0 * v[:, :, 0]) * torch.exp(-1.5 * v[:, :, 1])).sum(
            dim=1
        ) + (e[:, :, 1] ** 2).sum(dim=1)
        return torch.stack([t0, t1], dim=-1)


class _FaultyValuePredictorStub(_BaseStubPredictor):
    """Predictor stub that injects a chosen non-finite scalar (`nan` or `inf`) into logits."""

    def __init__(self, faulty_scalar: float) -> None:
        super().__init__(torch.ones((3, 2), dtype=torch.float32))
        self.faulty_scalar = faulty_scalar

    def forward(self, batch_graph: Any) -> torch.Tensor:
        v = batch_graph.V.reshape(
            batch_graph.batch_size, batch_graph.n_atoms, batch_graph.V.shape[-1]
        )
        e = batch_graph.E.reshape(
            batch_graph.batch_size, batch_graph.n_edges, batch_graph.E.shape[-1]
        )
        total = (v * self.faulty_scalar).sum(dim=(1, 2)) + e.sum(dim=(1, 2))
        return total.unsqueeze(-1)


def test_computes_exact_per_atom_scores_for_linear_model_with_bonds() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    atom_features = torch.tensor(
        [[1.0, 2.0], [0.0, 0.0], [-1.0, 0.5]], dtype=torch.float32
    )
    # Two directed edges between atom 0 and atom 2, each with feature sum 2.0 -> +1.0 on atom 0 and atom 2 per edge
    bond_features = torch.tensor([[1.0, 1.0], [0.5, 1.5]], dtype=torch.float32)
    edge_index = torch.tensor([[0, 2], [2, 0]], dtype=torch.long)

    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(atom_features, bond_features, edge_index, num_targets=3),
        steps=20,
    )
    scores = torch.tensor(explainer.explain(mol, num_targets=3))

    # Atom base sums [3.0, 0.0, -0.5] + 50/50 bond projection [2.0, 0.0, 2.0] = [5.0, 0.0, 1.5]
    expected = torch.tensor(
        [[5.0, 0.0, 1.5], [-10.0, 0.0, -3.0], [15.0, 0.0, 4.5]], dtype=torch.float32
    )
    torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-5)


def test_satisfies_completeness_dummy_and_step_convergence_on_nonlinear_model() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    atom_features = torch.tensor(
        [[1.8, -1.2], [0.2, -0.3], [-1.5, 1.4]], dtype=torch.float32
    )
    bond_features = torch.tensor([[0.6, -0.4], [-0.2, 0.8]], dtype=torch.float32)
    # Edges only touch atoms 0 and 2, leaving atom 1 equal to baseline -> dummy atom gets 0 attribution
    edge_index = torch.tensor([[0, 2], [2, 0]], dtype=torch.long)
    atom_baseline = torch.tensor([0.2, -0.3], dtype=torch.float32)
    bond_baseline = torch.tensor([0.1, 0.1], dtype=torch.float32)

    predictor = _NonlinearPredictorStub(atom_features, bond_features, edge_index)
    mol_graph = predictor.build_mol_graph(mol)
    forward_func = make_input_forward_func(predictor, mol_graph)
    v_in, e_in = atom_features.unsqueeze(0), bond_features.unsqueeze(0)
    v_base = atom_baseline.expand_as(v_in)
    e_base = bond_baseline.expand_as(e_in)
    delta_f = (forward_func(v_in, e_in) - forward_func(v_base, e_base)).squeeze(0)

    coarse = torch.tensor(
        IntegratedGradientsExplainer(
            predictor,
            steps=2,
            atom_baseline_vector=atom_baseline,
            bond_baseline_vector=bond_baseline,
        ).explain(mol, 2)
    )
    fine = torch.tensor(
        IntegratedGradientsExplainer(
            predictor,
            steps=50,
            atom_baseline_vector=atom_baseline,
            bond_baseline_vector=bond_baseline,
        ).explain(mol, 2)
    )

    coarse_err = (coarse.sum(dim=1) - delta_f).abs().max().item()
    fine_err = (fine.sum(dim=1) - delta_f).abs().max().item()
    assert coarse_err > 1e-3
    assert fine_err < coarse_err
    torch.testing.assert_close(fine.sum(dim=1), delta_f, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        fine[:, 1], torch.zeros((2,), dtype=torch.float32), atol=1e-6, rtol=0.0
    )


def test_works_inside_torch_no_grad_and_preserves_input() -> None:
    mol = Chem.MolFromSmiles("CC")
    assert mol is not None
    atom_features = torch.tensor([[1.0, -0.5], [2.0, 0.25]], dtype=torch.float32)
    snapshot = atom_features.clone()
    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(atom_features, num_targets=2), steps=15
    )

    scores_normal = explainer.explain(mol, num_targets=2)
    with torch.no_grad():
        scores_no_grad = explainer.explain(mol, num_targets=2)

    assert scores_no_grad == scores_normal
    assert torch.equal(atom_features, snapshot) and atom_features.requires_grad is False


def test_preserves_dimensions_at_minimal_squeeze_boundary() -> None:
    mol = Chem.MolFromSmiles("C")
    assert mol is not None
    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(torch.tensor([[2.5]], dtype=torch.float32), num_targets=1),
        steps=1,
    )

    scores = explainer.explain(mol, 1)

    assert len(scores) == 1 and len(scores[0]) == 1
    assert scores[0][0] == pytest.approx(2.5, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize(
    ("bad_mol", "num_targets"),
    [(None, 2), ("CCO", 2), (Chem.MolFromSmiles("CCO"), 0)],
)
def test_rejects_invalid_inputs(bad_mol: object, num_targets: int) -> None:
    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(torch.ones((3, 2), dtype=torch.float32), num_targets=2),
        steps=5,
    )

    with pytest.raises(ModelInferenceError):
        explainer.explain(bad_mol, num_targets=num_targets)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_atom_features",
    [torch.ones(3), torch.ones((0, 2))],
)
def test_rejects_invalid_featurized_atom_shapes(
    bad_atom_features: torch.Tensor,
) -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(bad_atom_features, num_targets=1), steps=5
    )

    with pytest.raises(ModelInferenceError):
        explainer.explain(mol, num_targets=1)


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf")])
def test_rejects_non_finite_input_features(non_finite: float) -> None:
    mol = Chem.MolFromSmiles("CC")
    assert mol is not None
    atom_features = torch.tensor([[non_finite, 1.0], [1.0, 1.0]], dtype=torch.float32)
    explainer = IntegratedGradientsExplainer(
        _LinearPredictorStub(atom_features, num_targets=1), steps=5
    )

    with pytest.raises(ModelInferenceError):
        explainer.explain(mol, num_targets=1)


@pytest.mark.parametrize("faulty_scalar", [float("nan"), float("inf")])
def test_rejects_non_finite_output_attributions(faulty_scalar: float) -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None
    explainer = IntegratedGradientsExplainer(
        _FaultyValuePredictorStub(faulty_scalar), steps=5
    )

    with pytest.raises(ModelInferenceError):
        explainer.explain(mol, num_targets=1)


@pytest.mark.parametrize(
    ("steps", "internal_batch_size"),
    [(0, None), (-5, None), (10, 0), (10, -2)],
)
def test_rejects_non_positive_steps_or_batch_size(
    steps: int, internal_batch_size: int | None
) -> None:
    stub = _LinearPredictorStub(torch.ones((2, 2), dtype=torch.float32))
    with pytest.raises(ValueError):
        IntegratedGradientsExplainer(
            predictor=stub,
            steps=steps,
            internal_batch_size=internal_batch_size,
        )
