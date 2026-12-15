import pytest
import torch
from rdkit import Chem

from src.config import TASKS_NUMBER
from src.gnn_models.chemeleon import CheMeleon
from src.xai.gradient_utils import make_input_forward_func
from src.xai.integrated_gradients import IntegratedGradientsExplainer


def test_chemeleon_and_ig_satisfy_completeness_axiom_with_production_steps(
    real_chemeleon: CheMeleon,
    train_mean_baselines: tuple[torch.Tensor, torch.Tensor],
    production_ig_explainer: IntegratedGradientsExplainer,
) -> None:
    """Input IG attributions sum to F(V, E) - F(V_mean, E_mean) per task without mutating model state."""
    mol = Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1")
    assert mol is not None

    state_before = {
        name: tensor.detach().clone()
        for name, tensor in real_chemeleon.model.state_dict().items()
    }

    attributions = production_ig_explainer.explain(mol, TASKS_NUMBER)

    mol_graph = real_chemeleon.build_mol_graph(mol)
    atom_mean, bond_mean = train_mean_baselines
    v_in = torch.as_tensor(
        mol_graph.V, dtype=torch.float32, device=real_chemeleon.device
    ).unsqueeze(0)
    e_in = torch.as_tensor(
        mol_graph.E, dtype=torch.float32, device=real_chemeleon.device
    ).unsqueeze(0)
    v_base = atom_mean.to(device=v_in.device, dtype=v_in.dtype).expand_as(v_in)
    e_base = bond_mean.to(device=e_in.device, dtype=e_in.dtype).expand_as(e_in)

    forward_func = make_input_forward_func(real_chemeleon, mol_graph)
    with torch.no_grad():
        fx = forward_func(v_in, e_in).squeeze(0)
        f0 = forward_func(v_base, e_base).squeeze(0)
    expected_deltas = (fx - f0).tolist()

    assert len(attributions) == TASKS_NUMBER
    attribution_sums = [sum(scores) for scores in attributions]
    assert all(abs(total) > 1e-6 for total in attribution_sums)
    for task_idx in range(TASKS_NUMBER):
        assert attribution_sums[task_idx] == pytest.approx(
            expected_deltas[task_idx], rel=0.08, abs=1e-3
        )

    assert real_chemeleon.model.training is False
    assert all(param.grad is None for param in real_chemeleon.model.parameters())
    assert all(
        torch.equal(tensor, state_before[name])
        for name, tensor in real_chemeleon.model.state_dict().items()
    )


def test_chemeleon_predict_matches_native_mpnn_forward(
    real_chemeleon: CheMeleon,
) -> None:
    """`CheMeleon.predict` matches native `MPNN.forward` probabilities."""
    mol = Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1")
    assert mol is not None

    probs = real_chemeleon.predict(mol)["probabilities"].detach()
    batch_graph = real_chemeleon.build_batch_mol_graph(
        [real_chemeleon.build_mol_graph(mol)]
    )
    with torch.no_grad():
        native_probs = real_chemeleon.model(batch_graph).squeeze(0)

    assert probs.shape == (TASKS_NUMBER,)
    torch.testing.assert_close(probs, native_probs, rtol=1e-6, atol=1e-6)


def test_chemeleon_and_ig_are_permutation_equivariant_under_atom_renumbering(
    real_chemeleon: CheMeleon,
    fast_ig_explainer: IntegratedGradientsExplainer,
) -> None:
    """Reversing atom indices preserves chiral predictions and permutes IG attributions identically."""
    mol_orig = Chem.MolFromSmiles("C[C@H](O)Cl")
    assert mol_orig is not None

    perm = list(reversed(range(mol_orig.GetNumAtoms())))
    mol_renum = Chem.RenumberAtoms(mol_orig, perm)

    pred_orig = real_chemeleon.predict(mol_orig)
    pred_renum = real_chemeleon.predict(mol_renum)

    torch.testing.assert_close(
        pred_orig["probabilities"], pred_renum["probabilities"], rtol=1e-4, atol=1e-6
    )
    assert torch.equal(pred_orig["predictions"], pred_renum["predictions"])

    attr_orig = torch.tensor(
        fast_ig_explainer.explain(mol_orig, TASKS_NUMBER),
        dtype=torch.float32,
    )
    attr_renum = torch.tensor(
        fast_ig_explainer.explain(mol_renum, TASKS_NUMBER),
        dtype=torch.float32,
    )
    torch.testing.assert_close(attr_renum, attr_orig[:, perm], rtol=1e-4, atol=1e-5)


def test_chemeleon_and_ig_produce_nontrivial_distinct_outputs_for_different_structures(
    real_chemeleon: CheMeleon,
    fast_ig_explainer: IntegratedGradientsExplainer,
) -> None:
    """Distinct structures yield distinct probabilities and non-degenerate per-atom IG spread on every task."""
    mol_ethanol = Chem.MolFromSmiles("CCO")
    mol_nitro = Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1")
    assert mol_ethanol is not None and mol_nitro is not None

    probs_ethanol = real_chemeleon.predict(mol_ethanol)["probabilities"].detach()
    probs_nitro = real_chemeleon.predict(mol_nitro)["probabilities"].detach()

    assert not torch.allclose(probs_ethanol, probs_nitro, atol=1e-5)

    nitro_attr = fast_ig_explainer.explain(mol_nitro, TASKS_NUMBER)
    spreads = [max(scores) - min(scores) for scores in nitro_attr]
    assert all(spread > 1e-5 for spread in spreads)
