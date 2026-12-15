"""Integrated Gradients convergence ablation over `n_steps` and Captum integration methods."""

import numpy as np
import pandas as pd
import torch
from chemprop.data import MolGraph
from rdkit import Chem

from benchmark.agreement import spearman_agreement
from benchmark.faithfulness import evaluate_faithfulness
from methods.explainer_interface import XAIExplainer
from methods.input_ig import InputIntegratedGradientsExplainer
from methods.post_mp_ig import PostMPIntegratedGradientsExplainer
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS, get_task_group

IG_VARIANTS = ("post_mp_ig", "post_mp_ig_mean", "input_ig", "input_ig_mean")
IG_STEP_COUNTS = (10, 20, 50, 100, 200)
IG_INTEGRATION_METHODS = (
    "gausslegendre",
    "riemann_trapezoid",
    "riemann_middle",
    "riemann_left",
    "riemann_right",
)


def build_ig_explainer(
    model: CheMeleon,
    variant: str,
    n_steps: int,
    integration_method: str,
    atom_mean: torch.Tensor,
    bond_mean: torch.Tensor,
    post_mp_mean: torch.Tensor,
) -> XAIExplainer:
    """Instantiate one of the 4 IG variants with a chosen step count and quadrature rule."""
    if variant == "post_mp_ig":
        return PostMPIntegratedGradientsExplainer(
            model, n_steps=n_steps, integration_method=integration_method
        )
    if variant == "post_mp_ig_mean":
        return PostMPIntegratedGradientsExplainer(
            model,
            n_steps=n_steps,
            baseline_vector=post_mp_mean,
            integration_method=integration_method,
        )
    if variant == "input_ig":
        return InputIntegratedGradientsExplainer(
            model, n_steps=n_steps, integration_method=integration_method
        )
    if variant == "input_ig_mean":
        return InputIntegratedGradientsExplainer(
            model,
            n_steps=n_steps,
            atom_baseline_vector=atom_mean,
            bond_baseline_vector=bond_mean,
            integration_method=integration_method,
        )
    raise ValueError(f"Unknown IG variant: {variant}")


@torch.no_grad()
def compute_baseline_logits(
    model: CheMeleon,
    mol_graph: MolGraph,
    variant: str,
    atom_mean: torch.Tensor,
    bond_mean: torch.Tensor,
    post_mp_mean: torch.Tensor,
) -> np.ndarray:
    """Compute exact baseline logits `F(x')` for IG's Completeness error check."""
    device = model.device
    num_atoms = mol_graph.V.shape[0]

    if variant in ("post_mp_ig", "post_mp_ig_mean"):
        batch_index = torch.zeros(num_atoms, dtype=torch.long, device=device)
        if variant == "post_mp_ig":
            baseline_emb = torch.zeros((num_atoms, 2048), device=device)
        else:
            baseline_emb = post_mp_mean.to(device).unsqueeze(0).expand(num_atoms, -1)
        return model.forward_from_embeddings(baseline_emb, batch_index)[0].cpu().numpy()

    batch_graph = model.build_batch_mol_graph([mol_graph])
    if variant == "input_ig":
        batch_graph.V = torch.zeros_like(batch_graph.V)
        batch_graph.E = torch.zeros_like(batch_graph.E)
    else:
        batch_graph.V = atom_mean.to(device=device, dtype=batch_graph.V.dtype).expand_as(batch_graph.V)
        batch_graph.E = bond_mean.to(device=device, dtype=batch_graph.E.dtype).expand_as(batch_graph.E)
    return model(batch_graph)[0].cpu().numpy()


def run_ig_convergence(
    model: CheMeleon,
    atom_mean: torch.Tensor,
    bond_mean: torch.Tensor,
    post_mp_mean: torch.Tensor,
    tasks_by_smiles: dict[str, list[int]],
    step_counts: tuple[int, ...] = IG_STEP_COUNTS,
    integration_methods: tuple[str, ...] = IG_INTEGRATION_METHODS,
) -> pd.DataFrame:
    """Evaluate IG numerical convergence across all 4 variants, step counts, and quadrature rules.

    Measures Completeness relative error `|sum(scores) - (F(x) - F(x'))| / |F(x) - F(x')|`,
    Spearman rank correlation against the high-precision reference (`gausslegendre`, max steps),
    and induced-subgraph Del-AUC / Ins-AUC.
    """
    ref_steps = max(step_counts)
    rows: list[dict[str, object]] = []

    for smiles, task_indices in tasks_by_smiles.items():
        mol = Chem.MolFromSmiles(smiles)
        mol_graph = model.build_mol_graph(mol)
        full_logits = model.predict_mol_graphs([mol_graph])[0].cpu().numpy()

        for variant in IG_VARIANTS:
            baseline_logits = compute_baseline_logits(
                model, mol_graph, variant, atom_mean, bond_mean, post_mp_mean
            )
            ref_explainer = build_ig_explainer(
                model, variant, ref_steps, "gausslegendre", atom_mean, bond_mean, post_mp_mean
            )
            ref_scores = ref_explainer.explain(mol, task_indices=task_indices)

            for integration_method in integration_methods:
                for n_steps in step_counts:
                    if integration_method == "gausslegendre" and n_steps == ref_steps:
                        scores = ref_scores
                    else:
                        explainer = build_ig_explainer(
                            model,
                            variant,
                            n_steps,
                            integration_method,
                            atom_mean,
                            bond_mean,
                            post_mp_mean,
                        )
                        scores = explainer.explain(mol, task_indices=task_indices)

                    for row_idx, task_idx in enumerate(task_indices):
                        task_name = ALL_TASKS[task_idx]
                        atom_scores = scores[row_idx]
                        logit_delta = float(full_logits[task_idx] - baseline_logits[task_idx])
                        completeness_err = abs(float(atom_scores.sum()) - logit_delta) / max(
                            abs(logit_delta), 1e-6
                        )
                        faith = evaluate_faithfulness(
                            model, mol_graph, task_idx, atom_scores, protocol="induced_subgraph"
                        )
                        rows.append(
                            {
                                "smiles": smiles,
                                "task": task_name,
                                "task_group": get_task_group(task_name),
                                "variant": variant,
                                "integration_method": integration_method,
                                "n_steps": n_steps,
                                "completeness_rel_err": completeness_err,
                                "spearman_vs_ref": spearman_agreement(atom_scores, ref_scores[row_idx]),
                                "del_auc": faith["del_auc"],
                                "ins_auc": faith["ins_auc"],
                            }
                        )

    return pd.DataFrame(rows)
