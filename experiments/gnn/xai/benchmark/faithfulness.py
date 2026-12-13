"""Faithfulness evaluation (deletion and insertion AUCs)."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from chemprop.data import MolGraph
from rdkit import Chem

from model.chemeleon import CheMeleon
from model.config import ALL_TASKS, get_task_group
from model.perturbations import build_feature_zeroed_graph, build_induced_subgraph

# 11-point perturbation grid from 0% to 100% masked atoms (10% steps)
FAITHFULNESS_RATIOS: np.ndarray = np.linspace(0.0, 1.0, 11)


def apply_graph_perturbation(
    mol_graph: MolGraph,
    keep_atom_indices: Sequence[int],
    drop_atom_indices: Sequence[int],
    protocol: str,
) -> MolGraph:
    """Apply 'induced_subgraph' or 'feature_zeroing' masking to mol_graph."""
    if protocol == "induced_subgraph":
        return build_induced_subgraph(mol_graph, keep_atom_indices)
    if protocol == "feature_zeroing":
        return build_feature_zeroed_graph(mol_graph, drop_atom_indices)
    raise ValueError(f"Unknown protocol {protocol}; use 'induced_subgraph' or 'feature_zeroing'.")


def build_deletion_and_insertion_graphs(
    mol_graph: MolGraph,
    atom_scores: np.ndarray,
    protocol: str,
) -> list[MolGraph]:
    """Build the 18 intermediate perturbed graphs (9 deletion + 9 insertion) for one method."""
    num_atoms = mol_graph.V.shape[0]
    # Rank atoms from highest (most positive) to lowest (most negative); mergesort keeps ties deterministic.
    ranked_atom_indices = np.argsort(-atom_scores, kind="mergesort")
    perturbed_graphs: list[MolGraph] = []

    masked_counts = [round(fraction * num_atoms) for fraction in FAITHFULNESS_RATIOS[1:-1]]

    # Deletion curve (10% .. 90%): progressively remove top-ranked atoms.
    for num_masked in masked_counts:
        perturbed_graphs.append(
            apply_graph_perturbation(
                mol_graph,
                keep_atom_indices=ranked_atom_indices[num_masked:],
                drop_atom_indices=ranked_atom_indices[:num_masked],
                protocol=protocol,
            )
        )

    # Insertion curve (10% .. 90%): progressively keep only top-ranked atoms.
    for num_masked in masked_counts:
        perturbed_graphs.append(
            apply_graph_perturbation(
                mol_graph,
                keep_atom_indices=ranked_atom_indices[:num_masked],
                drop_atom_indices=ranked_atom_indices[num_masked:],
                protocol=protocol,
            )
        )

    return perturbed_graphs


@torch.no_grad()
def evaluate_faithfulness(
    model: CheMeleon,
    mol_graph: MolGraph,
    task_idx: int,
    atom_scores: np.ndarray,
    protocol: str = "induced_subgraph",
) -> dict[str, float | np.ndarray]:
    """Compute Deletion AUC (lower is better) and Insertion AUC (higher is better)."""
    num_atoms = mol_graph.V.shape[0]
    empty_graph = apply_graph_perturbation(
        mol_graph,
        keep_atom_indices=[],
        drop_atom_indices=list(range(num_atoms)),
        protocol=protocol,
    )
    intermediate_graphs = build_deletion_and_insertion_graphs(mol_graph, atom_scores, protocol)

    # Evaluate [full, empty, 9 deletion graphs, 9 insertion graphs]
    all_graphs = [mol_graph, empty_graph] + intermediate_graphs
    probabilities = torch.sigmoid(model.predict_mol_graphs(all_graphs)[:, task_idx]).cpu().numpy()

    full_prob = probabilities[0]
    empty_prob = probabilities[1]
    deletion_curve = np.concatenate(([full_prob], probabilities[2:11], [empty_prob]))
    insertion_curve = np.concatenate(([empty_prob], probabilities[11:20], [full_prob]))

    return {
        "del_auc": float(np.trapezoid(deletion_curve, FAITHFULNESS_RATIOS)),
        "ins_auc": float(np.trapezoid(insertion_curve, FAITHFULNESS_RATIOS)),
        "del_curve": deletion_curve,
        "ins_curve": insertion_curve,
    }


@torch.no_grad()
def evaluate_faithfulness_tie_aware(
    model: CheMeleon,
    mol_graph: MolGraph,
    task_idx: int,
    atom_scores: np.ndarray,
    protocol: str = "induced_subgraph",
) -> dict[str, float | np.ndarray]:
    """Tie-aware Deletion/Insertion AUC that masks all equal-scored atoms together.

    Instead of splitting tied atoms across a fixed 10% grid, removes/inserts one
    unique score group at a time (highest to lowest) and integrates over the exact
    cumulative fraction of atoms masked.
    """
    num_atoms = mol_graph.V.shape[0]
    all_atoms = set(range(num_atoms))
    empty_graph = apply_graph_perturbation(
        mol_graph,
        keep_atom_indices=[],
        drop_atom_indices=list(range(num_atoms)),
        protocol=protocol,
    )

    # Group atoms with equal scores (within 6 decimals) from highest to lowest.
    rounded_scores = np.round(atom_scores, decimals=6)
    unique_scores = np.sort(np.unique(rounded_scores))[::-1]

    deletion_graphs: list[MolGraph] = []
    insertion_graphs: list[MolGraph] = []
    masked_fractions: list[float] = [0.0]
    selected_atoms: set[int] = set()

    for score_level in unique_scores:
        tied_atoms = np.flatnonzero(rounded_scores == score_level).tolist()
        selected_atoms.update(tied_atoms)
        masked_fractions.append(len(selected_atoms) / num_atoms)

        if len(selected_atoms) < num_atoms:
            remaining_atoms = sorted(all_atoms - selected_atoms)
            chosen_atoms = sorted(selected_atoms)
            deletion_graphs.append(
                apply_graph_perturbation(
                    mol_graph,
                    keep_atom_indices=remaining_atoms,
                    drop_atom_indices=chosen_atoms,
                    protocol=protocol,
                )
            )
            insertion_graphs.append(
                apply_graph_perturbation(
                    mol_graph,
                    keep_atom_indices=chosen_atoms,
                    drop_atom_indices=remaining_atoms,
                    protocol=protocol,
                )
            )

    all_graphs = [mol_graph, empty_graph] + deletion_graphs + insertion_graphs
    probabilities = torch.sigmoid(model.predict_mol_graphs(all_graphs)[:, task_idx]).cpu().numpy()

    num_steps = len(deletion_graphs)
    full_prob = probabilities[0]
    empty_prob = probabilities[1]
    deletion_curve = np.concatenate(([full_prob], probabilities[2 : 2 + num_steps], [empty_prob]))
    insertion_curve = np.concatenate(
        ([empty_prob], probabilities[2 + num_steps : 2 + 2 * num_steps], [full_prob])
    )
    x_axis = np.array(masked_fractions, dtype=np.float64)

    return {
        "del_auc": float(np.trapezoid(deletion_curve, x_axis)),
        "ins_auc": float(np.trapezoid(insertion_curve, x_axis)),
        "del_curve": deletion_curve,
        "ins_curve": insertion_curve,
        "masked_fractions": x_axis,
    }


def evaluate_decile_faithfulness(
    model: CheMeleon,
    tasks_by_smiles: dict[str, list[int]],
    method_names: list[str],
    attributions: dict[tuple[str, int, str], np.ndarray],
    protocol: str = "induced_subgraph",
) -> pd.DataFrame:
    """Evaluate deletion/insertion AUC at 11 fixed masking levels (0%, 10%, ..., 100% of atoms).

    For each `(molecule, task, explainer)`, masks atoms in order of importance using `protocol`
    (`"induced_subgraph"` removes atoms and their bonds; `"feature_zeroing"` sets their features
    to zero), computes `del_auc` and `ins_auc`, and records the predicted probability at each of
    the 11 steps (`del_00`..`del_10`, `ins_00`..`ins_10`) for plotting deletion/insertion curves.
    """
    rows: list[dict[str, object]] = []

    for smiles, task_indices in tasks_by_smiles.items():
        mol_graph = model.build_mol_graph(Chem.MolFromSmiles(smiles))
        num_atoms = mol_graph.V.shape[0]

        for task_idx in task_indices:
            task_name = ALL_TASKS[task_idx]
            task_group = get_task_group(task_name)

            for method_name in method_names:
                atom_scores = attributions[(smiles, task_idx, method_name)]
                result = evaluate_faithfulness(
                    model, mol_graph, task_idx, atom_scores, protocol=protocol
                )
                row: dict[str, object] = {
                    "smiles": smiles,
                    "task": task_name,
                    "task_group": task_group,
                    "num_atoms": num_atoms,
                    "method": method_name,
                    "del_auc": result["del_auc"],
                    "ins_auc": result["ins_auc"],
                }
                for step_idx, (del_prob, ins_prob) in enumerate(
                    zip(result["del_curve"], result["ins_curve"])
                ):
                    row[f"del_{step_idx:02d}"] = float(del_prob)
                    row[f"ins_{step_idx:02d}"] = float(ins_prob)
                rows.append(row)

    return pd.DataFrame(rows)


def evaluate_tie_aware_faithfulness(
    model: CheMeleon,
    tasks_by_smiles: dict[str, list[int]],
    method_names: list[str],
    attributions: dict[tuple[str, int, str], np.ndarray],
    protocol: str = "induced_subgraph",
) -> pd.DataFrame:
    """Evaluate deletion/insertion AUC by masking equal-score atoms together as tied groups.

    Unlike `evaluate_decile_faithfulness`, the masking fractions vary per molecule based on how
    many distinct attribution values exist, so only scalar `del_auc` and `ins_auc` are recorded.
    """
    rows: list[dict[str, object]] = []

    for smiles, task_indices in tasks_by_smiles.items():
        mol_graph = model.build_mol_graph(Chem.MolFromSmiles(smiles))
        num_atoms = mol_graph.V.shape[0]

        for task_idx in task_indices:
            task_name = ALL_TASKS[task_idx]
            task_group = get_task_group(task_name)

            for method_name in method_names:
                atom_scores = attributions[(smiles, task_idx, method_name)]
                result = evaluate_faithfulness_tie_aware(
                    model, mol_graph, task_idx, atom_scores, protocol=protocol
                )
                rows.append(
                    {
                        "smiles": smiles,
                        "task": task_name,
                        "task_group": task_group,
                        "num_atoms": num_atoms,
                        "method": method_name,
                        "del_auc": result["del_auc"],
                        "ins_auc": result["ins_auc"],
                    }
                )

    return pd.DataFrame(rows)
