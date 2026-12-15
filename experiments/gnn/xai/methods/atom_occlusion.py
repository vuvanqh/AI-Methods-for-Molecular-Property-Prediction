"""Leave-one-atom-out structural occlusion explainer."""

from collections.abc import Sequence

import numpy as np
import torch
from chemprop.data import MolGraph
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS
from model.perturbations import build_induced_subgraph


class AtomOcclusionExplainer(XAIExplainer):
    """Leave-one-atom-out occlusion in one batched forward pass."""

    name = "atom_occlusion"

    def __init__(self, model: CheMeleon) -> None:
        self.model = model

    @torch.no_grad()
    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Score every non-hydrogen atom across all requested tasks."""
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)
        mol_graph = self.model.build_mol_graph(mol)
        num_atoms = mol_graph.V.shape[0]

        # Build the original graph followed by N graphs with one heavy atom removed each.
        candidate_graphs: list[MolGraph] = [mol_graph] + [
            build_induced_subgraph(
                mol_graph,
                [atom_idx for atom_idx in range(num_atoms) if atom_idx != occluded_atom],
            )
            for occluded_atom in range(num_atoms)
        ]

        # Evaluate all 1 + N graphs -> tensor of shape [1 + num_atoms, num_tasks]
        logits = self.model.predict_mol_graphs(candidate_graphs)

        # Importance of atom i = drop in logit when atom i is removed:
        # logit_drops -> tensor of shape [num_tasks, num_atoms] (to match the convention -
        # attribution for all atoms per task)
        logit_drops = (logits[0] - logits[1:]).T.cpu().numpy()
        return logit_drops[tasks]
