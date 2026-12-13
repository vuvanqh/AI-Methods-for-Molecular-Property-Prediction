from collections.abc import Sequence

import numpy as np
import torch
from chemprop.data import MolGraph
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from methods.helpers.substructures import extract_sme_substructures
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS
from model.perturbations import build_induced_subgraph


class SubstructureMaskExplainer(XAIExplainer):
    """Substructure Mask Explanation: removes each RDKit chemical substructure, measures
    the resulting logit drop, and averages those drops onto the atoms in each substructure.
    """

    name = "sme"

    def __init__(self, model: CheMeleon) -> None:
        self.model = model

    @torch.no_grad()
    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Score every non-hydrogen atom by averaging masked substructure logit drops."""
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)
        mol_graph = self.model.build_mol_graph(mol)
        num_atoms = mol_graph.V.shape[0]
        all_atoms = set(range(num_atoms))

        # Extract substructures and build one masked graph per substructure.
        substructures = extract_sme_substructures(mol)
        candidate_graphs: list[MolGraph] = [mol_graph] + [
            build_induced_subgraph(mol_graph, all_atoms - substructure)
            for substructure in substructures
        ]

        # Evaluate original + all masked graphs -> [1 + num_substructures, 18].
        logits = self.model.predict_mol_graphs(candidate_graphs)

        # Logit drop per substructure for requested tasks -> [num_tasks, num_substructures].
        substructure_logit_drops = (logits[0] - logits[1:]).T.cpu().numpy()[tasks]

        # Sum each substructure's drop onto its member atoms, then average by coverage count.
        atom_scores = np.zeros((len(tasks), num_atoms), dtype=np.float32)
        atom_counts = np.zeros(num_atoms, dtype=np.int32)
        for sub_idx, substructure in enumerate(substructures):
            for atom_idx in substructure:
                atom_scores[:, atom_idx] += substructure_logit_drops[:, sub_idx]
                atom_counts[atom_idx] += 1

        # one atom can be a part of a few substructures, so we divide by the number of substructures it belongs to
        atom_scores /= np.maximum(atom_counts, 1)
        return atom_scores
