"""End-to-end Input × Gradient over raw atom & bond features via Captum."""

from collections.abc import Sequence

import numpy as np
import torch
from captum.attr import InputXGradient
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from methods.helpers.gradient_utils import (
    make_input_forward_func,
    project_edge_attributions_to_atoms,
)
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS


class InputXGradientExplainer(XAIExplainer):
    """E2E Input x Gradient from inputs to logits.

    Multiplies atom and bond input features by their logit gradients in one
    backward pass per task and splits directed bond scores 50/50 onto atoms.
    """

    name = "input_x_grad"

    def __init__(self, model: CheMeleon) -> None:
        self.model = model

    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Attribute logits to inputs with Captum InputXGradient."""
        device = self.model.device
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)
        mol_graph = self.model.build_mol_graph(mol)
        num_atoms = mol_graph.V.shape[0]

        # extract atom [1, N, 72] and directed bond [1, 2M, 14] features adding batch size 1 for captum
        # Captum's InputXGradient expects requires_grad=True on the input tensors
        atom_features = torch.as_tensor(mol_graph.V, dtype=torch.float32, device=device).unsqueeze(0).requires_grad_(True)
        bond_features = torch.as_tensor(mol_graph.E, dtype=torch.float32, device=device).unsqueeze(0).requires_grad_(True)
        edge_index = torch.as_tensor(mol_graph.edge_index, dtype=torch.long, device=device)

        # Forward function called by Captum IXG once per task
        forward_func = make_input_forward_func(self.model, mol_graph)

        # Run Captum InputXGradient per task and project bond scores 50/50 to atoms.
        input_x_gradient = InputXGradient(forward_func)
        scores = np.empty((len(tasks), num_atoms), dtype=np.float32)

        with torch.enable_grad():
            for row_idx, task_idx in enumerate(tasks):
                atom_attributions, bond_attributions = input_x_gradient.attribute(
                    inputs=(atom_features, bond_features),
                    target=task_idx,
                )
                atom_scores = project_edge_attributions_to_atoms(
                    atom_attributions.squeeze(0), bond_attributions.squeeze(0), edge_index
                )
                scores[row_idx] = atom_scores.detach().cpu().numpy()

        return scores
