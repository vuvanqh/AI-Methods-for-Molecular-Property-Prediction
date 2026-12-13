from collections.abc import Sequence

import numpy as np
import torch
from captum.attr import IntegratedGradients
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from methods.helpers.gradient_utils import (
    make_input_forward_func,
    project_edge_attributions_to_atoms,
)
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS


class InputIntegratedGradientsExplainer(XAIExplainer):
    """E2E Integrated Gradients from inputs to logits."""

    name = "input_ig"

    def __init__(
        self,
        model: CheMeleon,
        n_steps: int = 50,
        internal_batch_size: int = 16,
        atom_baseline_vector: torch.Tensor | None = None,
        bond_baseline_vector: torch.Tensor | None = None,
        integration_method: str = "gausslegendre",
    ) -> None:
        self.model = model
        self.n_steps = n_steps
        self.internal_batch_size = internal_batch_size
        self.atom_baseline_vector = atom_baseline_vector
        self.bond_baseline_vector = bond_baseline_vector
        self.integration_method = integration_method

    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Attribute logits to input with Captum Integrated Gradients."""
        device = self.model.device
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)
        mol_graph = self.model.build_mol_graph(mol)
        num_atoms = mol_graph.V.shape[0]

        # extract atom [1, N, 72] and directed bond [1, 2M, 14] features adding batch size 1 for captum
        atom_features = torch.as_tensor(mol_graph.V, dtype=torch.float32, device=device).unsqueeze(0)
        bond_features = torch.as_tensor(mol_graph.E, dtype=torch.float32, device=device).unsqueeze(0)
        edge_index = torch.as_tensor(mol_graph.edge_index, dtype=torch.long, device=device)

        # build baselines with correct shape
        inputs = (atom_features, bond_features)
        if self.atom_baseline_vector is None:
            atom_baseline = torch.zeros_like(atom_features)
        else:
            atom_baseline = self.atom_baseline_vector.to(
                device=atom_features.device, dtype=atom_features.dtype
            ).expand_as(atom_features)

        if self.bond_baseline_vector is None:
            bond_baseline = torch.zeros_like(bond_features)
        else:
            bond_baseline = self.bond_baseline_vector.to(
                device=bond_features.device, dtype=bond_features.dtype
            ).expand_as(bond_features)
        baselines = (atom_baseline, bond_baseline)

        # Forward function called by Captum IG on each batch of interpolated embeddings.
        forward_func = make_input_forward_func(self.model, mol_graph)

        # Run Captum IG per task and project bond scores 50/50 to atoms.
        integrated_gradients = IntegratedGradients(forward_func)
        scores = np.empty((len(tasks), num_atoms), dtype=np.float32)

        with torch.enable_grad():
            for row_idx, task_idx in enumerate(tasks):
                atom_attributions, bond_attributions = integrated_gradients.attribute(
                    inputs=inputs,
                    baselines=baselines,
                    target=task_idx,
                    n_steps=self.n_steps,
                    method=self.integration_method,
                    internal_batch_size=self.internal_batch_size,
                )
                atom_scores = project_edge_attributions_to_atoms(
                    atom_attributions.squeeze(0), bond_attributions.squeeze(0), edge_index
                )
                scores[row_idx] = atom_scores.detach().cpu().numpy()

        return scores
