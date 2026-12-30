"""Input-level Integrated Gradients."""

import torch
from captum.attr._utils.approximation_methods import approximation_parameters
from rdkit import Chem

from ..exceptions import ModelInferenceError
from ..gnn_models.gnn_interface import GNNPredictor
from .gradient_utils import make_input_forward_func, project_edge_attributions_to_atoms
from .xai_interface import XAIExplainer


class IntegratedGradientsExplainer(XAIExplainer):
    """E2E Integrated Gradients from RDKit atom and bond inputs to logits."""

    def __init__(
        self,
        predictor: GNNPredictor,
        steps: int = 50,
        atom_baseline_vector: torch.Tensor | None = None,
        bond_baseline_vector: torch.Tensor | None = None,
        integration_method: str = "gausslegendre",
        internal_batch_size: int | None = None,
    ) -> None:
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")
        if internal_batch_size is not None and internal_batch_size <= 0:
            raise ValueError(
                f"internal_batch_size must be positive, got {internal_batch_size}"
            )
        self.predictor = predictor
        self.steps = steps
        self.atom_baseline_vector = atom_baseline_vector
        self.bond_baseline_vector = bond_baseline_vector
        self.integration_method = integration_method
        self.internal_batch_size = internal_batch_size

    def explain(self, mol: Chem.Mol, num_targets: int) -> list[list[float]]:
        """Attribute logits to input atom and bond features with Captum Integrated Gradients."""
        if mol is None or not isinstance(mol, Chem.Mol):
            raise ModelInferenceError("mol must be a valid RDKit Mol.")
        if num_targets <= 0:
            raise ModelInferenceError(
                f"num_targets must be positive, got {num_targets}"
            )

        device = self.predictor.device
        mol_graph = self.predictor.build_mol_graph(mol)

        # extract atom [1, N, 72] and directed bond [1, 2M, 14] features adding batch size 1 for Captum
        atom_raw = torch.as_tensor(mol_graph.V, dtype=torch.float32, device=device)
        bond_raw = torch.as_tensor(mol_graph.E, dtype=torch.float32, device=device)
        edge_index = torch.as_tensor(
            mol_graph.edge_index, dtype=torch.long, device=device
        )

        if atom_raw.ndim != 2 or atom_raw.shape[0] == 0:
            raise ModelInferenceError(
                f"Expected 2D non-empty atom features [N, F_v], got shape {list(atom_raw.shape)}"
            )
        if bond_raw.ndim != 2:
            raise ModelInferenceError(
                f"Expected 2D bond features [E, F_e], got shape {list(bond_raw.shape)}"
            )
        if not torch.isfinite(atom_raw).all() or not torch.isfinite(bond_raw).all():
            raise ModelInferenceError(
                "NaN or Inf detected in input atom/bond features."
            )

        num_atoms = atom_raw.shape[0]
        atom_features = atom_raw.detach().unsqueeze(0)
        bond_features = bond_raw.detach().unsqueeze(0)

        # build baselines with correct shape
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

        # Forward function called by IG on each batch of interpolated features.
        forward_func = make_input_forward_func(self.predictor, mol_graph)

        # RUn one forward pass for all targets at once for faster execution 
        step_sizes_func, alphas_func = approximation_parameters(self.integration_method)
        step_sizes = step_sizes_func(self.steps)
        alphas = alphas_func(self.steps)
        chunk_size = self.internal_batch_size or self.steps

        total_atom_grads = [torch.zeros_like(atom_features) for _ in range(num_targets)]
        total_bond_grads = [torch.zeros_like(bond_features) for _ in range(num_targets)]

        with torch.enable_grad():
            for start in range(0, self.steps, chunk_size):
                end = min(start + chunk_size, self.steps)
                chunk_alphas = alphas[start:end]
                # convert weight list to [chunk_len, 1, 1] to broadcast [chunk_len, atoms_num, features_num]
                chunk_step_sizes = torch.tensor(
                    step_sizes[start:end], dtype=torch.float32, device=device
                ).view(-1, 1, 1)

                scaled_atoms = (
                    torch.cat(
                        [
                            atom_baseline + alpha * (atom_features - atom_baseline)
                            for alpha in chunk_alphas
                        ],
                        dim=0,
                    )
                    .detach()
                    .requires_grad_()
                )
                scaled_bonds = (
                    torch.cat(
                        [
                            bond_baseline + alpha * (bond_features - bond_baseline)
                            for alpha in chunk_alphas
                        ],
                        dim=0,
                    )
                    .detach()
                    .requires_grad_()
                )

                logits = forward_func(scaled_atoms, scaled_bonds)
                for task_idx in range(num_targets):
                    atom_grad, bond_grad = torch.autograd.grad(
                        logits[:, task_idx].sum(),
                        (scaled_atoms, scaled_bonds),
                        retain_graph=(task_idx < num_targets - 1), # free the memory only after the last target 
                        allow_unused=True,
                    )
                    if atom_grad is not None:
                        total_atom_grads[task_idx] += (
                            atom_grad * chunk_step_sizes
                        ).sum(dim=0, keepdim=True)
                    if bond_grad is not None:
                        total_bond_grads[task_idx] += (
                            bond_grad * chunk_step_sizes
                        ).sum(dim=0, keepdim=True)

        raw_scores: list[list[float]] = []
        for task_idx in range(num_targets):
            atom_attributions = total_atom_grads[task_idx] * (
                atom_features - atom_baseline
            )
            bond_attributions = total_bond_grads[task_idx] * (
                bond_features - bond_baseline
            )

            if (
                atom_attributions.shape != atom_features.shape
                or bond_attributions.shape != bond_features.shape
            ):
                raise ModelInferenceError(
                    "Attribution shapes do not match input feature shapes."
                )

            atom_scores = project_edge_attributions_to_atoms(
                atom_attributions.squeeze(0),
                bond_attributions.squeeze(0),
                edge_index,
            )

            if atom_scores.shape[0] != num_atoms:
                raise ModelInferenceError(
                    f"Expected {num_atoms} attribution scores for target {task_idx}, "
                    f"got {atom_scores.shape[0]}"
                )
            if not torch.isfinite(atom_scores).all():
                raise ModelInferenceError(
                    f"NaN or Inf detected in attribution scores for target {task_idx}."
                )

            raw_scores.append(atom_scores.detach().cpu().tolist())

        return raw_scores
