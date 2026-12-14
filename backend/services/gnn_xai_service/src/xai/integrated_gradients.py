"""Input-level Integrated Gradients."""

import torch
from captum.attr import IntegratedGradients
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

        # Forward function called by Captum IG on each batch of interpolated features.
        forward_func = make_input_forward_func(self.predictor, mol_graph)

        # Run Captum IG per task and project bond scores 50/50 to atoms.
        integrated_gradients = IntegratedGradients(forward_func)
        raw_scores: list[list[float]] = []

        with torch.enable_grad():
            for task_idx in range(num_targets):
                atom_attributions, bond_attributions = integrated_gradients.attribute(
                    inputs=inputs,
                    baselines=baselines,
                    target=task_idx,
                    n_steps=self.steps,
                    method=self.integration_method,
                    internal_batch_size=self.internal_batch_size,
                )

                if (
                    atom_attributions.shape != atom_features.shape
                    or bond_attributions.shape != bond_features.shape
                ):
                    raise ModelInferenceError(
                        "Captum attribution shapes do not match input feature shapes."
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
