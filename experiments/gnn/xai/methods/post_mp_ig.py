from collections.abc import Sequence

import numpy as np
import torch
from captum.attr import IntegratedGradients
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS


class PostMPIntegratedGradientsExplainer(XAIExplainer):
    """Atom-level Integrated Gradients over post-message-passing embeddings.
    """

    name = "post_mp_ig"

    def __init__(
        self,
        model: CheMeleon,
        n_steps: int = 50,
        baseline_vector: torch.Tensor | None = None,
        integration_method: str = "gausslegendre",
    ) -> None:
        self.model = model
        self.n_steps = n_steps
        self.baseline_vector = baseline_vector
        self.integration_method = integration_method

    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Attribute logits to post-MP atom embeddings with  Integrated Gradients."""
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)

        # Run message passing once (no grad) to get post-MP atom embeddings [N, 2048].
        mol_graph = self.model.build_mol_graph(mol)
        batch_graph = self.model.build_batch_mol_graph([mol_graph])
        with torch.no_grad():
            atom_embeddings = self.model.get_embeddings(batch_graph)
        num_atoms = atom_embeddings.shape[0]

        # Captum expects axis 0 to be the batch dimension: [1, N, 2048].
        inputs = atom_embeddings.unsqueeze(0)
        if self.baseline_vector is None:
            baselines = torch.zeros_like(inputs)
        else:
            # Broadcast [2048] baseline vector to every atom: [1, N, 2048].
            baselines = self.baseline_vector.to(
                device=inputs.device, dtype=inputs.dtype
            ).expand_as(inputs)

        # Forward function called by Captum on each batch of interpolated embeddings.
        def forward_func(batched_atom_embeddings: torch.Tensor) -> torch.Tensor:
            batch_size = batched_atom_embeddings.shape[0]
            flat_embeddings = batched_atom_embeddings.reshape(-1, batched_atom_embeddings.shape[-1])
            batch = torch.arange(batch_size, device=flat_embeddings.device).repeat_interleave(
                num_atoms
            )
            return self.model.forward_from_embeddings(flat_embeddings, batch)

        # Run IG per task and sum over hidden channels.
        integrated_gradients = IntegratedGradients(forward_func)
        scores = np.empty((len(tasks), num_atoms), dtype=np.float32)

        with torch.enable_grad():
            for idx, task_idx in enumerate(tasks):
                attributions = integrated_gradients.attribute(
                    inputs=inputs,
                    baselines=baselines,
                    target=task_idx,
                    n_steps=self.n_steps,
                    method=self.integration_method,
                )
                # Sum across hidden dimensions: [1, N, 2048] -> [N].
                atom_scores = attributions.squeeze(0).sum(dim=-1)
                scores[idx] = atom_scores.detach().cpu().numpy()

        return scores
