from collections.abc import Sequence

import numpy as np
from rdkit import Chem

from methods.explainer_interface import XAIExplainer
from model.config import ALL_TASKS


class RandomExplainer(XAIExplainer):
    """Reproducible N(0, 1) random baseline used as a lower-bound sanity control."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return random N(0, 1) atom scores of shape [len(tasks), num_atoms]."""
        tasks = list(range(len(ALL_TASKS))) if task_indices is None else list(task_indices)
        num_atoms = mol.GetNumAtoms()
        return self.rng.standard_normal((len(tasks), num_atoms)).astype(np.float32)
