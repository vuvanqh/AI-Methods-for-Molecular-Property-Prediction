"""Abstract base interface shared by all atom-level molecular XAI explainers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from rdkit import Chem


class XAIExplainer(ABC):
    """Abstract interface for signed atom-level XAI attribution explainers."""

    name: str

    @abstractmethod
    def explain(
        self,
        mol: Chem.Mol,
        task_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Compute signed atom attributions of shape `[n_tasks, n_atoms]`.

        When `task_indices` is `None`, explains all 18 tasks; otherwise explains
        only the specified task indices.
        """
