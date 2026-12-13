"""Inter-method ranking agreement (pairwise Spearman correlation)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from benchmark.setup import macro_average_by_task
from model.config import ALL_TASKS


def spearman_agreement(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute signed Spearman rank correlation between two atom attribution vectors."""
    if len(scores_a) == 0 or np.all(scores_a == scores_a[0]) or np.all(scores_b == scores_b[0]):
        return 0.0
    correlation = spearmanr(scores_a, scores_b).statistic
    return 0.0 if np.isnan(correlation) else float(correlation)


def evaluate_agreement(
    tasks_by_smiles: dict[str, list[int]],
    method_names: list[str],
    attributions: dict[tuple[str, int, str], np.ndarray],
) -> pd.DataFrame:
    """Measure how similarly every pair of explainers ranks atoms on the same molecule and task.

    Computes signed Spearman rank correlation between each unordered pair of explainers on every
    `(molecule, task)`, then macro-averages equally across all 18 tasks.
    """
    rows: list[dict[str, object]] = []

    for smiles, task_indices in tasks_by_smiles.items():
        for task_idx in task_indices:
            task_name = ALL_TASKS[task_idx]
            for method_a, method_b in combinations(method_names, 2):
                rho = spearman_agreement(
                    attributions[(smiles, task_idx, method_a)],
                    attributions[(smiles, task_idx, method_b)],
                )
                rows.append(
                    {
                        "task": task_name,
                        "method_a": method_a,
                        "method_b": method_b,
                        "spearman": rho,
                    }
                )

    return macro_average_by_task(pd.DataFrame(rows), ["method_a", "method_b"], ["spearman"])
