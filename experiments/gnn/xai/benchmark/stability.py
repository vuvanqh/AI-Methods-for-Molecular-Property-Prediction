"""Cross-seed (3 seeds) and cross-fold (5 CV folds) attribution stability evaluation."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark.agreement import spearman_agreement
from benchmark.setup import (
    CV_FOLD_CHECKPOINTS,
    CV_FOLDS_DIR,
    SEED_CHECKPOINTS,
    TRAIN_CSV,
    build_explainers,
    compute_attributions,
    compute_train_mean_baselines,
    ensure_artifact,
)
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS, get_task_group


def evaluate_stability(attributions_across_models: Sequence[np.ndarray]) -> float:
    """Mean pairwise Spearman correlation across independently trained models."""
    if len(attributions_across_models) < 2:
        raise ValueError("Need at least 2 models to measure stability.")
    pairwise_rhos = [
        spearman_agreement(scores_a, scores_b)
        for scores_a, scores_b in combinations(attributions_across_models, 2)
    ]
    return float(np.mean(pairwise_rhos))


def evaluate_checkpoint_group(
    checkpoint_and_train_csvs: list[tuple[Path, Path]],
    tasks_by_smiles: dict[str, list[int]],
    device: torch.device,
) -> pd.DataFrame:
    """Measure pairwise Spearman attribution stability across a group of trained checkpoints.

    Each tuple `(ckpt_path, train_csv)` pairs a checkpoint with its own training split so
    `train_mean` IG baselines are computed without validation/test leakage.
    """
    # key: (smiles, task_idx, method), value: [atom_scores_ckpt_1, atom_scores_ckpt_2, ...]
    scores_across_models: dict[tuple[str, int, str], list[np.ndarray]] = defaultdict(list)

    for ckpt_path, train_csv in checkpoint_and_train_csvs:
        ckpt_model = CheMeleon(ensure_artifact(ckpt_path), device=device)
        atom_mean, bond_mean, post_mp_mean = compute_train_mean_baselines(ckpt_model, train_csv)

        all_explainers = build_explainers(
            ckpt_model,
            atom_baseline_vector=atom_mean,
            bond_baseline_vector=bond_mean,
            post_mp_baseline_vector=post_mp_mean,
        )
        non_random_explainers = {
            name: explainer for name, explainer in all_explainers.items() if name != "random"
        }

        ckpt_scores = compute_attributions(non_random_explainers, tasks_by_smiles)
        for score_key, atom_scores in ckpt_scores.items():
            scores_across_models[score_key].append(atom_scores)

    rows: list[dict[str, object]] = []
    for (smiles, task_idx, method_name), score_list in scores_across_models.items():
        task_name = ALL_TASKS[task_idx]
        rows.append(
            {
                "smiles": smiles,
                "task": task_name,
                "task_group": get_task_group(task_name),
                "method": method_name,
                "spearman": evaluate_stability(score_list),
            }
        )
    return pd.DataFrame(rows)


def run_model_stability(
    device: torch.device,
    tasks_by_smiles: dict[str, list[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure attribution stability across 3 training seeds and 5 CV folds on shared True Positives."""
    seed_pairs = [(ckpt_path, TRAIN_CSV) for ckpt_path in SEED_CHECKPOINTS.values()]
    fold_pairs = [
        (ckpt_path, CV_FOLDS_DIR / f"fold_{fold_idx}_train.csv")
        for fold_idx, ckpt_path in CV_FOLD_CHECKPOINTS.items()
    ]
    cross_seed_df = evaluate_checkpoint_group(seed_pairs, tasks_by_smiles, device)
    cross_fold_df = evaluate_checkpoint_group(fold_pairs, tasks_by_smiles, device)
    return cross_seed_df, cross_fold_df
