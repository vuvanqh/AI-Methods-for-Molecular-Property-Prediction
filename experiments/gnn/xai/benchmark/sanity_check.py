"""Adebayo cascading top-down parameter randomization sanity check."""

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from benchmark.agreement import spearman_agreement
from benchmark.setup import SANITY_SEEDS, SANITY_STAGES, build_explainers, compute_attributions
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS


def randomize_chemeleon_cascading(
    model: CheMeleon,
    stage: str,
    seed: int,
) -> CheMeleon:
    """Adebayo et al. (NeurIPS 2018) cascading top-down parameter randomization sanity check.

    Stages:
      - `"head"`:    re-initialize branched MLP classification head (`predictor.ffn`)
      - `"head_wo"`: Stage 1 + MPNN readout projection (`message_passing.W_o`)
      - `"full"`:    Stage 2 + MPNN message weights (`message_passing.W_i`, `W_h`)
    """
    if stage not in ("head", "head_wo", "full"):
        raise ValueError(f"Unknown stage {stage}; choose 'head', 'head_wo', or 'full'.")

    device = model.device
    randomized_model = copy.deepcopy(model).cpu()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Stage 1: randomize all Linear layers in the classification head.
        for submodule in randomized_model.model.predictor.ffn.modules():
            if isinstance(submodule, nn.Linear):
                submodule.reset_parameters()

        # Stage 2: also randomize the MPNN readout layer W_o.
        if stage in ("head_wo", "full"):
            randomized_model.model.message_passing.W_o.reset_parameters()

        # Stage 3: also randomize the MPNN input & hidden message layers W_i and W_h.
        if stage == "full":
            randomized_model.model.message_passing.W_i.reset_parameters()
            randomized_model.model.message_passing.W_h.reset_parameters()

    randomized_model.to(device)
    randomized_model.device = device
    randomized_model.eval()
    return randomized_model


def compare_trained_vs_randomized(
    trained_attributions: dict[tuple[str, int, str], np.ndarray],
    randomized_attributions: dict[tuple[str, int, str], np.ndarray],
    tasks_by_smiles: dict[str, list[int]],
    method_names: list[str],
) -> pd.DataFrame:
    """Compare each xai method's trained-model atom scores against its randomized-model atom scores.

    For each `(molecule, task, xai method)`, computes Spearman rank correlation between the atom
    importance vector on the trained CheMeleon model and on the randomized model, then averages
    over molecules inside each `(task, xai method)`.
    """
    rows: list[dict[str, object]] = []
    for smiles, task_indices in tasks_by_smiles.items():
        for task_idx in task_indices:
            task_name = ALL_TASKS[task_idx]
            for method_name in method_names:
                rho = spearman_agreement(
                    trained_attributions[(smiles, task_idx, method_name)],
                    randomized_attributions[(smiles, task_idx, method_name)],
                )
                rows.append({"task": task_name, "method": method_name, "spearman": rho})

    return pd.DataFrame(rows).groupby(["task", "method"], as_index=False)["spearman"].mean()


def run_adebayo_sanity(
    model: CheMeleon,
    atom_mean: torch.Tensor,
    bond_mean: torch.Tensor,
    post_mp_mean: torch.Tensor,
    tasks_by_smiles: dict[str, list[int]],
    trained_attributions: dict[tuple[str, int, str], np.ndarray],
) -> pd.DataFrame:
    """Test whether each explainer depends on CheMeleon's learned weights.

    Randomizes CheMeleon top-down in 3 cascading depths (`head`, `head_wo`, `full`) x 3 seeds,
    re-runs each non-random explainer on the randomized model, and compares its atom rankings
    against `trained_attributions` via Spearman correlation (valid explainers drop toward 0).
    """
    results: list[pd.DataFrame] = []

    for stage in SANITY_STAGES:
        for seed in SANITY_SEEDS:
            randomized_model = randomize_chemeleon_cascading(model, stage=stage, seed=seed)
            all_explainers = build_explainers(
                randomized_model,
                atom_baseline_vector=atom_mean,
                bond_baseline_vector=bond_mean,
                post_mp_baseline_vector=post_mp_mean,
            )
            # Exclude the random xai method - meaningless
            non_random_explainers = {
                name: explainer for name, explainer in all_explainers.items() if name != "random"
            }

            randomized_attributions = compute_attributions(non_random_explainers, tasks_by_smiles)
            stage_df = compare_trained_vs_randomized(
                trained_attributions,
                randomized_attributions,
                tasks_by_smiles,
                list(non_random_explainers.keys()),
            )
            stage_df["stage"] = stage
            stage_df["seed"] = seed
            results.append(stage_df[["stage", "seed", "task", "method", "spearman"]])

    return pd.concat(results, ignore_index=True)
