"""Run all 4 CheMeleon XAI benchmarks and save results under `xai/results/`.

Evaluates explainers on True Positives from the test set with num_atoms >= 10:
(`y_true == 1`, `y_prob >= threshold[task]`, `N_heavy >= 10`):
  1. Faithfulness (`benchmark/faithfulness.py`) ->
       - `results/faithfulness_subgraph_decile.csv.gz`     (10%-step graph deletion/insertion + 11-point curves)
       - `results/faithfulness_zeroing_decile.csv.gz`      (10%-step feature zeroing + 11-point curves)
       - `results/faithfulness_subgraph_tie_aware.csv.gz`  (tie-group graph deletion/insertion)
       - `results/faithfulness_zeroing_tie_aware.csv.gz`   (tie-group feature zeroing)
  2. Agreement    (`benchmark/agreement.py`)    -> `results/agreement.csv`
  3. Sanity Check (`benchmark/sanity_check.py`) -> `results/sanity_check.csv`
  4. Stability    (`benchmark/stability.py`)    ->
       - `results/stability_cross_seed.csv.gz`             (3 training seeds: s42, s123, s777)
       - `results/stability_cross_fold.csv.gz`             (5 scaffold CV folds: fold0..4)

Usage:
    experiments/gnn/.venv/bin/python experiments/gnn/xai/run_xai_benchmark.py
"""

import json

import pandas as pd
import torch

from benchmark.agreement import evaluate_agreement
from benchmark.faithfulness import (
    evaluate_decile_faithfulness,
    evaluate_tie_aware_faithfulness,
)
from benchmark.sanity_check import run_adebayo_sanity
from benchmark.setup import (
    GNN_ROOT,
    RESULTS_DIR,
    SEED_CHECKPOINTS,
    TEST_CSV,
    THRESHOLDS_JSON,
    TRAIN_CSV,
    build_explainers,
    compute_attributions,
    compute_train_mean_baselines,
    ensure_artifact,
    macro_average_by_task,
    select_true_positive_pairs,
)
from benchmark.stability import run_model_stability
from model.chemeleon import CheMeleon


def build_summary_json(
    champion_tasks_by_smiles: dict[str, list[int]],
    shared_tasks_by_smiles: dict[str, list[int]],
    subgraph_decile_df: pd.DataFrame,
    zeroing_decile_df: pd.DataFrame,
    subgraph_tie_aware_df: pd.DataFrame,
    zeroing_tie_aware_df: pd.DataFrame,
    agreement_df: pd.DataFrame,
    sanity_df: pd.DataFrame,
    cross_seed_df: pd.DataFrame,
    cross_fold_df: pd.DataFrame,
) -> dict[str, object]:
    """Assemble a 1/18 equal-task macro-averaged JSON summary across all benchmark tables."""
    subgraph_macro = macro_average_by_task(subgraph_decile_df, ["method"], ["del_auc", "ins_auc"])
    subgraph_by_group = macro_average_by_task(
        subgraph_decile_df, ["task_group", "method"], ["del_auc", "ins_auc"]
    )
    subgraph_by_task = subgraph_decile_df.groupby(
        ["task", "task_group", "method"], as_index=False
    )[["del_auc", "ins_auc"]].mean()
    zeroing_macro = macro_average_by_task(zeroing_decile_df, ["method"], ["del_auc", "ins_auc"])
    subgraph_tie_aware_macro = macro_average_by_task(
        subgraph_tie_aware_df, ["method"], ["del_auc", "ins_auc"]
    )
    zeroing_tie_aware_macro = macro_average_by_task(
        zeroing_tie_aware_df, ["method"], ["del_auc", "ins_auc"]
    )

    sanity_per_seed = macro_average_by_task(sanity_df, ["stage", "seed", "method"], ["spearman"])
    sanity_macro = sanity_per_seed.groupby(["stage", "method"], as_index=False)["spearman"].agg(
        spearman_mean="mean", spearman_std="std"
    )
    cross_seed_macro = macro_average_by_task(cross_seed_df, ["method"], ["spearman"])
    cross_fold_macro = macro_average_by_task(cross_fold_df, ["method"], ["spearman"])

    return {
        "eval_counts": {
            "champion_pairs": sum(len(tasks) for tasks in champion_tasks_by_smiles.values()),
            "unique_champion_molecules": len(champion_tasks_by_smiles),
            "shared_stability_pairs": sum(len(tasks) for tasks in shared_tasks_by_smiles.values()),
            "unique_shared_molecules": len(shared_tasks_by_smiles),
        },
        "faithfulness_subgraph_decile_macro": subgraph_macro.round(4).to_dict(orient="records"),
        "faithfulness_subgraph_decile_by_group": subgraph_by_group.round(4).to_dict(orient="records"),
        "faithfulness_subgraph_decile_by_task": subgraph_by_task.round(4).to_dict(orient="records"),
        "faithfulness_zeroing_decile_macro": zeroing_macro.round(4).to_dict(orient="records"),
        "faithfulness_subgraph_tie_aware_macro": subgraph_tie_aware_macro.round(4).to_dict(orient="records"),
        "faithfulness_zeroing_tie_aware_macro": zeroing_tie_aware_macro.round(4).to_dict(orient="records"),
        "agreement_macro": agreement_df.round(4).to_dict(orient="records"),
        "sanity_check_macro": sanity_macro.round(4).to_dict(orient="records"),
        "stability_cross_seed_macro": cross_seed_macro.round(4).to_dict(orient="records"),
        "stability_cross_fold_macro": cross_fold_macro.round(4).to_dict(orient="records"),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load champion model, calibrated thresholds and get the test set
    champion_model = CheMeleon(ensure_artifact(SEED_CHECKPOINTS["s42"]), device=device)
    thresholds = json.loads(THRESHOLDS_JSON.read_text())["thresholds"]
    test_df = pd.read_csv(TEST_CSV)

    # Compute and save train.csv feature and post-MP mean baselines for IG
    atom_mean, bond_mean, post_mp_mean = compute_train_mean_baselines(champion_model, TRAIN_CSV)
    (RESULTS_DIR / "train_mean_baselines.json").write_text(
        json.dumps(
            {
                "source_csv": str(TRAIN_CSV.relative_to(GNN_ROOT)),
                "atom_mean": atom_mean.tolist(),
                "bond_mean": bond_mean.tolist(),
                "post_mp_mean": post_mp_mean.tolist(),
            },
            indent=2,
        )
    )

    # Select True Positives
    champion_tasks_by_smiles, shared_tasks_by_smiles = select_true_positive_pairs(
        test_df, thresholds, device
    )

    # compute all explainers' attributions once
    explainers = build_explainers(
        champion_model,
        atom_baseline_vector=atom_mean,
        bond_baseline_vector=bond_mean,
        post_mp_baseline_vector=post_mp_mean,
    )
    method_names = list(explainers.keys())
    attributions = compute_attributions(explainers, champion_tasks_by_smiles)

    # run benchmarks and save results
    subgraph_decile_df = evaluate_decile_faithfulness(
        champion_model, champion_tasks_by_smiles, method_names, attributions, protocol="induced_subgraph"
    )
    zeroing_decile_df = evaluate_decile_faithfulness(
        champion_model, champion_tasks_by_smiles, method_names, attributions, protocol="feature_zeroing"
    )
    subgraph_tie_aware_df = evaluate_tie_aware_faithfulness(
        champion_model, champion_tasks_by_smiles, method_names, attributions, protocol="induced_subgraph"
    )
    zeroing_tie_aware_df = evaluate_tie_aware_faithfulness(
        champion_model, champion_tasks_by_smiles, method_names, attributions, protocol="feature_zeroing"
    )
    agreement_df = evaluate_agreement(champion_tasks_by_smiles, method_names, attributions)
    sanity_df = run_adebayo_sanity(
        champion_model, atom_mean, bond_mean, post_mp_mean, champion_tasks_by_smiles, attributions
    )
    cross_seed_stability_df, cross_fold_stability_df = run_model_stability(device, shared_tasks_by_smiles)

    subgraph_decile_df.to_csv(RESULTS_DIR / "faithfulness_subgraph_decile.csv.gz", index=False)
    zeroing_decile_df.to_csv(RESULTS_DIR / "faithfulness_zeroing_decile.csv.gz", index=False)
    subgraph_tie_aware_df.to_csv(RESULTS_DIR / "faithfulness_subgraph_tie_aware.csv.gz", index=False)
    zeroing_tie_aware_df.to_csv(RESULTS_DIR / "faithfulness_zeroing_tie_aware.csv.gz", index=False)
    agreement_df.to_csv(RESULTS_DIR / "agreement.csv", index=False)
    sanity_df.to_csv(RESULTS_DIR / "sanity_check.csv", index=False)
    cross_seed_stability_df.to_csv(RESULTS_DIR / "stability_cross_seed.csv.gz", index=False)
    cross_fold_stability_df.to_csv(RESULTS_DIR / "stability_cross_fold.csv.gz", index=False)

    # 5. Save macro-averaged summary JSON.
    summary = build_summary_json(
        champion_tasks_by_smiles,
        shared_tasks_by_smiles,
        subgraph_decile_df,
        zeroing_decile_df,
        subgraph_tie_aware_df,
        zeroing_tie_aware_df,
        agreement_df,
        sanity_df,
        cross_seed_stability_df,
        cross_fold_stability_df,
    )
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
