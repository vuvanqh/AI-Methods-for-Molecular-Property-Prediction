"""Run Integrated Gradients convergence ablation (step counts x quadrature rules) and save results.

Evaluates all 4 IG variants (`post_mp_ig`, `post_mp_ig_mean`, `input_ig`, `input_ig_mean`) across
5 step counts `(10, 20, 50, 100, 200)` and all 5 Captum integration methods on all calibrated
locked-test True Positives (`N_heavy >= 10`).

Outputs:
  - `experiments/gnn/xai/results/ig_convergence.csv.gz`
  - `experiments/gnn/xai/results/ig_convergence_summary.json`

Usage:
    experiments/gnn/.venv/bin/python experiments/gnn/xai/run_ig_convergence.py
"""

import json

import pandas as pd
import torch

from benchmark.ig_convergence import run_ig_convergence
from benchmark.setup import (
    RESULTS_DIR,
    SEED_CHECKPOINTS,
    TEST_CSV,
    THRESHOLDS_JSON,
    TRAIN_CSV,
    compute_train_mean_baselines,
    ensure_artifact,
    macro_average_by_task,
    select_true_positive_pairs,
)
from model.chemeleon import CheMeleon


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    champion_model = CheMeleon(ensure_artifact(SEED_CHECKPOINTS["s42"]), device=device)
    thresholds = json.loads(THRESHOLDS_JSON.read_text())["thresholds"]
    test_df = pd.read_csv(TEST_CSV)

    baselines_path = RESULTS_DIR / "train_mean_baselines.json"
    if baselines_path.exists():
        saved = json.loads(baselines_path.read_text())
        atom_mean = torch.tensor(saved["atom_mean"], dtype=torch.float32)
        bond_mean = torch.tensor(saved["bond_mean"], dtype=torch.float32)
        post_mp_mean = torch.tensor(saved["post_mp_mean"], dtype=torch.float32)
    else:
        atom_mean, bond_mean, post_mp_mean = compute_train_mean_baselines(champion_model, TRAIN_CSV)

    champion_tasks_by_smiles, _ = select_true_positive_pairs(test_df, thresholds, device)

    convergence_df = run_ig_convergence(
        champion_model,
        atom_mean,
        bond_mean,
        post_mp_mean,
        champion_tasks_by_smiles,
    )
    convergence_df.to_csv(RESULTS_DIR / "ig_convergence.csv.gz", index=False)

    summary_df = macro_average_by_task(
        convergence_df,
        ["variant", "integration_method", "n_steps"],
        ["completeness_rel_err", "spearman_vs_ref", "del_auc", "ins_auc"],
    )
    (RESULTS_DIR / "ig_convergence_summary.json").write_text(
        json.dumps(summary_df.round(4).to_dict(orient="records"), indent=2)
    )


if __name__ == "__main__":
    main()
