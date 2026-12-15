"""Find the best threshold for each of CheMeleon's 18 tasks.

CheMeleon outputs a probability between 0 and 1 for each task. By default, anything >= 0.50 is
treated as positive (toxic/active). However, many toxicity assays have very few positive molecules
(3%-16%), so a flat 0.50 cutoff misses too many true positives.

How this script works:
  1. Loads validation predictions from all 5 cross-validation models (each molecule is predicted
     only by the model that did not train on it, and the held-out test set is never touched here).
  2. For each task, uses the GHOST method to test cutoffs from 0.05 to 0.90 across 100 random
     validation subsamples and pick the cutoff with the highest median agreement between
     predicted and true labels beyond random chance (Cohen's kappa).
  3. Checks how those chosen cutoffs perform on the separate held-out test set compared to 0.50,
     and saves the thresholds and test metrics to:
       - `experiments/gnn/xai/results/thresholds.json`
       - `experiments/gnn/xai/results/thresholds.csv`
"""

import json

import ghostml
import numpy as np
import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

from benchmark.setup import PREDICTION_CSVS, RESULTS_DIR, ensure_artifact
from model.config import ALL_TASKS

OUT_JSON = RESULTS_DIR / "thresholds.json"
OUT_CSV = RESULTS_DIR / "thresholds.csv"

THRESHOLDS_GRID = [i / 100 for i in range(5, 91)]  # 0.05, 0.06, ..., 0.90
RANDOM_SEED = 42
METRICS = ("kappa", "f1", "precision", "recall")


def load_cv_val_and_test_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load stacked 5-fold cross-validation predictions and champion Chemeleon test predictions."""
    val_parts: list[pd.DataFrame] = []
    for fold_idx in range(5):
        fold_df = pd.read_csv(ensure_artifact(PREDICTION_CSVS[fold_idx]))
        val_parts.append(fold_df[fold_df["split"] == "valid"])
    val_df = pd.concat(val_parts, ignore_index=True)

    champion_df = pd.read_csv(ensure_artifact(PREDICTION_CSVS["s42"]))
    test_df = champion_df[champion_df["split"] == "test"].reset_index(drop=True)
    return val_df, test_df


def extract_labeled_task(df: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(y_true, y_prob)` arrays with unlabeled `NaN` rows removed for `task`."""
    y_true = df[f"y_true_{task}"].to_numpy()
    y_prob = df[f"y_prob_{task}"].to_numpy()
    labeled_mask = ~np.isnan(y_true)
    return y_true[labeled_mask].astype(int), y_prob[labeled_mask].astype(float)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute binary classification metrics at a fixed decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_df, test_df = load_cv_val_and_test_predictions()

    rows: list[dict[str, object]] = []
    thresholds_by_task: dict[str, float] = {}

    for task in ALL_TASKS:
        # Fit threshold on 5 folds validation predictions.
        y_val, p_val = extract_labeled_task(val_df, task)
        calibrated_threshold = round(
            float(
                ghostml.optimize_threshold_from_predictions(
                    labels=y_val,
                    probs=p_val,
                    thresholds=THRESHOLDS_GRID,
                    random_seed=RANDOM_SEED,
                )
            ),
            4,
        )
        thresholds_by_task[task] = calibrated_threshold

        # evaluate new thresholds on the test set: default 0.50 vs. calibrated thresholds
        y_test, p_test = extract_labeled_task(test_df, task)
        metrics_val = compute_binary_metrics(y_val, p_val, calibrated_threshold)
        metrics_test_050 = compute_binary_metrics(y_test, p_test, 0.50)
        metrics_test_cal = compute_binary_metrics(y_test, p_test, calibrated_threshold)

        row: dict[str, object] = {
            "task": task,
            "val_n": len(y_val),
            "val_pos_rate": round(float(y_val.mean()), 4),
            "threshold_calibrated": calibrated_threshold,
            "val_kappa": round(metrics_val["kappa"], 4),
            "val_f1": round(metrics_val["f1"], 4),
            "test_n": len(y_test),
        }
        for metric in METRICS:
            row[f"test_{metric}_050"] = round(metrics_test_050[metric], 4)
            row[f"test_{metric}_calibrated"] = round(metrics_test_cal[metric], 4)
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUT_CSV, index=False)

    macro_summary = {}
    for metric in METRICS:
        macro_summary[f"macro_{metric}_050"] = round(float(results_df[f"test_{metric}_050"].mean()), 4)
        macro_summary[f"macro_{metric}_calibrated"] = round(float(results_df[f"test_{metric}_calibrated"].mean()), 4)

    summary = {
        "thresholds": thresholds_by_task,
        "test_macro_summary": macro_summary,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
