"""Shared paths, explainers initialization, baselines calculation for IG explainers, test data selection."""

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from methods.atom_occlusion import AtomOcclusionExplainer
from methods.explainer_interface import XAIExplainer
from methods.input_ig import InputIntegratedGradientsExplainer
from methods.input_x_gradient import InputXGradientExplainer
from methods.post_mp_ig import PostMPIntegratedGradientsExplainer
from methods.random_explainer import RandomExplainer
from methods.sme import SubstructureMaskExplainer
from model.chemeleon import CheMeleon
from model.config import ALL_TASKS


XAI_ROOT = Path(__file__).resolve().parents[1]
GNN_ROOT = XAI_ROOT.parent
RESULTS_DIR = XAI_ROOT / "results"
THRESHOLDS_JSON = RESULTS_DIR / "thresholds.json"
DATA_DIR = GNN_ROOT / "gnn_data" / "data" / "processed"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
CV_FOLDS_DIR = DATA_DIR / "cv_folds"

RELEASE_BASE_URL = (
    "https://github.com/vuvanqh/AI-Methods-for-Molecular-Property-Prediction"
    "/releases/download/gnn-chemeleon-checkpoints"
)
CHECKPOINTS_DIR = GNN_ROOT / "checkpoints" / "chemeleon"

SEED_CHECKPOINTS: dict[str, Path] = {
    "s42": GNN_ROOT
    / "mlruns/1/4dd19b1103054233af75057bff5bc5c3/artifacts/s7_loss_focal_g1_nopw_best_ep7.pt",
    "s123": GNN_ROOT
    / "mlruns/1/ad11405e333e43f7b911f9ef248be76e/artifacts/s7_champion_s123_best_ep9.pt",
    "s777": GNN_ROOT
    / "mlruns/1/dac9dec73e8e4bf5879bcc04058a6fcb/artifacts/s7_champion_s777_best_ep11.pt",
}

CV_FOLD_CHECKPOINTS: dict[int, Path] = {
    0: GNN_ROOT
    / "mlruns/1/e9d81eaec615429ebebe25f856f1b219/artifacts/s7_champion_cv_fold0_best_ep7.pt",
    1: GNN_ROOT
    / "mlruns/1/085a7fdb663548ee99729868e42b1181/artifacts/s7_champion_cv_fold1_best_ep9.pt",
    2: GNN_ROOT
    / "mlruns/1/ac1fce005db84284b233c4f7db4a6b10/artifacts/s7_champion_cv_fold2_best_ep7.pt",
    3: GNN_ROOT
    / "mlruns/1/7744ecd4ed9f423385849fb629f51d6c/artifacts/s7_champion_cv_fold3_best_ep10.pt",
    4: GNN_ROOT
    / "mlruns/1/b8a870453f3a4f45a8233915542cd1a3/artifacts/s7_champion_cv_fold4_best_ep7.pt",
}

PREDICTION_CSVS: dict[str | int, Path] = {
    "s42": SEED_CHECKPOINTS["s42"].parent / "s7_loss_focal_g1_nopw_predictions.csv",
    0: CV_FOLD_CHECKPOINTS[0].parent / "s7_champion_cv_fold0_predictions.csv",
    1: CV_FOLD_CHECKPOINTS[1].parent / "s7_champion_cv_fold1_predictions.csv",
    2: CV_FOLD_CHECKPOINTS[2].parent / "s7_champion_cv_fold2_predictions.csv",
    3: CV_FOLD_CHECKPOINTS[3].parent / "s7_champion_cv_fold3_predictions.csv",
    4: CV_FOLD_CHECKPOINTS[4].parent / "s7_champion_cv_fold4_predictions.csv",
}


def ensure_artifact(local_path: Path) -> Path:
    """Use `local_path` if present in `mlruns/`, otherwise download once from the GitHub Release."""
    if local_path.exists():
        return local_path
    downloaded = CHECKPOINTS_DIR / local_path.name
    if not downloaded.exists():
        downloaded.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{RELEASE_BASE_URL}/{local_path.name}", downloaded)
    return downloaded

MIN_HEAVY_ATOMS = 10
SANITY_STAGES = ("head", "head_wo", "full")
SANITY_SEEDS = (42, 123, 777)


def build_explainers(
    model: CheMeleon,
    post_mp_steps: int = 50,
    input_ig_steps: int = 50,
    internal_batch_size: int = 16,
    atom_baseline_vector: torch.Tensor | None = None,
    bond_baseline_vector: torch.Tensor | None = None,
    post_mp_baseline_vector: torch.Tensor | None = None,
    random_seed: int = 42,
) -> dict[str, XAIExplainer]:
    """Instantiate all benchmark explainers for `model`:

      - `post_mp_ig`: Post-MP Integrated Gradients (zero baseline)
      - `post_mp_ig_mean`: Post-MP Integrated Gradients (training-mean embedding baseline, if provided)
      - `input_ig`: Input Integrated Gradients through message passing (zero baseline)
      - `input_ig_mean`: Input Integrated Gradients (training-mean atom/bond baseline, if provided)
      - `input_x_grad`: Input x Gradient through message passing
      - `atom_occlusion`: Leave-one-atom-out perturbation
      - `sme`: Substructure Mask Explanation (BRICS + Murcko + functional groups)
      - `random`: Standard-normal random control
    """
    explainers: dict[str, XAIExplainer] = {
        "post_mp_ig": PostMPIntegratedGradientsExplainer(model, n_steps=post_mp_steps),
    }
    if post_mp_baseline_vector is not None:
        explainers["post_mp_ig_mean"] = PostMPIntegratedGradientsExplainer(
            model,
            n_steps=post_mp_steps,
            baseline_vector=post_mp_baseline_vector,
        )

    explainers["input_ig"] = InputIntegratedGradientsExplainer(
        model,
        n_steps=input_ig_steps,
        internal_batch_size=internal_batch_size,
    )
    if atom_baseline_vector is not None and bond_baseline_vector is not None:
        explainers["input_ig_mean"] = InputIntegratedGradientsExplainer(
            model,
            n_steps=input_ig_steps,
            internal_batch_size=internal_batch_size,
            atom_baseline_vector=atom_baseline_vector,
            bond_baseline_vector=bond_baseline_vector,
        )

    explainers["input_x_grad"] = InputXGradientExplainer(model)
    explainers["atom_occlusion"] = AtomOcclusionExplainer(model)
    explainers["sme"] = SubstructureMaskExplainer(model)
    explainers["random"] = RandomExplainer(seed=random_seed)
    return explainers


@torch.no_grad()
def compute_train_mean_baselines(
    model: CheMeleon,
    train_csv_path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-feature means `(V_mean [72], E_mean [14], h_mean [2048])` on `train_csv_path`."""
    train_df = pd.read_csv(train_csv_path)
    unique_smiles = train_df["smiles"].dropna().unique().tolist()

    mol_graphs = [model.build_mol_graph(Chem.MolFromSmiles(s)) for s in unique_smiles]

    atom_sum = np.zeros(mol_graphs[0].V.shape[1])
    bond_sum = np.zeros(mol_graphs[0].E.shape[1])
    embedding_sum = np.zeros(2048)
    total_atoms = 0
    total_bonds = 0

    for mol_graph in mol_graphs:
        atom_sum += mol_graph.V.sum(axis=0)
        total_atoms += mol_graph.V.shape[0]
        if mol_graph.E.shape[0] > 0:
            bond_sum += mol_graph.E.sum(axis=0)
            total_bonds += mol_graph.E.shape[0]
        batch_graph = model.build_batch_mol_graph([mol_graph])
        embeddings = model.get_embeddings(batch_graph).cpu().numpy()
        embedding_sum += embeddings.sum(axis=0)

    atom_mean = torch.tensor(atom_sum / total_atoms, dtype=torch.float32)
    bond_mean = torch.tensor(bond_sum / total_bonds, dtype=torch.float32)
    post_mp_mean = torch.tensor(embedding_sum / total_atoms, dtype=torch.float32)
    return atom_mean, bond_mean, post_mp_mean


def select_true_positive_pairs(
    test_df: pd.DataFrame,
    thresholds: dict[str, float],
    device: torch.device,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Select True Positive molecules (with at least `MIN_HEAVY_ATOMS` atoms) and their active tasks.

    Returns two dicts mapping `smiles -> list[task_idx]`:
      - `champion_tasks_by_smiles`: all True Positives of the best Chemeleon model.
      - `shared_tasks_by_smiles`: subset of `champion_tasks_by_smiles` where all 8 Chemeleon models
        (3 seeds + 5 folds) predict positive - for stability check.
    """
    # keep only molecules that have >= MIN_HEAVY_ATOMS and at least one positive label.
    all_mols = [Chem.MolFromSmiles(s) for s in test_df["smiles"]]
    enough_atoms = np.array([mol.GetNumAtoms() >= MIN_HEAVY_ATOMS for mol in all_mols])
    has_positive_label = (test_df[ALL_TASKS].to_numpy() == 1).any(axis=1)
    candidate_mask = enough_atoms & has_positive_label

    candidate_df = test_df.loc[candidate_mask].reset_index(drop=True)
    candidate_smiles = candidate_df["smiles"].tolist()
    candidate_mols = [mol for mol, keep in zip(all_mols, candidate_mask) if keep]
    positive_labels = candidate_df[ALL_TASKS].to_numpy() == 1
    threshold_array = np.array([thresholds[task_name] for task_name in ALL_TASKS])

    # predict probabilities across all 8 checkpoints on the candidate molecules.
    all_checkpoints = list(SEED_CHECKPOINTS.values()) + list(CV_FOLD_CHECKPOINTS.values())
    all_models_positive_mask = np.ones((len(candidate_smiles), len(ALL_TASKS)), dtype=bool)
    candidate_mol_graphs = None
    champion_probs = None

    for ckpt_path in all_checkpoints:
        ckpt_model = CheMeleon(ensure_artifact(ckpt_path), device=device)
        if candidate_mol_graphs is None:
            # same mol graphs for all models so computed once
            candidate_mol_graphs = [ckpt_model.build_mol_graph(mol) for mol in candidate_mols]
        probs = torch.sigmoid(ckpt_model.predict_mol_graphs(candidate_mol_graphs)).cpu().numpy()

        if ckpt_path == SEED_CHECKPOINTS["s42"]:
            champion_probs = probs
        all_models_positive_mask &= probs >= threshold_array

    # collect predicted True Positive and labeled Positive tasks per molecule.
    is_true_positive = positive_labels & (champion_probs >= threshold_array)
    champion_tasks_by_smiles: dict[str, list[int]] = {}
    shared_tasks_by_smiles: dict[str, list[int]] = {}

    for mol_idx, smiles in enumerate(candidate_smiles):
        # tasks where the best Chemeleon correctly predicts positive.
        champion_tasks = [
            task_idx for task_idx in range(len(ALL_TASKS)) if is_true_positive[mol_idx, task_idx]
        ]
        if champion_tasks:
            champion_tasks_by_smiles[smiles] = champion_tasks

        # subset of champion_tasks where ALL 8 checkpoints also predict positive.
        shared_tasks = [
            task_idx for task_idx in champion_tasks if all_models_positive_mask[mol_idx, task_idx]
        ]
        if shared_tasks:
            shared_tasks_by_smiles[smiles] = shared_tasks

    return champion_tasks_by_smiles, shared_tasks_by_smiles


def compute_attributions(
    explainers: dict[str, XAIExplainer],
    tasks_by_smiles: dict[str, list[int]],
) -> dict[tuple[str, int, str], np.ndarray]:
    """Run every explainer once on every molecule and return `(smiles, task_idx, method) -> atom_scores`."""
    attributions: dict[tuple[str, int, str], np.ndarray] = {}
    for smiles, task_indices in tasks_by_smiles.items():
        mol = Chem.MolFromSmiles(smiles)
        for method_name, explainer in explainers.items():
            scores = explainer.explain(mol, task_indices=task_indices)
            for row_idx, task_idx in enumerate(task_indices):
                attributions[(smiles, task_idx, method_name)] = scores[row_idx]
    return attributions


def macro_average_by_task(
    df: pd.DataFrame,
    group_columns: list[str],
    metric_columns: list[str],
) -> pd.DataFrame:
    """Average `metric_columns` within each task first, then average equally across all 18 tasks."""
    # one mean per (group_columns, task) so big tasks don't outweigh small tasks
    task_means = df.groupby(group_columns + ["task"], as_index=False)[metric_columns].mean()
    # average those 18 task means equally for each combination of group_columns
    return task_means.groupby(group_columns, as_index=False)[metric_columns].mean()

