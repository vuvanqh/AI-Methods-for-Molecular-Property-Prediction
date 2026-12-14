"""Service configuration constants: target endpoints (Tox21, CYP450, hERG), calibrated thresholds, checkpoint paths, device, and IG settings."""

from pathlib import Path

import torch

# Prediction target groups

TOX_21 = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]
CYP450 = [
    "CYP2C19",
    "CYP2D6",
    "CYP3A4",
    "CYP1A2",
    "CYP2C9",
]
HERG = [
    "hERG_Karim",
]

TASKS = TOX_21 + CYP450 + HERG
TASKS_NUMBER = len(TASKS)

# calibrated thresholds
BINARY_PREDICTION_THRESHOLDS: dict[str, float] = {
    # Tox21
    "NR-AR": 0.58,
    "NR-AR-LBD": 0.37,
    "NR-AhR": 0.48,
    "NR-Aromatase": 0.40,
    "NR-ER": 0.41,
    "NR-ER-LBD": 0.43,
    "NR-PPAR-gamma": 0.38,
    "SR-ARE": 0.47,
    "SR-ATAD5": 0.39,
    "SR-HSE": 0.44,
    "SR-MMP": 0.56,
    "SR-p53": 0.42,
    # CYP450
    "CYP2C19": 0.53,
    "CYP2D6": 0.50,
    "CYP3A4": 0.50,
    "CYP1A2": 0.50,
    "CYP2C9": 0.48,
    # hERG
    "hERG_Karim": 0.57,
}

# best CheMeleon checkpoint and training set mean baselines for XAI
MODELS_DIR = Path(__file__).resolve().parent / "gnn_models"
CHECKPOINT_PATH = MODELS_DIR / "chemeleon_s42.pt"
TRAIN_MEAN_BASELINES_PATH = MODELS_DIR / "train_mean_baselines.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IG_STEPS = 50
IG_INTEGRATION_METHOD = "gausslegendre"
IG_INTERNAL_BATCH_SIZE = 50
