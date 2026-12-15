import asyncio
from typing import Any

import pytest
import torch
from fastapi import FastAPI

from src.config import (
    BINARY_PREDICTION_THRESHOLDS,
    CHECKPOINT_PATH,
    IG_INTEGRATION_METHOD,
    IG_INTERNAL_BATCH_SIZE,
    IG_STEPS,
    TASKS,
    TASKS_NUMBER,
    TRAIN_MEAN_BASELINES_PATH,
)
from src.controller import gnn_router
from src.gnn_models.chemeleon import CheMeleon, load_train_mean_baselines
from src.service import MolecularInferenceService
from src.xai.integrated_gradients import IntegratedGradientsExplainer

FAST_IG_STEPS = 20


def create_controller_app(service: Any) -> FastAPI:
    """Build a FastAPI app mounting `gnn_router` with an isolated `asyncio.Lock`."""
    test_app = FastAPI()
    test_app.state.inference_service = service
    test_app.state.inference_lock = asyncio.Lock()
    test_app.include_router(gnn_router, prefix="/gnn-xai")
    return test_app


@pytest.fixture(scope="session")
def real_chemeleon() -> CheMeleon:
    """Trained `CheMeleon` model shared read-only across the integration test session."""
    thresholds = [BINARY_PREDICTION_THRESHOLDS[task] for task in TASKS]
    return CheMeleon(
        TASKS_NUMBER,
        torch.device("cpu"),
        thresholds,
        checkpoint_path=CHECKPOINT_PATH,
    )


@pytest.fixture(scope="session")
def train_mean_baselines() -> tuple[torch.Tensor, torch.Tensor]:
    """Training-set mean `(atom_mean, bond_mean)` baseline vectors."""
    return load_train_mean_baselines(TRAIN_MEAN_BASELINES_PATH)


@pytest.fixture(scope="session")
def fast_ig_explainer(
    real_chemeleon: CheMeleon,
    train_mean_baselines: tuple[torch.Tensor, torch.Tensor],
) -> IntegratedGradientsExplainer:
    """Real input-level `IntegratedGradientsExplainer` with 20 Gauss-Legendre steps for fast integration tests."""
    atom_mean, bond_mean = train_mean_baselines
    return IntegratedGradientsExplainer(
        predictor=real_chemeleon,
        steps=FAST_IG_STEPS,
        atom_baseline_vector=atom_mean,
        bond_baseline_vector=bond_mean,
        integration_method=IG_INTEGRATION_METHOD,
        internal_batch_size=FAST_IG_STEPS,
    )


@pytest.fixture(scope="session")
def production_ig_explainer(
    real_chemeleon: CheMeleon,
    train_mean_baselines: tuple[torch.Tensor, torch.Tensor],
) -> IntegratedGradientsExplainer:
    """Real input-level `IntegratedGradientsExplainer` using production `IG_STEPS` (50)."""
    atom_mean, bond_mean = train_mean_baselines
    return IntegratedGradientsExplainer(
        predictor=real_chemeleon,
        steps=IG_STEPS,
        atom_baseline_vector=atom_mean,
        bond_baseline_vector=bond_mean,
        integration_method=IG_INTEGRATION_METHOD,
        internal_batch_size=IG_INTERNAL_BATCH_SIZE,
    )


@pytest.fixture(scope="session")
def real_inference_service(
    real_chemeleon: CheMeleon, fast_ig_explainer: IntegratedGradientsExplainer
) -> MolecularInferenceService:
    """Real `MolecularInferenceService` wired to trained `CheMeleon` and input IG explainer."""
    return MolecularInferenceService(real_chemeleon, fast_ig_explainer)
