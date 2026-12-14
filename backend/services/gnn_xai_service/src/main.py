import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import (
    BINARY_PREDICTION_THRESHOLDS,
    CHECKPOINT_PATH,
    DEVICE,
    IG_INTEGRATION_METHOD,
    IG_INTERNAL_BATCH_SIZE,
    IG_STEPS,
    TASKS,
    TASKS_NUMBER,
    TRAIN_MEAN_BASELINES_PATH,
)
from .controller import gnn_router
from .gnn_models.chemeleon import CheMeleon, load_train_mean_baselines
from .service import MolecularInferenceService
from .xai.integrated_gradients import IntegratedGradientsExplainer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and clean up the singleton inference service and async concurrency lock."""
    # Initialize the model and explainer once at startup
    thresholds = [BINARY_PREDICTION_THRESHOLDS[task] for task in TASKS]
    predictor = CheMeleon(
        TASKS_NUMBER,
        DEVICE,
        thresholds,
        checkpoint_path=CHECKPOINT_PATH,
    )
    atom_mean, bond_mean = load_train_mean_baselines(TRAIN_MEAN_BASELINES_PATH)
    explainer = IntegratedGradientsExplainer(
        predictor=predictor,
        steps=IG_STEPS,
        atom_baseline_vector=atom_mean,
        bond_baseline_vector=bond_mean,
        integration_method=IG_INTEGRATION_METHOD,
        internal_batch_size=IG_INTERNAL_BATCH_SIZE,
    )
    app.state.inference_service = MolecularInferenceService(
        predictor=predictor, explainer=explainer
    )
    # Lock to ensure only 1 request at a time executes the PyTorch model
    app.state.inference_lock = asyncio.Lock()

    try:
        yield
    finally:
        del app.state.inference_service
        del app.state.inference_lock


app = FastAPI(
    title="GNN and XAI Service",
    docs_url="/gnn-xai/docs",
    redoc_url="/gnn-xai/redoc",
    lifespan=lifespan,
)

app.include_router(gnn_router, prefix="/gnn-xai")
