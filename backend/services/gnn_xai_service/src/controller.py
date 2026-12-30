import logging

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .exceptions import ModelInferenceError, MoleculeValidationError
from .model import (
    ErrorResponse,
    GNNXAIInferenceResponse,
    HealthResponse,
    InferenceRequest,
)
from .validation import VALIDATION_ERROR_MESSAGES

logger = logging.getLogger(__name__)

gnn_router = APIRouter()


@gnn_router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Readiness probe: returns 200 when the inference service is initialized",
    responses={
        503: {
            "model": HealthResponse,
            "description": "Service Unavailable: Inference service is not initialized.",
        }
    },
)
async def health_endpoint(request: Request):
    """Report readiness without running an inference pass."""
    if getattr(request.app.state, "inference_service", None) is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable"},
        )
    return HealthResponse(status="ok")


@gnn_router.post(
    "/prediction_and_attribution",
    response_model=GNNXAIInferenceResponse,
    status_code=status.HTTP_200_OK,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Unprocessable Entity: RDKit failed to parse the given SMILES string or invalid molecular input.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal Server Error: GNN inference, shape assertion, or XAI computation failure.",
        },
    },
    summary="Run GNN prediction and XAI attribution for a given SMILES string",
)
async def prediction_and_attribution_endpoint(
    request: Request, payload: InferenceRequest
):
    """Serialize access with `inference_lock`, run prediction and XAI in a worker thread, and map errors to HTTP status codes."""
    inference_service = request.app.state.inference_service
    inference_lock = request.app.state.inference_lock

    # Acquire the single-inference lock asynchronously without blocking thread pool
    async with inference_lock:
        # Check if caller already disconnected/timed out while waiting in queue
        if await request.is_disconnected():
            logger.warning(
                "Client disconnected while waiting for inference lock. Aborting calculation."
            )
            return Response(status_code=499)

        try:
            result = await run_in_threadpool(
                inference_service.predict_and_explain, payload.smiles
            )
            return result

        except MoleculeValidationError as exc:
            logger.info("Molecule validation error (%s): %s", exc.code, exc)
            message = VALIDATION_ERROR_MESSAGES.get(
                exc.code, "Invalid molecular input."
            )
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={"message": message},
            )

        except (ModelInferenceError, RuntimeError):
            logger.exception("Internal model inference failure")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"message": "Internal inference engine failure."},
            )

        except Exception:
            logger.exception("Unexpected error occurred during inference")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "message": "An unexpected error occurred during prediction and attribution."
                },
            )
