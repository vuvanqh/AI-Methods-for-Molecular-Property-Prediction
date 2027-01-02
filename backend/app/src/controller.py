from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from .db.session import get_db
from .model import ErrorResponse, HealthResponse, InferenceRequest, PredictionResponse
from .service import predict_properties
from .validation import VALIDATION_ERROR_MESSAGES, MoleculeValidationError

app_router = APIRouter()


@app_router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    description="Readiness probe: returns 200 when core dependencies are initialized.",
    responses={
        503: {
            "model": HealthResponse,
            "description": "Service Unavailable: Orchestrator dependencies are not initialized.",
        }
    },
)
async def health_endpoint(request: Request):
    state = request.app.state
    if (
        getattr(state, "retriever", None) is None
        or getattr(state, "gnn_client", None) is None
    ):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable"},
        )
    return HealthResponse(status="ok")


@app_router.post(
    "/predict-properties",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    description="Predicts properties using GNN, attributes to substructures using XAI, extracts similar molecules and generates summary",
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Unprocessable Entity: RDKit failed to parse the given SMILES string.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Service Unavailable: The isolated GNN-XAI microservice container is unreachable or timed out.",
        },
    },
)
async def predict_properties_endpoint(
    request: Request,
    payload: InferenceRequest,
    db: Session = Depends(get_db),
):
    state = request.app.state
    try:
        result = await predict_properties(
            payload.smiles,
            state.retriever,
            state.evidence_sources,
            state.llm_client,
            state.gnn_client,
            db,
        )
        return result

    except MoleculeValidationError as exc:
        message = VALIDATION_ERROR_MESSAGES.get(
            exc.code, "The molecule could not be processed."
        )
        return JSONResponse(
            status_code=422,
            content={"message": message},
        )

    except ValueError:
        return JSONResponse(
            status_code=422,
            content={"message": "The molecule could not be processed."},
        )

    except ConnectionError:
        return JSONResponse(
            status_code=503,
            content={"message": "GNN service unavailable."},
        )
