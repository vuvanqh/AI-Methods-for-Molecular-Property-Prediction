import asyncio
import logging

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from .analysis_logging import log_analysis
from .clients import GNNClient, LLMClient
from .db.analysis_status import AnalysisStatus
from .descriptors import describe_molecule, standardize_smiles
from .rag import Retriever
from .rag.augmentation import ClientStrategyBase, build_prompt, gather_evidence
from .rag.augmentation.prompt_builder import order_neighbours_for_prompt
from .rag.config import RAG_TOP_K, SOURCE_URL_TEMPLATES
from .rag.morgan_fingerprint_helper import get_molecular_formula
from .validation import validate_smiles

logger = logging.getLogger(__name__)


async def _summarize(llm_client: LLMClient, prompt: str) -> str:
    try:
        return await llm_client.get_summary(prompt)
    except (ConnectionError, RuntimeError) as exc:
        # an empty summary hides the interpretation card instead of failing the prediction
        logger.warning("LLM summary skipped: %s", exc)
        return ""


async def predict_properties(
    smiles: str,
    retriever: Retriever,
    evidence_sources: list[ClientStrategyBase],
    llm_client: LLMClient,
    gnn_client: GNNClient,
    db: Session,
) -> dict:
    validate_smiles(smiles)  # rejects invalid/SMILES outside of domain
    molecule = describe_molecule(smiles)
    standardized_smiles = standardize_smiles(smiles)
    analysis_config = {
        "input_smiles": smiles,
        "retrieval_type": retriever.retrieval_type.value,
        "top_k": RAG_TOP_K,
    }

    try:
        ret = retriever.create_retriever(db)
        results = order_neighbours_for_prompt(
            await run_in_threadpool(ret.retrieve, smiles, RAG_TOP_K)
        )

        # the external evidence lookups take as long as the GNN, so they run side by side
        gnn_data, (evidence, unavailable) = await asyncio.gather(
            gnn_client.get_prediction_and_attribution(smiles),
            gather_evidence(evidence_sources, molecule["smiles"], results),
        )
        llm_summary = await _summarize(
            llm_client,
            build_prompt(smiles, molecule, gnn_data, results, evidence, unavailable),
        )

        similar_compounds_list = [
            {
                "smiles": result.molecule.standardized_smiles,
                "molecular_formula": get_molecular_formula(
                    result.molecule.standardized_smiles
                ),
                "similarity_score": result.score,
                "fingerprint_score": result.fingerprint_score,
                "semantic_score": result.semantic_score,
                "match_type": result.match_type,
                "sources": [
                    SOURCE_URL_TEMPLATES[source.provider].format(
                        source.source_identifier
                    )
                    for source in result.molecule.molecule_sources
                    # a provider ingestion added but that has no link template yet
                    if source.provider in SOURCE_URL_TEMPLATES
                ],
            }
            for result in results
        ]

        response = {
            "molecule": molecule,
            "properties_xai_data": gnn_data,
            "similar_compounds": similar_compounds_list,
            "llm_summary": llm_summary,
        }
    except ValueError:
        raise
    except Exception:
        await run_in_threadpool(
            log_analysis,
            db,
            standardized_smiles,
            AnalysisStatus.FAILED,
            analysis_config,
            None,
        )
        raise

    await run_in_threadpool(
        log_analysis,
        db,
        standardized_smiles,
        AnalysisStatus.COMPLETED,
        analysis_config,
        response,
    )

    return response
