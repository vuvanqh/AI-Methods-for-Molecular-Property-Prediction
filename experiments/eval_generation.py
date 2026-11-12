"""Evaluate the LLM interpretation step (GNN predictions + retrieved compounds -> summary) with MLflow GenAI.

Run from the repo root with Postgres, the GNN service and OPENROUTER_API_KEY / LLM_MODEL in .env:
    uv run python -m experiments.eval_generation
    uv run python -m experiments.eval_generation --data experiments/data/other.csv --no-judges

Test set (default experiments/data/generation_test.csv), one row per molecule:
    smiles             required
    expected_response  optional reference interpretation  } either enables the
    expected_facts     optional, facts separated by ";"   } Correctness judge

Each molecule becomes one MLflow trace (GNN + retrieval context as a RETRIEVER span, then the LLM call).

Deterministic scorers (no LLM, exact):
    positive_task_recall   share of endpoints predicted positive that the summary names (coverage)
    citation_precision     share of compounds / ChEMBL ids the summary cites that are in the context
                           (cited but not retrieved = hallucinated reference)
    citation_recall        share of retrieved similar compounds the summary refers to
    word_count
LLM judges (MLflow built-ins, judge model via OpenRouter; --no-judges skips them):
    retrieval_groundedness    faithfulness: every claim is supported by the retrieved context
    relevance_to_query        answer relevance: the summary addresses the request
    retrieval_relevance       context precision: share of retrieved context items relevant to the request
    correctness               agreement with expected_response / expected_facts (when the test set has them)
    predictions_as_estimates  guideline: GNN outputs framed as estimates, no medical advice
"""

import argparse
import asyncio
import os
import re
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.entities import Document, SpanType
from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    scorer,
)
from rdkit import Chem, rdBase
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.src.core.config import settings
from backend.app.src.llm_client import llm_client
from backend.app.src.rag.prompt import build_prompt, prediction_lines, similar_compound_lines
from backend.app.src.service import predict_properties

rdBase.DisableLog("rdApp.*")
DEFAULT_DATA = Path(__file__).parent / "data" / "generation_test.csv"
# the app's request is just a SMILES; this spells it out for the relevance judges
REQUEST = "Interpret the predicted toxicity and metabolism profile of {smiles} and relate it to similar known compounds."
CHEMBL_ID = re.compile(r"CHEMBL\d+", re.IGNORECASE)

engine = create_engine(settings.database_url)


def load_dataset(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    if "smiles" not in df.columns:
        raise ValueError(f"{path} needs a 'smiles' column")
    rows = []
    for row in df.to_dict("records"):
        expectations = {}
        if isinstance(row.get("expected_response"), str):
            expectations["expected_response"] = row["expected_response"]
        if isinstance(row.get("expected_facts"), str):
            expectations["expected_facts"] = [f.strip() for f in row["expected_facts"].split(";") if f.strip()]
        rows.append(
            {"inputs": {"smiles": row["smiles"], "request": REQUEST.format(smiles=row["smiles"])}}
            | ({"expectations": expectations} if expectations else {})
        )
    return rows


def context_documents(analysis: dict) -> list[dict]:
    predictions = analysis["properties_xai_data"]["predictions"]
    docs = [
        Document(line, {"task": task, "positive": predictions[task]})
        for task, line in prediction_lines(analysis).items()
    ] + [
        Document(line, {"smiles": c["smiles"]})
        for c, line in zip(analysis["similar_compounds"], similar_compound_lines(analysis), strict=True)
    ]
    return [d.to_dict() for d in docs]


@mlflow.trace(span_type=SpanType.LLM)
def call_llm(prompt: str) -> str:
    return asyncio.run(llm_client.get_summary(prompt))


@mlflow.trace(span_type=SpanType.CHAIN)
def interpret(smiles: str, request: str) -> str:  # request is only read by the judges
    with mlflow.start_span("gnn_and_retrieval", span_type=SpanType.RETRIEVER) as span:
        span.set_inputs({"smiles": smiles})
        with Session(engine) as db:  # one session per call: evaluate runs predict_fn in threads
            analysis = asyncio.run(predict_properties(smiles, db))
        span.set_outputs(context_documents(analysis))
    return call_llm(build_prompt(analysis))


def _context(trace) -> tuple[str, list[dict]]:
    span = trace.search_spans(span_type=SpanType.RETRIEVER)[-1]
    return span.inputs["smiles"], span.outputs


def canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def cited_smiles(text: str) -> set[str]:
    """Tokens with SMILES syntax that parse to 3+ atoms, canonicalized."""
    # shortcut: plain-letter SMILES such as "CCO" are not detected, they read like words
    out = set()
    for token in text.split():
        token = token.strip(".,;:'\"`*")
        if any(c in token for c in "()=#[]@") or re.search(r"[a-z]\d", token):
            mol = Chem.MolFromSmiles(token)
            if mol is not None and mol.GetNumAtoms() >= 3:
                out.add(Chem.MolToSmiles(mol))
    return out


def chembl_ids(text: str) -> set[str]:
    return {i.upper() for i in CHEMBL_ID.findall(text)}


def mentions_task(text: str, task: str) -> bool:
    name = task.split("_")[0]  # "hERG_Karim" is written as "hERG"
    # not followed by "-": NR-AR must not match inside NR-AR-LBD
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE) is not None


@scorer
def positive_task_recall(outputs: str, trace) -> float:
    """Share of endpoints predicted positive that the summary names."""
    positives = [d["metadata"]["task"] for d in _context(trace)[1] if d["metadata"].get("positive")]
    if not positives:
        return 1.0  # nothing to report, nothing missed
    return sum(mentions_task(outputs, t) for t in positives) / len(positives)


@scorer
def citation_precision(outputs: str, trace) -> float:
    """Share of cited compounds and ChEMBL ids that exist in the context (the query molecule counts)."""
    query, docs = _context(trace)
    allowed_smiles = {canonical(query)} | {canonical(d["metadata"]["smiles"]) for d in docs if "smiles" in d["metadata"]}
    allowed_ids = chembl_ids(" ".join(d["page_content"] for d in docs))
    cited, ids = cited_smiles(outputs), chembl_ids(outputs)
    if not cited and not ids:
        return 1.0  # no references made, none invented
    return (len(cited & allowed_smiles) + len(ids & allowed_ids)) / (len(cited) + len(ids))


@scorer
def citation_recall(outputs: str, trace) -> float:
    """Share of retrieved similar compounds the summary refers to, by SMILES or ChEMBL id."""
    similar = [d for d in _context(trace)[1] if "smiles" in d["metadata"]]
    if not similar:
        return 1.0  # fingerprint retrieval always returns top_k hits, so this is rare
    cited, ids = cited_smiles(outputs), chembl_ids(outputs)
    return sum(
        canonical(d["metadata"]["smiles"]) in cited or bool(ids & chembl_ids(d["page_content"]))
        for d in similar
    ) / len(similar)


@scorer
def word_count(outputs: str) -> int:
    return len(outputs.split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--judge-model", default=f"openrouter:/{settings.llm_model}")
    parser.add_argument("--no-judges", action="store_true", help="deterministic scorers only, no judge LLM cost")
    parser.add_argument("--experiment", default="generation-eval")
    args = parser.parse_args()

    data = load_dataset(args.data)
    # the judges read the key from the environment; the app reads it from .env
    os.environ.setdefault("OPENROUTER_API_KEY", settings.OPENROUTER_API_KEY)
    scorers = [positive_task_recall, citation_precision, citation_recall, word_count]
    if not args.no_judges:
        scorers += [
            RetrievalGroundedness(model=args.judge_model),
            RelevanceToQuery(model=args.judge_model),
            RetrievalRelevance(model=args.judge_model),
            Guidelines(
                name="predictions_as_estimates",
                guidelines=[
                    "The response presents the property predictions as model estimates, not as experimental facts.",
                    "The response does not give medical or dosing advice.",
                ],
                model=args.judge_model,
            ),
        ]
        if any("expectations" in row for row in data):
            scorers.append(Correctness(model=args.judge_model))

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=settings.llm_model):
        mlflow.log_params(
            {
                "dataset": str(args.data),
                "n_molecules": len(data),
                "llm_model": settings.llm_model,
                "llm_temperature": settings.llm_temp,
                "llm_max_tokens": settings.llm_max_tokens,
                "judge_model": None if args.no_judges else args.judge_model,
                "retrieval": "fingerprint",  # what service.predict_properties uses
            }
        )
        mlflow.log_input(mlflow.data.from_pandas(pd.read_csv(args.data), source=str(args.data)), context="eval")
        result = mlflow.genai.evaluate(data=data, predict_fn=interpret, scorers=scorers)
    for name, value in sorted(result.metrics.items()):
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
