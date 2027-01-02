"""
Ingest a ChEMBL corpus CSV into Postgres with Morgan fingerprints and semantic embeddings.

How to run from the repo root (after `cd backend && uv run --project .. alembic upgrade head`):
    uv run python -m scripts.ingestion.ingest --csv experiments/rag/data/corpus/chembl37_corpus.csv
    uv run python -m scripts.ingestion.ingest --model chemeleon --checkpoint experiments/rag/models/chemeleon/<slug>/model.pt --csv <corpus>

Input:
    Corpus CSV containing at least `chembl_id` and `smiles` columns (built by `experiments.rag.corpus.build_corpus`).

Safe to re-run after interruptions: batches commit atomically and existing molecules, sources, and
embeddings for the same `(model, version)` are skipped. Running again with a different `--model`
or `--checkpoint` reuses existing molecules/fingerprints and only adds the new model's embeddings.
"""

import argparse
import logging
import time
from pathlib import Path
from uuid import UUID

import pandas as pd
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.app.src.db.models import Molecule, MoleculeEmbedding, MoleculeSource
from backend.app.src.rag.embeddings.base_embeddings import BaseEmbeddings
from scripts.ingestion.ingestion_config import ingestion_config

from .embeddings import MODELS, build_embedder
from .fingerprints import morgan_fingerprints, standardize_smiles

PROVIDER = "ChEMBL"

log = logging.getLogger("ingest")


def iterate_csv_chunks(path: Path, chunk_size: int):
    """Stream the corpus csv in chunks of (chembl_id, smiles) pairs."""
    df = pd.read_csv(
        path,
        usecols=["chembl_id", "smiles"],
        chunksize=chunk_size,
        dtype=str,
        keep_default_na=False,
    )

    for chunk in df:
        yield list(zip(chunk["chembl_id"], chunk["smiles"]))


def clean_chunk(chunk) -> tuple[dict[str, str], int]:
    """Standardize and deduplicate SMILES in a chunk, and return ({smiles: chembl_id}, n_unparseable)"""
    smiles_to_chembl: dict[str, str] = {}
    n_unparsable = 0

    for chembl_id, raw_smiles in chunk:
        smiles = standardize_smiles(raw_smiles)
        if smiles:
            smiles_to_chembl.setdefault(smiles, chembl_id)
        else:
            n_unparsable += 1
    return smiles_to_chembl, n_unparsable


def upsert_molecules(
    session: Session, smiles_to_chembl_id: dict[str, str]
) -> dict[str, UUID]:
    """Upsert molecules into the database and return its uuid."""
    molecules = [
        {
            "standardized_smiles": smiles,
            "morgan_fingerprint": morgan_fingerprints(smiles),
        }
        for smiles in smiles_to_chembl_id
    ]

    session.execute(
        insert(Molecule).on_conflict_do_nothing(index_elements=["standardized_smiles"]),
        molecules,
    )

    pairs = session.execute(
        select(Molecule.standardized_smiles, Molecule.id).where(
            Molecule.standardized_smiles.in_(smiles_to_chembl_id)
        )
    ).all()
    return dict(pairs)


def upsert_sources(
    session: Session, smiles_to_chembl: dict[str, str], molecule_ids: dict[str, UUID]
) -> None:
    sources = [
        {
            "provider": PROVIDER,
            "molecule_id": molecule_ids[smiles],
            "source_identifier": chembl_id,
        }
        for smiles, chembl_id in smiles_to_chembl.items()
    ]

    session.execute(insert(MoleculeSource).on_conflict_do_nothing(), sources)


def upsert_embeddings(
    session: Session, molecule_ids: dict[str, UUID], embedder: BaseEmbeddings
) -> int:
    embedded = set(
        session.scalars(
            select(MoleculeEmbedding.molecule_id).where(
                MoleculeEmbedding.molecule_id.in_(molecule_ids.values()),
                MoleculeEmbedding.embedding_model == embedder.name,
                MoleculeEmbedding.embedding_model_version == embedder.version,
            )
        )
    )

    to_embedd = [
        smiles
        for smiles, molecule_id in molecule_ids.items()
        if molecule_id not in embedded
    ]

    if not to_embedd:
        return 0

    embeddings = embedder.embedd_batch(to_embedd)
    molecule_embeddings = [
        {
            "molecule_id": molecule_ids[smiles],
            "embedding_model": embedder.name,
            "embedding_model_version": embedder.version,
            "embedding": embedding,
        }
        for smiles, embedding in zip(to_embedd, embeddings, strict=True)
    ]

    session.execute(
        insert(MoleculeEmbedding).on_conflict_do_nothing(), molecule_embeddings
    )
    return len(molecule_embeddings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load molecules with fingerprints and semantic embeddings into Postgres."
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="unimol",
        help="which embedder's vectors to store; each gets its own embedding_model_version",
    )
    parser.add_argument(
        "--checkpoint",
        help="fine-tuned backbone (experiments/rag/models/<family>/<slug>/model.pt)",
    )
    parser.add_argument(
        "--pretrained",
        help="--model gin only: the released start the checkpoint was fine-tuned from (contextpred, "
        "supervised_contextpred, ...). Part of the stored version, so it must match the slug.",
    )
    parser.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="corpus CSV with chembl_id,smiles columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = create_engine(ingestion_config.database_url)
    embedder = build_embedder(args.model, args.checkpoint, args.pretrained)

    log.info(
        "ingesting %s -> %s (%s/%s)",
        args.csv,
        engine.url.render_as_string(hide_password=True),
        embedder.name,
        embedder.version,
    )

    start = time.perf_counter()
    total_embedded, total_unparseable = 0, 0
    batch_no = 0

    try:
        with Session(engine) as session:
            for batch_no, chunk in enumerate(
                iterate_csv_chunks(args.csv, ingestion_config.page_size), start=1
            ):
                smiles_to_chembl, n_unparseable = clean_chunk(chunk)
                total_unparseable += n_unparseable
                if not smiles_to_chembl:
                    continue

                molecule_ids = upsert_molecules(session, smiles_to_chembl)
                upsert_sources(session, smiles_to_chembl, molecule_ids)
                n_embedded = upsert_embeddings(session, molecule_ids, embedder)
                session.commit()

                total_embedded += n_embedded
                skipped = f", {n_unparseable} unparseable" if n_unparseable else ""
                log.info(
                    "batch %d: %d embedded%s (%.1fs elapsed)",
                    batch_no,
                    n_embedded,
                    skipped,
                    time.perf_counter() - start,
                )
    except Exception:
        log.exception(
            "failed on batch %d; earlier batches are saved, re-run to resume", batch_no
        )
        raise

    log.info(
        "done in %.1fs: %d embedded, %d unparseable",
        time.perf_counter() - start,
        total_embedded,
        total_unparseable,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    main()
