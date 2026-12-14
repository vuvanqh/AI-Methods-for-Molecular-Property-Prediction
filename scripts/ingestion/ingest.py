"""Fetch ChEMBL small molecules, compute Morgan fingerprints and semantic embeddings, load them into Postgres.

Run from the repo root, after creating the tables once with `cd backend && uv run --project .. alembic upgrade head`:
    uv run python -m scripts.ingestion.ingest --csv experiments/rag/data/corpus/chembl37_corpus.csv
    uv run python -m scripts.ingestion.ingest --model chemeleon         --checkpoint experiments/rag/models/chemeleon/<slug>/model.pt --csv <corpus>
Safe to re-run: molecules, sources and embeddings that already exist are skipped.

`--model` (with `--checkpoint` for a fine-tuned backbone) picks which embedder's vectors to store.
Each one lands under its own `embedding_model_version`, so running this once per model fills the table
for all of them without any of them overwriting another, and `eval_retrieval --model X --checkpoint Y`
then queries the version this wrote. Molecules, sources and fingerprints are shared and computed once;
a second model's pass only adds embeddings.
"""

import argparse
import asyncio
import csv
import logging
import math
import time

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from backend.app.src.db.models import Molecule, MoleculeEmbedding, MoleculeSource
from backend.app.src.rag.embeddings.base_embeddings import BaseEmbeddings

from .embeddings import MODELS, build_embedder
from .fetch_molecules import fetch_molecule_pages
from .fingerprints import morgan_fingerprint, standardize_smiles
from .source_data_models.chembl_source import ChEMBLSource

PROVIDER = "ChEMBL"

log = logging.getLogger("ingest")


class IngestSettings(BaseSettings):
    # default matches docker-compose.yml; DATABASE_URL in .env overrides it
    # 127.0.0.1 not localhost: on Windows localhost tries IPv6 first and hangs against Docker's IPv4-only port
    database_url: str = (
        "postgresql+psycopg://postgres:postgres@127.0.0.1:5433/molecules"
    )
    max_molecules: int = 10_000
    page_size: int = 1000  # ChEMBL's maximum
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


async def csv_pages(path: str, page_size: int):
    """The corpus CSV in the shape of ChEMBL API pages, so load_page treats both sources the same."""
    with open(path, newline="", encoding="utf-8") as f:
        records = [
            {"molecule_chembl_id": row["chembl_id"], "molecule_structures": {"canonical_smiles": row["smiles"]}}
            for row in csv.DictReader(f)
        ]
    for start in range(0, len(records), page_size):
        yield records[start : start + page_size]


def load_page(session: Session, records: list[dict], embedder: BaseEmbeddings) -> dict:
    """Upsert one page of ChEMBL records; returns counts and per-step timings for the log."""
    stats = {"unparseable": 0, "new_molecules": 0, "embedded": 0, "embed_s": 0.0}
    start = time.perf_counter()
    chembl_ids: dict[str, str] = {}
    for record in records:
        smiles = (record.get("molecule_structures") or {}).get("canonical_smiles")
        standardized = smiles and standardize_smiles(smiles)
        if standardized:
            chembl_ids.setdefault(standardized, record["molecule_chembl_id"])
        else:
            stats["unparseable"] += 1
    if not chembl_ids:
        return stats

    rows = [
        {"standardized_smiles": s, "morgan_fingerprint": morgan_fingerprint(s)}
        for s in chembl_ids
    ]
    stats["prepare_s"] = time.perf_counter() - start

    # RETURNING with DO NOTHING yields only the rows actually inserted, i.e. the new molecules
    stats["new_molecules"] = len(
        session.scalars(
            insert(Molecule)
            .on_conflict_do_nothing(index_elements=["standardized_smiles"])
            .returning(Molecule.id),
            rows,
        ).all()
    )

    molecule_ids = dict(
        session.execute(
            select(Molecule.standardized_smiles, Molecule.id).where(
                Molecule.standardized_smiles.in_(chembl_ids)
            )
        ).all()
    )

    session.execute(
        insert(MoleculeSource).on_conflict_do_nothing(),
        [
            {
                "provider": PROVIDER,
                "molecule_id": molecule_ids[s],
                "source_identifier": chembl_id,
            }
            for s, chembl_id in chembl_ids.items()
        ],
    )

    # embeddings are the slow step, so only compute the ones this model version doesn't have yet
    already_embedded = set(
        session.scalars(
            select(MoleculeEmbedding.molecule_id).where(
                MoleculeEmbedding.molecule_id.in_(molecule_ids.values()),
                MoleculeEmbedding.embedding_model == embedder.name,
                MoleculeEmbedding.embedding_model_version == embedder.version,
            )
        )
    )
    to_embed = [s for s, mid in molecule_ids.items() if mid not in already_embedded]
    if to_embed:
        embed_start = time.perf_counter()
        vectors = embedder.embedd_batch(to_embed)
        stats["embed_s"] = time.perf_counter() - embed_start
        session.execute(
            insert(MoleculeEmbedding).on_conflict_do_nothing(),
            [
                {
                    "molecule_id": molecule_ids[s],
                    "embedding_model": embedder.name,
                    "embedding_model_version": embedder.version,
                    "embedding": vector,
                }
                # strict: a length mismatch would attach embeddings to the wrong molecules
                for s, vector in zip(to_embed, vectors, strict=True)
            ],
        )

    session.commit()
    stats["embedded"] = len(to_embed)
    stats["total_s"] = time.perf_counter() - start
    return stats


def parse_args(settings: IngestSettings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load molecules with fingerprints and semantic embeddings into Postgres.")
    parser.add_argument(
        "--model", choices=MODELS, default="unimol",
        help="which embedder's vectors to store; each gets its own embedding_model_version",
    )
    parser.add_argument("--checkpoint", help="fine-tuned backbone (experiments/rag/models/<family>/<slug>/model.pt)")
    parser.add_argument(
        "--pretrained",
        help="--model gin only: the released start the checkpoint was fine-tuned from (contextpred, "
        "supervised_contextpred, ...). Part of the stored version, so it must match the slug.",
    )
    parser.add_argument(
        "--csv", help="corpus CSV with chembl_id,smiles columns (experiments/rag/build_corpus.py); "
        "default: the first --max-molecules ids from the ChEMBL API"
    )
    parser.add_argument("--max-molecules", type=int, default=settings.max_molecules, help="API source only")
    parser.add_argument("--page-size", type=int, default=settings.page_size, help="molecules per committed page")
    return parser.parse_args()


async def main() -> None:
    settings = IngestSettings()
    args = parse_args(settings)
    engine = create_engine(settings.database_url)
    embedder = build_embedder(args.model, args.checkpoint, args.pretrained)
    if args.csv:
        pages = csv_pages(args.csv, args.page_size)
        with open(args.csv, encoding="utf-8") as f:
            n_molecules = sum(1 for _ in f) - 1  # header
        source = f"the {n_molecules} molecules of {args.csv}"
    else:
        pages = fetch_molecule_pages(ChEMBLSource(), args.max_molecules, args.page_size)
        n_molecules = args.max_molecules
        source = f"up to {args.max_molecules} ChEMBL molecules"
    n_pages = math.ceil(n_molecules / args.page_size)
    log.info(
        "ingesting %s, %d per page, into %s (embeddings: %s/%s)",
        source,
        args.page_size,
        engine.url.render_as_string(hide_password=True),
        embedder.name,
        embedder.version,
    )
    totals = {"fetched": 0, "unparseable": 0, "new_molecules": 0, "embedded": 0}
    page_no, run_start = 0, time.perf_counter()  # page_no counts completed pages
    fetch_start = run_start
    try:
        with Session(engine) as session:
            async for page in pages:
                fetch_s = time.perf_counter() - fetch_start
                stats = load_page(session, page, embedder)
                for key in totals:
                    totals[key] += len(page) if key == "fetched" else stats[key]
                total_s = stats.get("total_s", 0.0)
                elapsed = time.perf_counter() - run_start
                # mean time of the pages so far; pages a re-run skips are fast, so the ETA starts low and catches up
                eta_min = elapsed / (page_no + 1) * (n_pages - page_no - 1) / 60
                log.info(
                    "page %d/%d (offset %d): %d fetched, %d unparseable, %d new molecules, %d embedded"
                    " | fetch %.1fs, prepare %.1fs, embed %.1fs, write %.1fs | elapsed %.0f min, ~%.0f min left",
                    page_no + 1,
                    n_pages,
                    page_no * args.page_size,
                    len(page),
                    stats["unparseable"],
                    stats["new_molecules"],
                    stats["embedded"],
                    fetch_s,
                    stats.get("prepare_s", 0.0),
                    stats["embed_s"],
                    total_s - stats.get("prepare_s", 0.0) - stats["embed_s"],
                    elapsed / 60,
                    eta_min,
                )
                page_no += 1
                fetch_start = time.perf_counter()
    except Exception:
        # pages are committed one by one, so a re-run skips everything before this point
        log.exception(
            "failed on page %d (offset %d); earlier pages are saved, re-run to continue",
            page_no + 1,
            page_no * args.page_size,
        )
        raise
    log.info(
        "done in %.1fs: %d fetched, %d unparseable, %d new molecules, %d embedded",
        time.perf_counter() - run_start,
        *totals.values(),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(
        logging.WARNING
    )  # one long request line per page; the page log covers it
    asyncio.run(main())
