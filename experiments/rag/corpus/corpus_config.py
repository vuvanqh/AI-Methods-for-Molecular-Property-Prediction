from pathlib import Path

from pydantic_settings import BaseSettings

RAG_DIR = Path(__file__).resolve().parent.parent


class CorpusConfig(BaseSettings):
    chembl_db_path: Path = RAG_DIR / "data" / "chembl_33.db"
    tdc_data_dir: Path = RAG_DIR / "data" / "processed"
    output_dir: Path = RAG_DIR / "data" / "corpus"

    threshold: float = 5.0
    min_agreement: float = 0.7
    mol_per_target: int = 1500

    seed: int = 42


corpus_config = CorpusConfig()
