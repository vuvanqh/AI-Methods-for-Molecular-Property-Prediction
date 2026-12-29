MORGAN_FINGERPRINT_SIZE = 2048
MORGAN_FINGERPRINT_RADIUS = 2
RAG_TOP_K = 5
# molecule_sources stores the provider's identifier; the link the frontend shows is built from it
SOURCE_URL_TEMPLATES = {"ChEMBL": "https://www.ebi.ac.uk/chembl/explore/compound/{}"}

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT_ENV = Path(__file__).resolve().parents[4] / ".env"


class UniMolSettings(BaseSettings):
    model_name: str = "unimolv1"
    # fine-tuned backbone from experiments/rag/finetune_embeddings.py (env UNIMOL_CHECKPOINT); None = pretrained weights
    unimol_checkpoint: str | None = None
    batch_size: int = 32
    remove_hydrogens: bool = False
    idle_unload_seconds: float = 600
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT_ENV, ".env"), env_file_encoding="utf-8", extra="ignore"
    )


class GINSettings(BaseSettings):
    """A pretrained molecular GIN/GINE as the semantic embedder: a 2D graph model, fast on CPU.

    The architecture constants are fixed by the released checkpoints (Hu et al., MIT licensed) and
    are settings only so a differently-shaped checkpoint can be pointed at without a code change.
    `pretrained` picks which released weight file to download: contextpred, infomax, edgepred,
    masking, or their supervised_* variants.
    """

    pretrained: str = "contextpred"
    weights_url: str = "https://github.com/snap-stanford/pretrain-gnns/raw/refs/heads/master/chem/model_gin/{name}.pth"
    weights_dir: str = str(REPO_ROOT_ENV.parent / ".cache" / "gnn")
    # fine-tuned backbone from experiments/rag/finetune_embeddings.py (env GIN_CHECKPOINT)
    checkpoint: str | None = None
    num_layer: int = 5
    emb_dim: int = 300
    batch_size: int = 256
    idle_unload_seconds: float = 600
    model_config = SettingsConfigDict(
        env_prefix="gin_",
        env_file=(REPO_ROOT_ENV, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


class ChemeleonSettings(BaseSettings):
    """CheMeleon as the semantic embedder: a pretrained D-MPNN, 2048-dimensional, 2D graphs only.

    The architecture is not configurable here on purpose --- d_h, depth and the feature dimensions come
    out of the checkpoint's own `hyper_parameters`, so the weights can never disagree with the settings.
    """

    weights_url: str = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
    weights_dir: str = str(REPO_ROOT_ENV.parent / ".cache" / "chemeleon")
    # fine-tuned backbone from experiments/rag/finetune_embeddings.py (env CHEMELEON_CHECKPOINT).
    # This default is the deployed embedder, chosen in rag_results/04: the best leak-free run
    # (probe_objective_mean 0.543). supervised_* GIN starts score higher, but their pretraining saw
    # property labels, so they leak into the 18-endpoint evaluation.
    # The weights live in the package, as the GNN service's predictor does, so the image's `COPY src` is
    # enough. The directory keeps the training run's slug because the stored embedding version is built
    # from it: rename it and retrieval asks Postgres for a version nothing was ingested under.
    checkpoint: str | None = str(
        Path(__file__).resolve().parent
        / "models/chemeleon_lr0.0003_head0.0003_bs32_wd0.01/model.pt"
    )
    batch_size: int = 64
    idle_unload_seconds: float = 600
    model_config = SettingsConfigDict(
        env_prefix="chemeleon_",
        env_file=(REPO_ROOT_ENV, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


class RetrievalSettings(BaseSettings):
    # Kept for .env / tracking backwards compatibility; HybridRetrieval now uses unweighted stratified fusion.
    fingerprint_weight: float = 0.5
    semantic_weight: float = 0.5
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT_ENV, ".env"), env_file_encoding="utf-8", extra="ignore"
    )


class PromptBuilderSettings(BaseSettings):
    # 15 guarantees room for 1 measurement per tracked ChEMBL safety target (11 targets) plus general context.
    max_evidence_per_molecule: int = 15
    abstract_max_chars: int = 500
    top_attributed_atoms: int = 3
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT_ENV, ".env"), env_file_encoding="utf-8", extra="ignore"
    )


# Endpoint -> ChEMBL human single-protein target ids measuring the same biology (checked against ChEMBL 37).
# Ordered by clinical/safety priority: hERG cardiotoxicity -> CYP450 drug-drug interactions -> Tox21 nuclear receptors.
# The five SR-* stress-response endpoints have no single protein target id.
ENDPOINT_TARGETS: dict[str, set[str]] = {
    "hERG_Karim": {"CHEMBL240"},  # KCNH2
    "CYP3A4_Veith": {"CHEMBL340"},
    "CYP2D6_Veith": {"CHEMBL289"},
    "CYP2C9_Veith": {"CHEMBL3397"},
    "CYP2C19_Veith": {"CHEMBL3622"},
    "CYP1A2_Veith": {"CHEMBL3356"},
    "NR-AR": {"CHEMBL1871"},
    "NR-AR-LBD": {"CHEMBL1871"},
    "NR-ER": {"CHEMBL206"},  # ESR1
    "NR-ER-LBD": {"CHEMBL206"},
    "NR-AhR": {"CHEMBL3201"},
    "NR-Aromatase": {"CHEMBL1978"},  # CYP19A1
    "NR-PPAR-gamma": {"CHEMBL235"},
}
ENDPOINT_TARGET_PRIORITY: dict[str, int] = {}
for _rank_idx, _tids in enumerate(ENDPOINT_TARGETS.values()):
    for _tid in _tids:
        ENDPOINT_TARGET_PRIORITY.setdefault(_tid, _rank_idx)
ENDPOINT_TARGET_IDS: set[str] = set(ENDPOINT_TARGET_PRIORITY)


unimolSettings = UniMolSettings()
chemeleonSettings = ChemeleonSettings()
ginSettings = GINSettings()
retrievalSettings = RetrievalSettings()
promptBuilderSettings = PromptBuilderSettings()

CHEMBL_DOCUMENT_URL = "https://www.ebi.ac.uk/chembl/explore/document/{}"
