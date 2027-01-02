from backend.app.src.rag.config import (
    ENDPOINT_TARGET_IDS,
    ENDPOINT_TARGETS,
)


ROC_AUC_LABELS = {"hERG_Karim"}
METADATA_COLUMNS = {
    "chembl_id",
    "inchikey",
    "origin",
    "scaffold",
    "n_known",
    "n_positive",
    "measured_families",
    "positive_families",
}

SELECTION_STRATEGIES = ("tiered", "tiered_blind", "potency", "endpoint_only")
CENSORED_RELATIONS = {">", ">=", "<", "<="}
INACTIVE_COMMENTS = {
    "not active",
    "inactive",
    "inhibition < 50% @ 10 um and thus dose-reponse curve not measured",
}
ACTIVE_COMMENTS = {"active", "potent", "inhibitor"}
