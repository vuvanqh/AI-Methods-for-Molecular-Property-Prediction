TOX21_TASKS: list[str] = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]
CYP450_TASKS: list[str] = [
    "CYP2C19_Veith",
    "CYP2D6_Veith",
    "CYP3A4_Veith",
    "CYP1A2_Veith",
    "CYP2C9_Veith",
]
HERG_TASKS: list[str] = ["hERG_Karim"]

ALL_TASKS: list[str] = TOX21_TASKS + CYP450_TASKS + HERG_TASKS

TASK_GROUPS: dict[str, list[str]] = {
    "Tox21": TOX21_TASKS,
    "CYP450": CYP450_TASKS,
    "hERG": HERG_TASKS,
}


def get_task_group(task_name_or_idx: str | int) -> str:
    """Return the endpoint family (`'Tox21'`, `'CYP450'`, or `'hERG'`) for a task."""
    task_name = (
        ALL_TASKS[task_name_or_idx] if isinstance(task_name_or_idx, int) else task_name_or_idx
    )
    if task_name in TOX21_TASKS:
        return "Tox21"
    if task_name in CYP450_TASKS:
        return "CYP450"
    if task_name in HERG_TASKS:
        return "hERG"
    raise ValueError(f"Unknown task '{task_name}'.")
