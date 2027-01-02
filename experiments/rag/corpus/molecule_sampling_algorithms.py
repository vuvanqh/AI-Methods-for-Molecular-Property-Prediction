import random

import pandas as pd


def random_sampling(labels: pd.Series, cap: int, seed: int):
    """Randomly sample up to `cap` molecules per label."""
    rng = random.Random(seed)

    active_labels, inactive_labels = (
        sorted(labels.index[labels == 1]),
        sorted(labels.index[labels == 0]),
    )  # sort to ensure reproducibility

    n_active = min(cap // 2, len(active_labels))
    n_inactive = min(cap - n_active, len(inactive_labels))
    n_active = min(cap - n_inactive, len(active_labels))

    active_sample = rng.sample(active_labels, n_active)
    inactive_sample = rng.sample(inactive_labels, n_inactive)

    return set(active_sample + inactive_sample)
