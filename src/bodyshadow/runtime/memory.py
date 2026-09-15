"""Memory guard: fail with a legible message instead of letting Windows page the laptop to death."""

import psutil


class MemoryBudgetError(RuntimeError):
    """Not enough free RAM to continue safely."""


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def available_gb() -> float:
    return psutil.virtual_memory().available / 2**30


def assert_available_ram(min_gb: float, context: str) -> None:
    avail = available_gb()
    if avail < min_gb:
        raise MemoryBudgetError(
            f"{context}: only {avail:.2f} GB free, need {min_gb}. Lower stream.subsample_hz / "
            "stream.defender_radius_m / chunk size, or switch to configs/paths.kaggle.yaml"
        )
