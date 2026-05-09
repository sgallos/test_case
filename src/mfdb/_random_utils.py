"""Internal random-number-generator helpers shared across modules."""

from __future__ import annotations

import numpy as np

__all__ = ["as_generator"]


def as_generator(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Coerce ``rng`` into a :class:`numpy.random.Generator` instance.

    Parameters
    ----------
    rng : numpy.random.Generator, int, or None
        Existing generator, integer seed, or ``None`` (uses fresh entropy).

    Returns
    -------
    numpy.random.Generator
        ``rng`` itself if it is already a Generator; otherwise a new one
        seeded by ``np.random.default_rng(rng)``.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)
