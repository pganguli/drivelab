"""Seeding utilities for fully reproducible simulation.

All stateful random components (plants, noise filters, collision detectors)
receive independent :class:`numpy.random.Generator` instances spawned from a
shared :class:`numpy.random.SeedSequence`.  This guarantees that:

* The same integer seed always produces identical rollouts.
* Multiple workers in a ``VecEnv`` can use different seeds without correlation.
* No ``numpy.random`` global state is ever modified.
"""

import numpy as np
from numpy.random import SeedSequence


def spawn_rngs(seed: int | None, n: int) -> list:
    """Spawn ``n`` independent :class:`numpy.random.Generator` instances.

    Args:
        seed: Root integer seed, or ``None`` for a random seed.
        n:    Number of independent generators to produce.

    Returns:
        List of ``n`` independent :class:`numpy.random.Generator` objects.

    Raises:
        ValueError: If ``n`` is not positive.

    Example::

        plant_rng, sensor_rng, reward_rng = spawn_rngs(42, 3)
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    ss = SeedSequence(seed)
    return [np.random.default_rng(child) for child in ss.spawn(n)]


def child_rng(parent_rng: np.random.Generator, n: int) -> list:
    """Spawn ``n`` child generators from an existing generator.

    This is useful when a component (e.g. :class:`~drivelab.sensors.base.SensorSuite`)
    needs to distribute independent seeds to its sub-components at ``reset()``
    time without access to the original seed integer.

    Args:
        parent_rng: Parent generator to derive child seeds from.
        n:          Number of child generators to produce.

    Returns:
        List of ``n`` independent :class:`numpy.random.Generator` objects.

    Raises:
        ValueError: If ``n`` is not positive.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    ss = SeedSequence(parent_rng.integers(2 ** 31))
    return [np.random.default_rng(child) for child in ss.spawn(n)]
