"""Abstract sensor base class and SensorSuite aggregator.

Every sensor exposes two observation paths:

* :meth:`observe_perfect` — noiseless ground truth.
* :meth:`observe`         — noiseless ground truth piped through the noise pipeline.

The noise pipeline is a list of :class:`~drivelab.sensors.noise.base.BaseNoiseFilter`
objects applied in order.  An empty pipeline returns perfect observations.
"""

from abc import ABC, abstractmethod

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.types import AgentState
from drivelab.utils.seeding import child_rng
from drivelab.world.base import BaseMap, WorldState


class BaseSensor(ABC):
    """Abstract base class for all sensor modalities.

    Subclasses must set the class attribute :attr:`name` and implement
    :attr:`observation_space`, :meth:`observe_perfect`, and :meth:`_to_array`.

    **Observation contract**:

    * :meth:`observe_perfect` and :meth:`observe` return a named *dict* that
      the noise pipeline can operate on by key.
    * :meth:`_to_array` converts that dict to a flat :class:`numpy.ndarray`
      whose shape and dtype match :attr:`observation_space`.
    * :class:`SensorSuite` calls :meth:`_to_array` on every sensor output, so
      the RL-facing observation is always ``{sensor_name: flat_array}`` — a
      single-level :class:`gymnasium.spaces.Dict` of :class:`gymnasium.spaces.Box`
      spaces, compatible with SB3's ``MultiInputPolicy``.

    Args:
        noise_pipeline: Ordered list of noise filters applied after
                        :meth:`observe_perfect`.
    """

    name: str = "unnamed"

    def __init__(self, noise_pipeline: list | None = None) -> None:
        """Store the noise pipeline (defaults to empty = perfect observations)."""
        self.noise_pipeline: list = noise_pipeline or []

    @property
    @abstractmethod
    def observation_space(self) -> gym.spaces.Box:
        """Return the flat :class:`gymnasium.spaces.Box` for this sensor."""

    @abstractmethod
    def observe_perfect(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return a noiseless observation dict.

        Args:
            state: Current agent state.
            world: Current world state (map, all agents, waypoints).

        Returns:
            Dictionary mapping signal names to arrays or scalars.
        """

    @abstractmethod
    def _to_array(self, obs: dict) -> np.ndarray:
        """Convert an observation dict to a flat array matching :attr:`observation_space`.

        Args:
            obs: Dict returned by :meth:`observe_perfect` or :meth:`observe`.

        Returns:
            Flat :class:`numpy.ndarray` with dtype and shape matching
            :attr:`observation_space`.
        """

    def observe(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return an observation with the noise pipeline applied.

        Args:
            state: Current agent state.
            world: Current world state.

        Returns:
            Noise-corrupted observation dictionary.
        """
        obs = self.observe_perfect(state, world)
        for filt in self.noise_pipeline:
            obs = filt.apply(obs, state)
        return obs

    def reset(
        self,
        world_map: BaseMap,
        rng: np.random.Generator,
    ) -> None:
        """Reset all noise filters with fresh independent random generators.

        Args:
            world_map: Current map (may be used by some filters).
            rng:       Parent random generator; child seeds are spawned from it.
        """
        _ = world_map  # available to subclasses if needed
        if self.noise_pipeline:
            rngs = child_rng(rng, len(self.noise_pipeline))
            for filt, filt_rng in zip(self.noise_pipeline, rngs, strict=True):
                filt.reset(filt_rng)


class SensorSuite:
    """Aggregates multiple sensors into a single Gymnasium ``Dict`` observation.

    Args:
        sensors: List of :class:`BaseSensor` instances.

    Raises:
        ValueError: If ``sensors`` is empty.
    """

    def __init__(self, sensors: list) -> None:
        """Validate and store the sensor list."""
        if not sensors:
            raise ValueError("SensorSuite requires at least one sensor.")
        for i, s in enumerate(sensors):
            if not isinstance(s, BaseSensor):
                raise TypeError(f"sensors[{i}] must be a BaseSensor instance, got {type(s)}")
        self.sensors: list = list(sensors)

    @property
    def observation_space(self) -> gym.spaces.Dict:
        """Return a ``Dict`` space covering all sensor observation spaces.

        Returns:
            :class:`gymnasium.spaces.Dict` keyed by sensor name.
        """
        return gym.spaces.Dict({s.name: s.observation_space for s in self.sensors})

    def observe_perfect(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return noiseless flat observations from all sensors.

        Args:
            state: Current agent state.
            world: Current world state.

        Returns:
            Dict of ``{sensor.name: flat_array}`` for each sensor.
        """
        return {s.name: s._to_array(s.observe_perfect(state, world)) for s in self.sensors}

    def observe(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return noise-corrupted flat observations from all sensors.

        Args:
            state: Current agent state.
            world: Current world state.

        Returns:
            Dict of ``{sensor.name: flat_array}`` for each sensor.
        """
        return {s.name: s._to_array(s.observe(state, world)) for s in self.sensors}

    def reset(
        self,
        world_map: BaseMap,
        rng: np.random.Generator,
    ) -> None:
        """Reset all sensors with fresh independent random generators.

        Distributes independent child seeds from ``rng`` to each sensor so
        that all sensor noise is reproducible and uncorrelated.

        Args:
            world_map: Active map (passed to each sensor's reset).
            rng:       Parent random generator.
        """
        rngs = child_rng(rng, len(self.sensors))
        for sensor, sensor_rng in zip(self.sensors, rngs, strict=True):
            sensor.reset(world_map, sensor_rng)
