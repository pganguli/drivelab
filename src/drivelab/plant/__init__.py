"""Vehicle plant (dynamics model) subpackage.

The only concrete plant is :class:`~drivelab.plant.single_track_drift.SingleTrackDriftPlant`,
which delegates all physics to CommonRoad's ``vehicle_dynamics_std`` model and
integrates with ``scipy.integrate.solve_ivp`` (LSODA).
"""

from drivelab.plant.base import BasePlant
from drivelab.plant.single_track_drift import SingleTrackDriftPlant

__all__ = [
    "BasePlant",
    "SingleTrackDriftPlant",
]
