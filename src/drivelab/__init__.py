"""drivelab — modular Gymnasium environment for autonomous vehicle research.

Quick start::

    from drivelab import make_env
    from drivelab.world.png_yaml_map import PNGYAMLMap

    world_map = PNGYAMLMap()
    world_map.load("maps/Spa/Spa_map.yaml")
    env = make_env("vehicle2", map_path="maps/Spa/Spa_map.yaml")
    obs, info = env.reset(seed=42)
"""

from drivelab.registry import make_env, register_platform

__version__ = "0.1.0"
__all__ = ["__version__", "make_env", "register_platform"]
