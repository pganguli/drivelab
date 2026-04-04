"""Platform registry and :func:`make_env` factory.

Use ``@register_platform("name")`` to register a platform class, then call
:func:`make_env` to instantiate an environment from a platform name or a
YAML config path.

Example::

    @register_platform("f1tenth")
    class F1TenthPlatform:
        ...

    env = make_env("f1tenth", map_path="maps/Spa/Spa_map.yaml")
    env = make_env("f1tenth", config="configs/f1tenth_time_trial.yaml")
"""

from typing import Callable

from drivelab.world.png_yaml_map import PNGYAMLMap

# Global registry: platform name -> platform class
_REGISTRY: dict[str, type] = {}


def register_platform(name: str) -> Callable:
    """Class decorator that registers a platform under ``name``.

    Args:
        name: Unique platform identifier (e.g. ``"f1tenth"``).

    Returns:
        A decorator that registers the decorated class and returns it unchanged.

    Raises:
        ValueError: If ``name`` is already registered.

    Example::

        @register_platform("f1tenth")
        class F1TenthPlatform:
            ...
    """
    def decorator(cls: type) -> type:
        if name in _REGISTRY:
            raise ValueError(
                f"Platform '{name}' is already registered. "
                "Use a unique name or unregister the existing entry first."
            )
        _REGISTRY[name] = cls
        return cls
    return decorator


def list_platforms() -> list[str]:
    """Return the names of all registered platforms.

    Returns:
        Sorted list of platform name strings.
    """
    return sorted(_REGISTRY.keys())


def make_env(
    platform_or_config: str,
    map_path: str | None = None,
    config: str | None = None,
    render_mode: str | None = None,
    **kwargs,
):
    """Create an environment from a platform name or YAML config.

    Dispatch logic:

    1. If ``config`` is provided, delegates to
       :func:`~drivelab.utils.config.build_env_from_config`.
    2. If ``platform_or_config`` is a registered platform name, calls the
       platform's ``make_env`` factory method (or :func:`~drivelab.envs.f110_preset.make_f110_env`
       for ``"f1tenth"``).
    3. If ``platform_or_config`` ends with ``.yaml``, treats it as a config path.

    Args:
        platform_or_config: Registered platform name or path to a ``.yaml`` config.
        map_path:           Path to a map YAML (required for platform-based creation).
        config:             Path to a full environment config YAML.
        render_mode:        ``"online"``, ``"offline"``, or ``None``.
        **kwargs:           Extra keyword arguments forwarded to the factory.

    Returns:
        A configured :class:`~drivelab.envs.base_env.ModularEnv`.

    Raises:
        ValueError:       If the platform is not registered and no config is given.
        FileNotFoundError: If a required file path does not exist.
    """
    from drivelab.utils.config import build_env_from_config

    # Path-based config
    if config is not None:
        return build_env_from_config(config, render_mode=render_mode)
    if platform_or_config.endswith(".yaml"):
        return build_env_from_config(platform_or_config, render_mode=render_mode)

    # Platform-based creation
    name = platform_or_config
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown platform '{name}'. "
            f"Registered platforms: {list_platforms()}. "
            "Pass config=<path> to load directly from a YAML file."
        )

    if map_path is None:
        raise ValueError(
            "map_path is required when creating a platform-based environment. "
            "Pass map_path=<path_to_map.yaml>."
        )

    world_map = PNGYAMLMap()
    world_map.load(map_path)

    platform_cls = _REGISTRY[name]
    if hasattr(platform_cls, "make_env"):
        return platform_cls.make_env(
            world_map=world_map,
            render_mode=render_mode,
            **kwargs,
        )

    raise ValueError(
        f"Platform '{name}' does not implement a make_env() class method."
    )


# ---------------------------------------------------------------------------
# Built-in platform registrations
# ---------------------------------------------------------------------------

@register_platform("f1tenth")
class F1TenthPlatform:
    """F1Tenth 1:10-scale RC car platform (dynamic Pacejka bicycle model, 1080-beam LiDAR)."""

    @staticmethod
    def make_env(world_map, render_mode: str | None = None, **kwargs):
        """Create an F1Tenth environment with default settings.

        Args:
            world_map:   Loaded map instance.
            render_mode: ``"online"``, ``"offline"``, or ``None``.
            **kwargs:    Forwarded to :func:`~drivelab.envs.f110_preset.make_f110_env`.

        Returns:
            Configured :class:`~drivelab.envs.base_env.ModularEnv`.
        """
        from drivelab.envs.f110_preset import make_f110_env
        return make_f110_env(world_map=world_map, render_mode=render_mode, **kwargs)
