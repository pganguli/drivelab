"""NullRenderer — zero-overhead headless renderer for training.

Used whenever ``render_mode=None``.  All methods are no-ops so the renderer
can be safely injected into the environment without conditional checks in the
hot step loop.
"""

from drivelab.rendering.base import BaseRenderer, EnvState


class NullRenderer(BaseRenderer):
    """No-op renderer for headless training.

    All methods are immediate returns with no side effects.  Thread-safe.
    """

    def render(self, env_state: EnvState) -> None:
        """Do nothing.

        Args:
            env_state: Ignored.
        """
        _ = env_state  # intentionally unused

    def close(self) -> None:
        """Do nothing."""
