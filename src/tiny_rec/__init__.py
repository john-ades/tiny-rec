"""Local multi-interest recommendations with Vowpal Wabbit and learned event scoring."""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["Engine", "Failure", "__version__", "create_app"]


def __getattr__(name: str):
    if name == "create_app":
        from .api import create_app

        return create_app
    if name in ("Engine", "Failure"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
