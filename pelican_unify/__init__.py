"""Pelican-Unify 2.0 Base inference."""

__all__ = ["Pipeline"]


def __getattr__(name):
    if name == "Pipeline":
        from .pipeline import Pipeline

        return Pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
