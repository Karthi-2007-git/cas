"""Research code for subject-level blood-cell image classification."""

__all__ = ["evaluate_probabilities", "predict_probabilities", "select_threshold"]


def __getattr__(name: str):
    """Load evaluation helpers only when requested.

    Lightweight visualization and metadata scripts do not need PyTorch just
    because they import another module from the ``src`` package.
    """
    if name in __all__:
        from importlib import import_module

        return getattr(import_module(".evaluate", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
