"""Quantum-Classical Neural Network project."""

__all__ = ["QClassicalNN"]


def __getattr__(name):
    if name == "QClassicalNN":
        from .model import QClassicalNN

        return QClassicalNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
