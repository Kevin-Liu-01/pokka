"""Compatibility import for the CPU runtime."""

from pokka.inference.rust import RustModel as CPUModel

__all__ = ["CPUModel"]
