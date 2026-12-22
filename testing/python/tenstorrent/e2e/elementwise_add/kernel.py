"""Use the shared elementwise_add kernel without changing its precision or schedule."""

from testing.python.tenstorrent.workloads.elementwise_add import make_elementwise_add

__all__ = ["make_elementwise_add"]
