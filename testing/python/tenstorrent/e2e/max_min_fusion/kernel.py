"""Use the shared max_min_fusion kernel without changing its precision or schedule."""

from testing.python.tenstorrent.workloads.max_min_fusion import make_max_min_fusion

__all__ = ["make_max_min_fusion"]
