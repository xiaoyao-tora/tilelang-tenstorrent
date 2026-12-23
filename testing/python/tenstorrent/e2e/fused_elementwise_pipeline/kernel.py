"""Use the shared fused_elementwise_pipeline kernel without changing its precision or schedule."""

from testing.python.tenstorrent.workloads.fused_elementwise_pipeline import make_fused_elementwise_pipeline

__all__ = ["make_fused_elementwise_pipeline"]
