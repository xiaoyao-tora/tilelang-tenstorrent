"""Use the shared rotary_qk kernel without changing its precision or schedule."""

from testing.python.tenstorrent.workloads.rotary_qk import make_rotary_qk

__all__ = ["make_rotary_qk"]
