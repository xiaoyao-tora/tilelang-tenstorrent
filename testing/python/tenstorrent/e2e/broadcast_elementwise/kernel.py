"""Use the shared broadcast_elementwise kernel without changing its precision or schedule."""

from testing.python.tenstorrent.workloads.broadcast_elementwise import make_broadcast_elementwise

__all__ = ["make_broadcast_elementwise"]
