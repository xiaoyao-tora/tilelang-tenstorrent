"""Use the shared flash_attention kernel without changing its precision or schedule."""

from examples.tenstorrent.flash_attn import make_flash_attention

__all__ = ["make_flash_attention"]
