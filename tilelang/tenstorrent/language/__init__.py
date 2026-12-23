"""Tenstorrent language dialect: common TileLang plus communication primitives."""

from __future__ import annotations

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL
from tilelang.language.loop import Tiles as Tiles

from . import comm as comm
from .numeric import *  # noqa: F401,F403
from .numeric import __all__ as _NUMERIC_ALL
from .annotations import annotate_memory_space as annotate_memory_space
from .annotations import annotate_storage_format as annotate_storage_format
from .annotations import annotate_tile_shape as annotate_tile_shape
from .copy import copy as copy
from .reduce import reduce as reduce
from .reduce import reduce_max as reduce_max
from .reduce import reduce_min as reduce_min
from .reduce import reduce_sum as reduce_sum
from . import script as _script  # Register internal T.tt TVMScript constructors.

__tilelang_dialect__ = "tenstorrent"
__all__ = tuple(
    dict.fromkeys((*_COMMON_ALL, *_NUMERIC_ALL, "Tiles", "comm", "annotate_storage_format", "annotate_tile_shape", "annotate_memory_space"))
)

del _COMMON_ALL
del _script
