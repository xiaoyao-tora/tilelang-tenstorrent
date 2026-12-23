"""Tiled Tensor ABI and slice mapping for initial TTL.

Shape/stride metadata describes the logical Tensor. The caller must supply
already tiled storage; these builders do not convert data or allocate memory.
"""

from dataclasses import dataclass

from tvm import tirx


_TILE_DTYPES = {"bfloat16": "BFloat16", "float32": "Float32", "int32": "Int32", "uint32": "UInt32", "uint16": "UInt16", "uint8": "UInt8"}


def tile_dtype(bindings, dtype):
    if str(dtype) not in _TILE_DTYPES:
        raise NotImplementedError(f"TTL tile dtype {dtype!r} is not supported")
    return getattr(bindings.ttcore.DataType, _TILE_DTYPES[str(dtype)])


@dataclass(frozen=True)
class TensorLayoutPlan:
    logical_shape: tuple[int, ...]
    tile_shape: tuple[int, int]
    tile_grid: tuple[int, ...]
    distribution_grid: tuple[int, int]
    dtype: str


def _static(values, label):
    if any(not isinstance(value, (int, tirx.IntImm)) for value in values):
        raise NotImplementedError(f"{label} requires static integer geometry")
    return tuple(int(value) for value in values)


def plan_tensor_layout(tensor, launch_grid) -> TensorLayoutPlan:
    """Map the basic DRAM ABI to TTL, retaining batch and Core-grid units."""
    shape = _static(tensor.shape, "Tensor shape")
    tile = _static(tensor.tile_shape, "Tensor tile shape")
    grid = _static(tensor.tile_grid_shape, "Tensor tile grid")
    cores = _static((launch_grid.x, launch_grid.y), "launch grid")
    if len(shape) < 2:
        raise NotImplementedError("TTL Tensor ABI requires at least two logical axes")
    if any(extent <= 0 for extent in (*shape, *cores)):
        raise ValueError("Tensor and launch extents must be positive")
    if len(tile) != 2 or tile[0] not in (1, 2, 4, 8, 16, 32) or tile[1] not in (16, 32):
        raise NotImplementedError("Unsupported physical Tensor tile shape")
    tail = len(shape) == 2 and tile == (32, 32) and not str(tensor.storage_format) and str(tensor.dtype) in ("float32", "bfloat16")
    if not tail and any(extent != 1 and extent % tile_size for extent, tile_size in zip(shape[-2:], tile)):
        raise NotImplementedError("TTL basic Tensor ABI requires whole tiles without tail padding")
    expected = shape[:-2] + tuple(1 + (extent - 1) // tile_size for extent, tile_size in zip(shape[-2:], tile))
    if grid != expected:
        raise ValueError("Tensor logical shape disagrees with tile-grid metadata")
    if str(tensor.memory_space) != "dram" or str(tensor.memory_layout) != "interleaved" or tensor.shard_spec is not None:
        raise NotImplementedError("TTL basic Tensor ABI requires unsharded interleaved DRAM storage")
    dtype = str(tensor.dtype)
    if dtype not in _TILE_DTYPES:
        raise NotImplementedError(f"TTL basic Tensor ABI does not support dtype {dtype}")
    # The pinned frontend's API uses (cols, rows), its LayoutAttr uses (rows, cols).
    return TensorLayoutPlan(shape, tile, grid, (cores[1], cores[0]), dtype)


def plan_tensor_slice(shape, tile_shape, offsets, extents, block_shape, *, tile_index=None):
    """Keep full-rank indices even when the DFB omits leading singleton axes.

    When emitting TTL, tile_index proves alignment under the current loop
    bindings before converting dynamic element offsets to page indices.
    """
    extents = _static(extents, "Tensor slice extents")
    block = _static(block_shape, "DFB block shape")
    rank = len(shape)
    if len(offsets) != rank or len(extents) != rank or not 0 < len(block) <= rank:
        raise ValueError("Tensor slice/DFB rank mismatch")
    leading = rank - len(block)
    if any(extent != 1 for extent in extents[:leading]):
        raise ValueError("Rank-reducing Tensor slices require leading singleton regions")
    scales = (1,) * (rank - 2) + tuple(map(int, tile_shape))[-rank:]
    indices = []
    for offset, extent, size, scale in zip(offsets, extents, shape, scales):
        if extent <= 0 or extent > int(size):
            raise ValueError("Tensor slice is outside the logical domain")
        if extent % scale and (not isinstance(offset, (int, tirx.IntImm)) or int(offset) + extent != int(size)):
            raise NotImplementedError("Partial tile transfers must end at the Tensor boundary")
        if isinstance(offset, (int, tirx.IntImm)):
            if int(offset) < 0 or int(offset) + extent > int(size):
                raise ValueError("Tensor slice is outside the logical domain")
            if int(offset) % scale:
                raise NotImplementedError("Tensor slice requires tile-aligned offsets")
        if tile_index is not None:
            indices.append(tile_index(offset, scale))
        elif isinstance(offset, (int, tirx.IntImm)):
            indices.append(int(offset) // scale)
        else:
            indices.append(offset // scale if scale != 1 else offset)
    transfer_shape = tuple(1 + (extent - 1) // scale for extent, scale in zip(extents, scales))[leading:]
    if transfer_shape != block:
        raise ValueError("Tensor slice tile shape must match the unit-transaction DFB block")
    return tuple(indices)
