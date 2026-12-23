"""Tenstorrent physical storage annotations, independent of logical dtype."""

from collections.abc import Mapping

from tvm.tirx import Buffer, IntImm
from tvm.tirx.script.builder.ir import func_attr


def annotate_memory_space(spaces: Mapping[Buffer, str]) -> None:
    """Place interleaved Tensor arguments in TTNN DRAM (default) or L1.

    Use ``T.annotate_memory_space({A: "l1"})`` for a compact input whose
    pages satisfy L1 alignment. Supply a matching TTNN Tensor at launch.
    """
    if not isinstance(spaces, Mapping):
        raise TypeError("Memory spaces must map Tensor buffers to strings.")
    annotations = {}
    for buffer, space in spaces.items():
        if not isinstance(buffer, Buffer) or buffer.scope() != "global":
            raise ValueError("Memory space annotations require global Tensor buffers.")
        if space not in ("dram", "l1"):
            raise ValueError("Tensor memory space must be dram or l1.")
        annotations[buffer.data] = space
    func_attr({"tt.tensor_memory_spaces": annotations})


def annotate_storage_format(formats: Mapping[Buffer, str]) -> None:
    """Set physical storage for global Tensor arguments inside a PrimFunc.

    For example, ``T.annotate_storage_format({A: "bfp_bf8", C: "bfp_bf4"})``
    keeps both Tensor dtypes as ``bfloat16``. The empty string selects ordinary
    dtype storage. Shared buffers use ``alloc_shared``'s ``tt.storage_format``
    allocation annotation instead. Supply all Tensor formats in one call.
    """
    if not isinstance(formats, Mapping):
        raise TypeError("Storage formats must be a mapping from Tensor buffers to strings.")
    annotations = {}
    for buffer, storage_format in formats.items():
        if not isinstance(buffer, Buffer) or buffer.scope() != "global":
            raise ValueError("Storage format annotations require global Tensor buffers.")
        if not isinstance(storage_format, str):
            raise TypeError("`tt.storage_format` must be a string.")
        if storage_format not in ("", "bfp_bf8", "bfp_bf4"):
            raise ValueError(f"Unsupported Tenstorrent storage_format: {storage_format!r}.")
        if storage_format and str(buffer.dtype) != "bfloat16":
            raise ValueError("BFP storage_format requires logical bfloat16.")
        annotations[buffer.data] = storage_format
    func_attr({"tt.tensor_storage_formats": annotations})


def _checked_shape(shape: tuple[int, int]) -> list[int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 2 or any(type(v) is not int for v in shape):
        raise TypeError("Physical tile shape must be a pair of integers")
    if shape[0] not in (1, 2, 4, 8, 16, 32) or shape[1] not in (16, 32):
        raise ValueError(f"Unsupported Tenstorrent physical tile shape {shape}")
    return list(shape)


def annotate_tile_shape(shape: tuple[int, int] | Mapping[Buffer, tuple[int, int]]) -> None:
    """Select one kernel tile or specify tiles per global Tensor.

    With a mapping, omitted Tensors and shared buffers default to (32, 32).
    Set shared buffer tiles via the allocation annotation ``tt.tile_shape``.
    Pass a single tuple to require that shape throughout the kernel.
    """
    if isinstance(shape, Mapping):
        tiles = {}
        for buffer, tile in shape.items():
            if not isinstance(buffer, Buffer) or buffer.scope() != "global":
                raise ValueError("Tile shape annotations require global Tensor buffers.")
            tiles[buffer.data] = [IntImm("int32", v) for v in _checked_shape(tile)]
        func_attr({"tt.tensor_tile_shapes": tiles})
    else:
        func_attr({"tt.physical_tile_shape": _checked_shape(shape)})
