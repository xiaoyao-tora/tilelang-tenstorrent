"""Memory allocation utilities for Tile-AI programs.

This module provides a set of functions for allocating different types of memory buffers
in Tile-AI programs. It wraps TVM's buffer allocation functionality with convenient
interfaces for different memory scopes.

Available allocation functions:
    - alloc_shared: Allocates shared memory buffers for inter-thread communication
    - alloc_local: Allocates local memory buffers for thread-private storage
    - alloc_fragment: Allocates fragment memory buffers for specialized operations
    - alloc_var: Allocates single-element variable buffers
    - alloc_global: Allocates global memory buffers as workspace

Each function takes shape and dtype parameters and returns a TVM buffer object
with the appropriate memory scope.
"""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any, overload, Literal
from tilelang._typing import DType, ShapeType
from tilelang import tvm as tvm
from tvm.script import tirx as T
from tvm.tirx import PrimExpr
from tvm.tirx.script.builder.ir import sblock_attr
from tvm.tirx.buffer import Buffer
from tvm.tirx.expr import FloatImm, IntImm

from . import dtypes as _dtypes
from .dtypes import dtype as tl_dtype
from .eager.builder import OutTensor
from .proxy import Tensor, ptr as _ptr_sentinel


_ALLOC_BUFFER_ANNOTATIONS = "tl.alloc_buffer_annotations"
_TT_DFB_BLOCK_COUNT = "tt.dfb_block_count"
_TT_TILE_SHAPE = "tt.tile_shape"
_TT_STORAGE_FORMAT = "tt.storage_format"
_TT_TENSOR_BACKED = "tt.tensor_backed"
_SUPPORTED_TT_ALLOC_SHARED_ANNOTATIONS = {
    _TT_DFB_BLOCK_COUNT,
    _TT_TILE_SHAPE,
    _TT_STORAGE_FORMAT,
}


def _with_span(buffer: Buffer) -> Buffer:
    """Stamp the buffer with the current user source location.

    The span lets compiler diagnostics (e.g. layout inference failures) and
    tools (LSP, visualizers) point back to the `T.alloc_*` line. It is a no-op
    outside eager parsing or when TILELANG_ENABLE_IR_SPAN is disabled.
    """
    from .eager.builder import Builder

    builder = Builder.current()
    if builder is not None:
        builder.with_buffer_span(buffer)
    return buffer


def _compile_time_int(value: Any, annotation: str) -> int:
    if isinstance(value, bool) or (isinstance(value, IntImm) and value.dtype == "bool"):
        raise TypeError(f"`{annotation}` must be a compile-time integer, not bool.")
    if isinstance(value, int):
        return value
    if isinstance(value, IntImm):
        return int(value.value)
    raise TypeError(f"`{annotation}` must be a compile-time integer, got {type(value).__name__}.")


def _normalize_alloc_shared_annotations(
    buffer: Buffer,
    annotations: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if annotations is None:
        return {}
    if not isinstance(annotations, Mapping):
        raise TypeError("`annotations` must be a mapping from string keys to values.")

    normalized = dict(annotations)
    for key in normalized:
        if not isinstance(key, str):
            raise TypeError("`alloc_shared` annotation keys must be strings.")
        if key == _TT_TENSOR_BACKED:
            raise NotImplementedError("`tt.tensor_backed` is not supported in the Phase 1 alloc_shared metadata path.")
        if key.startswith("tt.") and key not in _SUPPORTED_TT_ALLOC_SHARED_ANNOTATIONS:
            raise ValueError(f"Unsupported Tenstorrent alloc_shared annotation `{key}`.")

    has_tt_metadata = any(key in normalized for key in _SUPPORTED_TT_ALLOC_SHARED_ANNOTATIONS)
    if not has_tt_metadata:
        return normalized

    if buffer.scope() not in ("shared", "shared.dyn"):
        raise ValueError("Tenstorrent DFB metadata requires a shared or shared.dyn buffer.")

    if _TT_STORAGE_FORMAT in normalized:
        storage_format = normalized[_TT_STORAGE_FORMAT]
        if not isinstance(storage_format, str):
            raise TypeError("`tt.storage_format` must be a string.")
        if storage_format not in ("", "bfp_bf8", "bfp_bf4"):
            raise ValueError(f"Unsupported Tenstorrent storage_format: {storage_format!r}.")
        if storage_format and str(buffer.dtype) != "bfloat16":
            raise ValueError("BFP storage_format requires logical bfloat16.")

    if _TT_DFB_BLOCK_COUNT in normalized:
        block_count = _compile_time_int(normalized[_TT_DFB_BLOCK_COUNT], _TT_DFB_BLOCK_COUNT)
        if not 1 <= block_count <= 32:
            raise ValueError(f"`{_TT_DFB_BLOCK_COUNT}` must be in [1, 32], got {block_count}.")
        normalized[_TT_DFB_BLOCK_COUNT] = IntImm("int32", block_count)

    tile_shape_value = normalized.get(_TT_TILE_SHAPE, (32, 32))
    if not isinstance(tile_shape_value, (tuple, list)) or len(tile_shape_value) != 2:
        raise TypeError(f"`{_TT_TILE_SHAPE}` must be a pair of compile-time integers.")
    tile_shape = tuple(_compile_time_int(value, _TT_TILE_SHAPE) for value in tile_shape_value)
    if any(value <= 0 for value in tile_shape):
        raise ValueError(f"`{_TT_TILE_SHAPE}` dimensions must be positive, got {tile_shape}.")
    if tile_shape[0] not in (1, 2, 4, 8, 16, 32) or tile_shape[1] not in (16, 32):
        raise ValueError(f"Unsupported `{_TT_TILE_SHAPE}` value {tile_shape}.")
    if _TT_TILE_SHAPE in normalized:
        normalized[_TT_TILE_SHAPE] = [IntImm("int32", value) for value in tile_shape]

    if not buffer.shape:
        raise ValueError(f"Tenstorrent DFB metadata requires a non-scalar shared buffer, got rank {len(buffer.shape)}.")
    for axis, extent in enumerate(buffer.shape):
        if not isinstance(extent, IntImm) or extent.value <= 0:
            raise ValueError(f"Tenstorrent DFB metadata requires positive compile-time shape extents, got axis {axis}: {extent}.")
        # Leading batch axes are untiled. Rank-one reduction results have an
        # implicit padded row; their only explicit axis uses the tile width.
        tile_extent = tile_shape[axis - len(buffer.shape)] if axis + 2 >= len(buffer.shape) else 1
        if _TT_TILE_SHAPE in normalized and extent.value % tile_extent != 0:
            raise ValueError(
                f"Shared buffer shape axis {axis} ({extent.value}) must be divisible by `{_TT_TILE_SHAPE}` axis {axis} ({tile_extent})."
            )

    return normalized


def alloc_shared(
    shape: ShapeType,
    dtype: DType,
    scope="shared.dyn",
    *,
    annotations: Mapping[str, Any] | None = None,
) -> Buffer:
    """Allocate a shared memory buffer for inter-thread communication.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (str): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "shared.dyn"
        annotations (Mapping, optional): Per-buffer allocation metadata. The
            Tenstorrent path supports ``tt.dfb_block_count``, ``tt.tile_shape``
            and ``tt.storage_format`` (``""``, ``"bfp_bf8"``, ``"bfp_bf4"``).
            BFP storage requires logical ``bfloat16``.

    Returns:
        T.Buffer: A TVM buffer object allocated in shared memory
    """
    if dtype == "bool":
        # lei: This is a hack to handle bool type.
        # Because tilelang's merge smem pass cannot merge bool type currently.
        scope = "shared"
    buffer = _with_span(T.sblock_alloc_buffer(shape, dtype, scope=scope))
    normalized_annotations = _normalize_alloc_shared_annotations(buffer, annotations)
    if normalized_annotations:
        sblock_attr({_ALLOC_BUFFER_ANNOTATIONS: {buffer.data: normalized_annotations}})
    return buffer


def alloc_local(shape: ShapeType, dtype: DType, scope="local") -> Buffer:
    """Allocate a local memory buffer for thread-private storage.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (str): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "local"

    Returns:
        T.Buffer: A TVM buffer object allocated in local memory
    """
    return _with_span(T.sblock_alloc_buffer(shape, dtype, scope=scope))


def alloc_fragment(shape: ShapeType, dtype: DType, scope="local.fragment") -> Buffer:
    """Allocate a fragment memory buffer for specialized operations.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (str): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "local.fragment"

    Returns:
        T.Buffer: A TVM buffer object allocated in fragment memory
    """
    return _with_span(T.sblock_alloc_buffer(shape, dtype, scope=scope))


@overload
def alloc_var(dtype: DType, init: PrimExpr | int | float, scope: str = "local.var") -> Buffer: ...


@overload
def alloc_var(dtype: DType, scope: str = "local.var", *, init: PrimExpr | int | float | None = None) -> Buffer: ...


def alloc_var(dtype: DType, *args, scope: str = "local.var", init: PrimExpr | int | float | None = None) -> Buffer:
    """Allocate a single-element variable buffer.

    Args:
        dtype (str): The data type of the buffer (e.g., 'float32', 'int32')
        *args: Optional positional arguments. A single positional string is treated
            as the scope for backward compatibility. A single non-string positional
            argument (or keyword ``init``) specifies the initializer. When two
            positional arguments are provided, they are interpreted as
            ``(init, scope)``.
        scope (str, optional): The memory scope. Defaults to "local.var".
            Use as keyword argument for clarity when also providing an initializer.
        init (PrimExpr, optional): The optional initializer value. When provided,
            the generated code will initialize the variable with this value instead
            of defaulting to zero.
    Examples:
        a = T.alloc_var('int32', 1) # var with init 1
        a = T.alloc_var('int32', 'local.var') # var with local.var scope
        a = T.alloc_var('int32', 1, 'local.var') # var with init 1 and local.var scope
        a = T.alloc_var('int32', 'local.var', init=1) # var with init 1 and local.var scope
        a = T.alloc_var('int32', init=1) # var with init 1 and local.var scope
    Returns:
        T.Buffer: A TVM buffer object allocated as a single-element variable
    """
    parsed_scope = scope
    parsed_init = init

    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, str) and parsed_init is None and scope == "local.var":
            parsed_scope = arg
        else:
            if parsed_init is not None:
                raise TypeError("Initializer specified multiple times in alloc_var.")
            parsed_init = arg
    elif len(args) == 2:
        if parsed_init is not None:
            raise TypeError("Initializer specified multiple times in alloc_var.")
        parsed_init, parsed_scope_arg = args
        if not isinstance(parsed_scope_arg, str):
            raise TypeError("Scope must be provided as a string in alloc_var.")
        parsed_scope = parsed_scope_arg
    elif len(args) > 2:
        raise TypeError(f"alloc_var expected at most 3 positional arguments but got {len(args) + 1}.")

    if not isinstance(parsed_scope, str):
        raise TypeError("Scope must be a string in alloc_var.")

    if dtype is _ptr_sentinel:
        dtype = _dtypes.int64

    buffer = _with_span(T.sblock_alloc_buffer([1], dtype, scope=parsed_scope))
    if parsed_init is not None:
        # Always use T.buffer_store for reliable initialisation across all
        # backends.  The sblock_attr("tl.local_var_init") path feeds into the
        # flatten_buffer transform which does not reliably emit initialiser
        # code on some backends (e.g. HIP codegen silently drops the
        # annotation for integer/float literals, leaving the scalar
        # uninitialised).  T.buffer_store emits an explicit BufferStore TIR
        # node that every backend lowers to an assignment statement.
        if isinstance(parsed_init, (int, float)):
            parsed_init = tvm.tirx.const(parsed_init, dtype=tl_dtype(dtype))
        elif isinstance(parsed_init, (IntImm, FloatImm)):
            parsed_init = tl_dtype(dtype)(parsed_init)
        T.buffer_store(buffer, parsed_init, 0)
    return buffer


def alloc_global(shape: ShapeType, dtype: DType, scope="global") -> Buffer:
    """Allocate a global memory buffer as a global workspace.

    NOTE(chaofan): Memory allocated in this way doesn't go through torch allocator. Instead,
    it's allocated directly by the corresponding backend APIs, like cudaMalloc. We
    recommend allocating workspace in Torch side and pass it to the kernel via arguments,
    which is managed under the hood by the framework. This API is mainly for testing
    purposes and some specific purposes.

    NOTE(chaofan): This API may not be available in all backends (e.g. CuteDSL).

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (str): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "global"

    Returns:
        T.Buffer: A TVM buffer object allocated in global memory
    """

    return _with_span(T.sblock_alloc_buffer(shape, dtype, scope=scope))


def alloc_barrier(arrive_count: int | list[int]) -> Buffer:
    """Allocate a barrier buffer.

    Args:
        arrive_count (int | list[int]): The number of threads that need to arrive at each barrier

    Returns:
        T.Buffer: A TVM buffer object allocated as a barrier

    Examples
    --------
    >>> mbar = alloc_barrier(128)  # allocate a barrier with arrive count 128
    >>> mbars = alloc_barrier([128] * n)  # allocate n barriers with the same arrive count 128
    """
    # Normalize to list
    if isinstance(arrive_count, int):
        arrive_count = [arrive_count]
    else:
        arrive_count = list(arrive_count)
    buffer = _with_span(T.sblock_alloc_buffer((len(arrive_count),), _dtypes.uint64, scope="shared.barrier"))
    # Convert to TIR IntImm expressions for C++ pass to consume as Map<Var, Array<PrimExpr>>
    # Use buffer.data as key to support multiple barrier buffer allocations
    arrive_count_exprs = [IntImm("int32", c) for c in arrive_count]
    sblock_attr({"barrier_init": {buffer.data: arrive_count_exprs}})

    return buffer


def alloc_cluster_barrier(arrive_count: int | list[int]) -> Buffer:
    """Allocate a cluster barrier buffer.

    Args:
        arrive_count (int | list[int]): The number of threads that need to arrive at each barrier

    Returns:
        T.Buffer: A TVM buffer object allocated as a cluster barrier
    """
    # Normalize to list
    if isinstance(arrive_count, int):
        arrive_count = [arrive_count]
    else:
        arrive_count = list(arrive_count)
    buffer = _with_span(T.sblock_alloc_buffer((len(arrive_count),), _dtypes.uint64, scope="shared.cluster_barrier"))
    # Convert to TIR IntImm expressions for C++ pass to consume as Map<Var, Array<PrimExpr>>
    # Use buffer.data as key to support multiple barrier buffer allocations
    arrive_count_exprs = [IntImm("int32", c) for c in arrive_count]
    sblock_attr({"barrier_init": {buffer.data: arrive_count_exprs}})

    return buffer


def alloc_tmem(shape: ShapeType, dtype: DType) -> Buffer:
    """
    Allocate a Tensor Memory (TMEM) buffer for use with 5th generation Tensor Core operations (e.g., TCGEN5.MMA).

    TMEM is a dedicated on-chip memory introduced in Blackwell GPUs, designed to reduce register pressure and enable asynchronous, single-threaded MMA operations. It is organized as a 2D array of 512 columns by 128 rows (lanes), with each cell being 32 bits. Allocation is performed in units of columns, and every lane of a column is allocated together.

    Key properties and requirements:
        - The number of columns allocated must be a power of 2 and at least 32.
        - TMEM allocations are dynamic. TileLang deallocates them automatically at
          the end of the allocation block unless you call ``T.deallocate_tmem`` to
          take manual control of the lifetime.
        - Both allocation and deallocation must be performed by the same warp.
        - The base address of the TMEM allocation is stored in shared memory and used as the offset for TCGEN5.MMA accumulator tensors.
        - Only TCGEN5.MMA and specific TMEM load/store instructions can access TMEM; all pre-processing must occur before data is loaded into TMEM, and all post-processing after data is retrieved.
        - The number of columns allocated should not increase between any two allocations in the execution order within the CTA.

    Args:
        shape (ShapeType): Logical buffer shape.  The last two modes are the
            matrix modes; any leading modes are batch dimensions that repeat
            the buffer along TMEM columns.
        dtype (DType): Element data type.

    Returns:
        T.Buffer: A TVM buffer object allocated in TMEM scope, suitable for use as an accumulator or operand in TCGEN5.MMA operations.

    Note:
        - TMEM is only available on supported architectures (e.g., Blackwell and later).
        - The buffer returned should be used according to TMEM access restrictions.
          Use ``T.deallocate_tmem`` only when you need an earlier, explicit release.
    """

    # The last two modes are the matrix modes; leading modes are batch
    # dimensions (for example a software-pipeline stage) that repeat the
    # accumulator along TMEM columns.
    assert len(shape) >= 2, "shape must be a 2D or higher tensor for TMEM allocation"
    return _with_span(T.sblock_alloc_buffer(shape, dtype, scope="shared.tmem"))


ReducerOp = Literal["sum", "max", "min", "bitand", "bitor", "bitxor"]
_BITWISE_REDUCER_OPS = ("bitand", "bitor", "bitxor")


def alloc_reducer(shape: ShapeType, dtype: DType, op: ReducerOp = "sum", replication=None) -> Buffer:
    """
    Allocate a reducer: a first-class deferred reduction epoch handle.

    The reducer lives in the virtual ``local.reducer`` scope and may only be
    accessed through the epoch operations::

        acc = T.alloc_reducer(shape, dtype, op="sum")
        T.reducer_init(acc)          # or T.reducer_init(acc, init_value)
        for ...:
            T.reducer_update(acc[indices], contribution)
        dst = T.alloc_fragment(shape, dtype)
        T.finalize_reducer(acc, dst)

    Ordinary reads/writes, ``T.clear``/``T.fill``, aliasing, and in-place
    finalize are rejected at compile time. Physical storage and the
    cross-thread communication plan are chosen by the compiler; the physical
    layout can never change how many times a logical contribution is combined.

    Args:
        shape (tuple): Logical shape of the reduction result.
        dtype (str): Element data type (e.g., 'float32', 'int32').
        op (str): Combine op: "sum", "max", "min", "bitand", "bitor" or
            "bitxor" (the bitwise ops require an integer dtype).
        replication (str | None): Deprecated legacy (v1) knob. Passing "all"
            or "none" selects the legacy fragment-based reducer for backward
            compatibility; it will be removed together with the v1 lowering.

    Returns:
        T.Buffer: The reducer handle.
    """

    assert op in ["sum", "max", "min", "bitand", "bitor", "bitxor"]
    if op in _BITWISE_REDUCER_OPS:
        dtype_str = str(dtype)
        assert dtype_str.startswith(("int", "uint")) or dtype_str == "bool", (
            f"bitwise reducer op '{op}' requires an integer dtype, got {dtype_str}"
        )
        assert replication is None, "the legacy v1 reducer only supports sum/max/min"

    if replication is not None:
        # Legacy v1 reducer path (fragment buffer + reducer_info annotation).
        import warnings

        warnings.warn(
            "alloc_reducer(replication=...) selects the deprecated v1 reducer; "
            "migrate to reducer_init/reducer_update/finalize_reducer(acc, dst).",
            DeprecationWarning,
            stacklevel=2,
        )
        assert replication in ["all", "none"]
        reducer = _with_span(T.sblock_alloc_buffer(shape, dtype, scope="local.fragment"))
        sblock_attr({"reducer_info": {reducer.data: {"rep": replication, "op": op}}})
        return reducer

    reducer = _with_span(T.sblock_alloc_buffer(shape, dtype, scope="local.reducer"))
    sblock_attr({"reducer_info_v2": {reducer.data: {"op": op}}})

    return reducer


DescKind = Literal["wgmma", "tcgen05_smem", "tcgen05_instr"]


def alloc_descriptor(
    kind: DescKind = "wgmma",
    dtype: DType = _dtypes.uint64,
) -> Buffer:
    """Allocate a descriptor buffer for WGMMA and TCGEN5.MMA.

    Args:
        kind: The descriptor kind, one of "wgmma", "tcgen05" ("utcmma" as alias).

    Returns:
        T.Buffer: A TVM buffer object allocated as a descriptor
    """

    scope = "local.descriptor." + kind
    # Buffer naming via `name` is not supported by this TVM builder signature;
    # keep parameter for forward-compat, but do not pass it.
    return _with_span(T.sblock_alloc_buffer([1], dtype, scope=scope))


def alloc_wgmma_desc(dtype: DType = _dtypes.uint64) -> Buffer:
    return alloc_descriptor("wgmma", dtype=dtype)


def alloc_tcgen05_smem_desc(dtype: DType = _dtypes.uint64) -> Buffer:
    return alloc_descriptor("tcgen05_smem", dtype=dtype)


def alloc_tcgen05_instruction_desc(dtype: DType = _dtypes.uint32) -> Buffer:
    return alloc_descriptor("tcgen05_instr", dtype=dtype)


# Alias: short name consistent with imports
def alloc_tcgen05_instr_desc(dtype: DType = _dtypes.uint32) -> Buffer:
    return alloc_tcgen05_instruction_desc(dtype)


@overload
def empty(shape, dtype: DType = _dtypes.float32) -> Tensor: ...


def empty(*shape, dtype: DType = _dtypes.float32) -> Tensor:
    """Declare the output tensor used in eager-style JIT.

    Tensors allocated in this way should be returned as the output of the function.

    Args:
        shape (tuple): The shape of the tensor to allocate
        dtype (str): The data type of the tensor (e.g., 'float32', 'int32')

    Returns:
        Tensor: The declared OutTensor object.
    """

    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return OutTensor(shape[0], dtype)
    elif len(shape) == 2 and isinstance(shape[0], (tuple, list)) and isinstance(shape[1], str):
        return OutTensor(shape[0], shape[1])
    elif all([isinstance(x, (int, PrimExpr)) for x in shape]):
        return OutTensor(shape, dtype)
    else:
        raise TypeError(f"Invalid shape {shape}")
