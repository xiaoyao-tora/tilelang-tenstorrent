"""In-memory initial TTL artifact and runtime ABI metadata."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from tilelang import tvm

from ..contracts import PrecisionPolicy, TTLANG_REFERENCE_COMMIT, validate_matmul_precision
from .block_gemm import BlockGemms, analyze_block_gemms
from .dst import DstGemm, analyze_dst_gemm


@dataclass(frozen=True, slots=True)
class TensorABI:
    global_arg_index: int
    shape: tuple[int, ...]
    dtype: str
    tile_shape: tuple[int, ...]
    memory_space: str
    memory_layout: str
    effect: str
    alias_group: int
    storage_format: str = ""


@dataclass(frozen=True, slots=True)
class TTLModuleMetadata:
    target_arch: str
    launch_grid: tuple[int, int]
    tensor_abi: tuple[TensorABI, ...]
    precision_policy: tuple[PrecisionPolicy, ...]
    contract_digest: str
    dependency_revisions: tuple[tuple[str, str], ...]
    source_map_summary: tuple[tuple[str, str, int, int], ...]
    build_digest: str
    dst_gemm: DstGemm | BlockGemms | None = None
    full_fp32_k_tiles: int | None = None

    def validate_precision_policy(self) -> None:
        """Reject unprovable hard requirements before loading TT-Lang."""
        validate_matmul_precision(
            self.precision_policy, self.dst_gemm, target_arch=self.target_arch, full_fp32_k_tiles=self.full_fp32_k_tiles
        )


def _static_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise NotImplementedError(f"TTL codegen requires static {name}, got {value}") from error


def build_module_metadata(device_mod) -> TTLModuleMetadata:
    attrs = device_mod.attrs
    grid = attrs["tt.launch_grid"]
    launch_grid = (int(grid.x), int(grid.y))
    target_arch = str(attrs["tt.target_arch"])
    tensors = tuple(
        TensorABI(
            global_arg_index=int(tensor.global_arg_index),
            shape=tuple(_static_int(value, "Tensor shape") for value in tensor.shape),
            dtype=str(tensor.dtype),
            tile_shape=tuple(_static_int(value, "Tensor tile shape") for value in tensor.tile_shape),
            memory_space=str(tensor.memory_space),
            memory_layout=str(tensor.memory_layout),
            effect=str(tensor.effect),
            alias_group=int(tensor.alias_group),
            storage_format=str(getattr(tensor, "storage_format", "")),
        )
        for tensor in attrs["tt.tensor_table"]
    )
    precision = []
    source_map = []
    dst_gemm = analyze_dst_gemm(device_mod) or analyze_block_gemms(device_mod)
    full_fp32_k_tiles = None
    for function in device_mod.functions.values():
        span = function.span
        source_map.append(
            (
                str(function.attrs["global_symbol"]),
                "" if span is None or span.source_name is None else str(span.source_name.name),
                0 if span is None else int(span.line),
                0 if span is None else int(span.column),
            )
        )
        requirements = function.attrs.get("tt.compute_requirements")
        if requirements is None:
            continue
        precision.append(
            PrecisionPolicy(
                str(function.attrs["global_symbol"]),
                str(requirements.destination_width),
                str(requirements.matmul_full_fp32),
            )
        )
        # Each core executes the same compute function with its own local K extent.
        # The adapter verifies that the resolved matmul covers that entire extent.
        if (
            dst_gemm is None
            and target_arch == "wormhole_b0"
            and precision[-1].matmul_full_fp32 == "required"
            and len(requirements.accumulators) == 1
        ):
            (accumulator,) = requirements.accumulators
            dtypes = (accumulator.input_dtype, accumulator.accumulation_dtype, accumulator.output_dtype)
            if all(str(dtype) == "float32" for dtype in dtypes):
                full_fp32_k_tiles = int(accumulator.full_k_tiles)
    build_digest = _codegen_build_digest()
    contract = {
        "device_ir": tvm.ir.save_json(device_mod),
        "ttlang": TTLANG_REFERENCE_COMMIT,
        "codegen": build_digest,
    }
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8")).hexdigest()
    return TTLModuleMetadata(
        target_arch=target_arch,
        launch_grid=launch_grid,
        tensor_abi=tensors,
        precision_policy=tuple(sorted(precision)),
        contract_digest=digest,
        dependency_revisions=(("tt-lang", TTLANG_REFERENCE_COMMIT),),
        source_map_summary=tuple(sorted(source_map)),
        build_digest=build_digest,
        dst_gemm=dst_gemm,
        full_fp32_k_tiles=full_fp32_k_tiles,
    )


def _codegen_build_digest() -> str:
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    # Include new emitters automatically, as well as the Python Lower
    # pipeline, compiler handoff and precision contracts outside this package.
    files = [directory.parent / name for name in ("contracts.py", "pipeline.py", "ttlang_adapter.py", "ttkernel_passes.py")]
    for path in [*files, *sorted(directory.glob("*.py"))]:
        digest.update(path.relative_to(directory.parent).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class TenstorrentTTLModuleNode:
    """Own one mutable MLIR module together with its originating context."""

    format = "ttl"
    eager_source_inspection = False

    def __init__(self, context, module, metadata: TTLModuleMetadata, bindings) -> None:
        self._context = context
        self._module = module
        self.metadata = metadata
        self.bindings = bindings
        self._mutation_lock = threading.Lock()
        self._consumed = False

    @property
    def context(self):
        return self._context

    @property
    def mlir_module(self):
        return self._module

    @property
    def operation(self):
        return self._module.operation

    @property
    def body(self):
        return self._module.body

    def inspect_source(self, _format: str = "") -> str:
        return str(self._module)

    @contextmanager
    def exclusive_mutation(self) -> Iterator[Any]:
        if not self._mutation_lock.acquire(blocking=False):
            raise RuntimeError("the same initial TTL Module cannot run concurrent TT-Lang pipelines")
        try:
            if self._consumed:
                raise RuntimeError("the initial TTL Module has already been consumed by TT-Lang")
            # A failed pass can mutate the module before raising. Never
            # expose a partially lowered module to a second pipeline.
            self._consumed = True
            yield self._module
        finally:
            self._mutation_lock.release()

    def __str__(self) -> str:
        return self.inspect_source()


__all__ = [
    "TTLModuleMetadata",
    "TensorABI",
    "TenstorrentTTLModuleNode",
    "build_module_metadata",
]
