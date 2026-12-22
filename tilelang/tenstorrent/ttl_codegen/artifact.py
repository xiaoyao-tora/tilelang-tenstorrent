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

from ..contracts import PrecisionPolicy, TTLANG_REFERENCE_COMMIT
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
    dst_gemm: DstGemm | None = None
    full_fp32_k_tiles: int | None = None

    def validate_precision_policy(self) -> None:
        """Reject unprovable hard requirements before loading TT-Lang."""
        if self.dst_gemm is not None:
            if self.full_fp32_k_tiles is not None:
                raise ValueError("Explicit DST GEMM and ordinary full-K matmul plans are mutually exclusive")
            return
        if self.target_arch == "wormhole_b0" and self.full_fp32_k_tiles is not None:
            return
        if any(policy.matmul_full_fp32 == "required" for policy in self.precision_policy):
            raise NotImplementedError(
                "matmul_full_fp32=required needs a TT-Lang hard-require API and "
                "resolved-schedule query; the current boolean is only a preference"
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
    dst_gemm = analyze_dst_gemm(device_mod)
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
    for name in ("contracts.py", "ttlang_adapter.py", "ttkernel_passes.py"):
        digest.update(name.encode())
        digest.update((directory.parent / name).read_bytes())
    for name in (
        "artifact.py",
        "attributes.py",
        "bindings.py",
        "dst.py",
        "verify_dst.py",
        "expression.py",
        "function.py",
        "module.py",
        "precision.py",
        "records.py",
        "resources.py",
        "scalar.py",
        "stmt.py",
        "types.py",
    ):
        path = directory / name
        digest.update(name.encode())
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
        self._compiled = False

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
            if self._compiled:
                raise RuntimeError("the initial TTL Module has already been consumed by TT-Lang")
            yield self._module
            self._compiled = True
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
