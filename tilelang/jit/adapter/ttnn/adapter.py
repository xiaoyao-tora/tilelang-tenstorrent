"""TileLang callable adapter for TT-Lang ``CompiledTTNNKernel`` objects."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import importlib
from pathlib import Path
import threading
import shlex

from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter
from tilelang.tenstorrent.ttlang_adapter import compile_ttl_module, verify_kernel_sources
from tilelang.tenstorrent.ttl_codegen.artifact import TenstorrentTTLModuleNode, TensorABI


_active_calls = threading.local()


@contextmanager
def _serialized_call(lock):
    # TT-Lang uses an RLock internally. A synchronous callback attempting
    # another dispatch through this same owner must not retire outer resources.
    active = getattr(_active_calls, "locks", ())
    if lock in active:
        raise RuntimeError("cannot recursively dispatch a TTNN kernel with active runtime resources")
    with lock:
        _active_calls.locks = (*active, lock)
        try:
            yield
        finally:
            _active_calls.locks = active


def _ttnn_flags(flags):
    tokens = shlex.split(flags if isinstance(flags, str) else " ".join(flags or ()))
    fidelity = None
    fpu_broadcast_mul = False
    options = []
    args = iter(tokens)
    for token in args:
        key, separator, value = token.partition("=")
        if key == "--tt-fpu-broadcast-mul":
            if separator or fpu_broadcast_mul:
                raise ValueError("--tt-fpu-broadcast-mul takes no value and may be specified only once")
            fpu_broadcast_mul = True
            continue
        if key != "--tt-math-fidelity":
            options.append(token)
            continue
        if fidelity is not None:
            raise ValueError("--tt-math-fidelity must be specified only once")
        fidelity = value if separator else next(args, "")
        if not fidelity:
            raise ValueError("--tt-math-fidelity requires a value")
    return fidelity, fpu_broadcast_mul, options


class TTNNKernelAdapter(BaseKernelAdapter):
    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int] | int | None,
        func_or_mod,
        device_artifact,
        *,
        verbose: bool = False,
        compiler_options=None,
        compile_flags: list[str] | None = None,
    ) -> None:
        if not isinstance(device_artifact, TenstorrentTTLModuleNode):
            raise TypeError("TTNNKernelAdapter requires an in-memory TenstorrentTTLModuleNode")
        self.device_artifact = device_artifact
        self.tensor_abi = tuple(
            sorted(
                device_artifact.metadata.tensor_abi,
                key=lambda entry: entry.global_arg_index,
            )
        )
        metadata_outputs = [index for index, entry in enumerate(self.tensor_abi) if entry.effect in ("output", "inout")]
        if result_idx is None:
            result_idx = metadata_outputs
        normalized = [result_idx] if isinstance(result_idx, int) else list(result_idx)
        normalized = [index + len(params) if index < 0 else index for index in normalized]
        if normalized != metadata_outputs:
            raise ValueError(
                f"TileLang result_idx does not match the Tenstorrent Tensor ABI: expected {metadata_outputs}, got {normalized}"
            )
        self.verbose = verbose
        self._ttnn = importlib.import_module("ttnn")
        fidelity, fpu_broadcast_mul, compile_flags = _ttnn_flags(compile_flags)
        if compiler_options is None and compile_flags:
            compiler_options = importlib.import_module("ttl").CompilerOptions.from_string(shlex.join(compile_flags))
        self.compiled_kernel = compile_ttl_module(
            device_artifact,
            compiler_options=compiler_options,
            math_fidelity=fidelity,
            fpu_broadcast_mul=fpu_broadcast_mul,
            verbose=verbose,
        )
        if self.compiled_kernel is None:
            raise RuntimeError("TT-Lang did not produce a CompiledTTNNKernel")
        # TT-Lang attaches the same RLock to every user of a runtime cache.
        # Only kernels that created their own cache register its finalizer.
        cache = getattr(self.compiled_kernel, "_runtime_resource_cache", None)
        self._call_lock = cache.lock if cache is not None else threading.Lock()
        self._owned_cache = cache if hasattr(self.compiled_kernel, "_runtime_resource_finalizer") else None
        super().__init__(func_or_mod, params=params, result_idx=normalized)

    def _dtype(self, dtype: str, storage_format: str = ""):
        if storage_format:
            if dtype != "bfloat16":
                raise ValueError("BFP storage_format requires logical bfloat16")
            formats = {"bfp_bf8": "bfloat8_b", "bfp_bf4": "bfloat4_b"}
            if storage_format not in formats:
                raise NotImplementedError(f"TTNN runtime storage_format {storage_format!r} is not supported")
            return getattr(self._ttnn, formats[storage_format])
        if dtype not in ("bfloat16", "float32", "int32", "uint32", "uint16", "uint8"):
            raise NotImplementedError(f"TTNN runtime dtype {dtype!r} is not supported")
        return getattr(self._ttnn, dtype)

    def _memory_config(self, memory_space: str):
        mapping = {
            "dram": self._ttnn.DRAM_MEMORY_CONFIG,
            "l1": self._ttnn.L1_MEMORY_CONFIG,
        }
        try:
            return mapping[memory_space]
        except KeyError as error:
            raise NotImplementedError(f"TTNN runtime memory space {memory_space!r} is not supported") from error

    def _validate_tensor(self, tensor, abi: TensorABI, index: int) -> None:
        tensor_type = getattr(self._ttnn, "Tensor", None)
        if tensor_type is None or not isinstance(tensor, tensor_type):
            raise TypeError(f"Tenstorrent argument {index} must be a device-resident ttnn.Tensor")
        if tensor.device() is None:
            raise ValueError(f"Tenstorrent argument {index} is not device-resident")
        if tuple(map(int, tensor.shape)) != abi.shape:
            raise ValueError(f"Tenstorrent argument {index} shape mismatch: expected {abi.shape}, got {tuple(tensor.shape)}")
        expected_dtype = self._dtype(abi.dtype, abi.storage_format)
        if tensor.dtype != expected_dtype:
            if not abi.storage_format:
                raise ValueError(f"Tenstorrent argument {index} dtype mismatch: expected {abi.dtype}, got {tensor.dtype}")
            raise ValueError(
                f"Tenstorrent argument {index} dtype mismatch: expected {expected_dtype} "
                f"(logical dtype {abi.dtype}, storage_format {abi.storage_format!r}), got {tensor.dtype}"
            )
        if tensor.layout != self._ttnn.TILE_LAYOUT:
            raise ValueError(f"Tenstorrent argument {index} must use ttnn.TILE_LAYOUT")
        get_tile = getattr(tensor, "get_tile", None)
        tile = get_tile() if callable(get_tile) else getattr(tensor, "tile", None)
        if tile is None:
            raise ValueError(f"Cannot verify physical tile of Tenstorrent argument {index}")
        actual_tile = tuple(map(int, tile.tile_shape))
        if actual_tile != abi.tile_shape:
            raise ValueError(f"Tenstorrent argument {index} tile mismatch: expected {abi.tile_shape}, got {actual_tile}")
        # Whole-page DMA uses a compact grid. A different padded stride
        # would move the second tile row, even for matching logical shapes.
        if len(abi.shape) in (1, 2) and any(d % t for d, t in zip(reversed(abi.shape), reversed(actual_tile))):
            logical = (1, *abi.shape) if len(abi.shape) == 1 else abi.shape
            expected = tuple((d + t - 1) // t * t for d, t in zip(logical, actual_tile, strict=True))
            padded = tuple(map(int, getattr(tensor, "padded_shape", ())))
            if padded != expected:
                raise ValueError(f"Tenstorrent argument {index} padded shape mismatch: expected {expected}, got {padded}")
        # TensorABI and generated CB descriptors use the default face order,
        # even for a square tile whose dimensions survive a transpose.
        for flag in ("transpose_of_faces", "transpose_within_face"):
            transposed = getattr(tile, flag, None)
            if transposed is None:
                raise ValueError(f"Cannot verify physical tile of Tenstorrent argument {index}: missing {flag}")
            if transposed:
                raise ValueError(f"Tenstorrent argument {index} requires the default tile orientation, got {flag}=True")
        actual_memory = str(tensor.memory_config().buffer_type).lower()
        if abi.memory_space not in actual_memory:
            raise ValueError(
                f"Tenstorrent argument {index} memory mismatch: expected {abi.memory_space}, got {tensor.memory_config().buffer_type}"
            )
        actual_layout = str(tensor.memory_config().memory_layout).lower()
        if abi.memory_layout not in actual_layout:
            raise ValueError(
                f"Tenstorrent argument {index} memory layout mismatch: expected "
                f"{abi.memory_layout}, got {tensor.memory_config().memory_layout}"
            )

    @staticmethod
    def _storage_identity(tensor):
        buffer_address = getattr(tensor, "buffer_address", None)
        if callable(buffer_address):
            try:
                return (tensor.device(), int(buffer_address()))
            except (RuntimeError, TypeError, ValueError):
                pass
        return id(tensor)

    def _validate_aliases(self, tensors) -> None:
        for left_index, left_abi in enumerate(self.tensor_abi):
            for right_index in range(left_index + 1, len(self.tensor_abi)):
                right_abi = self.tensor_abi[right_index]
                same_group = left_abi.alias_group == right_abi.alias_group
                same_storage = self._storage_identity(tensors[left_index]) == self._storage_identity(tensors[right_index])
                if same_group != same_storage:
                    relation = "alias" if same_group else "not alias"
                    raise ValueError(f"Tenstorrent arguments {left_index} and {right_index} must {relation}")

    @staticmethod
    def _same_device(left, right) -> bool:
        if left is right:
            return True
        left_id = getattr(left, "id", None)
        right_id = getattr(right, "id", None)
        return callable(left_id) and callable(right_id) and left_id() == right_id()

    def _allocate_output(self, abi: TensorABI, device):
        if abi.memory_layout != "interleaved":
            raise NotImplementedError("TTNN output allocation currently requires interleaved Tensor layout")
        ttnn = self._ttnn
        dtype = self._dtype(abi.dtype, abi.storage_format)
        config = self._memory_config(abi.memory_space)
        if abi.tile_shape != (32, 32):
            # The shape overload and empty() both choose the default page
            # layout. The TensorSpec overload preserves the physical tile.
            spec = ttnn.TensorSpec(
                ttnn.Shape(abi.shape),
                dtype,
                ttnn.TILE_LAYOUT,
                buffer_type=config.buffer_type,
                tile=ttnn.Tile(abi.tile_shape),
            )
            return ttnn.allocate_tensor_on_device(spec, device)
        return ttnn.empty(abi.shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)

    def _prepare_tensors(self, args):
        input_indices = [index for index, abi in enumerate(self.tensor_abi) if abi.effect != "output"]
        if len(args) not in (len(input_indices), len(self.tensor_abi)):
            raise ValueError(
                f"TTNN kernel expects {len(input_indices)} inputs or {len(self.tensor_abi)} preallocated tensors, got {len(args)}"
            )
        tensors = [None] * len(self.tensor_abi)
        if len(args) == len(self.tensor_abi):
            tensors[:] = args
        else:
            for index, tensor in zip(input_indices, args):
                tensors[index] = tensor
        device = None
        for index in input_indices:
            tensor = tensors[index]
            self._validate_tensor(tensor, self.tensor_abi[index], index)
            tensor_device = tensor.device()
            if device is None:
                device = tensor_device
            elif not self._same_device(device, tensor_device):
                raise ValueError("all TTNN kernel tensors must reside on the same device")
        if device is None:
            for tensor in tensors:
                if tensor is not None and isinstance(tensor, self._ttnn.Tensor):
                    device = tensor.device()
                    if device is not None:
                        break
        if device is None:
            raise ValueError("TTNN kernel requires a device-resident input or preallocated output")
        for index in self.result_idx:
            if tensors[index] is None:
                alias = next(
                    (
                        tensor
                        for candidate, tensor in enumerate(tensors)
                        if candidate != index
                        and tensor is not None
                        and self.tensor_abi[candidate].alias_group == self.tensor_abi[index].alias_group
                    ),
                    None,
                )
                tensors[index] = alias if alias is not None else self._allocate_output(self.tensor_abi[index], device)
            self._validate_tensor(tensors[index], self.tensor_abi[index], index)
            if not self._same_device(device, tensors[index].device()):
                raise ValueError("all TTNN kernel tensors must reside on the same device")
        self._validate_aliases(tensors)
        return tensors

    def _dispatch(self, tensors):
        if self._owned_cache is None:
            self.compiled_kernel(*tensors)
            return

        from ttl.kernel_runner import release_cached_runtime_resources

        # A previous failed synchronization leaves the owners live. Retry
        # before the runner can reuse that generation's scratch addresses.
        release_cached_runtime_resources(self._owned_cache)
        try:
            self.compiled_kernel(*tensors)
        except BaseException as failure:
            # The runner handles generic_op failures itself. Descriptor
            # construction may also fail after allocating hidden resources.
            try:
                release_cached_runtime_resources(self._owned_cache)
            except BaseException as cleanup:
                if hasattr(failure, "add_note"):
                    failure.add_note(f"TT-Lang runtime resource cleanup failed: {cleanup}")
            raise

        # The public release helper waits for device completion only when
        # there are persistent resources. Ordinary kernels stay asynchronous.
        release_cached_runtime_resources(self._owned_cache)

    def _convert_torch_func(self):
        @wraps(self.compiled_kernel)
        def launcher(*args, **kwargs):
            if kwargs:
                raise TypeError("TTNNKernelAdapter accepts positional Tensor arguments only")
            with _serialized_call(self._call_lock):
                verify_kernel_sources(self.compiled_kernel)
                tensors = self._prepare_tensors(args)
                self._dispatch(tensors)
            outputs = [tensors[index] for index in self.result_idx]
            if not outputs:
                return None
            if len(outputs) == 1:
                return outputs[0]
            return tuple(outputs)

        return launcher

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        verify_kernel_sources(self.compiled_kernel)
        sources = []
        for path, _thread_type in self.compiled_kernel.kernel_paths:
            sources.append(Path(path).read_text(encoding="utf-8"))
        return "\n\n".join(sources)


__all__ = ["TTNNKernelAdapter"]
