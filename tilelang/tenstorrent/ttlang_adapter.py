"""Pinned TT-Lang compiler adapter for in-memory initial TTL modules."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from functools import lru_cache
import hashlib
import importlib
import json
from importlib import metadata as package_metadata
from pathlib import Path

from .contracts import PrecisionPolicy, destination_width_enabled, validate_matmul_precision
from .ttkernel_passes import lower_repack_layouts, lower_strided_rhs_blocks, normalize_matmul_startup, run_wormhole_passes
from .ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from .ttl_codegen.artifact import TenstorrentTTLModuleNode
from .ttl_codegen.dst import DstGemm
from .ttl_codegen.verify_dst import bind_dst_gemm, verify_dst_gemm


_REQUIRED_TTL_API = (
    "PassManager",
    "_compile_ttnn_kernel",
    "_extract_dfb_reset_count",
    "_extract_pipe_global_semaphore_count",
    "_extract_pipe_sram_scratch_bytes",
    "_extract_pipe_sync_semaphore_count",
    "_forward_mlir_warning",
    "_get_kernel_bool_attr",
    "_get_kernel_crta_indices",
    "_resolve_dfb_configs",
    "get_ttkernel_names",
)


def stable_program_hash(
    artifact: TenstorrentTTLModuleNode,
    *,
    compiler_options=None,
    math_fidelity: str | None = None,
) -> int:
    metadata = artifact.metadata
    payload = {
        "contract": metadata.contract_digest,
        "arch": metadata.target_arch,
        "grid": metadata.launch_grid,
        "tensors": [asdict(entry) for entry in metadata.tensor_abi],
        "precision": metadata.precision_policy,
        "codegen": metadata.build_digest,
        "dependencies": metadata.dependency_revisions,
        "compiler_options": {k: v for k, v in asdict(compiler_options).items() if not k.startswith("_")}
        if is_dataclass(compiler_options)
        else compiler_options,
        "builds": compiler_builds(),
    }
    if math_fidelity is not None:
        payload["math_fidelity"] = math_fidelity
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _package_version(name: str) -> str:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return "source"


@lru_cache(maxsize=16)
def _binary_digest(path: Path, stamp: tuple[int, ...]) -> str:
    # The stamp invalidates the local memoization only. Identical builds in
    # different installation directories must have identical program hashes.
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def compiler_builds() -> dict:
    """Identify both the Metal revision used by TT-Lang and the installed runtime."""
    builds = {name: _package_version(name) for name in ("tt-lang", "ttnn")}
    for package, patterns in (
        ("ttl", ("_mlir_libs/libTTLangPythonCAPI.so",)),
        ("ttnn", ("_ttnn*.so", "build/lib/libtt_metal.so")),
    ):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.origin:
            continue
        if package == "ttl":
            builds["ttl.build_info"] = importlib.import_module("ttl").build_info()
        directory = Path(spec.origin).parent
        for pattern in patterns:
            for path in directory.glob(pattern):
                stat = path.stat()
                builds[path.name] = _binary_digest(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return builds


class KernelSourceError(RuntimeError):
    """An external TT-Metal kernel source is missing or has changed."""


def _kernel_sources(compiled_kernel):
    sources = []
    for path, kind in compiled_kernel.kernel_paths:
        try:
            content = Path(path).read_bytes()
        except OSError as exc:
            raise KernelSourceError(f"Cannot read TT-Metal kernel source {path}") from exc
        if not content:
            raise KernelSourceError(f"Empty TT-Metal kernel source {path}")
        sources.append((kind, hashlib.sha256(content).hexdigest()))
    return tuple(sources)


def verify_kernel_sources(compiled_kernel):
    """Check the external C++ files before cache reuse or dispatch."""
    expected = getattr(compiled_kernel, "_tilelang_source_digests", None)
    if expected is not None and _kernel_sources(compiled_kernel) != expected:
        raise KernelSourceError("TT-Metal kernel source digest mismatch. Recompile the kernel.")


def _compile_prebuilt_module(
    ttl_api,
    module,
    *,
    tensor_abi,
    grid,
    target_arch,
    compiler_options,
    bindings,
    math_fidelity=None,
    precision_policy=(),
    dst_gemm=None,
    full_fp32_k_tiles=None,
    program_hash=None,
    verbose=False,
):
    tensor_abi = tuple(tensor_abi)
    module.operation.verify()

    precision_policy = tuple(PrecisionPolicy(*entry) for entry in precision_policy)
    validate_matmul_precision(precision_policy, dst_gemm, target_arch=target_arch, full_fp32_k_tiles=full_fp32_k_tiles)
    full_fp32_policies = {entry.matmul_full_fp32 for entry in precision_policy}
    required = "required" in full_fp32_policies
    if dst_gemm is not None:
        matmul_full_fp32 = dst_gemm.fp32
    else:
        matmul_full_fp32 = "forbidden" not in full_fp32_policies and (required or compiler_options.matmul_full_fp32)

    l1_gemm = isinstance(dst_gemm, DstGemm) and dst_gemm.use_l1
    if l1_gemm and (not compiler_options.maximize_dst or not compiler_options.use_block_matmul or compiler_options.subblock_sync):
        raise ValueError("Packer L1 GEMM requires maximize_dst, use_block_matmul and no subblock_sync")
    # Wormhole's binary FPU reads through SrcA/SrcB. Even with FP32 DST
    # those inputs lose low mantissa bits (e.g. 512.375 becomes 512).
    # Let TT-Lang plan register allocation and unpack-to-DST for the SFPU
    # before it decides which compute expressions can be fused.
    full_width_binary = target_arch == "wormhole_b0" and any(p.destination_width == "bits32_required" for p in precision_policy)
    options = {
        "lower-to-emitc": False,
        "maximize-dst": compiler_options.maximize_dst,
        "enable-fpu-binary-ops": compiler_options.enable_fpu_binary_ops and not full_width_binary,
        "use-block-matmul": compiler_options.use_block_matmul,
        "subblock-sync": compiler_options.subblock_sync,
        "combine-pack-tiles": compiler_options.combine_pack_tiles,
        "reduce-full-fp32": compiler_options.reduce_full_fp32,
        "matmul-full-fp32": matmul_full_fp32,
        "strict-f32-acc": compiler_options.strict_f32_acc or (l1_gemm and dst_gemm.fp32),
        "compiler-dfbs": compiler_options.compiler_dfbs,
        "pipe-computed-addresses": compiler_options.pipe_computed_addresses,
        "pipe-capacity-sync": compiler_options.pipe_capacity_sync,
        "pipe-global-semaphores-only": compiler_options.pipe_global_semaphores_only,
        "pipe-batch-tiles": compiler_options.pipe_batch_tiles,
        "l1-budget-override": compiler_options.l1_budget,
        "reuse-user-dfbs": compiler_options.reuse_user_dfbs,
        "unsafe-assume-allocation-groups": compiler_options.unsafe_assume_dfb_allocation_groups,
        "exact-coloring-search-limit": compiler_options.dfb_exact_coloring_search_limit,
        "specialize-cores": compiler_options.specialize_cores,
    }
    option_string = " ".join(f"{name}={str(value).lower() if isinstance(value, bool) else value}" for name, value in options.items())

    def run(pipeline):
        manager = ttl_api.PassManager.parse(f"builtin.module({pipeline})", context=module.context)
        manager.enable_verifier(True)
        with module.context.attach_diagnostic_handler(ttl_api._forward_mlir_warning):
            manager.run(module.operation)
        module.operation.verify()

    # The pinned LLVM form-expressions rewrite indexes duplicate operands
    # incorrectly. EmitC translation also accepts the unformed operations.
    lower = f"ttl-to-ttkernel-pipeline{{{option_string}}}"
    emit = "convert-ttkernel-to-emitc,canonicalize"
    layout_key = "tilelang.repack_layouts"
    repacks = int(module.operation.attributes[layout_key]) if layout_key in getattr(module.operation, "attributes", {}) else 0
    if dst_gemm is not None:
        # Split the expanded pass list at the last point where ttl.bind_cb
        # still exists. Let the pinned compiler resolve all pass options.
        expanded = str(ttl_api.PassManager.parse(f"builtin.module({lower})", context=module.context))
        passes = expanded.removeprefix("builtin.module(").removesuffix(")")
        boundary = passes.find(",convert-ttl-to-ttkernel{")
        if boundary < 0 or "ttl-finalize-dfb-indices" not in passes[:boundary]:
            raise RuntimeError("TT-Lang pipeline is missing the DST GEMM allocation boundary")
        run(passes[:boundary])
        bound_gemm = bind_dst_gemm(module, dst_gemm)
        run(passes[boundary + 1 :])
    else:
        run(lower)

    if repacks:
        lower_repack_layouts(module, bindings, repacks)
        run("canonicalize")

    # A verified DST region may feed a transpose or a narrowing conversion.
    # Configure their physical CBs before lowering the affine loop structure.
    if target_arch == "wormhole_b0":
        run_wormhole_passes(module, bindings, full_fp32_k_tiles=full_fp32_k_tiles)

    if dst_gemm is not None or target_arch == "wormhole_b0":
        run("lower-affine")
        if dst_gemm is not None:
            verify_dst_gemm(ttl_api, module, bound_gemm)
        if target_arch == "wormhole_b0":
            lower_strided_rhs_blocks(module, bindings)
        run(emit)
    else:
        run(f"lower-affine,{emit}")

    kernel_info = list(ttl_api.get_ttkernel_names(module))
    compute_kernels = [name for name, thread_type in kernel_info if thread_type == "compute"]
    for function in module.body.operations:
        if function.attributes["sym_name"].value in compute_kernels:
            normalize_matmul_startup(function, bindings.ir)
    for policy in precision_policy:
        destination_width = policy.destination_width
        expected_width = destination_width_enabled(destination_width)
        # Transfer-only programs may lack a compute kernel. A hard precision
        # constraint needs a resolved configuration for every compute clone.
        if not compute_kernels and (expected_width is not None or policy.matmul_full_fp32 == "forbidden"):
            raise RuntimeError(f"TT-Lang produced no compute kernel to verify the precision requirements of {policy.kernel_symbol!r}")
        for kernel_name in compute_kernels:
            resolved_width = ttl_api._get_kernel_bool_attr(module, kernel_name, "fp32_dest_acc_en")
            if expected_width is not None and resolved_width != expected_width:
                raise RuntimeError(f"TT-Lang resolved fp32_dest_acc_en={resolved_width} for {kernel_name!r}, violating {destination_width}")
            if str(policy.matmul_full_fp32) == "forbidden" and resolved_width:
                raise RuntimeError(f"TT-Lang enabled a 32-bit matmul destination for {kernel_name!r} despite matmul_full_fp32=forbidden")

    pipe_sync_semaphore_count = ttl_api._extract_pipe_sync_semaphore_count(module)
    if pipe_sync_semaphore_count is None:
        raise RuntimeError("compiled module is missing pipe synchronization semaphore metadata")
    thread_tensor_indices = [ttl_api._get_kernel_crta_indices(module, name) for name, _ in kernel_info]
    return ttl_api._compile_ttnn_kernel(
        module,
        [None] * len(tensor_abi),
        tuple(map(int, grid)),
        sum(str(entry.effect) in ("output", "inout") for entry in tensor_abi),
        thread_tensor_indices,
        ttl_api._resolve_dfb_configs(module),
        program_hash=program_hash,
        num_pipe_sync_semaphores=pipe_sync_semaphore_count,
        num_dfb_resets=ttl_api._extract_dfb_reset_count(module),
        pipe_sram_scratch_bytes=ttl_api._extract_pipe_sram_scratch_bytes(module),
        num_pipe_global_semaphores=ttl_api._extract_pipe_global_semaphore_count(module),
        target_arch=target_arch,
        operation_name="tilelang",
        math_fidelity=math_fidelity,
        verbose=verbose,
    )


def compile_ttl_module(
    artifact: TenstorrentTTLModuleNode,
    *,
    compiler_options=None,
    math_fidelity: str | None = None,
    program_hash: int | None = None,
    verbose: bool = False,
):
    if not isinstance(artifact, TenstorrentTTLModuleNode):
        raise TypeError(f"TT-Lang adapter requires TenstorrentTTLModuleNode, got {type(artifact).__name__}")
    metadata = artifact.metadata
    metadata.validate_precision_policy()
    bindings = load_bindings()
    ttl_api = importlib.import_module("ttl.ttl_api")
    missing = [name for name in _REQUIRED_TTL_API if not hasattr(ttl_api, name)]
    if missing:
        raise ImportError(
            f"pinned TT-Lang {TTLANG_REVISION} is missing the private compiler ABI required by TileLang: " + ", ".join(missing)
        )
    if math_fidelity is not None:
        importlib.import_module("ttl.constants").validate_math_fidelity(math_fidelity)
        if program_hash is not None:
            raise ValueError("math_fidelity requires a configuration-derived program hash")
    if compiler_options is None:
        compiler_options = importlib.import_module("ttl.compiler_options").CompilerOptions()
    if program_hash is None:
        program_hash = stable_program_hash(
            artifact,
            compiler_options=compiler_options,
            math_fidelity=math_fidelity,
        )
    with artifact.exclusive_mutation() as module:
        compiled = _compile_prebuilt_module(
            ttl_api,
            module,
            tensor_abi=metadata.tensor_abi,
            grid=metadata.launch_grid,
            target_arch=metadata.target_arch,
            compiler_options=compiler_options,
            math_fidelity=math_fidelity,
            precision_policy=metadata.precision_policy,
            dst_gemm=metadata.dst_gemm,
            full_fp32_k_tiles=metadata.full_fp32_k_tiles,
            program_hash=program_hash,
            verbose=verbose,
            bindings=bindings,
        )
    if compiled is not None:
        compiled._tilelang_source_digests = _kernel_sources(compiled)
    return compiled


__all__ = ["compile_ttl_module", "stable_program_hash"]
