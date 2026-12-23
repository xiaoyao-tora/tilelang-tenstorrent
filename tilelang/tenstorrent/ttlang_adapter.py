"""Pinned TT-Lang compiler adapter for in-memory initial TTL modules."""

from __future__ import annotations

import importlib
import hashlib
import json
from importlib import metadata as package_metadata

from .contracts import PrecisionPolicy, destination_width_enabled
from .ttkernel_passes import run_wormhole_passes
from .ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from .ttl_codegen.artifact import TenstorrentTTLModuleNode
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
) -> int:
    payload = {
        "contract": artifact.metadata.contract_digest,
        "dependencies": artifact.metadata.dependency_revisions,
        "compiler_options": repr(compiler_options),
        "packages": {name: _package_version(name) for name in ("tt-lang", "ttnn")},
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _package_version(name: str) -> str:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return "source"


def _compile_prebuilt_module(
    ttl_api,
    module,
    *,
    tensor_abi,
    grid,
    target_arch,
    compiler_options,
    bindings,
    precision_policy=(),
    dst_gemm=None,
    full_fp32_k_tiles=None,
    program_hash=None,
    verbose=False,
):
    tensor_abi = tuple(tensor_abi)
    module.operation.verify()

    precision_policy = tuple(PrecisionPolicy(*entry) for entry in precision_policy)
    full_fp32_policies = {str(entry.matmul_full_fp32) for entry in precision_policy}
    unknown_policies = full_fp32_policies - {"required", "forbidden", "allowed"}
    if unknown_policies:
        raise ValueError("invalid matmul_full_fp32 policy: " + ", ".join(sorted(unknown_policies)))
    if {"required", "forbidden"}.issubset(full_fp32_policies):
        raise ValueError("conflicting matmul_full_fp32 policies: required and forbidden")
    required = "required" in full_fp32_policies
    if dst_gemm is not None:
        expected = PrecisionPolicy(
            dst_gemm.symbol,
            "bits32_required" if dst_gemm.fp32 else "bits16_required",
            "required" if dst_gemm.fp32 else "forbidden",
        )
        if precision_policy != (expected,):
            raise ValueError("DST GEMM requires a matching hard destination and full-K precision policy")
        matmul_full_fp32 = dst_gemm.fp32
    else:
        if required and (full_fp32_k_tiles is None or target_arch != "wormhole_b0"):
            raise NotImplementedError("matmul_full_fp32=required needs a TT-Lang hard-require API for this kernel")
        matmul_full_fp32 = "forbidden" not in full_fp32_policies and (required or compiler_options.matmul_full_fp32)

    options = {
        "lower-to-emitc": False,
        "maximize-dst": compiler_options.maximize_dst,
        "enable-fpu-binary-ops": compiler_options.enable_fpu_binary_ops,
        "use-block-matmul": compiler_options.use_block_matmul,
        "subblock-sync": compiler_options.subblock_sync,
        "combine-pack-tiles": compiler_options.combine_pack_tiles,
        "reduce-full-fp32": compiler_options.reduce_full_fp32,
        "matmul-full-fp32": matmul_full_fp32,
        "strict-f32-acc": compiler_options.strict_f32_acc,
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
    if dst_gemm is not None:
        # Split the expanded pass list at the last point where ttl.bind_cb
        # still exists. Let the pinned compiler resolve all pass options.
        expanded = str(ttl_api.PassManager.parse(f"builtin.module({lower},lower-affine)", context=module.context))
        passes = expanded.removeprefix("builtin.module(").removesuffix(")")
        boundary = passes.find(",convert-ttl-to-ttkernel{")
        if boundary < 0 or "ttl-finalize-dfb-indices" not in passes[:boundary]:
            raise RuntimeError("TT-Lang pipeline is missing the DST GEMM allocation boundary")
        run(passes[:boundary])
        bound_gemm = bind_dst_gemm(module, dst_gemm)
        run(passes[boundary + 1 :])
        verify_dst_gemm(ttl_api, module, bound_gemm)
        run(emit)
    elif target_arch == "wormhole_b0":
        run(lower)
        run_wormhole_passes(module, bindings, full_fp32_k_tiles=full_fp32_k_tiles if required else None)
        run(f"lower-affine,{emit}")
    else:
        run(f"{lower},lower-affine,{emit}")

    compute_kernels = [name for name, thread_type in ttl_api.get_ttkernel_names(module) if thread_type == "compute"]
    if required and not compute_kernels:
        raise RuntimeError("Cannot verify required FP32 DST because TT-Lang emitted no compute kernel")
    for policy in precision_policy:
        destination_width = policy.destination_width
        expected_width = destination_width_enabled(destination_width)
        for kernel_name in compute_kernels:
            resolved_width = ttl_api._get_kernel_bool_attr(module, kernel_name, "fp32_dest_acc_en")
            if expected_width is not None and resolved_width != expected_width:
                raise RuntimeError(f"TT-Lang resolved fp32_dest_acc_en={resolved_width} for {kernel_name!r}, violating {destination_width}")
            if str(policy.matmul_full_fp32) == "forbidden" and resolved_width:
                raise RuntimeError(f"TT-Lang enabled a 32-bit matmul destination for {kernel_name!r} despite matmul_full_fp32=forbidden")

    pipe_sync_semaphore_count = ttl_api._extract_pipe_sync_semaphore_count(module)
    if pipe_sync_semaphore_count is None:
        raise RuntimeError("compiled module is missing pipe synchronization semaphore metadata")
    kernel_info = ttl_api.get_ttkernel_names(module)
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
        verbose=verbose,
    )


def compile_ttl_module(
    artifact: TenstorrentTTLModuleNode,
    *,
    compiler_options=None,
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
    if compiler_options is None:
        compiler_options = importlib.import_module("ttl.compiler_options").CompilerOptions()
    if program_hash is None:
        program_hash = stable_program_hash(
            artifact,
            compiler_options=compiler_options,
        )
    with artifact.exclusive_mutation() as module:
        return _compile_prebuilt_module(
            ttl_api,
            module,
            tensor_abi=metadata.tensor_abi,
            grid=metadata.launch_grid,
            target_arch=metadata.target_arch,
            compiler_options=compiler_options,
            precision_policy=metadata.precision_policy,
            dst_gemm=metadata.dst_gemm,
            full_fp32_k_tiles=metadata.full_fp32_k_tiles,
            program_hash=program_hash,
            verbose=verbose,
            bindings=bindings,
        )


__all__ = ["compile_ttl_module", "stable_program_hash"]
