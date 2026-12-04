"""Pinned TT-Lang compiler adapter for in-memory initial TTL modules."""

from __future__ import annotations

import importlib
import hashlib
import json
from importlib import metadata as package_metadata

from .contracts import PrecisionPolicy, destination_width_enabled
from .ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from .ttl_codegen.artifact import TenstorrentTTLModuleNode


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


def _hoist_fp32_transpose_init(init, ir):
    """Run the long init once per compiler-generated transpose loop."""
    loop = init.parent
    if loop.name != "scf.for" or not any(key in loop.attributes for key in ("ttl.subblock_loop_stride", "ttl.tile_loop_stride")):
        return

    # Repeating unpack hardware setup can clear SrcA_override while MATH
    # is still transposing the previous subblock's FP32 high and low halves.
    # Only move across a nonempty loop with the same CBs as its common init.
    bounds = [operand.owner for operand in loop.operands[:3]]
    if any(getattr(op, "name", None) != "arith.constant" for op in bounds):
        raise NotImplementedError("Wormhole FP32 transpose requires static tile loop bounds")
    lower, upper, step = (ir.IntegerAttr(op.attributes["value"]).value for op in bounds)
    if lower >= upper or step <= 0:
        return
    previous = None
    for view in loop.block.operations:
        if view.operation == loop:
            break
        previous = view.operation
    if previous is None or previous.name != "ttkernel.init_sfpu" or list(previous.operands) != list(init.operands):
        raise NotImplementedError("Wormhole FP32 transpose requires matching loop-invariant input and output CBs")

    source, destination = init.operands
    for view in init.block.operations:
        op = view.operation
        if op == init or op.name.startswith("arith."):
            continue
        if op.name in (
            "affine.linearize_index",
            "scf.yield",
            "ttkernel.tile_regs_acquire",
            "ttkernel.tile_regs_commit",
            "ttkernel.tile_regs_wait",
            "ttkernel.tile_regs_release",
        ):
            continue
        if op.name == "ttkernel.transpose_wh_tile" and op.operands[0] == source:
            continue
        if op.name in ("ttkernel.pack_tile", "ttkernel.pack_tile_block") and op.operands[1] == destination:
            continue
        raise NotImplementedError(f"Cannot hoist Wormhole FP32 transpose initialization across {op.name}")
    init.move_before(loop)


def _configure_wormhole_fp32_transpose(module, bindings):
    """Preserve FP32 input to transpose on the pinned TT-Lang revision."""
    ir = bindings.ir
    attr_name = "ttl.unpack_to_dest_fp32"
    fp32_buffers = set()
    for entry in module.operation.attributes["ttl.dfb_allocations"]:
        tile_type = bindings.ttcore.ir.TileType.maybe_downcast(ir.TypeAttr(entry["element_type"]).value)
        if tile_type.data_type_as_int == int(bindings.ttcore.DataType.Float32):
            fp32_buffers.add(ir.IntegerAttr(entry["dfb_index"]).value)
    if not fp32_buffers:
        return

    for function in module.body.operations:
        transpose_buffers = set()
        transpose_inits = []

        def visit(operation, transpose_buffers=transpose_buffers, transpose_inits=transpose_inits):
            if operation.name not in ("ttkernel.transpose_wh_tile", "ttkernel.transpose_wh_init"):
                return ir.WalkResult.ADVANCE
            cb = operation.operands[0].owner
            index = ir.IntegerAttr(cb.attributes["arg_index"]).value
            if index in fp32_buffers:
                if operation.name == "ttkernel.transpose_wh_init":
                    transpose_inits.append(operation)
                else:
                    transpose_buffers.add(index)
            return ir.WalkResult.ADVANCE

        function.operation.walk(visit)
        for init in transpose_inits:
            _hoist_fp32_transpose_init(init, ir)
        if transpose_buffers:
            # The pinned compiler selects FP32 DST but omits the transpose input
            # from its unpack set. The TT-Metal transpose needs both settings.
            attrs = function.attributes
            attrs[attr_name] = ir.DenseI32ArrayAttr.get(sorted(set(attrs[attr_name]) | transpose_buffers), module.context)


def _verify_full_fp32_matmul(module, bindings, expected_k_tiles):
    matmul_k_tiles = []

    def visit(operation):
        if operation.name == "ttkernel.matmul_block":
            dimension = operation.operands[-1].owner
            value = dimension.attributes["value"] if getattr(dimension, "name", None) == "arith.constant" else None
            matmul_k_tiles.append(bindings.ir.IntegerAttr(value).value if value is not None else None)
        return bindings.ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    if matmul_k_tiles != [expected_k_tiles]:
        raise NotImplementedError(f"TT-Lang could not keep all {expected_k_tiles} K tiles in one FP32 DST matmul")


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
    ttkernel_pipeline = f"ttl-to-ttkernel-pipeline{{{option_string}}}"
    # The pinned LLVM form-expressions rewrite indexes duplicate operands
    # incorrectly. EmitC translation also accepts the unformed operations.
    emitc_pipeline = "lower-affine,convert-ttkernel-to-emitc,canonicalize"
    with module.context.attach_diagnostic_handler(ttl_api._forward_mlir_warning):
        if target_arch == "wormhole_b0":
            manager = ttl_api.PassManager.parse(f"builtin.module({ttkernel_pipeline})", context=module.context)
            manager.enable_verifier(True)
            manager.run(module.operation)
            if required:
                _verify_full_fp32_matmul(module, bindings, full_fp32_k_tiles)
            _configure_wormhole_fp32_transpose(module, bindings)
        else:
            emitc_pipeline = f"{ttkernel_pipeline},{emitc_pipeline}"
        manager = ttl_api.PassManager.parse(f"builtin.module({emitc_pipeline})", context=module.context)
        manager.enable_verifier(True)
        manager.run(module.operation)
    module.operation.verify()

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
    if artifact.metadata.full_fp32_k_tiles is None and any(policy == "required" for _, _, policy in artifact.metadata.precision_policy):
        raise NotImplementedError(
            "matmul_full_fp32=required needs a TT-Lang hard-require API and "
            "resolved-schedule query; the current boolean is only a preference"
        )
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
    metadata = artifact.metadata
    with artifact.exclusive_mutation() as module:
        return _compile_prebuilt_module(
            ttl_api,
            module,
            tensor_abi=metadata.tensor_abi,
            grid=metadata.launch_grid,
            target_arch=metadata.target_arch,
            compiler_options=compiler_options,
            precision_policy=metadata.precision_policy,
            full_fp32_k_tiles=metadata.full_fp32_k_tiles,
            program_hash=program_hash,
            verbose=verbose,
            bindings=bindings,
        )


__all__ = ["compile_ttl_module", "stable_program_hash"]
