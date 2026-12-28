"""Pinned TT-Lang compiler adapter for in-memory initial TTL modules."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from functools import lru_cache
import hashlib
import importlib
import json
import os
from importlib import metadata as package_metadata
from pathlib import Path

from .contracts import PrecisionPolicy, destination_width_enabled, validate_matmul_precision
from .ttkernel_passes import (
    factor_compute_prefix,
    lower_repack_layouts,
    lower_strided_rhs_blocks,
    normalize_matmul_startup,
    replay_bf16_rounding,
    reuse_bf16_startup,
    run_wormhole_passes,
)
from .ttl_codegen.artifact import TenstorrentTTLModuleNode
from .ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from .ttl_codegen.block_gemm import BlockGemms
from .ttl_codegen.broadcast import share_broadcast_expressions
from .ttl_codegen.dst import DstGemm
from .ttl_codegen.precision import bf16_binary_inputs, forward_terminal_copies
from .ttl_codegen.verify_dst import bind_dst_gemm, fold_guarded_narrowing, verify_dst_gemm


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
    fpu_broadcast_mul: bool = False,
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
    if fpu_broadcast_mul:
        payload["fpu_broadcast_mul"] = True
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _package_version(name: str) -> str:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return "source"


@lru_cache(maxsize=32)
def _binary_digest(path: Path, stamp: tuple[int, ...]) -> str:
    # The stamp invalidates the local memoization only. Identical builds in
    # different installation directories must have identical program hashes.
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


# The recorded instruction count belongs to the pinned Wormhole LLK. Reject
# overrides or replacement headers even if the TTNN package version matches.
_CAST_HEADER = "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h"
_CAST_DIGEST = "22926b3a8a5158032949dee413c041742ae1e247e26f52b34b89c34192551f62"


# The short broadcast overload and source-zero state tracker are specific
# to this TT-Metal / Wormhole LLK interface.
_BF16_INIT_HEADERS = {
    "tt_metal/hw/inc/api/compute/bcast.h": "c1962e8063dc47a6d8ed9ba71bc67d611e0b88c1643a48be4ff6128a067e56cc",
    "tt_metal/hw/inc/api/compute/eltwise_unary/eltwise_unary.h": "c26ad70eec08a108a44e5387feddb0f2b05ef06f5675882e4591d3baee7b52bd",
    "tt_metal/hw/inc/api/compute/eltwise_binary.h": "f53dc9b4089586b0b3506b5f3f3e3adf52afd5f83b710193ea7668710b427a91",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/cmath_common.h": "61ee838eef64df992aa329f2d65e27d8221c7960a104cec1229f91f360ff9207",
}


_SFPU_HEADERS = {
    "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_addrmod.h": "273f5a453f44bdebbb44e84a1eaeac21e47ba14648dfb9fb0d43f6cee81cfd2e",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_instr_params.h": "5e91a7841ed3b25c20a379e98ce823dc8b9e43cf9dc115b0ca3213203700767e",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_ops.h": "5ca458469e6fb68bc5712eccd0bf6bd5293c0b858b80d85c8f27e9b95ec7d900",
    "runtime/sfpi/include/sfpi_constants.h": "795fde1e629337dd8c8696f8ab2aba064eb45e97137b0bc9158d32ab3c696205",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_sfpu_common.h": "4fbe9da3efa62b07ec33b252e701966614ae6c9daaaeb07bbf20247e9b928c2a",
}

_UNARY_HEADERS = {
    **_SFPU_HEADERS,
    "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu.h": "bdf6d49550503f61db7e1d1c028b2a13b65a90edb9e146a40d17690636ac5fd1",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h": "3963477600a6692eff31fa22da4fd85c3532f036260f5d5acbde458c9b744008",
}

_CAST_API_HEADERS = {
    **_UNARY_HEADERS,
    "tt_metal/hw/inc/api/compute/eltwise_unary/typecast.h": "d79a7e796e82ff3a8515efbd11ea05528c1138b3efd06057a264d3313447e973",
}

# The multiply replay encodes the LLK binary operation and its face traversal.
_BF16_MUL_HEADERS = {
    **_SFPU_HEADERS,
    "tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h": "361500d1df1b86cf0b8dc90ac2f5c2dd161fb9c6366b475c6489e249a6977d49",
    "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_binary.h": "a2dc236785fc9d4f84b59e1c38b419983960886e263b3850239d5f2d561af1b4",
    "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_conversions.h": "c1320ed1fead8117c47986ee3f732830a58016ca5628a9f34c10d30c5e35a693",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_binary_sfpu.h": "bde1894f8a043ab6d43e71f3289cfb5376b5e7553adcd9f584e2c3bb44bcdd88",
    "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_binary_sfpu_params.h": "d8bd39a80167608a2241b4802fea2bf4cd509cebde26bf719dc39f2ce67c784e",
}


def _matches_wormhole_headers(headers):
    if _package_version("ttnn") != "0.77.0" or os.getenv("TT_METAL_HOME") or os.getenv("TT_METAL_RUNTIME_ROOT"):
        return False
    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.origin:
        return False
    try:
        for name, digest in headers.items():
            path = Path(spec.origin).parent / name
            stat = path.stat()
            if _binary_digest(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)) != digest:
                return False
        return True
    except OSError:
        return False


def _has_wormhole_replay():
    return _matches_wormhole_headers({**_CAST_API_HEADERS, _CAST_HEADER: _CAST_DIGEST})


def _has_bf16_startup():
    return _matches_wormhole_headers(_BF16_INIT_HEADERS)


def _has_bf16_mul_replay():
    return _matches_wormhole_headers(_BF16_MUL_HEADERS)


def _has_bf16_group_replay():
    return _matches_wormhole_headers(
        {
            **_BF16_MUL_HEADERS,
            "tt_metal/hw/inc/api/compute/eltwise_unary/fill.h": "e65b17d76e898a162e1967d9967fefc3a84879989a3a5747f166cfdb84d6aef6",
            "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/ckernel_sfpu_fill.h": "0d21c682b8634424807a6e1d5bff89ffa708347498853d93ca370a29b7af96e7",
        }
    )


def _has_bf16_exp_replay():
    return _matches_wormhole_headers(
        {
            **_UNARY_HEADERS,
            "tt_metal/hw/inc/api/compute/compute_kernel_api.h": "7672a24134bf0ea6734b2e32bb0b8849663ef230e5384e189ab6ad0ba1410181",
            "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_exp2.h": "7b79c692603b6df3e745eb4b8a716d0098347aa0bf4549138a6934988eed3ae1",
            "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h": "3ba0039ccd929203da799681956a56408b32f92aba9fa094cc3b7bf9e41a7308",
            "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/ckernel_sfpu_polyval.h": "70e7034e3c503a40c7035ab53b20d3bbcf8544e3ceed7c7b7aa0332d3f6e56f5",
        }
    )


def _has_bf16_div_pair():
    return _matches_wormhole_headers(
        {
            **_BF16_MUL_HEADERS,
            "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_recip.h": "2dc9550c11359bf1a031e3b4dc3fc722c35b85d2c443fa604a865a6fda40c3c1",
        }
    )


def compiler_builds() -> dict:
    """Identify both the Metal revision used by TT-Lang and the installed runtime."""
    builds = {name: _package_version(name) for name in ("tt-lang", "ttnn")}
    builds["wormhole_bf16_replay"] = _has_wormhole_replay()
    builds["wormhole_bf16_startup"] = _has_bf16_startup()
    builds["wormhole_bf16_mul_replay"] = _has_bf16_mul_replay()
    builds["wormhole_bf16_group_replay"] = _has_bf16_group_replay()
    builds["wormhole_bf16_exp_replay"] = _has_bf16_exp_replay()
    builds["wormhole_bf16_div_pair"] = _has_bf16_div_pair()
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
    fpu_broadcast_mul=False,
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
    # Full-K GEMMs can still have an entirely BF16 epilogue. Check every
    # strategy-dependent binary because the switch applies to the whole module.
    if full_width_binary and isinstance(dst_gemm, BlockGemms) and bf16_binary_inputs(module, bindings):
        full_width_binary = False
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
        if isinstance(bound_gemm, DstGemm) and compiler_options.subblock_sync:
            bound_gemm = replace(bound_gemm, subblock_sync=True)
        run(passes[boundary + 1 :])
    else:
        backup = None
        if target_arch == "wormhole_b0":
            for function in module.body.operations:
                if "fp32_dest_acc_en" in function.attributes and not function.attributes["fp32_dest_acc_en"].value:
                    forward_terminal_copies(function, bindings)
            backup = share_broadcast_expressions(module, bindings)
        if backup is None:
            run(lower)
        else:
            try:
                run(lower)
            except bindings.ir.MLIRError as exc:
                if "DFB allocation needs" not in str(exc) and "L1 budget" not in str(exc):
                    raise
                module = backup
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
                groups = fold_guarded_narrowing(ttl_api, module, bound_gemm)
                if groups and _has_wormhole_replay():
                    for group in groups:
                        replay_bf16_rounding(group, bindings.ir)
        if target_arch == "wormhole_b0":
            factor_compute_prefix(module, bindings)
            lower_strided_rhs_blocks(module, bindings)
        run(emit)
    else:
        run(f"lower-affine,{emit}")

    kernel_info = list(ttl_api.get_ttkernel_names(module))
    configs = ttl_api._resolve_dfb_configs(module)
    compute_kernels = [name for name, thread_type in kernel_info if thread_type == "compute"]
    for function in module.body.operations:
        if function.attributes["sym_name"].value in compute_kernels:
            normalize_matmul_startup(function, bindings.ir)
            if target_arch == "wormhole_b0" and _has_bf16_startup():
                reuse_bf16_startup(
                    function,
                    bindings.ir,
                    configs,
                    replay_mul=_has_bf16_mul_replay(),
                    pair_div=_has_bf16_div_pair(),
                    replay_groups=_has_bf16_group_replay(),
                    replay_exp=_has_bf16_exp_replay(),
                    fpu_broadcast_mul=fpu_broadcast_mul and options["enable-fpu-binary-ops"] and math_fidelity in (None, "HiFi4"),
                )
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
        configs,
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
    fpu_broadcast_mul: bool = False,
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
    if not isinstance(fpu_broadcast_mul, bool):
        raise TypeError("fpu_broadcast_mul must be a bool")
    if fpu_broadcast_mul and program_hash is not None:
        raise ValueError("fpu_broadcast_mul requires a configuration-derived program hash")
    if compiler_options is None:
        compiler_options = importlib.import_module("ttl.compiler_options").CompilerOptions()
    if program_hash is None:
        program_hash = stable_program_hash(
            artifact,
            compiler_options=compiler_options,
            math_fidelity=math_fidelity,
            fpu_broadcast_mul=fpu_broadcast_mul,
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
            fpu_broadcast_mul=fpu_broadcast_mul,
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
