"""Compile the registered workloads offline through initial TTL and the public JIT."""

from dataclasses import replace
import importlib.metadata
import importlib.util
from pathlib import Path
import re

import pytest

import tilelang
from tilelang import tvm
from tilelang.jit.adapter.ttnn import TTNNKernelAdapter
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, collective_tensors, make_collective
from testing.python.tenstorrent.hardware.utils import compile_kernel
from testing.python.tenstorrent.workloads import ALL_WORKLOADS, get_workload, workloads_for_stage


_CONTROLS = (
    replace(
        get_workload("elementwise_broadcast_reduce.default"),
        id="elementwise_broadcast_reduce.single_tile",
        parameters=(("rows", 32), ("cols", 32)),
    ),
    replace(get_workload("layer_norm.multicore"), id="layer_norm.fp32", parameters=(("input_dtype", "float32"),)),
)
_CASES = [pytest.param(case, arch, id=f"{case.id}-{arch}") for case in (*ALL_WORKLOADS, *_CONTROLS) for arch in case.architectures]
_REQUIRES_FULL_K = {
    "flash_attention.mixed",
    "matmul_bias.default",
    "matmul_k_accumulation.default",
    "norm_mlp_residual.default",
    "norm_qkv_projection.default",
    "projection_residual.default",
    "silu_linear.default",
    "tensor_parallel_linear.all_gather",
    "tensor_parallel_linear.all_reduce",
}
_FP32_REDUCTIONS = {
    "elementwise_broadcast_reduce.default",
    "layer_norm.multicore",
    "rms_norm.default",
    "softmax.default",
    *(case.id for case in _CONTROLS),
}


def test_every_workload_has_a_compilation_expectation():
    # Check the partition even when the optional backend is absent.
    cases = {case.id for case in ALL_WORKLOADS}
    ttl = {case.id for case in workloads_for_stage("ttl")}
    jit = {case.id for case in workloads_for_stage("jit")}
    assert jit == ttl == cases
    assert cases >= _REQUIRES_FULL_K


@pytest.fixture(scope="module")
def compiler(record_testsuite_property):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    bindings = load_bindings()
    import ttl

    record_testsuite_property("tilelang.source", tilelang.__file__)
    record_testsuite_property("tilelang.library", tilelang._LIB_PATH)
    record_testsuite_property("ttl.source", ttl.__file__)
    record_testsuite_property("ttl.revision", ttl.build_info()["ttlang"])
    return bindings


@pytest.fixture(scope="module")
def ttnn_package(record_testsuite_property):
    spec = importlib.util.find_spec("ttnn")
    if spec is None:
        pytest.skip("public TTNN JIT requires the ttnn package")
    record_testsuite_property("ttnn.source", spec.origin)
    try:
        version = importlib.metadata.version("ttnn")
    except importlib.metadata.PackageNotFoundError:
        version = "source"
    record_testsuite_property("ttnn.version", version)


def _check_reduction_types(artifact, case):
    fp32 = "!ttcore.tile<32x32, f32>"
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        ops = list(compute.body.blocks[0].operations)
        reductions = [op for op in ops if op.operation.name == "ttl.reduce"]
        assert len(reductions) == (1 if case.id == "rms_norm.default" else 2)
        for reduce in reductions:
            source, scaler = reduce.operands
            assert source.type.element_type == scaler.type.element_type == reduce.result.type.element_type
            assert str(source.type.element_type) == fp32
            assert list(scaler.type.shape) == [1, 1]
        if case.id == "layer_norm.multicore":
            promotion = reductions[0].operands[0].owner
            assert promotion.name == "ttl.typecast"
            assert str(promotion.operands[0].type.element_type) == "!ttcore.tile<32x32, bf16>"
        if case.id == "layer_norm.fp32":
            assert not any(op.operation.name == "ttl.typecast" for op in ops)

        broadcasts = [op for op in ops if op.operation.name == "ttl.block.broadcast"]
        assert broadcasts
        for op in broadcasts:
            source = op.operands[0]
            assert source.type.element_type == op.result.type.element_type
            assert str(source.type.element_type) == fp32
        if case.id.startswith("elementwise_broadcast_reduce."):
            n = dict(case.parameters).get("rows", 64) // 32
            grids = {(tuple(op.dims), tuple(op.operands[0].type.shape)) for op in broadcasts if tuple(op.result.type.shape) == (n, n)}
            assert grids == {((0,), (1, n)), ((1,), (n, 1)), ((0, 1), (1, 1))}


def _check_compute_buffers(package):
    # These straight-line kernels have one producer and one consumer per
    # local block. A successful compilation can still place a wait before
    # its push when two stores of the same expression are fused.
    path = next(path for path, kind in package.kernel_paths if kind == "compute")
    events = {}
    for cb, op in re.findall(r"(cb_ctarg_\d+)\.(reserve_back|push_back|wait_front|pop_front)\(", Path(path).read_text()):
        events.setdefault(cb, []).append(op)
    inputs = ["wait_front", "pop_front"]
    outputs = ["reserve_back", "push_back"]
    local = outputs + inputs
    assert any(len(sequence) >= len(local) for sequence in events.values())
    for cb, sequence in events.items():
        if sequence not in (inputs, outputs):
            assert sequence == local * (len(sequence) // len(local)), (cb, sequence)


@pytest.mark.parametrize("case,arch", _CASES)
def test_workload_initial_ttl(case, arch, compiler):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({case.symbol: case.build()}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    assert artifact.metadata.target_arch == arch
    assert artifact.operation.verify()
    if case.id in _REQUIRES_FULL_K:
        assert artifact.metadata.dst_gemm.fp32
        assert "ttl.tile_matmul_block" in artifact.inspect_source()
    if case.id in _FP32_REDUCTIONS:
        _check_reduction_types(artifact, case)
    if case.id in ("deep_unary_chain.default", "fused_elementwise_pipeline.default"):
        assert "ttl.compiler_allocated" not in artifact.inspect_source()


def _check_package(adapter, device):
    from ttl.ttl_api import CompiledTTNNKernel

    assert isinstance(adapter, TTNNKernelAdapter)
    package = adapter.compiled_kernel
    assert isinstance(package, CompiledTTNNKernel)
    assert adapter.tensor_abi == build_module_metadata(device).tensor_abi
    assert package.num_tensors == len(adapter.tensor_abi)
    assert adapter.result_idx == [t.global_arg_index for t in adapter.tensor_abi if t.effect in ("output", "inout")]

    functions = {str(f.attrs["tt.logical_kernel"].kernel_id): f for f in device.functions.values()}
    assert {s.identity for s in package.kernel_logical_selectors} == set(functions)
    assert {str(f.attrs["tt.kernel_slot"]) for f in functions.values()} == {"trisc", "ncrisc", "brisc"}
    assert len(package.kernel_paths) == len({path for path, _ in package.kernel_paths}) == 3
    cb_ids = {cb.dfb_index for cb in package.cb_configs}
    assert len(cb_ids) == len(package.cb_configs) > 0 and min(cb_ids) >= 0
    assert all(cb.num_tiles > 0 and cb.block_count > 0 and cb.page_size > 0 for cb in package.cb_configs)
    has_pipes = len(device.attrs["tt.transport_families"]) > 0
    assert package.num_pipe_sync_semaphores >= 0
    assert (package.num_pipe_sync_semaphores > 0) == has_pipes

    for selector, (path, kind), indices, addresses in zip(
        package.kernel_logical_selectors,
        package.kernel_paths,
        package.kernel_tensor_indices,
        package.kernel_pipe_computed_address_dfb_indices,
        strict=True,
    ):
        function = functions[selector.identity]
        slot = str(function.attrs["tt.kernel_slot"])
        assert kind == ("compute" if slot == "trisc" else "noc")
        assert indices == list(map(int, function.attrs["tt.tensor_arg_indices"]))
        assert bool(addresses) == (has_pipes and slot == "brisc")
        assert set(addresses) <= cb_ids
        source = Path(path)
        assert source.suffix == ".cpp" and source.is_file() and source.stat().st_size > 0


@pytest.fixture
def offline_jit(compiler, ttnn_package, monkeypatch):
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    return compile_kernel


@pytest.mark.parametrize("case,arch", _CASES)
def test_workload_public_jit(case, arch, offline_jit):
    program = case.build()
    kernel = offline_jit(program, arch)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({case.symbol: program}), target)
    assert kernel.adapter.device_artifact.metadata.target_arch == arch
    _check_package(kernel.adapter, device)
    if case.id in _FP32_REDUCTIONS:
        _check_compute_buffers(kernel.adapter.compiled_kernel)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("case", COLLECTIVE_CASES)
def test_collective_public_jit(arch, case, offline_jit):
    options = COLLECTIVE_CASES[case]
    program = make_collective(**options)
    adapter = offline_jit(program, arch).adapter
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    _check_package(adapter, device)

    metadata = adapter.device_artifact.metadata
    assert metadata.target_arch == arch
    assert metadata.launch_grid == (options.get("nx", 2), options.get("ny", 2))
    package = adapter.compiled_kernel
    grid = package.core_ranges.bounding_box().grid_size()
    assert (grid.x, grid.y) == metadata.launch_grid
    assert all(ranges is None for ranges in package.kernel_core_ranges)
    assert package.num_pipe_sync_semaphores > 0
    assert package.num_tensors == 2 and adapter.result_idx == [1]
    for tensor, reference in zip(adapter.tensor_abi, collective_tensors(**options), strict=True):
        assert tensor.shape == tuple(reference.shape)
        assert tensor.dtype == options.get("dtype", "float32")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("op", ["sum", "min", "max", "gather"])
def test_single_rank_collective_public_jit(arch, op, offline_jit):
    kind = "all_gather" if op == "gather" else "all_reduce"
    program = make_collective(kind, "grid", 2, nx=1, ny=1, op=op)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    adapter = offline_jit(program, arch).adapter
    _check_package(adapter, device)
    assert adapter.compiled_kernel.num_pipe_sync_semaphores == 0


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("storage_format", ["bfp_bf8", "bfp_bf4"])
@pytest.mark.parametrize("gather", [False, True])
def test_bfp_collective_public_jit(arch, storage_format, gather, offline_jit):
    from testing.python.tenstorrent.frontend.test_tilelang_tenstorrent_storage_format import collective_program

    program = collective_program(storage_format, gather)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    adapter = offline_jit(program, arch).adapter
    _check_package(adapter, device)
    assert all(tensor.storage_format == storage_format for tensor in adapter.tensor_abi)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("storage_format", ["bfp_bf8", "bfp_bf4"])
def test_bfp_shared_gemm_accumulation(arch, storage_format, offline_jit):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2, "tt.storage_format": storage_format}

    @T.prim_func
    def main(A: T.Tensor((32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((32, 32), "bfloat16")):
        T.annotate_storage_format({C: storage_format})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "bfloat16")
            b = T.alloc_shared((32, 32), "bfloat16")
            c = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            T.copy(A, a)
            T.copy(B, b)
            T.fill(c, 1)
            T.gemm(a, b, c, clear_accum=False)
            T.copy(c, C)

    adapter = offline_jit(main, arch).adapter
    output = adapter.tensor_abi[-1]
    assert (output.dtype, output.storage_format) == ("bfloat16", storage_format)
    # TT-Lang folds the addition into matmul. Its preload must initialize
    # the same DST slot that matmul_block updates, even after unpacking C.
    artifact = adapter.device_artifact
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
        calls = [
            (op.attributes["callee"].value, op) for op in compute.body.blocks[0].operations if op.operation.name == "emitc.call_opaque"
        ]
        (index,) = [i for i, (name, _) in enumerate(calls) if name == "matmul_block"]
        begin = max(i for i, (name, _) in enumerate(calls[:index]) if name == "tile_regs_acquire")
        (preload,) = [op for name, op in calls[begin:index] if name == "copy_tile"]
        assert preload.operands[2] == calls[index][1].operands[4]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_shared_widening_publishes_before_each_local_wait(arch, offline_jit):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((32, 64), "bfloat16"), B: T.Tensor((32, 64), "float32"), C: T.Tensor((32, 64), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "bfloat16", annotations=metadata)
            b = T.alloc_shared((32, 64), "float32", annotations=metadata)
            c = T.alloc_shared((32, 64), "float32", annotations=metadata)
            T.copy(A, a)
            for i, j in T.Tiles(b):
                b[i, j] = T.cast(a[i, j], "float32")
            T.copy(b, B)
            for i, j in T.Tiles(c):
                c[i, j] = T.cast(a[i, j], "float32")
            T.copy(c, C)

    _check_compute_buffers(offline_jit(main, arch).adapter.compiled_kernel)


@pytest.mark.parametrize("direct", [True, False])
def test_broadcast_promotion_requires_a_direct_cast(direct, offline_jit):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((32, 64), "bfloat16"), C: T.Tensor((32, 64), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "bfloat16", annotations=metadata)
            c = T.alloc_shared((32, 64), "bfloat16", annotations=metadata)
            tmp = T.alloc_fragment((32, 64), "float32")
            T.copy(A, a)
            for i, j in T.Tiles(tmp):
                tmp[i, j] = T.exp(T.cast(a[i, j], "float32"))
            for i, j in T.Tiles(c):
                if direct:
                    c[i, j] = T.cast(tmp[i, j] + T.cast(a[0, j], "float32"), "bfloat16")
                else:
                    c[i, j] = T.cast(tmp[i, j] + T.cast(a[0, j] * a[0, j], "float32"), "bfloat16")
            T.copy(c, C)

    if direct:
        _check_compute_buffers(offline_jit(main, "wormhole_b0").adapter.compiled_kernel)
    else:
        with pytest.raises(NotImplementedError, match="cannot lower BF16 broadcast .*32-bit destination registers"):
            offline_jit(main, "wormhole_b0")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("axis,width", [(0, 128), (1, 128), (1, 32)])
def test_shared_reduction_broadcast_reuses_fp32_input(arch, axis, width, offline_jit):
    from testing.python.tenstorrent.semantics.test_tilelang_tenstorrent_attention_regions import shared_reduction_program

    program = shared_reduction_program(axis, width)
    _check_compute_buffers(offline_jit(program, arch).adapter.compiled_kernel)


@pytest.mark.parametrize("sfpu", [False, True])
def test_reduction_and_broadcast_share_the_default_unpack_route(sfpu, offline_jit):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((32, 64), "float32"), B: T.Tensor((32, 64), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "float32", annotations=metadata)
            b = T.alloc_shared((32, 64), "float32", annotations=metadata)
            row = T.alloc_fragment((32, 1), "float32")
            T.copy(A, a)
            if sfpu:
                tmp = T.alloc_fragment((32, 64), "float32")
                for i, j in T.Tiles(tmp):
                    tmp[i, j] = T.exp(a[i, j])
            T.reduce_sum(a, row, dim=1, clear=True)
            for i, j in T.Tiles(b):
                if sfpu:
                    b[i, j] = row[i, 0] + a[0, j] + tmp[i, j]
                else:
                    b[i, j] = row[i, 0] + a[0, j]
            T.copy(b, B)

    _check_compute_buffers(offline_jit(main, "wormhole_b0").adapter.compiled_kernel)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_cast_inside_fp32_state_loop(arch, offline_jit):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((256, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            panel = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            output = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            state = T.alloc_fragment((32, 32), "float32")
            T.clear(state)
            for step in T.serial(8):
                T.copy(A[step * 32 : (step + 1) * 32, 0:32], panel)
                for i, j in T.Tiles(state):
                    state[i, j] = state[i, j] + T.cast(panel[i, j], "float32")
            for i, j in T.Tiles(output):
                output[i, j] = T.cast(state[i, j], "bfloat16")
            T.copy(output, B)

    assert offline_jit(main, arch).adapter.compiled_kernel.num_tensors == 2


@pytest.mark.parametrize("arch", get_workload("flash_attention.mixed").architectures)
@pytest.mark.parametrize(
    "options,k_tiles",
    [
        ({}, (1, 1)),
        ({"seq_kv": 128, "block_kv": 64}, (1, 2)),
        ({"head_dim": 64, "heads": 2, "seq_q": 128, "seq_kv": 128, "causal": True}, (2, 1)),
    ],
)
@pytest.mark.usefixtures("offline_jit")
def test_mixed_flash_attention_full_k(arch, options, k_tiles):
    case = get_workload("flash_attention.multicore")
    program = case.factory(**dict(case.parameters, accum_dtype="float32", **options))
    adapter = tilelang.compile(
        program,
        target={"kind": "tenstorrent", "arch": arch},
        target_host="c",
        execution_backend="ttnn",
        compile_flags=["--ttl-matmul-full-fp32", "--ttl-strict-f32-acc"],
    ).adapter
    qk, pv = adapter.device_artifact.metadata.dst_gemm.blocks
    assert (qk.transpose_rhs, pv.transpose_rhs) == (True, False)
    assert (qk.k, pv.k) == k_tiles
    assert (qk.n, pv.n) == k_tiles[::-1]
    assert qk.loops == pv.loops == (((0, 2), (0, 2), (0, 4)) if options.get("causal") else ((0, 2),))
    assert qk.panel_reuse == (1, 0) and pv.panel_reuse == (0, 0)
    package = adapter.compiled_kernel
    assert package.num_tensors == (5 if options.get("causal") else 4)
    (compute,) = (cfg for (_, kind), cfg in zip(package.kernel_paths, package.kernel_configs, strict=True) if kind == "compute")
    assert compute.fp32_dest_acc_en
