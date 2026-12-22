"""Compile the registered workloads offline through initial TTL and the public JIT."""

import importlib.metadata
import importlib.util
from pathlib import Path

import pytest

import tilelang
from tilelang import tvm
from tilelang.jit.adapter.ttnn import TTNNKernelAdapter
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.hardware.utils import compile_kernel
from testing.python.tenstorrent.workloads import ALL_WORKLOADS, workloads_for_stage


_CASES = [pytest.param(case, arch, id=f"{case.id}-{arch}") for case in ALL_WORKLOADS for arch in case.architectures]
_FULL_K = r"matmul_full_fp32=required needs a TT-Lang hard-require API"
_UNSUPPORTED_TTL = {
    "elementwise_broadcast_reduce.default": "cannot lower BF16 broadcast .*32-bit destination registers",
    "matmul_bias.default": _FULL_K,
    "matmul_k_accumulation.default": _FULL_K,
    "norm_mlp_residual.default": _FULL_K,
    "norm_qkv_projection.default": _FULL_K,
    "projection_residual.default": _FULL_K,
    "silu_linear.default": _FULL_K,
    "tensor_parallel_linear.all_gather": _FULL_K,
    "tensor_parallel_linear.all_reduce": _FULL_K,
}
_INVALID_TTL = {"layer_norm.multicore": r"'ttl\.reduce' op result element type .*f32.* must match input element type .*bf16"}
_MIXED_TILES = r"'ttl\.compute' op mixed f32 and non-f32 tile arguments"
_PIPELINE_ERRORS = {"rms_norm.default": _MIXED_TILES, "softmax.default": _MIXED_TILES}


def test_every_workload_has_a_compilation_expectation():
    # Check the partition even when the optional backend is absent.
    cases = {case.id for case in ALL_WORKLOADS}
    ttl = {case.id for case in workloads_for_stage("ttl")}
    jit = {case.id for case in workloads_for_stage("jit")}
    assert jit <= ttl
    assert _UNSUPPORTED_TTL.keys().isdisjoint(_INVALID_TTL)
    assert cases - ttl == _UNSUPPORTED_TTL.keys() | _INVALID_TTL.keys()
    assert ttl - jit == _PIPELINE_ERRORS.keys()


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


def _ttl_rejection(case, compiler):
    if case.id in _UNSUPPORTED_TTL:
        return pytest.raises(NotImplementedError, match=_UNSUPPORTED_TTL[case.id])
    return pytest.raises(compiler.ir.MLIRError, match=_INVALID_TTL[case.id])


@pytest.mark.parametrize("case,arch", _CASES)
def test_workload_initial_ttl(case, arch, compiler):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({case.symbol: case.build()}), target)
    if "ttl" not in case.required_stages:
        with _ttl_rejection(case, compiler):
            codegen.build_ttl_without_compile(device, target)
        return

    artifact = codegen.build_ttl_without_compile(device, target)
    assert artifact.metadata.target_arch == arch
    assert artifact.operation.verify()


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


@pytest.mark.parametrize("case,arch", _CASES)
@pytest.mark.usefixtures("ttnn_package")
def test_workload_public_jit(case, arch, compiler, monkeypatch):
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    program = case.build()
    if "ttl" not in case.required_stages:
        with _ttl_rejection(case, compiler):
            compile_kernel(program, arch)
    elif "jit" not in case.required_stages:
        with pytest.raises(compiler.ir.MLIRError, match=_PIPELINE_ERRORS[case.id]):
            compile_kernel(program, arch)
    else:
        kernel = compile_kernel(program, arch)
        target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
        device = lower_tenstorrent_ir(tvm.IRModule({case.symbol: program}), target)
        assert kernel.adapter.device_artifact.metadata.target_arch == arch
        _check_package(kernel.adapter, device)
