"""Check real compiler diagnostics and precision metadata without a device."""

import importlib.util

import pytest

import tilelang
from testing.python.tenstorrent._support.multicore_cases import FLASH, multicore_case
from testing.python.tenstorrent.codegen.test_tilelang_tenstorrent_workload_compilation import _REQUIRES_FULL_K
from testing.python.tenstorrent.workloads import get_workload


@pytest.fixture(params=["wormhole_b0", "blackhole"])
def arch(request, monkeypatch):
    if any(importlib.util.find_spec(name) is None for name in ("ttl", "ttnn")):
        pytest.skip("requires pinned TT-Lang and TTNN")
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    return request.param


def _compile(program, arch, flags):
    return tilelang.compile(
        program,
        target={"kind": "tenstorrent", "arch": arch},
        target_host="c",
        execution_backend="ttnn",
        compile_flags=flags,
    ).adapter


@pytest.mark.parametrize("case_id", sorted(_REQUIRES_FULL_K))
def test_full_k_stays_required_without_dst_subblocking(arch, case_id):
    # The pinned pipeline omits the pass implementing strict-f32-acc when
    # maximize-dst is disabled. Explicit DST regions must stand on their own.
    flags = ["--ttl-matmul-full-fp32", "--ttl-strict-f32-acc", "--no-ttl-maximize-dst"]
    adapter = _compile(get_workload(case_id).build(), arch, flags)
    artifact = adapter.device_artifact
    (policy,) = artifact.metadata.precision_policy
    assert policy.matmul_full_fp32 == "required"
    assert policy.destination_width == "bits32_required"
    assert artifact.metadata.dst_gemm.fp32
    package = adapter.compiled_kernel
    (compute,) = (cfg for (_, kind), cfg in zip(package.kernel_paths, package.kernel_configs, strict=True) if kind == "compute")
    assert compute.fp32_dest_acc_en


def test_specialized_transport_needs_no_hard_precision(arch):
    adapter = _compile(multicore_case("point").program, arch, ["--ttl-specialize-cores"])
    assert adapter.compiled_kernel.num_pipe_sync_semaphores > 0
    for policy in adapter.device_artifact.metadata.precision_policy:
        assert policy.destination_width == "unconstrained"
        assert policy.matmul_full_fp32 == "allowed"


@pytest.mark.parametrize(
    "case_id,row_reductions",
    [
        ("elementwise_broadcast_reduce.default", 1),
        ("layer_norm.multicore", 2),
        ("rms_norm.default", 1),
        ("softmax.default", 2),
        (FLASH, 2),
        ("flash_attention.mixed", 2),
    ],
)
def test_row_reduction_preference_and_resolved_config(arch, case_id, row_reductions, capsys):
    from ttl import ttl_api
    import ttnn

    expected_fp32 = case_id != FLASH
    observed = []
    for prefer in (False, True):
        flag = "--ttl-reduce-full-fp32" if prefer else "--no-ttl-reduce-full-fp32"
        adapter = _compile(get_workload(case_id).build(), arch, [flag])
        # Read the real MLIR warning forwarded by the pinned adapter. Wormhole
        # does not issue this diagnostic even though its preference is unsupported.
        diagnostics = capsys.readouterr().err
        warnings = diagnostics.count("full-fp32 row reduce is unavailable on Blackhole")
        assert warnings == (row_reductions if prefer and arch == "blackhole" else 0), diagnostics

        artifact = adapter.device_artifact
        (policy,) = artifact.metadata.precision_policy
        assert policy.destination_width == ("bits32_required" if expected_fp32 else "bits16_required")
        assert policy.matmul_full_fp32 == {FLASH: "forbidden", "flash_attention.mixed": "required"}.get(case_id, "allowed")
        module = artifact.mlir_module
        package = adapter.compiled_kernel
        kernel_info = ttl_api.get_ttkernel_names(module)
        compute = []
        for (name, kind), config in zip(kernel_info, package.kernel_configs, strict=True):
            if kind != "compute":
                continue
            width = ttl_api._get_kernel_bool_attr(module, name, "fp32_dest_acc_en")
            assert width == config.fp32_dest_acc_en == expected_fp32
            indices = ttl_api._get_kernel_i32_array_attr(module, name, "ttl.unpack_to_dest_fp32")
            modes = ttnn.UnpackToDestMode
            assert [i for i, mode in enumerate(config.unpack_to_dest_mode) if mode == modes.UnpackToDestFp32] == indices
            assert all(mode in (modes.Default, modes.UnpackToDestFp32) for mode in config.unpack_to_dest_mode)
            compute.append((name, width, indices))
        assert compute
        observed.append(compute)
    # This checks transport of the resolved settings, not device arithmetic.
    assert observed[0] == observed[1]
