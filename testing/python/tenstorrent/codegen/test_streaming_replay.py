"""Replay the loops and CB addresses actually emitted by the TT-Lang translator."""

from pathlib import Path

import numpy as np
import pytest
import torch

from testing.python.tenstorrent._support.numeric import serial_gemm
from testing.python.tenstorrent._support.streaming_replay import replay, trace_kernel
from testing.python.tenstorrent.codegen.test_tilelang_tenstorrent_pipeline_dst import _lower as lower_pipeline
from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir, ttlang_adapter


def _compile_and_trace(monkeypatch, tmp_path, device, target):
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    verify = ttlang_adapter.verify_dst_gemm
    bindings = []

    def capture(api, module, plan):
        verify(api, module, plan)
        bindings.append((plan, {cb.dfb_index: cb.data_format for cb in api._resolve_dfb_configs(module)}))

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", capture)
    package = ttlang_adapter.compile_ttl_module(codegen.build_ttl_without_compile(device, target))
    (cpp,) = (Path(path).read_text() for path, kind in package.kernel_paths if kind == "compute")
    ((plan, formats),) = bindings
    assert plan.use_l1
    return trace_kernel(cpp, tmp_path), plan, formats


def _inputs(m, n, panel, stages, accum):
    rng = np.random.default_rng(42)
    x = rng.integers(-1, 2, (m, panel * stages)).astype(np.float32)
    y = rng.integers(-1, 2, (panel * stages, n)).astype(np.float32)
    if stages >= 3:
        # The first and last terms cancel. All interior panels vary by
        # element, tile and stage, including both inner K tiles.
        x[:, :panel] = 0
        x[:, 0] = 4096 if accum == "float32" else 64
        y[0, :] = 1
        x[:, -panel:] = -x[:, :panel]
        y[-panel:] = y[:panel]
    return x, y


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "storage,accum,output,m,n,panel,stages",
    [
        ("bfloat16", "float32", "bfloat16", 96, 96, 32, 3),
        ("bfloat16", "float32", "float32", 64, 160, 64, 4),
        ("float32", "float32", "float32", 128, 128, 64, 3),
        ("bfloat16", "bfloat16", "bfloat16", 128, 128, 64, 3),
        ("bfloat16", "float32", "bfloat16", 160, 160, 32, 1),
    ],
)
def test_replay_streamed_kernel(monkeypatch, tmp_path, arch, storage, accum, output, m, n, panel, stages):
    program = serial_gemm(output, stages, m=m, n=n, panel=panel, storage=storage, accum=accum)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    trace, plan, formats = _compile_and_trace(monkeypatch, tmp_path, device, target)
    lhs, rhs = _inputs(m, n, panel, stages, accum)
    memory = {}
    for x in (lhs, -lhs):
        expected = x @ rhs
        actual = replay(trace, plan, formats, x, rhs, memory)
        np.testing.assert_array_equal(actual, expected)
    if plan.private_partial and stages > 1:
        # Faults in the lowering must be visible to the numerical oracle,
        # even if the unmodified Device IR and its reference both pass.
        disabled = [(op, (0,) if op == "accumulate" else args) for op, args in trace]
        truncated = {**formats, plan.partial_cb: "bfloat16"}
        shifted = [
            (op, (args[0], args[1], (args[2] + 1) % plan.slots) if op == "pack" and args[1] == plan.partial_cb else args)
            for op, args in trace
        ]
        assert not np.array_equal(replay(shifted, plan, formats, lhs, rhs, {}), lhs @ rhs)
        assert not np.array_equal(replay(disabled, plan, formats, lhs, rhs, {}), lhs @ rhs)
        assert not np.array_equal(replay(trace, plan, truncated, lhs, rhs, {}), lhs @ rhs)
        # Force a non-representable final value from exactly BF16 operands.
        lhs[:, 32] = 1.0078125
        rhs[32, :] = 1.0
        result = lhs @ rhs
        rounded = torch.from_numpy(result).bfloat16().float().numpy()
        assert np.any(result != rounded)
        np.testing.assert_array_equal(replay(trace, plan, formats, lhs, rhs, {}), rounded)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("policy,depth,start", [("delayed", 3, -2), ("conservative", 2, 3)])
def test_replay_pipelined_kernel(monkeypatch, tmp_path, arch, policy, depth, start):
    device, target = lower_pipeline(arch, width=96, blocks=5, depth=depth, start=start, policy=policy)
    trace, plan, formats = _compile_and_trace(monkeypatch, tmp_path, device, target)
    lhs, rhs = _inputs(64, 96, 32, 5, "float32")
    np.testing.assert_array_equal(replay(trace, plan, formats, lhs, rhs, {}), lhs @ rhs)
