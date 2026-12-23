"""Offline checks of the benchmark protocol. No device timings are produced."""

from copy import deepcopy
from itertools import count
from importlib.util import find_spec
import json
from types import SimpleNamespace

import pytest

from testing.python.tenstorrent.hardware import utils
from testing.python.tenstorrent.performance import benchmark, wormhole


SAMPLING = {"warmup": 1, "iterations": 3, "repeats": 5}


@pytest.fixture
def runtime(monkeypatch):
    def compile_kernel(program, _arch):
        def kernel(a, b, total, *difference):
            total.copy_(a + b)
            if difference:
                difference[0].copy_(a - b)

        return kernel, {"program_hash": str(next(ids)), "resources": {"launch_grid": [1, 1]}}

    def add(a, b, *, output_tensor):
        output_tensor.copy_(a + b)

    ids = count()
    monkeypatch.setattr(utils, "to_device", lambda _ttnn, t, _device: t.clone())
    monkeypatch.setattr(utils, "from_device", lambda _ttnn, t: t.clone())
    monkeypatch.setattr(benchmark, "_compile", compile_kernel)
    monkeypatch.setattr(benchmark, "perf_counter_ns", count(10, 10).__next__)
    return SimpleNamespace(add=add, synchronize_device=lambda _device: None)


@pytest.fixture
def report(runtime):
    cases = benchmark._measure_cases(runtime, object(), "wormhole_b0", SAMPLING)
    return {
        "schema": 1,
        "environment": {"arch": "wormhole_b0", "device_ids": [0]},
        "tilelang": "unit-test",
        "timestamp_utc": "unit-test",
        "sampling": SAMPLING,
        "cases": cases,
    }


def test_same_inputs_and_round_statistics(report):
    add = report["cases"]["tilelang_add"]
    assert add["first_launch"] == {"host_call_ns": 10, "synchronized_ns": 20}
    assert add["values_sha256"] == report["cases"]["ttnn_add"]["values_sha256"]
    assert add["exact_checks"] == 8
    for samples, latency in zip(add["rounds"], (96, 98, 100, 102, 1000), strict=True):
        for sample in samples:
            sample["synchronized_ns"] = latency
    stats = benchmark._summary(add, SAMPLING)
    assert stats["median_synchronized_ns"] == 100
    assert stats["median_host_call_ns"] == 10
    assert stats["output_elements_per_second"] == 1024 * 1e9 / 100
    assert stats["limit_ns"] == pytest.approx(100 + 3 * 1.4826 * 2)


def test_reject_stale_results(runtime):
    data, measure = benchmark._prepare("ttnn_add", runtime, object(), "wormhole_b0", SAMPLING)
    runtime.add = lambda *args, **kwargs: None
    with pytest.raises(AssertionError):
        measure(0)
    assert data["rounds"] == []


def test_reject_cache_miss(monkeypatch):
    def miss(*args):
        return SimpleNamespace(adapter=SimpleNamespace(compiled_kernel=object(), device_artifact=SimpleNamespace(metadata=None)))

    monkeypatch.setattr(utils, "compile_kernel", miss)
    with pytest.raises(RuntimeError, match="did not reuse"):
        benchmark._compile(None, "wormhole_b0")


@pytest.mark.parametrize("field", ["shape", "resources", "values_sha256", "exact_checks", "rounds", "timing", "arch", "device_ids"])
def test_reject_mismatched_baseline(report, field):
    baseline = deepcopy(report)
    case = baseline["cases"]["delayed"]
    if field in baseline["environment"]:
        baseline["environment"][field] = "different"
    elif field == "rounds":
        case[field][0].pop()
    elif field == "timing":
        case["rounds"][0][1]["synchronized_ns"] = float("nan")
    else:
        case[field] = "different"
    with pytest.raises(ValueError):
        benchmark._compare(report, baseline)


def test_regression_writes_report_and_fails(monkeypatch, tmp_path, report):
    out, baseline = tmp_path / "new.json", tmp_path / "old.json"
    report["cases"]["delayed"]["summary"] = {"limit_ns": 1e9}
    monkeypatch.setattr(benchmark, "run", lambda config: report)
    assert benchmark.main(["--output", str(baseline)]) == 0
    for samples in report["cases"]["delayed"]["rounds"]:
        for sample in samples:
            sample["synchronized_ns"] += 10
    assert benchmark.main(["--output", str(out), "--baseline", str(baseline)]) == 1
    comparison = json.loads(out.read_text())["comparison"]
    assert comparison["delayed"] == {"baseline_ns": 20, "limit_ns": 20, "ratio": 1.5, "regression": True}
    assert not comparison["tilelang_add"]["regression"]


@pytest.mark.parametrize("key", ["TTLANG_COMPILE_ONLY", "TT_METAL_SIMULATOR"])
def test_never_record_offline_numbers(monkeypatch, tmp_path, key):
    monkeypatch.setenv(key, "1")
    out = tmp_path / "no-device.json"
    with pytest.raises(RuntimeError, match="Hardware benchmarking requires"):
        benchmark.main(["--output", str(out)])
    with pytest.raises(RuntimeError, match="Hardware benchmarking requires"):
        wormhole.main()
    assert not out.exists()


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_pipeline_policies_use_equal_physical_resources(monkeypatch, arch):
    if find_spec("ttl") is None or find_spec("ttnn") is None:
        pytest.skip("requires TT-Lang and TTNN")
    from tilelang.jit.adapter.ttnn.kernel_cache import TTNNKernelCache
    from testing.python.tenstorrent._support.loop_cases import loop_case

    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.delenv("TILELANG_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(TTNNKernelCache(), "_memory_cache", {})
    records = [benchmark._compile(loop_case(policy)[0], arch)[1] for policy in ("delayed", "conservative")]
    a, b = records
    assert json.loads(json.dumps(records)) == records
    assert a["resources"]["physical_dfbs"]
    assert a["resources"] == b["resources"]
    assert a["program_hash"] != b["program_hash"]


def test_wormhole_measurement_protocol(runtime, monkeypatch, capsys):
    import torch
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent._support.reference import interpret

    # Exercise the actual programs with the CPU Device IR interpreter and a fake clock.
    def compile_kernel(program, arch):
        assert arch == "wormhole_b0"
        device = lower_and_roundtrip(program, symbol="main", arch=arch).device

        def kernel(*args):
            tensors, _ = interpret(device, [tensor.float().numpy() for tensor in args])
            return args[-1].copy_(torch.from_numpy(tensors[-1]))

        return kernel

    syncs = []
    runtime.synchronize_device = syncs.append
    monkeypatch.setattr(utils, "compile_kernel", compile_kernel)
    monkeypatch.setattr(wormhole, "_WARMUP_RUNS", 1)
    monkeypatch.setattr(wormhole, "_TIMED_RUNS", 3)
    wormhole._run_cases(runtime, object())
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 16
    assert len(syncs) == 16 * (1 + 3)
    assert all("p50 0.02 us, p95 0.02 us" in line for line in lines)
    assert "2457.600000 GB/s" in lines[0]
    assert "3.276800 TFLOP/s" in lines[4]
