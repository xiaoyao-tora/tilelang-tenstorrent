"""Measure TileLang and TTNN on one device. See README.md for timing boundaries."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from math import prod
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns


CASES = ("tilelang_add", "ttnn_add", "conservative", "delayed")


def _compile(program, arch):
    from testing.python.tenstorrent.hardware.utils import compile_kernel

    start = perf_counter_ns()
    first = compile_kernel(program, arch)
    middle = perf_counter_ns()
    cached = compile_kernel(program, arch)
    end = perf_counter_ns()
    compiled = cached.adapter.compiled_kernel
    metadata = cached.adapter.device_artifact.metadata
    if compiled is not first.adapter.compiled_kernel:
        raise RuntimeError("The second TileLang compile did not reuse the compiled TTNN kernel")
    if metadata.target_arch != arch or metadata.launch_grid != (1, 1):
        raise RuntimeError("Compiled target or launch grid differs from the benchmark")
    return cached, {
        "first_compile_ns": middle - start,
        "cached_compile_ns": end - middle,
        "program_hash": str(compiled.program_hash),
        "contract": metadata.contract_digest,
        "codegen": metadata.build_digest,
        "resources": {
            "launch_grid": list(metadata.launch_grid),
            "precision": [policy._asdict() for policy in metadata.precision_policy],
            # Normalize the pinned compiler's tuple fields to JSON arrays
            # so an on-disk baseline can be compared with this run.
            "physical_dfbs": json.loads(json.dumps([asdict(cb) for cb in compiled.cb_configs])),
            "pipe_scratch_bytes": compiled.pipe_sram_scratch_bytes,
            "pipe_sync_semaphores": compiled.num_pipe_sync_semaphores,
            "pipe_global_semaphores": compiled.num_pipe_global_semaphores,
        },
    }


def _sample(call, tensors, sync):
    start = perf_counter_ns()
    result = call(*tensors)
    returned = perf_counter_ns()
    sync()
    end = perf_counter_ns()
    # Keep returned tensors alive until the device has finished.
    del result
    return {"host_call_ns": returned - start, "synchronized_ns": end - start}


def _prepare(name, ttnn, device, arch, sampling):
    import torch

    from testing.python.tenstorrent._support.loop_cases import loop_case
    from testing.python.tenstorrent.hardware.kernels import make_add
    from testing.python.tenstorrent.hardware.utils import from_device, to_device

    if name in ("conservative", "delayed"):
        program, (a, b), expected = loop_case(name)
    else:
        program = make_add("float32")
        a = torch.arange(1024, dtype=torch.float32).reshape(32, 32) % 17 - 8
        b = a.T.contiguous() + 3
        expected = (a + b,)

    if name == "ttnn_add":

        def call(lhs, rhs, dst):
            return ttnn.add(lhs, rhs, output_tensor=dst)

        data = {"first_compile_ns": None, "cached_compile_ns": None, "resources": {"launch_grid": "ttnn_auto"}}
    else:
        call, data = _compile(program, arch)

    def sync():
        ttnn.synchronize_device(device)

    # Alternate inputs between rounds to expose reuse of an old output. Both
    # a+b and a-b change by exactly the same small integer when a changes.
    left = [to_device(ttnn, a + shift, device) for shift in (0, 17)]
    right = to_device(ttnn, b, device)
    outputs = [to_device(ttnn, torch.full_like(t, float("nan")), device) for t in expected]
    values = hashlib.sha256()
    for tensor in (a, b, *expected):
        values.update(tensor.numpy().tobytes())
    data.update(shape=list(a.shape), outputs=len(outputs), values_sha256=values.hexdigest(), rounds=[], exact_checks=0)

    def check(index):
        for output, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(from_device(ttnn, output), reference + 17 * index, rtol=0, atol=0)
        data["exact_checks"] += 1

    sync()
    for index, label in enumerate(("first_launch", "second_launch")):
        data[label] = _sample(call, (left[index], right, *outputs), sync)
        check(index)
    for _ in range(sampling["warmup"]):
        call(left[0], right, *outputs)
        sync()
    check(0)

    def measure(round_index):
        index = (round_index + 1) % 2
        tensors = (left[index], right, *outputs)
        sync()
        samples = [_sample(call, tensors, sync) for _ in range(sampling["iterations"])]
        check(index)
        data["rounds"].append(samples)

    return data, measure


def _summary(case, sampling):
    rounds = case["rounds"]
    if len(rounds) != sampling["repeats"] or case["exact_checks"] != len(rounds) + 3:
        raise ValueError("Incomplete performance or numerical samples")
    calls, latencies, waits = [], [], []
    for samples in rounds:
        if len(samples) != sampling["iterations"]:
            raise ValueError("Incomplete round")
        for item in samples:
            call, synced = item["host_call_ns"], item["synchronized_ns"]
            if type(call) is not int or type(synced) is not int or not 0 < call <= synced:
                raise ValueError("Invalid timing sample")
        calls.append(median(s["host_call_ns"] for s in samples))
        latencies.append(median(s["synchronized_ns"] for s in samples))
        waits.append(median(s["synchronized_ns"] - s["host_call_ns"] for s in samples))
    typical = median(latencies)
    mad = median(abs(value - typical) for value in latencies)
    return {
        "median_host_call_ns": median(calls),
        "median_post_call_sync_ns": median(waits),
        "median_synchronized_ns": typical,
        "synchronized_mad_ns": mad,
        "limit_ns": typical + 3 * 1.4826 * mad if mad else max(latencies),
        "output_elements_per_second": prod(case["shape"]) * case["outputs"] * 1e9 / typical,
    }


def _compare(candidate, baseline):
    for key in ("schema", "environment", "sampling"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Incompatible benchmark {key}")
    comparison = {}
    for name in CASES:
        old, new = baseline["cases"][name], candidate["cases"][name]
        for key in ("shape", "outputs", "resources", "values_sha256"):
            if new[key] != old[key]:
                raise ValueError(f"Incompatible {name} {key}")
        # Always reconstruct thresholds from the baseline samples.
        before = _summary(old, baseline["sampling"])
        after = _summary(new, candidate["sampling"])
        latency = after["median_synchronized_ns"]
        comparison[name] = {
            "baseline_ns": before["median_synchronized_ns"],
            "limit_ns": before["limit_ns"],
            "ratio": latency / before["median_synchronized_ns"],
            "regression": latency > before["limit_ns"],
        }
    return comparison


def _environment(ttnn, device, arch):
    from tilelang.tenstorrent.ttlang_adapter import compiler_builds

    grid = device.compute_with_storage_grid_size()
    return {
        "host": platform.node(),
        "python": platform.python_version(),
        "arch": arch,
        "device_ids": device.get_device_ids(),
        "compute_grid": [grid.x, grid.y],
        "builds": compiler_builds(),
        "fast_runtime": ttnn.CONFIG.enable_fast_runtime_mode,
        "dispatch": "worker",
        "profiler": os.environ.get("TT_METAL_DEVICE_PROFILER"),
        "dtype": "float32",
        "layout": "tile_32x32_dram_interleaved",
        "pipeline": {"extent": 5, "start": -2, "stages": 3},
        "clock": "perf_counter_ns",
        "numerics": "exact FP32 before and after warmup and after each round",
        "synchronization": "ttnn.synchronize_device after each invocation",
    }


def _measure_cases(ttnn, device, arch, sampling):
    # Keep inputs and outputs alive through the final sync, then let the
    # closures release them before the device context closes.
    cases, tasks = {}, []
    for name in CASES:
        cases[name], task = _prepare(name, ttnn, device, arch, sampling)
        tasks.append(task)
    for lhs, rhs in (("delayed", "conservative"), ("tilelang_add", "ttnn_add")):
        if cases[lhs]["values_sha256"] != cases[rhs]["values_sha256"]:
            raise ValueError(f"Inputs or expected outputs differ for {lhs} and {rhs}")
    if cases["delayed"]["resources"] != cases["conservative"]["resources"]:
        raise ValueError("Pipeline resource allocations differ")
    if cases["delayed"]["program_hash"] == cases["conservative"]["program_hash"]:
        raise ValueError("Pipeline policies resolved to the same program")
    for i in range(sampling["repeats"]):
        # Reverse the order on alternating rounds to reduce timing bias.
        for measure in tasks if i % 2 == 0 else reversed(tasks):
            measure(i)
    return cases


def require_hardware():
    if os.environ.get("TTLANG_COMPILE_ONLY") or os.environ.get("TT_METAL_SIMULATOR"):
        raise RuntimeError("Hardware benchmarking requires TTLANG_COMPILE_ONLY and TT_METAL_SIMULATOR to be unset")
    if not any(Path("/dev").glob("tenstorrent*")) and os.environ.get("TTLANG_HAS_DEVICE") != "1":
        raise RuntimeError("No Tenstorrent hardware detected")


def run(sampling):
    if sampling["warmup"] < 1 or sampling["iterations"] < 3 or sampling["repeats"] < 5:
        raise ValueError("Use at least one warmup, three iterations per round and five repeats")
    require_hardware()

    import tilelang
    import ttnn
    from testing.python.tenstorrent.hardware.utils import open_device
    from testing.python.tenstorrent.hardware.report import checkout_revision

    if not tilelang.env.is_cache_enabled():
        raise RuntimeError("Enable the TileLang cache to measure reuse")
    with open_device(ttnn) as device:
        arch = {ttnn.Arch.WORMHOLE_B0: "wormhole_b0", ttnn.Arch.BLACKHOLE: "blackhole"}[device.arch()]
        device.enable_program_cache()
        cases = _measure_cases(ttnn, device, arch, sampling)
        environment = _environment(ttnn, device, arch)
    for case in cases.values():
        case["summary"] = _summary(case, sampling)
    latency = {name: case["summary"]["median_synchronized_ns"] for name, case in cases.items()}
    return {
        "schema": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tilelang": tilelang.__version__,
        "revision": checkout_revision(),
        "environment": environment,
        "sampling": sampling,
        "cases": cases,
        "latency_ratios": {
            "tilelang_over_ttnn_add": latency["tilelang_add"] / latency["ttnn_add"],
            "delayed_over_conservative": latency["delayed"] / latency["conservative"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new report path")
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if not isinstance(baseline, dict):
            parser.error("Expected a benchmark report as the baseline")
    sampling = {"warmup": args.warmup, "iterations": args.iterations, "repeats": args.repeats}
    report = run(sampling)
    if baseline is not None:
        report["comparison"] = _compare(report, baseline)
        report["baseline"] = {
            "path": str(args.baseline),
            "revision": baseline.get("revision"),
            "tilelang": baseline["tilelang"],
            "timestamp_utc": baseline["timestamp_utc"],
        }
    content = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(content + "\n")
    print(f"Saved {args.output}")
    regressions = [name for name, result in report.get("comparison", {}).items() if result["regression"]]
    if regressions:
        print("Synchronized latency exceeded the baseline limit for " + ", ".join(regressions))
    return int(bool(regressions))


if __name__ == "__main__":
    raise SystemExit(main())
