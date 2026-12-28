"""Opt-in Wormhole B0 measurements for transpose, copy and GEMM."""

from statistics import quantiles

from testing.python.tenstorrent.performance import benchmark


_WARMUP_RUNS = 10
_TIMED_RUNS = 100


def _measure(ttnn, device, launch):
    def sync():
        ttnn.synchronize_device(device)

    launch.check(ttnn)
    for _ in range(_WARMUP_RUNS):
        launch.call()
    sync()
    elapsed = [benchmark._sample(launch.call, (), sync)["synchronized_ns"] for _ in range(_TIMED_RUNS)]
    launch.check_output(ttnn)
    percentiles = quantiles(elapsed, n=100, method="inclusive")
    return percentiles[49], percentiles[94]


def _run_cases(ttnn, device):
    from testing.python.tenstorrent._support import wormhole_programs as wh
    from testing.python.tenstorrent.hardware.wormhole_launches import epilogue_launches, gemm_launch, transpose_launches

    def report(launch, label, work, unit):
        p50, p95 = _measure(ttnn, device, launch)
        print(f"{launch.name} {label}, p50 {p50 / 1000:.2f} us, p95 {p95 / 1000:.2f} us, effective {work / p50:.6f} {unit} at p50")

    for rows, cols in wh.TRANSPOSE_SIZES:
        for launch in transpose_launches(ttnn, device, rows, cols):
            logical_bytes = 2 * rows * cols * launch.expected.element_size()
            report(launch, f"{rows}x{cols} FP32", logical_bytes, "GB/s")
    for m, n, k in wh.GEMM_SIZES:
        shape = f"M={m} N={n} K={k}"
        # Thousands of GEMM operations per nanosecond give effective TFLOP/s.
        work = 2 * m * n * k / 1000
        for fp32 in (False, True):
            launch = gemm_launch(ttnn, device, m, n, k, fp32=fp32)
            report(launch, f"{shape} {'FP32' if fp32 else 'BF16 (FP32 accumulation)'}", work, "TFLOP/s")
        for column_bias in (False, True):
            bias = "column" if column_bias else "matrix"
            for launch in epilogue_launches(ttnn, device, m, n, k, column_bias):
                report(launch, f"{shape} BF16 {bias} bias", work, "TFLOP/s")


def main():
    benchmark.require_hardware()
    import ttnn
    from testing.python.tenstorrent.hardware.utils import open_device

    with open_device(ttnn) as device:
        if device.arch() != ttnn.Arch.WORMHOLE_B0:
            raise RuntimeError("These measurements require Wormhole B0")
        device.enable_program_cache()
        print(f"Wormhole B0, 1x1 core, tiled DRAM, {_WARMUP_RUNS} warmups and {_TIMED_RUNS} synchronized samples per case")
        _run_cases(ttnn, device)


if __name__ == "__main__":
    main()
