from statistics import quantiles
from time import perf_counter

import pytest
import torch

from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device
from tilelang.tenstorrent import language as T


pytestmark = pytest.mark.timeout(120)

_TILE = 32
_DTYPE = "bfloat16"
_DFB_ANNOTATIONS = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}
_WARMUP_RUNS = 10
_TIMED_RUNS = 100


def gemm_kernel(m, n, k):
    @T.prim_func
    def test_003_gemm(A: T.Tensor((m, k), _DTYPE), B: T.Tensor((k, n), _DTYPE), Y: T.Tensor((m, n), _DTYPE)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, k), _DTYPE, annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            accum = T.alloc_fragment((m, n), _DTYPE)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, accum, clear_accum=True)
            T.copy(accum, Y)

    return test_003_gemm


def gemm_fp32_kernel(m, n, k, *, fragment=False, post_op=False, cores=1):
    @T.prim_func
    def test_003_gemm_fp32(
        A: T.Tensor((cores * m, k), "float32"),
        B: T.Tensor((k, n), "float32"),
        Y: T.Tensor((cores * m, n), "float32"),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            row = x * m
            a = T.alloc_shared((m, k), "float32", annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), "float32", annotations=_DFB_ANNOTATIONS)
            if fragment:
                result = T.alloc_fragment((m, n), "float32")
            else:
                result = T.alloc_shared((m, n), "float32", annotations=_DFB_ANNOTATIONS)
            if post_op:
                output = T.alloc_fragment((m, n), "float32")
            T.copy(A[row : row + m, 0:k], a)
            T.copy(B, b)
            T.gemm(a, b, result, clear_accum=True)
            if post_op:
                for i, j in T.Tiles(output):
                    output[i, j] = T.Cast("float32", 0.5) * result[i, j]
                T.copy(output, Y[row : row + m, 0:n])
            else:
                T.copy(result, Y[row : row + m, 0:n])

    return test_003_gemm_fp32


def fused_kernel(m, n, k, column_bias):
    bias_shape = (_TILE if column_bias else m, n)

    @T.prim_func
    def test_003_gemm_scale_bias(
        A: T.Tensor((m, k), _DTYPE), B: T.Tensor((k, n), _DTYPE), Bias: T.Tensor(bias_shape, _DTYPE), Y: T.Tensor((m, n), _DTYPE)
    ):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, k), _DTYPE, annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            bias = T.alloc_shared(bias_shape, _DTYPE, annotations=_DFB_ANNOTATIONS)
            accum = T.alloc_fragment((m, n), _DTYPE)
            result = T.alloc_fragment((m, n), _DTYPE)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Bias, bias)
            T.gemm(a, b, accum, clear_accum=True)
            for i, j in T.Tiles(result):
                result[i, j] = T.Cast(_DTYPE, 0.5) * accum[i, j] + bias[0 if column_bias else i, j]
            T.copy(result, Y)

    return test_003_gemm_scale_bias


def scale_bias_kernel(m, n, column_bias):
    bias_shape = (_TILE if column_bias else m, n)

    @T.prim_func
    def test_003_scale_bias(P: T.Tensor((m, n), _DTYPE), Bias: T.Tensor(bias_shape, _DTYPE), Y: T.Tensor((m, n), _DTYPE)):
        with T.Kernel(1, 1, threads=1):
            product = T.alloc_shared((m, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            bias = T.alloc_shared(bias_shape, _DTYPE, annotations=_DFB_ANNOTATIONS)
            result = T.alloc_shared((m, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            T.copy(P, product)
            T.copy(Bias, bias)
            for i, j in T.Tiles(result):
                result[i, j] = T.Cast(_DTYPE, 0.5) * product[i, j] + bias[0 if column_bias else i, j]
            T.copy(result, Y)

    return test_003_scale_bias


def _operands(m, n, k):
    generator = torch.Generator().manual_seed(29)
    a = (torch.rand((m, k), generator=generator) - 0.5).bfloat16()
    b = (torch.rand((k, n), generator=generator) - 0.5).bfloat16()
    return a, b


def _assert_bf16_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    # Allow a few BF16 rounding steps in the matrix engine and an absolute
    # floor for cancellation near zero.
    mismatches = (~torch.isfinite(actual) | ~torch.isclose(actual.float(), expected.float(), rtol=0.02, atol=0.012)).nonzero()
    if len(mismatches):
        row, col = mismatches[0].tolist()
        pytest.fail(
            f"{len(mismatches)} mismatched elements. First mismatch at ({row}, {col}), "
            f"expected {expected[row, col].item()}, got {actual[row, col].item()}."
        )


def _output(ttnn, device, m, n):
    return ttnn.empty((m, n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _fp32_dst_enabled(kernel):
    compiled = kernel.adapter.compiled_kernel
    (compute_config,) = [
        config for (_, thread), config in zip(compiled.kernel_paths, compiled.kernel_configs, strict=True) if thread == "compute"
    ]
    return compute_config.fp32_dest_acc_en


def _measure(ttnn, device, launch, label, m, n, k, *, dtype="BF16"):
    for _ in range(_WARMUP_RUNS):
        launch()
    ttnn.synchronize_device(device)
    samples = []
    for _ in range(_TIMED_RUNS):
        start = perf_counter()
        launch()
        ttnn.synchronize_device(device)
        samples.append(perf_counter() - start)
    percentiles = quantiles(samples, n=100, method="inclusive")
    p50, p95 = percentiles[49], percentiles[94]
    print(
        f"{label} M={m} N={n} K={k}, {dtype} 1x1 core, {_WARMUP_RUNS} warmups, {_TIMED_RUNS} samples, "
        f"p50 {p50 * 1e6:.2f} us, p95 {p95 * 1e6:.2f} us, {2 * m * n * k / p50 / 1e12:.6f} effective TFLOP/s at p50"
    )


_SIZES = [pytest.param((32, 32, 32), id="base"), pytest.param((64, 64, 128), id="extended")]


@pytest.mark.parametrize("size", _SIZES)
def test_003_gemm_numeric(ttnn_module, tt_device, tt_arch, size):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole GEMM validation")
    m, n, k = size
    ttnn = ttnn_module
    host_a, host_b = _operands(m, n, k)
    expected = (host_a.float() @ host_b.float()).bfloat16()
    a, b = (to_device(ttnn, tensor, tt_device) for tensor in (host_a, host_b))
    output = _output(ttnn, tt_device, m, n)
    tt_device.enable_program_cache()
    gemm = compile_kernel(gemm_kernel(m, n, k), tt_arch)
    assert not _fp32_dst_enabled(gemm)
    assert gemm(a, b, output) is output
    actual = from_device(ttnn, output)
    _assert_bf16_close(actual, expected)
    assert torch.corrcoef(torch.stack((actual.flatten().float(), expected.flatten().float())))[0, 1] > 0.999
    print(f"BF16 GEMM M={m} N={n} K={k} max absolute error {(actual.float() - expected.float()).abs().max().item():.6g}")
    _measure(ttnn, tt_device, lambda: gemm(a, b, output), "gemm", m, n, k)


@pytest.mark.parametrize("size", _SIZES)
def test_003_gemm_fp32_auto_dst(ttnn_module, tt_device, tt_arch, size):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole FP32 GEMM validation")
    m, n, k = size
    ttnn = ttnn_module
    generator = torch.Generator().manual_seed(31)
    host_a = torch.rand((m, k), generator=generator, dtype=torch.float32) - 0.5
    host_b = torch.rand((k, n), generator=generator, dtype=torch.float32) - 0.5
    expected = host_a @ host_b
    a, b = (to_device(ttnn, tensor, tt_device) for tensor in (host_a, host_b))
    output = ttnn.empty((m, n), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=tt_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tt_device.enable_program_cache()
    gemm = compile_kernel(gemm_fp32_kernel(m, n, k), tt_arch)
    assert _fp32_dst_enabled(gemm)
    print(f"FP32 GEMM M={m} N={n} K={k} resolved fp32_dest_acc_en=True")
    assert gemm(a, b, output) is output
    actual = from_device(ttnn, output)
    # Wormhole uses reduced precision for matrix products of FP32 inputs.
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
    print(f"FP32 GEMM M={m} N={n} K={k} max absolute error {(actual - expected).abs().max().item():.6g}")
    _measure(ttnn, tt_device, lambda: gemm(a, b, output), "gemm", m, n, k, dtype="FP32")


@pytest.mark.parametrize(
    "cores, m, n, k",
    [(1, 32, 32, 32), (1, 64, 64, 64), (1, 32, 128, 64), (2, 32, 32, 32), (2, 32, 32, 128), (4, 32, 32, 64)],
)
def test_003_gemm_fp32_fragment(ttnn_module, tt_device, tt_arch, cores, m, n, k):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole FP32 GEMM validation")
    ttnn = ttnn_module
    generator = torch.Generator().manual_seed(31)
    host_a = torch.rand((cores * m, k), generator=generator, dtype=torch.float32) - 0.5
    host_b = torch.rand((k, n), generator=generator, dtype=torch.float32) - 0.5
    expected = 0.5 * (host_a @ host_b)
    a, b = (to_device(ttnn, tensor, tt_device) for tensor in (host_a, host_b))
    output = ttnn.empty(
        expected.shape,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=tt_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_device.enable_program_cache()
    gemm = compile_kernel(gemm_fp32_kernel(m, n, k, fragment=True, post_op=True, cores=cores), tt_arch)
    assert _fp32_dst_enabled(gemm)
    assert len(gemm.adapter.compiled_kernel.cb_configs) == 3  # A, B, and the final output.
    assert gemm(a, b, output) is output
    actual = from_device(ttnn, output)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=5e-3)
    print(f"FP32 fragment GEMM post-op max absolute error {(actual - expected).abs().max().item():.6g}")


@pytest.mark.parametrize("size", _SIZES)
@pytest.mark.parametrize("column_bias", [False, True], ids=["matrix-bias", "column-bias"])
def test_003_gemm_epilogue(ttnn_module, tt_device, tt_arch, size, column_bias):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole GEMM epilogue validation")
    m, n, k = size
    ttnn = ttnn_module
    host_a, host_b = _operands(m, n, k)
    columns = torch.arange(n, dtype=torch.float32)[None, :] / n - 0.5
    if column_bias:
        host_bias = columns.bfloat16()
        packed_bias = host_bias.expand(_TILE, n).contiguous()
    else:
        host_bias = (columns + torch.arange(m, dtype=torch.float32)[:, None] / (2 * m)).bfloat16()
        packed_bias = host_bias

    product = host_a.float() @ host_b.float()
    expected_fused = (0.5 * product + host_bias.float()).bfloat16()
    expected_staged = (0.5 * product.bfloat16().float() + host_bias.float()).bfloat16()
    a, b, bias = (to_device(ttnn, tensor, tt_device) for tensor in (host_a, host_b, packed_bias))
    intermediate = _output(ttnn, tt_device, m, n)
    fused_output = _output(ttnn, tt_device, m, n)
    staged_output = _output(ttnn, tt_device, m, n)
    tt_device.enable_program_cache()
    fused = compile_kernel(fused_kernel(m, n, k, column_bias), tt_arch)
    gemm = compile_kernel(gemm_kernel(m, n, k), tt_arch)
    scale_bias = compile_kernel(scale_bias_kernel(m, n, column_bias), tt_arch)

    def staged():
        gemm(a, b, intermediate)
        scale_bias(intermediate, bias, staged_output)

    assert fused(a, b, bias, fused_output) is fused_output
    _assert_bf16_close(from_device(ttnn, fused_output), expected_fused)
    staged()
    _assert_bf16_close(from_device(ttnn, staged_output), expected_staged)
    _measure(ttnn, tt_device, lambda: fused(a, b, bias, fused_output), "fused", m, n, k)
    _measure(ttnn, tt_device, staged, "staged", m, n, k)
