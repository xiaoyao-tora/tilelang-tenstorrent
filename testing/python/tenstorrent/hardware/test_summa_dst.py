"""Opt-in device validation of both SUMMA schedules with resident DST."""

import json
import os

import pytest
import torch

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.dst_summa import make_b_first_summa
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.test_multicore_summa import _CASES
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device

pytestmark = [
    pytest.mark.skipif(os.environ.get("TILELANG_TT_RUN_EXPERIMENTAL_SUMMA") != "1", reason="opt-in SUMMA device tests"),
    pytest.mark.timeout(180),
]
_SHAPES = _CASES | {"32-stages": (2, 2, 64, 64, 64, 32), "8-tiles": (2, 2, 64, 128, 64, 4)}
_PRECISIONS = {"bf16": ("bfloat16", "bfloat16"), "mixed": ("bfloat16", "float32"), "fp32": ("float32", "float32")}


def _run(ttnn, arch, device, shape, precision, schedule, a, b, *, b_first=False):
    gx, gy, bm, bn, bk, stages = shape
    storage, accum = _PRECISIONS[precision]
    options = dict(
        core_n=gx,
        core_m=gy,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        k_stages=stages,
        input_dtype=storage,
        accum_dtype=accum,
        dm_schedule=schedule,
    )
    program = make_b_first_summa(**options) if b_first else make_summa(gemm_accumulation="dst", **options)
    kernel = compile_kernel(program, arch)
    inputs = [to_device(ttnn, x, device) for x in (a, b)]
    # A missing write on either launch must be visible even when the expected
    # value is zero. Keep both allocations live so the second cannot reuse C.
    initial = torch.full((gy * bm, gx * bn), float("nan"), dtype=a.dtype)
    outputs = [to_device(ttnn, initial, device) for _ in range(2)]
    results = []
    for launch, output in enumerate(outputs, 1):
        result = kernel(*inputs, output)
        assert result is output
        actual = from_device(ttnn, output).float()
        assert torch.isfinite(actual).all(), f"DST GEMM launch {launch} left unwritten or non-finite output"
        results.append(actual)
    first, second = results
    check_close(second, first, rtol=0, atol=0)
    return second


@pytest.mark.parametrize("case,precision", [(name, p) for name in _SHAPES for p in _PRECISIONS if name != "8-tiles" or p == "bf16"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
def test_summa_dst(ttnn_module, tt_arch, tt_device, case, precision, schedule):
    gx, gy, bm, bn, bk, stages = _SHAPES[case]
    m, n, k = gy * bm, gx * bn, bk * stages
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    generator = torch.Generator().manual_seed(29)
    a, b = [(torch.rand(shape, generator=generator) - 0.5).to(dtype) for shape in ((m, k), (k, n))]
    y = _run(ttnn_module, tt_arch, tt_device, _SHAPES[case], precision, schedule, a, b)
    ref = a.float() @ b.float()
    pcc = torch.corrcoef(torch.stack((ref.flatten(), y.flatten())).double())[0, 1].item()

    def norms(t):
        return t.reshape(gy, bm, gx, bn).norm(dim=(1, 3))

    relative = norms(y - ref) / norms(ref)
    metrics = dict(
        case=case,
        schedule=schedule,
        precision=precision,
        pcc=pcc,
        relative_l2=relative.tolist(),
        max_abs_error=(y - ref).abs().max().item(),
        repeat_equal=True,
    )
    print("DST_METRICS", json.dumps(metrics), flush=True)
    assert pcc > 0.999 and relative.max() < 0.04, metrics


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
def test_no_intermediate_rounding(ttnn_module, tt_arch, tt_device, precision, schedule):
    # Each stage contributes a single exactly representable product. The left
    # half accumulates small increments, the right half also cancels the base.
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    shape = (2, 2, 32, 32, 32, 16)
    a = torch.zeros(64, 512, dtype=dtype)
    b = torch.zeros(512, 64, dtype=dtype)
    a[:, ::32] = 1
    b[0] = 1024
    b[32:-32:32] = 1
    b[-32, 32:] = -1024
    ref = a.float() @ b.float()
    rounded = torch.zeros_like(ref)
    for k in range(0, 512, 32):
        rounded = (rounded + a[:, k : k + 32].float() @ b[k : k + 32].float()).bfloat16().float()
    y = _run(ttnn_module, tt_arch, tt_device, shape, precision, schedule, a, b)
    expected = ref.to(dtype).float()
    assert torch.all(expected != rounded)
    assert torch.equal(y, expected)
    print("DST_PRECISION", precision, schedule, y[0, ::32].tolist(), "rounded", rounded[0, ::32].tolist())


@pytest.mark.parametrize("operand", ["lhs", "rhs"])
def test_fp32_input_precision(ttnn_module, tt_arch, tt_device, operand):
    # Isolate input precision from the accumulator with a single nonzero
    # product, varying one mantissa bit per column.
    a = torch.eye(32)
    b = torch.ones(32, 32)
    b[:, :23] += 2.0 ** -torch.arange(1, 24, dtype=torch.float32)
    inputs = (b, a) if operand == "lhs" else (a, b)
    y = _run(ttnn_module, tt_arch, tt_device, (1, 1, 32, 32, 32, 1), "fp32", "endpoint", *inputs)
    print("DST_MANTISSA", operand, (y[0, :23] - 1).tolist())
    torch.testing.assert_close(y, b, atol=2**-9, rtol=0)


@pytest.mark.parametrize("shape", [(1, 1, 32, 64, 32, 2), (2, 2, 32, 32, 32, 2), (3, 2, 32, 64, 32, 2)])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_dst_b_first_matmul(ttnn_module, tt_arch, tt_device, shape, schedule, precision):
    gx, gy, bm, bn, bk, stages = shape
    m, n, k = gy * bm, gx * bn, bk * stages
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    generator = torch.Generator().manual_seed(47)
    a, b = [(torch.rand(size, generator=generator) - 0.5).to(dtype) for size in ((m, k), (k, n))]
    expected = a.float() @ b.float()
    actual = _run(ttnn_module, tt_arch, tt_device, shape, precision, schedule, a, b, b_first=True)
    assert (actual - expected).norm() < 0.04 * expected.norm()
    if m == n == k:
        swapped = b.float() @ a.float()
        assert (expected - swapped).norm() > expected.norm()
        assert (actual - swapped).norm() > expected.norm()
