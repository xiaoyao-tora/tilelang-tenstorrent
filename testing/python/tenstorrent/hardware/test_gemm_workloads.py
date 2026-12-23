"""Check full-K FP32 accumulation, fused epilogues and every tensor-parallel replica."""

import pytest
import torch
from torch.nn import functional as F

from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device
from testing.python.tenstorrent.workloads import get_workload


def _epilogue(case_id):
    # A large product in the first K tile cancels the bias. The entire
    # second tile contribution would disappear in a BF16 GEMM result.
    index = torch.arange(64)
    a = torch.zeros(64, 64, dtype=torch.bfloat16)
    b = torch.zeros_like(a)
    a[:, 0], b[0] = 512 * (1 - 2 * (index % 2)), 1 - 2 * (index % 3 == 0)
    a[:, 32], b[32] = (index % 7 - 3) / 8, index % 5 - 2
    bias = -(a[:, :1].float() @ b[:1].float()).bfloat16()
    product = a.float() @ b.float()
    assert torch.equal(product.bfloat16(), -bias)
    shifted = product + bias.float()
    assert shifted.min() < 0 < shifted.max()
    result = F.silu(shifted) if case_id == "silu_linear.default" else shifted
    return (a, b, bias), (result.bfloat16(),)


def _normalized(case_id, seed):
    generator = torch.Generator().manual_seed(seed)

    def sample(scale):
        return (torch.randn(64, 64, generator=generator, dtype=torch.float32) * scale).bfloat16()

    x = sample(1)
    x[0].zero_()
    x[1] *= 1e-3
    x[2] *= 32
    # Match the explicit BF16 shared buffers between the FP32 stages.
    normalized = F.rms_norm(x.float(), (64,), eps=1e-5).bfloat16().float()
    if case_id == "norm_qkv_projection.default":
        weights = tuple(sample(1 / 8) for _ in range(3))
        return (x, *weights), tuple((normalized @ w.float()).bfloat16() for w in weights)

    residual, fc, proj = sample(1), sample(1 / 8), sample(1 / 8)
    activation = F.relu(normalized @ fc.float()).square().bfloat16()
    output = activation.float() @ proj.float() + residual.float()
    return (x, residual, fc, proj), (output.bfloat16(),)


def _pipelined():
    # Same cancellation witness as the CPU accumulator semantics test.
    # Packing 513 to BF16 after the second update would lose one full unit.
    a = torch.zeros(32, 128, dtype=torch.bfloat16)
    b = torch.zeros(128, 32, dtype=torch.bfloat16)
    a[:, ::32] = torch.tensor([512, 1, -512, 3 / 512])
    b[::32] = 1
    expected = (a.float() @ b.float()).bfloat16()
    rounded = torch.zeros_like(expected)
    for lhs, rhs in zip(a.split(32, dim=1), b.split(32), strict=True):
        rounded = (rounded.float() + lhs.float() @ rhs.float()).bfloat16()
    assert torch.all(expected == 1 + 1 / 128) and torch.all(rounded == 3 / 512)
    return (a, b), (expected,)


def _parallel(case_id):
    # Non-identical rank shards with exactly representable FP32 products.
    # A BF16 partial loses the low bits before reduction or concatenation.
    index = torch.arange(32)
    a = torch.zeros(2, 32, 32, dtype=torch.float32)
    b = torch.zeros_like(a)
    a[:, :, 0] = 1
    b[0, 0], b[1, 0] = 512, -512
    a[0, :, 1], a[1, :, 1] = index % 5 - 2, index % 7 - 3
    b[0, 1], b[1, 1] = (index % 7 - 3) / 8, (index % 5 - 2) / 8
    partials = torch.bmm(a, b)
    output = partials.sum(0) if case_id == "tensor_parallel_linear.all_reduce" else torch.cat(partials.unbind(), dim=1)
    return (a, b), (output.repeat(2, 1, 1),)


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "case_id,rtol,atol",
    [
        ("matmul_bias.default", 0, 0),
        ("projection_residual.default", 0, 0),
        ("silu_linear.default", 0.02, 0.002),
        ("norm_qkv_projection.default", 0.02, 0.02),
        ("norm_mlp_residual.default", 0.03, 0.05),
        ("matmul_k_accumulation.default", 0, 0),
        ("tensor_parallel_linear.all_gather", 0, 0),
        ("tensor_parallel_linear.all_reduce", 0, 0),
    ],
)
def test_gemm_workload(ttnn_module, tt_device, tt_arch, case_id, rtol, atol):
    seed = None
    if case_id.startswith("norm_"):
        seed = 23
        inputs, expected = _normalized(case_id, seed)
    elif case_id.startswith("tensor_parallel_linear."):
        inputs, expected = _parallel(case_id)
    elif case_id == "matmul_k_accumulation.default":
        inputs, expected = _pipelined()
    else:
        inputs, expected = _epilogue(case_id)

    kernel = compile_kernel(get_workload(case_id).build(), tt_arch)
    sources = [to_device(ttnn_module, value, tt_device) for value in inputs]
    outputs = [to_device(ttnn_module, torch.full_like(ref, float("nan")), tt_device) for ref in expected]
    result = kernel(*sources, *outputs)
    ttnn_module.synchronize_device(tt_device)
    results = (result,) if len(expected) == 1 else result
    for output, returned, ref in zip(outputs, results, expected, strict=True):
        assert returned is output
        check_close(from_device(ttnn_module, output), ref, seed=seed, rtol=rtol, atol=atol)
