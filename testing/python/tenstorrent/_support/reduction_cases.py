"""Deterministic inputs and whole-tensor PyTorch references shared by CPU and hardware tests."""

import pytest
import torch

from testing.python.tenstorrent.workloads import get_workload


REDUCTION_CASES = [
    pytest.param("elementwise_broadcast_reduce.default", {}, id="broadcast"),
    pytest.param("elementwise_broadcast_reduce.default", {"rows": 32, "cols": 32}, id="broadcast-within-tile"),
    pytest.param("layer_norm.multicore", {}, id="layer-norm-bf16"),
    pytest.param("layer_norm.multicore", {"input_dtype": "float32"}, id="layer-norm-fp32"),
    pytest.param("rms_norm.default", {}, id="rms-norm"),
    pytest.param("softmax.default", {}, id="softmax"),
]


def reduction_case(case_id, overrides):
    case = get_workload(case_id)
    program = case.factory(**overrides) if overrides else case.build()
    if case_id == "elementwise_broadcast_reduce.default":
        n = overrides.get("rows", 64)
        index = torch.arange(n)
        a = 4.0 + (index[:, None] + 3 * index[None, :]) % 5 / 8
        b, c, d = torch.zeros(n, 32), torch.zeros(32, n), torch.zeros(32, 32)
        # Unused lanes must differ from lane zero, including on a single tile.
        b[:, 0], c[0, :], d[0, 0] = 0.25 + index % 9 / 4, 0.25 + index % 7 / 4, 1.5
        offset = b[:, :1].square() + c[:1, :].square() + d[0, 0].square()
        assert torch.all(a.square() > offset)
        y = torch.sqrt(a.square() + offset).sum(1, keepdim=True).expand(n, 32)
        z = torch.sqrt(a.square() - offset).sum(0, keepdim=True).expand(32, n)
        return program, tuple(t.bfloat16() for t in (a, b, c, d)), (y.bfloat16(), z.bfloat16())

    generator = torch.Generator().manual_seed(23)
    dtype = torch.float32 if overrides.get("input_dtype") == "float32" else torch.bfloat16
    x = torch.randn(64, 64, generator=generator).to(dtype)
    if case_id == "layer_norm.multicore":
        # Exact row sum 64.25 rounds to 64 in BF16, changing both mean and variance.
        x[0, :32], x[0, 32:] = 1.0, 1.0 + 1 / 128
        weight = torch.rand(32, 64, generator=generator).to(dtype) + 0.5
        bias = torch.randn(32, 64, generator=generator).to(dtype)
        variance, mean = torch.var_mean(x.float(), dim=1, keepdim=True, correction=0)
        normalized = (x.float() - mean) * torch.rsqrt(variance + 1e-5)
        y = normalized * weight.float().repeat(2, 1) + bias.float().repeat(2, 1)
        return program, (x, weight, bias), (y.to(dtype),)
    if case_id == "rms_norm.default":
        x[0].zero_()
        x[1] *= 1e-4
        x[2] *= 1e3
        weight = torch.rand(64, 64, generator=generator).bfloat16()
        y = x.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-5) * weight.float()
        return program, (x, weight), (y.bfloat16(),)
    if case_id == "softmax.default":
        x[0] = 1000
        x[1, ::2], x[1, 1::2] = 1000, -1000
        x[2] = -1000
        x[2, 0] = -996
        return program, (x,), (torch.softmax(x.float(), dim=1).bfloat16(),)
    raise AssertionError(case_id)
