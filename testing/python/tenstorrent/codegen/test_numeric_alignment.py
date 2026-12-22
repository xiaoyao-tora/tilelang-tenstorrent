"""Compile each newly exposed primitive through the pinned backend."""

import numpy as np
import pytest
import torch

from tilelang.tenstorrent.ttl_codegen.module import emit_ttl

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.reference import interpret_values
from testing.python.tenstorrent._support.numeric import compare_program, unary_program
from testing.python.tenstorrent.hardware.utils import compile_kernel

UNARY = [
    "neg",
    "relu",
    "sigmoid",
    "recip",
    "tan",
    "asin",
    "acos",
    "atan",
    "sign",
    "gelu",
    "silu",
    "hardsigmoid",
    "expm1",
    "square",
    "softsign",
    "signbit",
    "frac",
    "trunc",
]
COMPARE = ["gt", "lt", "eq", "ne"]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("operation", COMPARE + UNARY)
def test_float_primitive(arch, dtype, operation):
    program = (compare_program if operation in COMPARE else unary_program)(dtype, operation)
    result = lower_and_roundtrip(program, symbol="main", arch=arch)
    # Compare the structured program with an independent CPU calculation.
    x = ((np.arange(1024, dtype="float32") % 16 - 7.5) / 8).reshape(32, 32)
    inputs = [x, x.T] if operation in COMPARE else [x]
    fn = (
        getattr(torch.nn.functional, operation, None)
        if operation in ("relu", "silu", "gelu", "softsign", "hardsigmoid")
        else getattr(torch, "reciprocal" if operation == "recip" else operation)
    )
    expected = fn(*map(torch.from_numpy, inputs)).to(getattr(torch, dtype)).float().numpy()
    actual, _ = interpret_values(result.device, [*inputs, np.zeros_like(x)])
    np.testing.assert_allclose(actual[-1], expected, atol=1e-6)
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    adapter = compile_kernel(program, arch).adapter
    assert adapter.compiled_kernel.kernel_paths
    assert f"ttl.{operation} " in str(emit_ttl(result.restored_tirx))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint16"])
@pytest.mark.parametrize("op", ["add", "sub", "mul", "broadcast", "copy"])
def test_integer_package(arch, dtype, op):
    pytest.importorskip("ttl")
    ttnn = pytest.importorskip("ttnn")
    from testing.python.tenstorrent.dtype.test_tilelang_tenstorrent_integer_support import (
        binary_program,
        broadcast_program,
        storage_program,
    )

    if op == "broadcast":
        program = broadcast_program(dtype)
    elif op == "copy":
        program = storage_program(dtype)
    else:
        program = binary_program(dtype, op)
    adapter = compile_kernel(program, arch).adapter
    assert all(adapter._dtype(abi.dtype, abi.storage_format) == getattr(ttnn, dtype) for abi in adapter.tensor_abi)


def test_nonmask_select_and_integer_comparison_are_rejected():
    from tilelang.tenstorrent import language as T
    from tilelang.tenstorrent.ttl_codegen.expression import check_expression
    from tvm import tirx

    lhs = tirx.Var("lhs", "float32")
    rhs = tirx.Var("rhs", "float32")
    with pytest.raises(NotImplementedError, match="1/0 Select"):
        check_expression(tirx.Select(lhs > rhs, lhs, rhs))
    with pytest.raises(TypeError, match="matching"):
        T.gt(lhs, tirx.Var("i", "int32"))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("operation", ["eq", "ne", "sub"])
def test_repeated_float_operand(arch, dtype, operation):
    import operator

    from tilelang.tenstorrent import language as T

    op = operator.sub if operation == "sub" else getattr(T, operation)

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), C: T.Tensor((32, 32), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), dtype)
            c = T.alloc_shared((32, 32), dtype)
            T.copy(A, a)
            for i, j in T.Tiles(c):
                c[i, j] = op(a[i, j], a[i, j])
            T.copy(c, C)

    result = lower_and_roundtrip(main, symbol="main", arch=arch)
    # A constant result would be wrong for a NaN input.
    x = np.ones((32, 32), dtype="float32")
    x[0, 0] = np.nan
    actual, _ = interpret_values(result.device, [x, np.zeros_like(x)])
    expected = getattr(torch, operation)(torch.from_numpy(x), torch.from_numpy(x)).float().numpy()
    np.testing.assert_array_equal(actual[-1], expected)
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    assert f"ttl.{operation} " in str(emit_ttl(result.restored_tirx))
    assert compile_kernel(main, arch).adapter.compiled_kernel.kernel_paths
