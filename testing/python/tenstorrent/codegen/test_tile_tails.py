"""Boundary pages use TTNN padding without changing the public logical shape."""

import os
from pathlib import Path
import re
import shlex
import subprocess

import numpy as np
import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.numeric import compile_numeric
from testing.python.tenstorrent._support.reference import interpret
from testing.python.tenstorrent._support.tile_tails import tail_add, tail_gemm, tail_reduce
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent.capabilities import lower_capability


def _interpret(program, arch, inputs, shape):
    mod = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    tensors, _ = interpret(mod, [*inputs, np.full(shape, np.nan, "float32")])
    return tensors[-1]


def _reader(adapter):
    return next(text for path, _ in adapter.compiled_kernel.kernel_paths if ".async_read_barrier()" in (text := Path(path).read_text()))


def _replay_padding(adapter, tmp_path, dtype, masks):
    """Execute the generated L1 stores and check every physical tile and face."""
    cpp = _reader(adapter)
    constants = re.findall(r"^  (?:size_t|u?int\d+_t) v\d+ = -?\d+;", cpp, re.M)
    strips = re.findall(r"\.async_read_barrier\(\);(.*?)cb_ctarg_\d+\.push_back", cpp, re.S)
    assert len(strips) == len(masks)
    bits = 16 if dtype == "bfloat16" else 32
    source = ["#include <cstdint>", "#include <cstddef>", "#include <cstdio>", "#define tt_l1_ptr", "int main() {", *constants]
    expected = []
    for strip, (shape, axis, fill) in zip(strips, masks, strict=True):
        rows, cols = ((d + 31) // 32 * 32 for d in shape)
        size = rows * cols
        strip = re.sub(r"cb_ctarg_\d+\.get_write_ptr\(\)", "data", strip)
        source += ["{", f"uint{bits}_t data[{size}];", "for (auto &x : data) x = 7;", strip, "fwrite(data, 1, sizeof(data), stdout);", "}"]
        values = np.full((rows, cols), 7, dtype=f"uint{bits}")
        values.swapaxes(0, axis)[shape[axis] :] = fill
        # Tile row, tile column, face row, face column, row, column.
        expected.append(values.reshape(rows // 32, 2, 16, cols // 32, 2, 16).transpose(0, 3, 1, 4, 2, 5).ravel())
    binary = tmp_path / "mask"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [*compiler, "-std=c++17", "-x", "c++", "-", "-o", binary], input="\n".join([*source, "}"]), text=True, check=True, timeout=60
    )
    actual = subprocess.check_output([binary], timeout=10)
    np.testing.assert_array_equal(np.frombuffer(actual, dtype=f"uint{bits}"), np.concatenate(expected))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("shape", [(33, 64), (64, 7), (33, 45), (31, 31)])
def test_elementwise_tail(arch, shape):
    assert lower_capability("elementwise", arch=arch, shape_class="static_tail").device_lower
    program = tail_add(shape, "float32")
    artifact, adapter = compile_numeric(program, arch)
    assert all(arg.shape == shape for arg in adapter.tensor_abi)
    assert "ttl.raw_element_write" not in str(artifact)
    x = np.arange(np.prod(shape), dtype="float32").reshape(shape)
    np.testing.assert_array_equal(_interpret(program, arch, [x, x], shape), x + x)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind,axis", [("max", 1), ("sum", 0), ("max", 0), ("sum", 1)])
def test_reduction_tail(arch, dtype, kind, axis, tmp_path):
    shape = (33, 45)
    keepdims = kind == "max"
    assert lower_capability(
        "reduce", arch=arch, input_dtype=dtype, shape_class="static_tail", reduction_kind=kind, reduction_axis=axis, keepdims=keepdims
    ).device_lower
    program = tail_reduce(shape, dtype, kind, axis, keepdims)
    artifact, adapter = compile_numeric(program, arch)
    assert str(artifact).count("ttl.raw_element_write") == 1
    fill = (0xFF80 if dtype == "bfloat16" else 0xFF800000) if kind == "max" else 0
    _replay_padding(adapter, tmp_path, dtype, [(shape, axis, fill)])
    x = -(1 + np.arange(np.prod(shape), dtype="float32").reshape(shape) % 5)
    expected = getattr(np, kind)(x, axis=axis, keepdims=keepdims)
    np.testing.assert_array_equal(_interpret(program, arch, [x], expected.shape), expected)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("m,n,k,transpose", [(33, 32, 32, False), (32, 45, 32, False), (32, 32, 37, False), (33, 45, 37, True)])
def test_gemm_tail(arch, m, n, k, transpose, tmp_path):
    assert lower_capability("gemm", arch=arch, input_dtype="bfloat16", shape_class="static_tail", transpose_b=transpose).device_lower
    program = tail_gemm(m, n, k, "bfloat16", transpose)
    artifact, adapter = compile_numeric(program, arch)
    assert str(artifact).count("ttl.raw_element_write") == (2 if k % 32 else 0)
    x = np.arange(m * k, dtype="float32").reshape(m, k) % 3 - 1
    y = np.arange(k * n, dtype="float32").reshape(k, n) % 5 - 2
    rhs = y.T if transpose else y
    if k % 32:
        _replay_padding(adapter, tmp_path, "bfloat16", [(x.shape, 1, 0), (rhs.shape, int(transpose), 0)])
    np.testing.assert_array_equal(_interpret(program, arch, [x, rhs], (m, n)), x @ y)


def test_reject_computed_reduction_tail():
    with pytest.raises(NotImplementedError, match="direct Tensor load"):
        lower_and_roundtrip(tail_reduce((33, 45), "float32", computed=True), arch="wormhole_b0", symbol="main")


def test_reject_partial_store_in_tensor_interior():
    @T.prim_func
    def main(A: T.Tensor((33, 32), "float32"), C: T.Tensor((64, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((33, 32), "float32")
            T.copy(A, a)
            T.copy(a, C[:33, :])

    with pytest.raises(ValueError, match="Tensor boundary"):
        lower_and_roundtrip(main, arch="wormhole_b0", symbol="main")
