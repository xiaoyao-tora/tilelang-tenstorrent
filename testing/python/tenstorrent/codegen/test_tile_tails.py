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
from testing.python.tenstorrent._support.repack import masked_transfer, replay_repack
from testing.python.tenstorrent._support.tile_tails import tail_add, tail_gemm, tail_reduce, tail_softmax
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


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("kind,axis", [("max", 1), ("sum", 0), ("max", 0), ("sum", 1)])
def test_computed_reduction_tail(arch, dtype, kind, axis, tmp_path):
    shape = (33, 45)
    program = tail_reduce(shape, dtype, kind, axis, kind == "max", computed=True)
    artifact, adapter = compile_numeric(program, arch)
    assert str(artifact).count("ttl.raw_element_read") == 1
    assert "tt_l1_ptr" not in _reader(adapter)
    fill = (0xFF80 if dtype == "bfloat16" else 0xFF800000) if kind == "max" else 0
    replay_repack(adapter, tmp_path, [masked_transfer(shape, axis, dtype, fill)])
    x = -(1 + np.arange(np.prod(shape), dtype="float32").reshape(shape) % 5) if kind == "max" else np.zeros(shape, dtype="float32")
    expected = getattr(np, kind)(x + x if kind == "max" else np.exp(x), axis=axis, keepdims=kind == "max")
    np.testing.assert_array_equal(_interpret(program, arch, [x], expected.shape), expected)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("transpose", [True, False])
def test_computed_gemm_tail(arch, transpose, tmp_path):
    x = np.arange(33 * 37, dtype="float32").reshape(33, 37) % 3 - 1
    y = np.arange(37 * 45, dtype="float32").reshape(37, 45) % 5 - 2
    rhs = y.T if transpose else y
    program = tail_gemm(33, 45, 37, "bfloat16", transpose, computed=True)
    artifact, adapter = compile_numeric(program, arch)
    assert str(artifact).count("ttl.raw_element_read") == 2
    replay_repack(
        adapter, tmp_path, [masked_transfer(x.shape, 1, "bfloat16", 0), masked_transfer(rhs.shape, int(transpose), "bfloat16", 0)]
    )
    np.testing.assert_array_equal(_interpret(program, arch, [x, rhs], (33, 45)), (x + x) @ (y + y))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_shared_softmax_tail(arch, tmp_path):
    shape = (33, 45)
    program = tail_softmax(shape)
    artifact, adapter = compile_numeric(program, arch)
    assert "ttl.exp" in str(artifact)
    _replay_padding(adapter, tmp_path, "float32", [(shape, 1, 0xFF800000)])
    replay_repack(adapter, tmp_path, [masked_transfer(shape, 1, "float32", 0)])
    x = np.arange(33 * 45, dtype="float32").reshape(shape) % 7 - 9
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    np.testing.assert_allclose(_interpret(program, arch, [x], shape), exp / exp.sum(axis=1, keepdims=True), rtol=1e-6)


def test_reject_partial_store_in_tensor_interior():
    @T.prim_func
    def main(A: T.Tensor((33, 32), "float32"), C: T.Tensor((64, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((33, 32), "float32")
            T.copy(A, a)
            T.copy(a, C[:33, :])

    with pytest.raises(NotImplementedError, match="tile-aligned.*Tensor boundary"):
        lower_and_roundtrip(main, arch="wormhole_b0", symbol="main")


def test_use_specific_padding(tmp_path):
    shape = (33, 45)
    output = (33, 1)

    @T.prim_func
    def main(A: T.Tensor(shape, "float32"), B: T.Tensor(output, "float32"), C: T.Tensor(output, "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, "float32")
            b = T.alloc_shared(output, "float32")
            c = T.alloc_shared(output, "float32")
            T.copy(A, a)
            T.reduce_sum(a, b, dim=1, clear=True)
            T.reduce_max(a, c, dim=1, clear=True)
            T.copy(b, B)
            T.copy(c, C)

    artifact, adapter = compile_numeric(main, "wormhole_b0")
    # The first consumer uses the reader's zero padding. Only the max
    # needs an independent copy with a different neutral value.
    assert str(artifact).count("ttl.raw_element_read") == 1
    _replay_padding(adapter, tmp_path, "float32", [(shape, 1, 0)])
    replay_repack(adapter, tmp_path, [masked_transfer(shape, 1, "float32", 0xFF800000)])


@pytest.mark.parametrize("width", [44, 64, None])
def test_reject_inconsistent_intermediate_extent(width):
    from tvm import tirx
    from tilelang.tenstorrent import transform

    mod = lower_and_roundtrip(tail_reduce((33, 45), "float32", computed=True), arch="wormhole_b0", symbol="main").restored_tirx

    def change_extent(call):
        if call.op.name == "tl.tt.dfb_compute" and call.annotations["tt.compute_kind"].value == "reduce":
            attrs = dict(call.annotations)
            # 44, 45 and 64 all cover two pages. Only 45 matches the producer.
            attrs["tt.input_shapes"] = [[tirx.IntImm("int32", 33), tirx.IntImm("int32", width)]] if width else [[33, 44]]
            return tirx.Call(call.dtype, call.op, call.args, attrs, call.span)

    for name, func in list(mod.functions.items()):
        if func.attrs["tt.kernel_slot"] == "trisc":
            mod.update_func(name, func.with_body(tirx.stmt_functor.ir_transform(func.body, None, change_extent, ["tirx.Call"])))
    message = "contracted input shape disagrees" if width else "shape entries must be PrimExpr"
    with pytest.raises(ValueError, match=message):
        transform.VerifyTenstorrentDeviceIR()(mod)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_repack_inside_loop(arch, tmp_path):
    @T.prim_func
    def main(A: T.Tensor((64, 45), "float32"), C: T.Tensor((64, 1), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 45), "float32")
            b = T.alloc_shared((32, 45), "float32")
            c = T.alloc_shared((32, 1), "float32")
            for k in T.serial(2):
                T.copy(A[k * 32 : k * 32 + 32, :], a)
                for i, j in T.Tiles(b):
                    b[i, j] = T.exp(a[i, j])
                T.reduce_sum(b, c, dim=1, clear=True)
                T.copy(c, C[k * 32 : k * 32 + 32, :])

    _, adapter = compile_numeric(main, arch)
    replay_repack(adapter, tmp_path, [masked_transfer((32, 45), 1, "float32", 0) for _ in range(2)])
