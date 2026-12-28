"""A stored BF16 value must stay live through its last consumer."""

from pathlib import Path
import re

import numpy as np
import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.numeric import compile_numeric
from testing.python.tenstorrent._support.reference import interpret_values
from tilelang.tenstorrent import language as T

BF = "bfloat16"


@T.prim_func
def product_chain(A: T.Tensor((32, 32), BF), B: T.Tensor((32, 64), BF), C: T.Tensor((64, 32), BF), D: T.Tensor((32, 32), BF)):
    with T.Kernel(1, 1, threads=1):
        a = T.alloc_shared((32, 32), BF)
        b = T.alloc_shared((32, 64), BF)
        c = T.alloc_shared((64, 32), BF)
        f = T.alloc_fragment((32, 64), BF)
        row = T.alloc_fragment((32, 1), BF)
        saved = T.alloc_shared((32, 64), BF)
        out = T.alloc_fragment((32, 32), BF)
        T.copy(A, a)
        T.copy(B, b)
        T.copy(C, c)
        T.gemm(a, b, f, clear_accum=True)
        T.reduce_max(f, row, dim=1, clear=True)
        for i, j in T.Tiles(f):
            f[i, j] = T.exp2(f[i, j] - row[i, 0])
        T.copy(f, saved)
        T.reduce_sum(f, row, dim=1, clear=True)
        T.gemm(saved, c, out, clear_accum=True)
        for i, j in T.Tiles(out):
            out[i, j] = out[i, j] / row[i, 0]
        T.copy(out, D)


def copied_fragment(change):
    @T.prim_func
    def main(A: T.Tensor((32, 64), BF), B: T.Tensor((32, 32), BF)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), BF)
            f = T.alloc_fragment((32, 64), BF)
            row = T.alloc_fragment((32, 1), BF)
            saved = T.alloc_shared((32, 64), "float32" if change == "cast" else BF)
            out = T.alloc_fragment((32, 32), BF)
            T.copy(A, a)
            for i, j in T.Tiles(f):
                f[i, j] = a[i, j] + a[i, j]
            T.copy(f, saved)
            if change == "overwrite":
                T.fill(saved, 0)
            if change == "new_value":
                T.fill(f, 1)
            T.reduce_sum(f, row, dim=1, clear=True)
            for i, j in T.Tiles(out):
                out[i, j] = row[i, 0]
            T.copy(out, B)

    return main


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_stored_product_and_copy_have_one_producer(arch):
    module, adapter = compile_numeric(product_chain, arch)
    with module.context:
        compute = next(f for f in module.body.operations if f.sym_name.value == "main_trisc")
        ops = list(compute.body.blocks[0].operations)
        maximum, total = [op for op in ops if op.operation.name == "ttl.reduce"]
        (sub,) = [op for op in ops if op.operation.name == "ttl.sub"]
        _, product = [op for op in ops if op.operation.name == "ttl.matmul"]
        # Check both uses of each snapshot, including the original in-place update.
        assert maximum.operands[0] == sub.operands[0]
        assert total.operands[0] == product.operands[0]
        assert sum(op.operation.name == "ttl.store" for op in ops) == 5

    (cpp,) = [Path(p).read_text() for p, kind in adapter.compiled_kernel.kernel_paths if kind == "compute"]
    # Neither product needs splitting at this size. The former double store
    # could move the wait on the second product's input ahead of its push.
    _, second = re.findall(r"matmul_block\(get_compile_time_arg_val\((\d+)\)", cpp)
    assert re.findall(rf"cb_ctarg_{second}\.(\w+)\(", cpp) == ["reserve_back", "push_back", "wait_front", "pop_front"]
    assert cpp.index(f"cb_ctarg_{second}.wait_front") < cpp.index("reduce_tile<PoolType::SUM") < cpp.rindex("matmul_block(")
    assert cpp.rindex("matmul_block(") < cpp.index(f"cb_ctarg_{second}.pop_front")


@pytest.mark.parametrize("change", ["none", "cast", "new_value", "overwrite"])
def test_only_exact_live_copy_can_feed_reduction(change):
    result = lower_and_roundtrip(copied_fragment(change), symbol="main", arch="wormhole_b0")
    assert result.tirx_source.count("T.tt.compute_value_store(") == int(change != "none")
    inputs = [np.ones((32, 64), dtype="float32"), np.full((32, 32), np.nan, dtype="float32")]
    outputs = interpret_values(result.restored_tirx, inputs)[0]
    np.testing.assert_array_equal(outputs[1], 64 if change == "new_value" else 128)
