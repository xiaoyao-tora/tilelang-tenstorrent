"""Regression tests for Device TIR to initial TTL lowering."""

import importlib.util

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase4_compute import gemm_program


TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


@pytest.fixture(autouse=True)
def _bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


@pytest.mark.parametrize("clear", [True, False])
def test_shared_gemm_preserves_existing_accumulator(clear):
    device = lower_tenstorrent_ir(
        tvm.IRModule({"main": gemm_program(output_dtype="bfloat16", clear=clear)}),
        TARGET,
    )
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        trisc = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
        ops = list(trisc.body.blocks[0].operations)
        (product,) = [op.result for op in ops if op.operation.name == "ttl.matmul"]
        stores = [op for op in ops if op.operation.name == "ttl.store"]
        if clear:
            assert any(store.operands[0] == product for store in stores)
            assert all(op.operation.name != "ttl.add" for op in ops)
        else:
            (add,) = [op for op in ops if op.operation.name == "ttl.add"]
            update = next(store for store in stores if store.operands[0] == add.result)
            assert add.operands[1] == product
            old_c = add.operands[0].owner
            assert old_c.name == "ttl.attach_cb"
            assert old_c.operands[1] == update.operands[1].owner.operands[0]
