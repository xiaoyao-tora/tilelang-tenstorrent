"""Check the data dependency on the previous shared GEMM output."""

import importlib.util

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.hardware.kernels import make_shared_gemm
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase4_compute import gemm_program


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("initial", ["clear", "fill", "external"])
def test_shared_gemm_accumulation(arch, initial):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    load_bindings()
    from ttl.passmanager import PassManager

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    func = make_shared_gemm() if initial == "external" else gemm_program(clear=initial == "clear", output_dtype="bfloat16")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": func}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        assert artifact.operation.verify()
        compute = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
        ops = list(compute.body.blocks[0].operations)
        (matmul,) = [op for op in ops if op.operation.name == "ttl.matmul"]
        adds = [op for op in ops if op.operation.name == "ttl.add"]
        store = next(op for op in ops[ops.index(matmul) + 1 :] if op.operation.name == "ttl.store")
        if initial == "clear":
            assert not adds
            assert store.operands[0] == matmul.result
        else:
            (add,) = adds
            old, product = add.operands
            assert product == matmul.result
            assert store.operands[0] == add.result
            assert old.owner.name == "ttl.attach_cb"
            assert old not in matmul.operands
            # A filled C reuses its CB. An external C is read from a separate input CB.
            old_cb = old.owner.operands[1]
            out_cb = store.operands[1].owner.operands[0]
            assert (old_cb == out_cb) == (initial == "fill")

        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        assert artifact.operation.verify()

        if initial == "external":
            # TT-Lang folds the add into the matmul by preloading its destination.
            compute = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
            ops = list(compute.body.blocks[0].operations)
            (mm,) = [op for op in ops if op.operation.name == "ttkernel.matmul_block"]
            (preload,) = [op for op in ops[: ops.index(mm)] if op.operation.name == "ttkernel.copy_tile"]
            assert preload.operands[0] not in mm.operands[:2]
            assert preload.operands[2] == mm.operands[4]
