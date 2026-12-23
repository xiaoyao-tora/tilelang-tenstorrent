"""Regression tests for Device TIR to initial TTL lowering."""

import importlib.util
from types import SimpleNamespace

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from tilelang.tenstorrent.ttl_codegen.function import TTLFunctionEmitter
from tilelang.tenstorrent.ttl_codegen.resources import ResourceResolutionError
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase4_compute import gemm_program


TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


@pytest.fixture
def _bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


@pytest.mark.parametrize("clear", [True, False])
def test_shared_gemm_preserves_existing_accumulator(_bindings, clear):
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


def test_singleton_local_copy_materializes_before_source_release(_bindings):
    @T.prim_func
    def singleton(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            source = T.alloc_shared((32, 32), "float32")
            destination = T.alloc_shared((32, 32), "float32")
            T.copy(A, source)
            T.comm.all_reduce(
                src=source,
                dst=destination,
                group=T.comm.CoreRange((0, 0), (1, 1)),
                op="sum",
            )
            T.copy(destination, C)

    device = lower_tenstorrent_ir(tvm.IRModule({"main": singleton}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    trisc = source.split("func.func @main_trisc()", 1)[1].split("func.func", 1)[0]
    assert "ttl.compiler_allocated" not in trisc
    assert trisc.index("ttl.store") < trisc.index("ttl.cb_push") < trisc.index("ttl.cb_pop")
    _lower_to_ttkernel(artifact.context, artifact.operation)


def _lower_to_ttkernel(context, operation):
    from ttl.passmanager import PassManager

    with context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=context)
        manager.enable_verifier(True)
        manager.run(operation)
        operation.verify()


def test_multicore_reduction_preserves_local_input_before_release(_bindings):
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import all_reduce

    device = lower_tenstorrent_ir(tvm.IRModule({"main": all_reduce}), TARGET)
    # The data-movement kernel still requires dynamic DFB selection. Verify
    # the TRISC independently, including the root's private contribution.
    ir = _bindings.ir
    with ir.Context() as context, ir.Location.unknown(context):
        _bindings.ttl.ensure_dialects_registered(context)
        module = ir.Module.create()
        grid = device.attrs["tt.launch_grid"]
        module.operation.attributes["ttl.launch_grid"] = ir.ArrayAttr.get(
            [ir.IntegerAttr.get(ir.IntegerType.get_signless(64, context), int(dim)) for dim in (grid.x, grid.y)], context
        )
        module.operation.attributes["ttl.target_arch"] = _bindings.ttcore.ir.ArchAttr.get(context, int(_bindings.ttcore.Arch.WormholeB0))
        with ir.InsertionPoint(module.body):
            trisc = TTLFunctionEmitter(_bindings, context, device).emit(device["main_trisc"])
        module.operation.verify()
        branch = next(op for op in trisc.body.blocks[0].operations if op.operation.name == "scf.if")
        root = list(branch.regions[0].blocks[0].operations)
        stores = [op for op in root if op.operation.name == "ttl.store"]
        pops = [op for op in root if op.operation.name == "ttl.cb_pop"]
        pushes = [op for op in root if op.operation.name == "ttl.cb_push"]
        (add,) = [op for op in root if op.operation.name == "ttl.add"]
        scratch = pushes[0].operands[0]
        assert "ttl.compiler_allocated" in scratch.owner.attributes
        assert stores[0].operands[1].owner.operands[0] == scratch
        assert root.index(stores[0]) < root.index(pops[0]) < root.index(add)
        assert add.operands[0].owner.operands[1] == scratch
        assert stores[1].operands[0] == add.result
        assert root.index(add) < root.index(pushes[1]) < root.index(pops[2])
        assert pops[2].operands[0] == scratch
        _lower_to_ttkernel(context, module.operation)


@pytest.mark.parametrize("missing", [0, 1])
def test_collective_reports_an_unavailable_operand(missing):
    emitter = SimpleNamespace(dfb_id=int, assembled={}, values={1 - missing: object()})
    with pytest.raises(ResourceResolutionError, match=f"no active value for DFB stream {missing}"):
        TTLFunctionEmitter.emit_collective_reduce(emitter, SimpleNamespace(args=[0, 1, 0, "sum"]))


@pytest.mark.parametrize("fragment", [False, True])
@pytest.mark.parametrize("propagate", [False, True])
def test_nan_propagation_is_not_silently_discarded(_bindings, fragment, propagate):
    @T.prim_func
    def main(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "float32")
            output = T.alloc_shared((32, 32), "float32")
            T.copy(A, a)
            if fragment:
                value = T.alloc_fragment((32, 32), "float32")
                reduced = T.alloc_fragment((32, 1), "float32")
                T.copy(a, value)
                T.reduce_max(value, reduced, dim=1, nan_propagate=propagate)
            else:
                reduced = T.alloc_shared((32, 1), "float32")
                T.reduce_max(a, reduced, dim=1, nan_propagate=propagate)
            for i, j in T.Tiles(output):
                output[i, j] = reduced[i, 0]
            T.copy(output, C)

    device = lower_tenstorrent_ir(tvm.IRModule({"main": main}), TARGET)
    if propagate:
        with pytest.raises(NotImplementedError, match="nan_propagate=true"):
            codegen.build_ttl_without_compile(device, TARGET)
    else:
        artifact = codegen.build_ttl_without_compile(device, TARGET)
        assert "ttl.reduce" in artifact.inspect_source()
