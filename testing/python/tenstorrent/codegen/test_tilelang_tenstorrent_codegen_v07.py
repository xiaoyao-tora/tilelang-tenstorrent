from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tilelang import tvm
from tvm.target import Target

from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.artifact import (
    TenstorrentTTLModuleNode,
    build_module_metadata,
)
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.workloads.elementwise_add import (
    make_elementwise_add,
)


TARGET = Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


@pytest.mark.parametrize("fail", [False, True])
def test_if_transient_state_isolated_across_nested_branches(fail):
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter._reset_transient_state()
    original = object()
    emitter.compute_values[0] = original
    outer_values = emitter.compute_values
    outer_transfers = emitter.completed_pipe_transfers
    emitter.scalar = SimpleNamespace(emit=lambda value: value)
    emitter.bindings = SimpleNamespace(
        ir=SimpleNamespace(InsertionPoint=lambda block: nullcontext()),
        scf=SimpleNamespace(
            IfOp=lambda **kwargs: SimpleNamespace(then_block=object(), else_block=object()),
            YieldOp=lambda values: None,
        ),
    )
    nested = SimpleNamespace(condition=True, then_case="nested_then", else_case="nested_else")

    def emit(branch):
        assert emitter.compute_values == {0: original}
        assert not emitter.completed_pipe_transfers
        if branch == "then":
            emitter.emit_if(nested)
            assert emitter.compute_values == {0: original}
        emitter.compute_values[1] = branch
        emitter.completed_pipe_transfers.add(branch)
        if fail and branch == "else":
            raise RuntimeError("branch failed")

    emitter.emit_statement = emit
    statement = SimpleNamespace(condition=True, then_case="then", else_case="else")
    if fail:
        with pytest.raises(RuntimeError, match="branch failed"):
            emitter.emit_if(statement)
    else:
        emitter.emit_if(statement)
    assert emitter.compute_values is outer_values
    assert emitter.compute_values == {0: original}
    assert emitter.completed_pipe_transfers is outer_transfers
    assert not emitter.completed_pipe_transfers


@pytest.mark.parametrize("fail", [False, True])
def test_loop_restores_scope_and_publishes_only_carried_results(fail):
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter._reset_transient_state()

    class Value(str):
        type = "tensor"

    emitter.loop_states[2] = Value("state_init")
    emitter.accumulators[3] = Value("acc_init")
    emitter.context = object()
    emitter.entry_block = object()
    emitter.next_private_cb = 10
    emitter.scalar_values = {"i": "outer_i"}
    emitter.scalar = SimpleNamespace(emit=lambda value: value, index_constant=lambda value: value)
    emitter._loop_carried_bindings = lambda body: (("loop_states", 2), ("accumulators", 3))
    yields = []

    def make_loop(lower, upper, step, carried):
        assert (lower, upper, step) == (0, 2, 1)
        assert carried == []
        return SimpleNamespace(
            body=object(),
            induction_variable="inner_i",
            inner_iter_args=("state_arg", "acc_arg"),
            results=("state_result", "acc_result"),
        )

    class InsertionPoint:
        def __new__(cls, block):
            return nullcontext()

        at_block_begin = staticmethod(lambda block: nullcontext())

    waits = []

    def wait(value_type, cb):
        name = "state" if cb.identifier == 10 else "acc"
        suffix = "arg" if cb.identifier not in waits else "result"
        waits.append(cb.identifier)
        return Value(name + "_" + suffix)

    emitter.bindings = SimpleNamespace(
        ir=SimpleNamespace(
            InsertionPoint=InsertionPoint,
            RankedTensorType=lambda value: SimpleNamespace(shape=[1, 1], element_type="tile"),
            UnitAttr=SimpleNamespace(get=lambda context: object()),
        ),
        ttl=SimpleNamespace(
            CircularBufferType=SimpleNamespace(get=lambda *args: "cb"),
            bind_cb=lambda typ, identifier, **kwargs: SimpleNamespace(identifier=identifier, owner=SimpleNamespace(attributes={})),
            cb_reserve=lambda *args: object(),
            store=lambda *args: None,
            cb_push=lambda *args: None,
            cb_pop=lambda *args: None,
            cb_wait=wait,
            attach_cb=lambda typ, value, cb: value,
        ),
        arith=SimpleNamespace(addi=lambda left, right: left + right),
        scf=SimpleNamespace(ForOp=make_loop, YieldOp=yields.append),
    )

    def emit(body):
        assert emitter.scalar_values["i"] == "inner_i"
        assert emitter.loop_states[2] == "state_arg"
        assert emitter.accumulators[3] == "acc_arg"
        emitter.loop_states[2] = Value("state_yield")
        emitter.accumulators[3] = Value("acc_yield")
        emitter.compute_values[5] = "local"
        if fail:
            raise RuntimeError("loop failed")

    emitter.emit_statement = emit
    statement = SimpleNamespace(min=0, extent=2, loop_var="i", body=object())
    if fail:
        with pytest.raises(RuntimeError, match="loop failed"):
            emitter.emit_for(statement)
        assert emitter.loop_states == {2: "state_init"}
        assert emitter.accumulators == {3: "acc_init"}
    else:
        emitter.emit_for(statement)
        assert yields == [[]]
        assert emitter.loop_states == {2: "state_result"}
        assert emitter.accumulators == {3: "acc_result"}
    assert emitter.scalar_values == {"i": "outer_i"}
    assert not emitter.compute_values


def _device_add():
    frontend = make_elementwise_add(32, 32, core_rows=1, dtype="float32")
    return lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)


def test_real_flash_attention_preserves_intra_tile_broadcast():
    _real_bindings()
    from examples.tenstorrent.flash_attn import make_flash_attention
    from ttl.passmanager import PassManager

    program = make_flash_attention(
        batch=1,
        heads=1,
        seq_q=64,
        seq_kv=32,
        head_dim=32,
        core_q=2,
        core_bh=1,
        block_q=32,
        block_kv=32,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "ttl.block.broadcast" in artifact.inspect_source()
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()
    assert "unary_bcast" in artifact.inspect_source()


def test_loop_carried_collection_excludes_local_initializers_in_nested_body():
    from tvm import tirx
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter.resource_id = lambda operand, kind: int(operand)

    def call(name, *args):
        return tirx.Evaluate(tirx.Call("handle", tvm.ir.Op.get("tl.tt." + name), [tirx.IntImm("int32", arg) for arg in args]))

    body = tirx.SeqStmt(
        [
            call("compute_value_state_init", 5, 0),
            call("compute_value_state_input", 0, 5),
            call("accumulator_init", 7),
            call("gemm_update", 0, 0, 7),
            tirx.For(
                tirx.Var("j", "int32"),
                0,
                2,
                tirx.ForKind.SERIAL,
                tirx.SeqStmt(
                    [
                        call("compute_value_state_yield", 3, 0),
                        call("compute_value_state_input", 0, 1),
                        call("gemm_update", 0, 0, 4),
                    ]
                ),
            ),
        ]
    )
    assert emitter._loop_carried_bindings(body) == (("loop_states", 1), ("loop_states", 3), ("accumulators", 4))


def test_codegen_prepare_trusts_lower_verified_device_ir(monkeypatch):
    device = _device_add()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("Codegen must not repeat Device verification or mapping preflight")

    import tilelang.tenstorrent.transform as transform

    monkeypatch.setattr(transform, "VerifyTenstorrentDeviceIR", unexpected)
    assert codegen.prepare_ttl_codegen(device, TARGET).same_as(device)


def test_codegen_mapping_error_occurs_at_emitter(monkeypatch):
    from tilelang.tenstorrent.ttl_codegen import module

    device = _device_add()
    attempts = []

    def missing_bindings():
        attempts.append(True)
        raise ImportError("pinned TT-Lang unavailable")

    monkeypatch.setattr(module, "load_bindings", missing_bindings)
    with pytest.raises(ImportError, match="pinned TT-Lang unavailable"):
        codegen.build_ttl_without_compile(device, TARGET)
    assert attempts == [True]


def test_codegen_prepare_keeps_target_stage_checks():
    structured = tvm.IRModule().with_attr("tt.ir_stage", "structured")
    with pytest.raises(ValueError, match="requires Device IR"):
        codegen.prepare_ttl_codegen(structured, TARGET)
    device = _device_add()
    with pytest.raises(ValueError, match="architecture mismatch"):
        codegen.prepare_ttl_codegen(
            device,
            Target({"kind": "tenstorrent", "arch": "blackhole"}),
        )


def test_ttl_module_metadata_is_deterministic_and_complete():
    device = _device_add()
    left = build_module_metadata(device)
    right = build_module_metadata(device)
    assert left == right
    assert left.target_arch == "wormhole_b0"
    assert left.launch_grid == (1, 1)
    assert [entry.effect for entry in left.tensor_abi] == ["input", "input", "output"]
    assert [entry.shape for entry in left.tensor_abi] == [(32, 32)] * 3
    assert len(left.contract_digest) == 64
    assert len(left.build_digest) == 64
    assert [entry[0] for entry in left.source_map_summary] == [
        "main_brisc",
        "main_ncrisc",
        "main_trisc",
    ]


class _Module:
    def __init__(self):
        self.operation = object()
        self.body = object()

    def __str__(self):
        return "module { }"


def test_ttl_module_node_owns_module_and_allows_one_pipeline():
    metadata = build_module_metadata(_device_add())
    context = object()
    module = _Module()
    artifact = TenstorrentTTLModuleNode(context, module, metadata, object())
    assert artifact.context is context
    assert artifact.mlir_module is module
    assert artifact.inspect_source() == "module { }"
    with artifact.exclusive_mutation() as owned:
        assert owned is module
        with pytest.raises(RuntimeError, match="concurrent"), artifact.exclusive_mutation():
            pass
    with pytest.raises(RuntimeError, match="already been consumed"), artifact.exclusive_mutation():
        pass


def test_program_hash_includes_compiler_policy(monkeypatch):
    from tilelang.tenstorrent import ttlang_adapter

    metadata = build_module_metadata(_device_add())
    artifact = TenstorrentTTLModuleNode(object(), _Module(), metadata, object())
    monkeypatch.setattr(ttlang_adapter, "_package_version", lambda _name: "test")
    left = ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", True),
    )
    right = ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", False),
    )
    assert left != right
    assert left == ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", True),
    )


def test_program_hash_includes_ttkernel_passes(monkeypatch):
    from pathlib import Path
    from tilelang.tenstorrent import ttlang_adapter, ttkernel_passes

    device = _device_add()
    pass_file = Path(ttkernel_passes.__file__).resolve()
    read_bytes = Path.read_bytes

    def changed_pass(path):
        data = read_bytes(path)
        return data + b"\n# pass revision\n" if path == pass_file else data

    def program_identity():
        metadata = build_module_metadata(device)
        artifact = TenstorrentTTLModuleNode(object(), _Module(), metadata, object())
        return metadata.build_digest, metadata.contract_digest, ttlang_adapter.stable_program_hash(artifact)

    build, contract, program = program_identity()
    monkeypatch.setattr(Path, "read_bytes", changed_pass)
    new_build, new_contract, new_program = program_identity()
    assert new_build != build
    assert new_contract != contract
    assert new_program != program
    assert program_identity() == (new_build, new_contract, new_program)


def _real_bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


@pytest.mark.parametrize("consumer", ["gemm", "add"])
def test_wormhole_fp32_transpose_checks_shared_unpack(consumer, monkeypatch):
    _real_bindings()
    from tilelang.tenstorrent import language as T, ttlang_adapter

    @T.prim_func
    def main(a: T.Tensor((32, 32), "float32"), out: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, 32), "float32")
            xt = T.alloc_shared((32, 32), "float32")
            y = T.alloc_shared((32, 32), "float32")
            T.copy(a, x)
            T.transpose(x, xt)
            if consumer == "gemm":
                T.gemm(x, xt, y, clear_accum=True)
            else:
                for i, j in T.Tiles(y):
                    y[i, j] = x[i, j] + xt[i, j]
            T.copy(y, out)

    device = lower_tenstorrent_ir(tvm.IRModule({"main": main}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    if consumer == "gemm":
        with pytest.raises(NotImplementedError, match=r"FP32 transpose.*CB 0.*incompatible.*ttkernel\."):
            ttlang_adapter.compile_ttl_module(artifact)
        return

    # The FP32 separation pass gives transpose its own input CB before
    # Wormhole checks the physical allocation for incompatible uses.
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        ops = list(_nested_ops(compute))
        (transpose,) = [op for op in ops if op.name == "ttl.transpose"]
        (add,) = [op for op in ops if op.name == "ttl.add"]
        assert transpose.operands[0].owner.operands[1] != add.operands[0].owner.operands[1]

    from ttl import ttl_api

    generated = []

    def inspect(module, *args, **kwargs):
        generated.append(ttl_api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", inspect)
    ttlang_adapter.compile_ttl_module(artifact)
    (source,) = generated
    assert "transpose_wh_tile(" in source
    assert "add_binary_tile(" in source


def test_wormhole_fp32_transpose_checks_physical_cb_reuse(monkeypatch):
    _real_bindings()
    from ttl import ttl_api
    from ttl.compiler_options import CompilerOptions
    from tilelang.tenstorrent import language as T, ttlang_adapter

    @T.prim_func
    def main(a: T.Tensor((32, 32), "float32"), b: T.Tensor((32, 32), "float32"), out: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, 32), "float32")
            y = T.alloc_shared((32, 32), "float32")
            c = T.alloc_shared((32, 32), "float32")
            d = T.alloc_shared((32, 32), "float32")
            e = T.alloc_shared((32, 32), "float32")
            et = T.alloc_shared((32, 32), "float32")
            T.copy(a, x)
            T.copy(b, y)
            T.gemm(x, y, c, clear_accum=True)
            T.gemm(c, y, d, clear_accum=True)
            T.gemm(d, y, e, clear_accum=True)
            T.transpose(e, et)
            T.copy(et, out)

    device = lower_tenstorrent_ir(tvm.IRModule({"main": main}), TARGET)

    def compile_with_reuse(reuse):
        artifact = codegen.build_ttl_without_compile(device, TARGET)
        return ttlang_adapter.compile_ttl_module(artifact, compiler_options=CompilerOptions(reuse_user_dfbs=reuse))

    generated = []

    def inspect(module, *args, **kwargs):
        generated.append(ttl_api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", inspect)
    # The pinned allocator can reuse c for e. Only c is a matmul input.
    with pytest.raises(NotImplementedError, match=r"FP32 transpose.*CB 2.*incompatible.*ttkernel\."):
        compile_with_reuse(True)
    assert not generated
    compile_with_reuse(False)
    assert "transpose_wh_tile(" in generated[0]


@pytest.mark.parametrize(
    "rows, cols, strips, options, marker, depth",
    [
        (64, 96, 1, "", "ttl.subblock_loop_stride", 1),
        (32, 160, 1, "", "ttl.tile_loop_stride", 1),
        (160, 160, 1, "", "ttl.tile_loop_stride", 2),
        (160, 160, 2, "", "ttl.tile_loop_stride", 2),
        (192, 192, 1, "", "ttl.subblock_loop_stride", 2),
        (64, 96, 1, "maximize-dst=false", "ttl.tile_loop_stride", 2),
        (64, 128, 1, "subblock-sync=true", "ttl.subblock_loop_stride", 1),
    ],
)
def test_wormhole_fp32_transpose_init_precedes_compiler_loop(rows, cols, strips, options, marker, depth):
    bindings = _real_bindings()
    from ttl.passmanager import PassManager
    from tilelang.tenstorrent.ttkernel_passes import run_wormhole_passes
    from testing.python.tenstorrent.e2e.transpose_copy.kernel import make_transpose_copy

    program = make_transpose_copy(rows, cols * strips, block_cols=cols, dtype="float32")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        manager = PassManager.parse(f"builtin.module(ttl-to-ttkernel-pipeline{{lower-to-emitc=false {options}}})", context=artifact.context)
        manager.run(artifact.operation)
        inits = []

        def collect(op):
            if op.name == "ttkernel.transpose_wh_init":
                inits.append(op)
            return bindings.ir.WalkResult.ADVANCE

        artifact.operation.walk(collect)
        (init,) = inits
        innermost = init.parent
        assert innermost.name == "scf.for"
        stride = innermost.attributes[marker]
        # The same body inside a user loop must keep its initialization.
        del innermost.attributes[marker]
        run_wormhole_passes(artifact.mlir_module, bindings)
        assert init.parent == innermost
        innermost.attributes[marker] = stride

        # Every crossed level must be nonempty and free of reconfiguration.
        child = init
        for _ in range(depth):
            loop = child.parent
            assert loop.name == "scf.for" and marker in loop.attributes
            upper = loop.operands[1]
            loop.operands[1] = loop.operands[0]
            run_wormhole_passes(artifact.mlir_module, bindings)
            assert init.parent == innermost
            loop.operands[1] = upper

            with bindings.ir.InsertionPoint(child):
                other_init = init.clone()
            other_init.move_after(child)
            with pytest.raises(NotImplementedError, match="across ttkernel.transpose_wh_init"):
                run_wormhole_passes(artifact.mlir_module, bindings)
            other_init.erase()
            child = loop

        run_wormhole_passes(artifact.mlir_module, bindings)
        artifact.operation.verify()
        assert init.block == loop.block and init.is_before_in_block(loop)
        function = loop.parent
        if strips > 1:
            assert function.name == "scf.for" and marker not in function.attributes
            function = function.parent
        source = bindings.ir.IntegerAttr(init.operands[0].owner.attributes["arg_index"]).value
        assert source in function.attributes["ttl.unpack_to_dest_fp32"]


@pytest.mark.parametrize("size", [32, 64])
def test_wormhole_reconfigures_pack_before_fp32_to_bf16_init(size):
    bindings = _real_bindings()
    from ttl.passmanager import PassManager
    from tilelang.tenstorrent.ttkernel_passes import run_wormhole_passes
    from testing.python.tenstorrent.e2e.rms_norm.kernel import make_rms_norm

    program = make_rms_norm(size, size)
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.run(artifact.operation)
        # Re-running the pass must not emit a second reconfiguration.
        for _ in range(2):
            run_wormhole_passes(artifact.mlir_module, bindings)
        artifact.operation.verify()
        reconfigs = []

        def collect(op):
            if op.name == "ttkernel.pack_reconfig_data_format":
                reconfigs.append(op)
            return bindings.ir.WalkResult.ADVANCE

        artifact.operation.walk(collect)
        (reconfig,) = reconfigs
        ops = [view.operation for view in reconfig.block.operations]
        init = ops[ops.index(reconfig) + 1]
        assert init.name == "ttkernel.init_sfpu"
        source, destination = init.operands
        assert reconfig.operands[0] == destination
        assert "f32" in str(source.type)
        assert "bf16" in str(destination.type)
        assert any(op.name == "ttkernel.cb_push_back" and op.operands[0] == source for op in ops[: ops.index(reconfig)])


def test_real_current_add_emits_in_memory_ttl_and_compiles():
    _real_bindings()
    from ttl.passmanager import PassManager

    artifact = codegen.build_ttl_without_compile(_device_add(), TARGET)
    assert isinstance(artifact, TenstorrentTTLModuleNode)
    source = artifact.inspect_source()
    assert source.count("func.func") == 3
    assert "ttl.add" in source
    assert "ttl.cb_push" in source
    assert "ttl.cb_pop" in source
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()
    assert "ttl.add" not in str(artifact)


@pytest.mark.parametrize("storage_format", ["bfp_bf8", "bfp_bf4"])
@pytest.mark.parametrize("route", ["tensor_transfer", "computed_transfer"])
def test_real_bfp_communication_compiles(storage_format, route):
    _real_bindings()
    from ttl.passmanager import PassManager
    from testing.python.tenstorrent.frontend.test_tilelang_tenstorrent_storage_format import communication_program

    program = communication_program(storage_format, route == "computed_transfer")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


@pytest.mark.parametrize("storage_format", ["", "bfp_bf8", "bfp_bf4"])
@pytest.mark.parametrize("gather", [False, True])
def test_collective_codegen_uses_static_bindings(storage_format, gather):
    _real_bindings()
    from testing.python.tenstorrent.frontend.test_tilelang_tenstorrent_storage_format import collective_program
    from tilelang.tenstorrent.ttl_codegen.resources import resolve_current_function_groups

    device = lower_tenstorrent_ir(tvm.IRModule({"main": collective_program(storage_format, gather)}), TARGET)
    groups = resolve_current_function_groups(device)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert artifact.operation.verify()
    with artifact.context:
        assert len(groups) == len(artifact.body.operations) == 3
        for function in artifact.body.operations:
            ops = list(_nested_ops(function))
            # The reduction root retains its local input in a private CB.
            # Only the Device IR bindings carry logical DFB identifiers.
            bindings = [op for op in ops if op.name == "ttl.bind_cb"]
            private = [op for op in bindings if "ttl.compiler_allocated" in op.attributes]
            assert len(private) == int(not gather and function.sym_name.value.endswith("_trisc"))
            ids = [int(op.attributes["dfb_id"]) for op in bindings if "ttl.compiler_allocated" not in op.attributes]
            assert tuple(ids) == groups[function.sym_name.value]
            for op in ops:
                for operand in op.operands:
                    if str(operand.type).startswith("!ttl.cb<"):
                        assert operand.owner.name == "ttl.bind_cb"
    source = artifact.inspect_source()
    assert "scf.if" in source
    assert (storage_format or "bf16") in source
    assert ("tensor.extract_slice" if gather else "ttl.add") in source


def _nested_ops(op):
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield child.operation
                yield from _nested_ops(child)


def test_real_current_loop_state_emits_explicit_dfb_state():
    _real_bindings()
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import (
        make_loop_carried_fragment_update,
    )

    frontend = make_loop_carried_fragment_update(8)
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    assert "scf.for" in source
    assert "iter_args" not in source
    assert "ttl.compiler_allocated" in source
    artifact.operation.verify()


@pytest.mark.parametrize("reduction", ["sum", "max"])
def test_real_current_reduction_compile_only(reduction):
    _real_bindings()
    from ttl.passmanager import PassManager
    from testing.python.tenstorrent.backend.test_tilelang_tenstorrent_capabilities import (
        keepdims_reduction,
    )

    device = lower_tenstorrent_ir(
        tvm.IRModule({"main": keepdims_reduction("float32", reduction)}),
        TARGET,
    )
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "ttl.reduce" in artifact.inspect_source()
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


def test_real_current_summa_pipenet_compile_only():
    _real_bindings()
    from ttl.passmanager import PassManager
    from examples.tenstorrent.summa import make_summa

    frontend = make_summa(
        core_m=2,
        core_n=2,
        k_stages=2,
        block_m=32,
        block_n=32,
        block_k=32,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    assert "ttl.pipenet_foreach_src" in source
    assert "ttl.pipenet_foreach_dst" in source
    assert source.count("func.func") == 3
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


@pytest.mark.parametrize("seq_kv", [32, 64])
def test_real_flash_attention_nested_loop_state_codegen(seq_kv):
    _real_bindings()
    from examples.tenstorrent.flash_attn import make_flash_attention

    frontend = make_flash_attention(
        batch=2,
        heads=1,
        seq_q=128,
        seq_kv=seq_kv,
        head_dim=32,
        core_q=2,
        core_bh=1,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "iter_args" not in artifact.inspect_source()
    assert "ttl.compiler_allocated" in artifact.inspect_source()
    artifact.operation.verify()


@pytest.mark.parametrize("cores", [2, 4])
@pytest.mark.parametrize("collective", ["all_gather", "all_reduce"])
def test_row_collective_uses_static_pipe_regions(cores, collective):
    _real_bindings()
    from ttl.passmanager import PassManager
    from testing.python.tenstorrent.e2e.linear_all_gather.kernel import make_linear_all_gather
    from testing.python.tenstorrent.e2e.linear_all_reduce.kernel import make_linear_all_reduce

    factory = make_linear_all_gather if collective == "all_gather" else make_linear_all_reduce
    program = factory(cores, 32, 32, 32, "float32")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    assert source.count("ttl.pipenet_foreach_src") == cores
    assert source.count("ttl.pipenet_foreach_dst") == cores
    assert "tensor.insert_slice" not in source
    if collective == "all_reduce":
        assert source.count("ttl.add") == cores - 1
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


def test_row_broadcast_sources_require_matching_sender(monkeypatch):
    from tvm import tirx
    from tilelang.tenstorrent.ttl_codegen import records

    mod = SimpleNamespace(attrs={"tt.launch_grid": SimpleNamespace(x=2, y=1)})
    core_x = tirx.call_intrin("int32", tvm.ir.Op.get("tl.tt.core_x"))
    net = tirx.call_intrin("handle", tvm.ir.Op.get("tl.tt.pipe_net_ref"), core_x)
    record = tirx.call_intrin("handle", tvm.ir.Op.get("tl.tt.pipe_record_ref"), net, 0)
    routes = {x: (records.ResolvedPipeRecord(x, 0, (x, 0), (0, 0), (2, 1), "collective"),) for x in range(2)}
    monkeypatch.setattr(records, "resolve_transport_records", lambda _: routes)
    assert records.resolve_row_broadcast_sources(mod, record) == range(2)
    routes[1] = (records.ResolvedPipeRecord(1, 0, (0, 0), (0, 0), (2, 1), "collective"),)
    assert records.resolve_row_broadcast_sources(mod, record) is None


def test_fp32_all_gather_uses_dfb_slices():
    from testing.python.tenstorrent.workloads.tensor_parallel_linear import make_tensor_parallel_linear

    _real_bindings()
    program = make_tensor_parallel_linear(mode="all_gather")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    (policy,) = build_module_metadata(device).precision_policy
    assert policy.destination_width == "bits32_required"
    assert policy.matmul_full_fp32 == "allowed"
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "tensor.extract_slice" in artifact.inspect_source()
    assert "tensor.insert_slice" not in artifact.inspect_source()


def test_real_gather_stores_rank_slices_before_one_publication():
    _real_bindings()
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import all_gather

    device = lower_tenstorrent_ir(tvm.IRModule({"main": all_gather}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        ops = list(_nested_ops(compute))
        slices = [op for op in ops if op.name == "tensor.extract_slice"]
        assert {tuple(op.attributes["static_offsets"]) for op in slices} == {(0, 0), (1, 0)}
        reserved = slices[0].operands[0]
        assert reserved.owner.name == "ttl.cb_reserve"
        assert all(op.operands[0] == reserved for op in slices)
        stores = [next(iter(op.result.uses)).owner for op in slices]
        assert all(op.name == "ttl.store" for op in stores)
        pushes = [op for op in ops if op.name == "ttl.cb_push" and op.operands[0] == reserved.owner.operands[0]]
        assert len(pushes) == 1 and all(ops.index(store) < ops.index(pushes[0]) for store in stores)


def test_non_affine_dfb_selection_is_unsupported():
    from tilelang.tenstorrent.ttl_codegen.resources import CoreSelector, ResourceResolutionError

    variable = tvm.tirx.Var("iteration", "int32")
    with pytest.raises(ResourceResolutionError, match="affine Core selector"):
        CoreSelector.parse(variable * variable)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("posts", [0, 2], ids=["missing", "duplicate"])
def test_all_reduce_rejects_unmatched_receiver_posts(arch, posts):
    compiler = _real_bindings()
    from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, make_collective
    from ttl.passmanager import PassManager

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    program = make_collective(**COLLECTIVE_CASES["sum-grid"])
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        guards = PassManager.parse("builtin.module(ttl-verify-pipenet-guards)", context=artifact.context)
        schedule = PassManager.parse("builtin.module(ttl-verify-pipenet-schedule)", context=artifact.context)
        guards.run(artifact.operation)
        schedule.run(artifact.operation)

        ops = list(_nested_ops(artifact.operation))
        receivers = [op for op in ops if op.name == "ttl.pipenet_foreach_dst"]
        sends = [op for op in ops if op.name == "ttl.pipenet_foreach_src"]
        # Three reductions and three broadcasts. Repeated rounds share
        # their static records and remain inside the Device loops.
        assert len(sends) == len(receivers) == 6
        assert any(op.name == "scf.for" for op in ops)
        assert {str(op.attributes["records"]) for op in receivers} == {str(op.attributes["records"]) for op in sends}
        assert len({str(op.attributes["records"]) for op in receivers}) == 6
        receiver = receivers[0]
        if posts == 0:
            receiver.erase()
        else:
            receiver.clone(ip=compiler.ir.InsertionPoint.after(receiver))

        # Each remaining callback still has a valid endpoint guard. Only the
        # schedule check compares the number of sends and receiver posts.
        assert artifact.operation.verify()
        guards.run(artifact.operation)
        with pytest.raises(compiler.ir.MLIRError, match=f"found {posts} static receiver post definition.* and 1 static send definition"):
            schedule.run(artifact.operation)


@pytest.mark.parametrize("case", ["gather-tall", "gather-wide"])
def test_large_gather_stores_preserve_rank_offsets(case):
    _real_bindings()
    from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, make_collective

    options = COLLECTIVE_CASES[case]
    axis = options["axis"]
    device = lower_tenstorrent_ir(tvm.IRModule({"main": make_collective(**options)}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
        offsets = set()
        for op in _nested_ops(compute):
            if op.name != "ttl.store" or op.operands[1].owner.name != "tensor.extract_slice":
                continue
            source, target = (operand.owner for operand in op.operands)
            assert source.name == "tensor.extract_slice"
            assert target.operands[0].owner.name == "ttl.cb_reserve"
            rows, columns = target.result.type.shape
            assert rows * columns <= 4 and source.result.type == target.result.type
            shift = target.operands[axis + 1].owner
            assert shift.name == "arith.addi"
            assert shift.operands[0] == source.operands[axis + 1]
            assert target.operands[2 - axis] == source.operands[2 - axis]
            offsets.add(int(shift.operands[1].owner.attributes["value"]))
        assert offsets == {0, options["panel"][axis] // 32}


def test_incomplete_stream_selection_is_unsupported():
    from tilelang.tenstorrent.ttl_codegen.resources import ResourceResolutionError
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    tirx = tvm.tirx
    core = tirx.call_intrin("int32", tvm.ir.Op.get("tl.tt.core_x"))
    stream = tirx.call_intrin("handle", tvm.ir.Op.get("tl.tt.dfb_stream_ref"), core)
    wait = tirx.Evaluate(tirx.call_intrin("void", tvm.ir.Op.get("tl.tt.dfb_wait"), stream))
    release = tirx.Evaluate(tirx.call_intrin("void", tvm.ir.Op.get("tl.tt.dfb_release"), stream))
    emitter = TTLStatementEmitterMixin()
    emitter.device_mod = SimpleNamespace(attrs={})
    with pytest.raises(ResourceResolutionError, match="balanced"):
        emitter.emit_statement(tirx.SeqStmt([wait, release]))
