"""Verify complete sums and ordinary Device consumers on both streaming paths."""

import pytest

from testing.python.tenstorrent.e2e.gemm_variation.epilogue import make_gemm_epilogue
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, ttlang_adapter, transform
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata
from tvm import tirx


def _lower_program(program, arch="wormhole_b0"):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target), target


def _lower(kind, arch="wormhole_b0", **options):
    return _lower_program(make_gemm_epilogue(kind, **options), arch)


def _compile(monkeypatch, device, *, compiler_options=None):
    api = pytest.importorskip("ttl.ttl_api")
    captured = []

    def inspect(module, *args, **kwargs):
        captured.append((api.ttkernel_to_cpp_by_name(module, "main_trisc"), args[4]))

    monkeypatch.setattr(api, "_compile_ttnn_kernel", inspect)
    artifact = codegen.build_ttl_without_compile(*device)
    ttlang_adapter.compile_ttl_module(artifact, compiler_options=compiler_options)
    (result,) = captured
    return artifact.metadata.dst_gemm, *result


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["row_col", "endpoint"])
@pytest.mark.parametrize(
    "kind,sides",
    [
        ("relu", 0),
        ("silu_native", 0),
        ("silu", 0),
        ("silu_native_residual", 1),
        ("residual", 1),
        ("affine", 2),
        ("reuse_residual", 1),
        ("silu_mul", 0),
    ],
)
@pytest.mark.parametrize("block,stages", [(64, 3), (96, 1), (128, 3)])
def test_completed_sum(monkeypatch, arch, schedule, kind, sides, block, stages):
    device = _lower(kind, arch, dm_schedule=schedule, block_m=block, block_n=block, k_stages=stages, blocks_m=2, blocks_n=3)
    plan, cpp, cbs = _compile(monkeypatch, device)
    assert plan.output_loops == (2, 3) and plan.epilogue is not None
    assert plan.use_l1 == (block > 64)
    assert len(cbs) == 4 + sides + 2 * int(schedule == "endpoint")
    assert cpp.count(".push_back(") == 2
    assert cpp.count("llk_pack_reconfig_l1_acc(") == (3 if plan.use_l1 else 0)
    post = cpp[cpp.index(".push_back(") :]
    assert post.count(".wait_front(") == post.count(".pop_front(") == sides + 1
    if plan.use_l1:
        assert post.index("llk_pack_reconfig_l1_acc(") < post.index(".wait_front(")
    if kind.startswith("silu_native"):
        assert "silu_tile(" in post and "exp_tile(" not in cpp
    if kind == "silu_mul":
        assert post.index("silu_tile(") < post.index("mul_binary_tile(")
    if kind == "silu":
        assert "div_binary_tile(" in post and "exp_tile(" in post
    if kind == "affine":
        assert post.index("mul_tiles(") < post.index("add_binary_tile(")


@pytest.mark.parametrize("block", [64, 96])
def test_partial_in_l1_budget(block):
    mod, _ = _lower("silu_native", block_m=block, block_n=block, core_m=1, core_n=1)
    # Two double-buffered inputs with BK=64, one output and one private sum.
    budget = (4 * block * 64 + 2 * block * block) * 2
    assert build_module_metadata(mod.with_attr("tt.l1_capacity_bytes", budget)).dst_gemm.epilogue is not None
    with pytest.raises(ValueError, match="L1 logical payload lower bound"):
        build_module_metadata(mod.with_attr("tt.l1_capacity_bytes", budget - 1))


@pytest.mark.parametrize(
    "fault,message",
    [
        ("stale_acc", "epilogue must consume"),
        ("skip_activation", "epilogue must consume"),
        ("state_yield", "loop-state value predecessor"),
    ],
)
def test_epilogue_must_consume_complete_reduction(fault, message):
    mod, target = _lower("silu_native_residual", blocks_n=2)
    gv = mod.get_global_var("main_trisc")
    func = mod[gv]
    state = {}

    def corrupt(call):
        op = call.op.name
        args, attrs = list(call.args), dict(call.annotations)
        if op == "tl.tt.compute_value_state_input":
            state["input"] = args[0]
        if op == "tl.tt.compute_value_state_result":
            state["result"] = args[0]
        if op == "tl.tt.compute_value_state_yield" and fault == "state_yield":
            args[1] = state["input"]
        elif op == "tl.tt.compute_value" and "tt.value_inputs" in attrs and fault == "stale_acc":
            attrs["tt.value_inputs"] = [state["input"]]
        elif op == "tl.tt.dfb_compute" and fault == "skip_activation":
            attrs["tt.value_inputs"] = [state["result"]]
        else:
            return None
        return tirx.Call(call.dtype, call.op, args, attrs, call.span)

    body = tirx.stmt_functor.ir_transform(func.body, None, corrupt, ["tirx.Call"])
    assert not body.same_as(func.body)
    mod.update_func(gv, func.with_body(body))
    with pytest.raises(ValueError, match=message):
        transform._verify_streaming_gemm(mod)
    with pytest.raises(ValueError, match=message):
        codegen.build_ttl_without_compile(mod, target)


@pytest.mark.parametrize("fault", ["missing_silu", "wrong_operand"])
def test_silu_consumes_the_sum(monkeypatch, fault):
    pytest.importorskip("ttl")
    from ttl import ir

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            fn = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = [op.operation for op in fn.body.blocks[0].operations]
            silu = next(op for op in ops if op.name == "ttkernel.silu_tile")
            if fault == "missing_silu":
                silu.erase()
            else:
                add = next(op for op in ops if op.name == "ttkernel.add_binary_tile")
                silu.operands[0] = add.operands[1]
            verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    artifact = codegen.build_ttl_without_compile(*_lower("silu_native_residual"))
    with pytest.raises(RuntimeError, match="SiLU"):
        ttlang_adapter.compile_ttl_module(artifact)


def _shared_consumer(operation, *, materialize=False, blocks=1):
    @T.prim_func
    def gemm(
        A: T.Tensor((64, 128), "bfloat16"),
        B: T.Tensor((128, 64 * blocks), "bfloat16"),
        R: T.Tensor((64, 64 * blocks), "bfloat16"),
        C: T.Tensor((64, 64 * blocks), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64, 64), "bfloat16")
            b = T.alloc_shared((64, 64), "bfloat16")
            x = T.alloc_fragment((64, 64), "bfloat16")
            r = T.alloc_shared((64, 64), "bfloat16")
            y = T.alloc_shared((64, 64), "bfloat16")
            for n in T.serial(blocks):
                col = n * 64
                T.clear(x)
                for k in T.serial(2):
                    T.copy(A[:, k * 64 : (k + 1) * 64], a)
                    T.copy(B[k * 64 : (k + 1) * 64, col : col + 64], b)
                    T.gemm(a, b, x, clear_accum=False)
                if materialize:
                    T.copy(x, r)
                    for i, j in T.Tiles(y):
                        y[i, j] = T.silu(r[i, j])
                else:
                    T.copy(R[:, col : col + 64], r)
                    for i, j in T.Tiles(y):
                        y[i, j] = operation(x[i, j], r[i, j])
                T.copy(y, C[:, col : col + 64])

    return gemm


def test_mask_uses_ordinary_path(monkeypatch):
    plan, cpp, _ = _compile(monkeypatch, _lower_program(_shared_consumer(lambda x, r: T.gt(x, r))))
    assert plan is None and "matmul_block(" in cpp


def test_explicit_shared_boundary_uses_ordinary_path(monkeypatch):
    plan, cpp, _ = _compile(monkeypatch, _lower_program(_shared_consumer(None, materialize=True)))
    assert plan is None and "silu_tile(" in cpp


@pytest.mark.parametrize("operation,blocks", [(lambda x, r: T.silu(x), 4), (lambda x, r: x + r, 5)])
def test_forwarded_export_l1_budget(operation, blocks):
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    from ttl import ir
    from ttl.compiler_options import CompilerOptions

    mod, target = _lower_program(_shared_consumer(operation))
    # A, B, the private sum, the final output and optionally the residual.
    budget = blocks * 64 * 64 * 2
    exact = mod.with_attr("tt.l1_capacity_bytes", budget)
    transform.VerifyTenstorrentDeviceIR()(exact)
    artifact = codegen.build_ttl_without_compile(exact, target)
    assert artifact.metadata.dst_gemm.epilogue.elided is not None
    package = ttlang_adapter.compile_ttl_module(artifact, compiler_options=CompilerOptions(l1_budget=budget))
    assert sum(cb.page_size * cb.num_tiles * cb.block_count for cb in package.cb_configs) == budget
    with pytest.raises(ValueError, match=rf"L1 logical payload lower bound {budget} bytes exceeds"):
        build_module_metadata(mod.with_attr("tt.l1_capacity_bytes", budget - 1))
    with pytest.raises(ValueError, match="tt.l1_payload_bytes disagrees"):
        transform._verify_streaming_gemm(exact.with_attr("tt.l1_payload_bytes", budget - 8192))
    with pytest.raises(ir.MLIRError, match=rf"requires {budget} L1 bytes"):
        ttlang_adapter.compile_ttl_module(
            codegen.build_ttl_without_compile(exact, target), compiler_options=CompilerOptions(l1_budget=budget - 1)
        )


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("operation", [lambda x, r: x + T.bfloat16(0.1), lambda x, r: x * T.bfloat16(0.01)])
def test_fill_rounds_to_fp32(monkeypatch, arch, operation):
    plan, cpp, _ = _compile(monkeypatch, _lower_program(_shared_consumer(operation), arch))
    assert plan.epilogue is not None and "fill_tile(" in cpp


def _subblock_program(kind, arch="wormhole_b0"):
    return _lower(kind, arch, core_m=1, core_n=1, block_m=64, block_n=128, k_stages=2, blocks_m=2, dm_schedule="endpoint")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("kind", ["silu_native_residual", "affine", "reuse_residual", "silu_mul"])
def test_epilogue_subblock_sync(monkeypatch, arch, kind):
    options = pytest.importorskip("ttl.compiler_options").CompilerOptions(subblock_sync=True)
    plan, cpp, _ = _compile(monkeypatch, _subblock_program(kind, arch), compiler_options=options)
    assert not plan.use_l1 and plan.epilogue is not None
    # A full-block space check plus a reserve and push inside the subblock loop.
    post = cpp[cpp.index(".push_back(") :]
    assert post.count(".reserve_back(") == 2 and post.count(".push_back(") == 2


def _compute_ops(fn, ir):
    ops = []

    def collect(op):
        ops.append(op)
        return ir.WalkResult.ADVANCE

    fn.operation.walk(collect, ir.WalkOrder.PRE_ORDER)
    return ops


@pytest.mark.parametrize("fault", ["reserve_cb", "reserve_count", "missing_push", "push_count", "pack_offset", "input_offset"])
def test_epilogue_subblock_protocol(monkeypatch, fault):
    options = pytest.importorskip("ttl.compiler_options").CompilerOptions(subblock_sync=True)
    from ttl import ir

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            fn = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = _compute_ops(fn, ir)
            outer, inner = [op for op in ops if op.name == "ttkernel.cb_reserve_back"][-2:]
            push = next(op for op in reversed(ops) if op.name == "ttkernel.cb_push_back")
            packs = [op for op in ops if op.name == "ttkernel.pack_tile"]
            copies = [op for op in ops if op.name == "ttkernel.copy_tile"]
            if fault == "reserve_cb":
                inner.operands[0] = copies[0].operands[0]
            elif fault == "reserve_count":
                inner.operands[1] = outer.operands[1]
            elif fault == "missing_push":
                push.erase()
            elif fault == "push_count":
                push.operands[1] = outer.operands[1]
            elif fault == "pack_offset":
                packs[-1].operands[2] = packs[-2].operands[2]
            else:
                copies[-1].operands[1] = copies[-2].operands[1]
            module.operation.verify()
            return verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(monkeypatch, _subblock_program("silu_native_residual"), compiler_options=options)


@pytest.mark.parametrize(
    "operation,instruction",
    [
        (lambda x, r: r + x, "add_tiles"),
        (lambda x, r: r - x, "sub_tiles"),
        (lambda x, r: x - r, "sub_tiles"),
        (lambda x, r: x * x, "mul_tiles"),
        (lambda x, r: x + x, "add_tiles"),
        (lambda x, r: T.exp2(x), "exp2_tile"),
        (lambda x, r: T.cos(x), "cos_tile"),
        (lambda x, r: T.floor(x), "floor_tile"),
        (lambda x, r: T.ceil(x), "ceil_tile"),
        (lambda x, r: T.neg(x), "negative_tile"),
        (lambda x, r: T.frac(x), "frac_tile"),
        (lambda x, r: T.trunc(x), "trunc_tile"),
        (lambda x, r: T.log2(x), "mul_unary_tile"),
    ],
)
def test_streaming_operands_are_independent_of_waits(monkeypatch, operation, instruction):
    plan, cpp, _ = _compile(monkeypatch, _lower_program(_shared_consumer(operation)))
    assert plan.epilogue.elided is not None
    assert instruction + "(" in cpp[cpp.index(".push_back(") :]


@pytest.mark.parametrize("fault", ["reverse_div", "wrong_sign", "one_ulp", "missing_exp", "overwrite", "wrong_op"])
def test_streaming_checks_value_at_pack(monkeypatch, fault):
    pytest.importorskip("ttl")
    from ttl import ir
    from ttl.dialects import ttkernel

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            fn = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = _compute_ops(fn, ir)
            if fault == "reverse_div":
                div = next(op for op in ops if op.name == "ttkernel.div_binary_tile")
                div.operands[0], div.operands[1] = div.operands[1], div.operands[0]
            elif fault == "wrong_sign":
                fills = [op for op in ops if op.name == "ttkernel.fill_tile"]
                neg, pos = [next(op for op in fills if float(op.operands[1].owner.attributes["value"].value) == n) for n in (-1, 1)]
                neg.operands[1] = pos.operands[1]
            elif fault == "one_ulp":
                scalar = next(
                    op.operands[1] for op in ops if op.name == "ttkernel.fill_tile" and op.operands[1].owner.attributes["value"].value == 1
                )
                scalar.owner.attributes["value"] = ir.FloatAttr.get(scalar.type, 1.0 + 2**-23)
            elif fault == "missing_exp":
                next(op for op in ops if op.name == "ttkernel.exp_tile").erase()
            elif fault == "overwrite":
                read = next(op for op in ops if op.name == "ttkernel.copy_tile")
                commit = next(op for op in reversed(ops) if op.name == "ttkernel.tile_regs_commit")
                with ir.InsertionPoint(commit):
                    ttkernel.copy_tile_init(read.operands[0])
                    ttkernel.copy_tile(*list(read.operands))
            else:
                replace = {"ttkernel.add_tiles_init": ttkernel.sub_tiles_init, "ttkernel.add_tiles": ttkernel.sub_tiles}
                for op in ops:
                    if op.name in replace:
                        with ir.InsertionPoint(op):
                            replace[op.name](*list(op.operands))
                        op.erase()
            module.operation.verify()
            return verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    kind = {"overwrite": "silu_native", "wrong_op": "residual"}.get(fault, "silu")
    with pytest.raises(RuntimeError, match="incorrect GEMM epilogue value"):
        _compile(monkeypatch, _lower(kind, block_m=96, block_n=96))


@pytest.mark.parametrize("fault", ["missing_wait", "missing_reset", "wrong_cb", "wrong_tile"])
def test_l1_result_handoff(monkeypatch, fault):
    pytest.importorskip("ttl")
    from ttl import ir

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            fn = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = _compute_ops(fn, ir)
            reset = next(op for op in reversed(ops) if op.name == "ttkernel.pack_reconfig_l1_acc")
            tail = ops[ops.index(reset) + 1 :]
            wait = next(op for op in tail if op.name == "ttkernel.cb_wait_front")
            if fault == "missing_wait":
                wait.erase()
            elif fault == "missing_reset":
                reset.erase()
            elif fault == "wrong_cb":
                pack = next(op for op in tail if op.name == "ttkernel.pack_tile")
                pack.operands[1] = wait.operands[0]
            else:
                copies = [op for op in tail if op.name == "ttkernel.copy_tile"]
                copies[-1].operands[1] = copies[-2].operands[1]
            module.operation.verify()
            return verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(monkeypatch, _lower("silu_native", block_m=96, block_n=96))
