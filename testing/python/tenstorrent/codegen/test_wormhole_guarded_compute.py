"""Check guarded compute paths at the TTL and final TT-Metal boundaries."""

from dataclasses import replace

import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent import ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.broadcast import share_broadcast_expressions
from tilelang.tenstorrent.ttl_codegen.module import emit_ttl

BF = "bfloat16"
TILE = (32, 32)
PANEL = (32, 128)


def _build(program):
    pytest.importorskip("ttl")
    return emit_ttl(lower_and_roundtrip(program, symbol="main", arch="wormhole_b0").restored_tirx)


def _compile(artifact, monkeypatch, **options):
    api = pytest.importorskip("ttl.ttl_api")
    cpp = []

    def capture(module, *args, **kwargs):
        cpp.append(api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(api, "_compile_ttnn_kernel", capture)
    ttlang_adapter.compile_ttl_module(artifact, **options)
    return cpp[0]


def _weights(scale):
    @T.prim_func
    def main(A: T.Tensor(TILE, BF), B: T.Tensor(PANEL, BF), C: T.Tensor(PANEL, BF)):
        with T.Kernel(2, 1, threads=1) as (x, _):
            a = T.alloc_shared(TILE, BF)
            b = T.alloc_shared(PANEL, BF)
            c = T.alloc_shared(TILE, BF)
            d = T.alloc_shared(PANEL, BF)
            T.copy(A, a)
            T.copy(B, b)
            if x == 0:
                for i, j in T.Tiles(c):
                    c[i, j] = T.exp2(a[i, j] * T.bfloat16(0.5))
                for i, j in T.Tiles(d):
                    d[i, j] = b[i, j] * T.exp2(a[i, 0] * T.bfloat16(scale)) + c[i, 0]
                T.copy(d, C)

    return main


@pytest.mark.parametrize("scale,expected", [(0.5, 1), (0.25, 0)])
def test_only_equivalent_expressions_share_scratch(scale, expected):
    artifact = _build(_weights(scale))
    with artifact.context:
        module = artifact.mlir_module
        # Plain elementwise arithmetic leaves the destination width open.
        # Only a 16-bit DST contract permits the extra BF16 round trip.
        assert share_broadcast_expressions(module, artifact.bindings) is None
        func = next(f for f in module.body.operations if f.sym_name.value == "main_trisc")
        func.attributes["fp32_dest_acc_en"] = artifact.bindings.ir.BoolAttr.get(False)
        before = str(module)
        backup = share_broadcast_expressions(module, artifact.bindings)
        assert (backup is not None) == bool(expected)
        assert before.count("ttl.exp2 ") == 2
        assert str(module).count("ttl.exp2 ") == 2 - expected
        assert module.operation.verify()
        if backup:
            assert str(backup) == before


@T.prim_func
def partial_sum(A: T.Tensor((128, 64), BF), B: T.Tensor((64, 64), BF), C: T.Tensor((64, 64), BF)):
    with T.Kernel(2, 1, threads=1) as (x, _):
        a = T.alloc_shared((64, 64), BF)
        b = T.alloc_shared((64, 64), BF)
        acc = T.alloc_fragment((64, 64), "float32")
        local = T.alloc_shared((64, 64), BF)
        peer = T.alloc_shared((64, 64), BF)
        out = T.alloc_shared((64, 64), BF)
        T.copy(A[x * 64 : x * 64 + 64, :], a)
        T.copy(B, b)
        T.clear(acc)
        T.gemm(a, b, acc, clear_accum=False)
        T.copy(acc, local)
        T.comm.transfer(src=local, dst=peer, src_core=(1, 0), dst_cores=(0, 0))
        if x == 0:
            for i, j in T.Tiles(out):
                out[i, j] = local[i, j] + peer[i, j]
            T.copy(out, C)


def test_guarded_rounding_stays_in_dst(monkeypatch):
    cpp = _compile(_build(partial_sum), monkeypatch)
    assert cpp.count("matmul_block(") == 2
    assert cpp.count("typecast_tile<") == 8
    assert "copy_tile(" not in cpp
    assert cpp.count("add_tiles(") == 4
    for body in cpp.split("matmul_block(")[1:]:
        assert body.index("typecast_tile<") < body.index("tile_regs_commit()") < body.index("pack_tile_block(")


def test_unsupported_epilogue_keeps_the_reload(monkeypatch):
    original = ttlang_adapter.fold_guarded_narrowing

    def mismatched_plan(api, module, plan):
        blocks = tuple(replace(item, physical_cbs=tuple(reversed(item.physical_cbs))) for item in plan.blocks)
        original(api, module, replace(plan, blocks=blocks))

    monkeypatch.setattr(ttlang_adapter, "fold_guarded_narrowing", mismatched_plan)
    cpp = _compile(_build(partial_sum), monkeypatch)
    assert cpp.count("copy_tile(") == 8
    assert cpp.count("typecast_tile<") == 8


@T.prim_func
def shared_prefix(A: T.Tensor((96, 32), BF), B: T.Tensor(TILE, BF), C: T.Tensor((96, 32), BF)):
    with T.Kernel(3, 1, threads=1) as (x, _):
        a = T.alloc_shared(TILE, BF)
        b = T.alloc_shared(TILE, BF)
        acc = T.alloc_fragment(TILE, BF)
        d = T.alloc_shared(TILE, BF)
        out = T.alloc_shared(TILE, BF)
        T.copy(A[32 * x : 32 * x + 32, :], a)
        T.copy(B, b)
        T.gemm(a, b, acc, clear_accum=True)
        T.copy(acc, d)
        if x == 1:
            for i, j in T.Tiles(out):
                out[i, j] = d[i, j] + b[i, j]
        else:
            for i, j in T.Tiles(out):
                out[i, j] = d[i, j] * b[i, j]
        T.copy(out, C[32 * x : 32 * x + 32, :])


def test_only_shared_prefix_is_hoisted(monkeypatch):
    artifact = _build(shared_prefix)
    assert artifact.inspect_source().count("ttl.matmul ") == 3
    cpp = _compile(artifact, monkeypatch)
    assert cpp.count("matmul_block(") == 1
    assert "add_tiles(" in cpp and "mul_tiles(" in cpp


@pytest.mark.parametrize("reason", ["overlapping_guards", "noc_thread"])
def test_ineligible_branches_are_not_folded(monkeypatch, reason):
    factor = ttlang_adapter.factor_compute_prefix
    observed = []

    def check(module, bindings):
        func = next(f for f in module.body.operations if f.sym_name.value == "main_trisc")
        branches = [op for op in func.body.blocks[0].operations if op.operation.name == "scf.if"]
        original = branches[1].operands[0]
        thread = func.attributes["ttkernel.thread"]
        if reason == "overlapping_guards":
            branches[1].operands[0] = branches[0].operands[0]
        else:
            func.attributes["ttkernel.thread"] = bindings.ttkernel.ir.ThreadTypeAttr.get(module.context, "noc")
        before = str(module)
        factor(module, bindings)
        assert before == str(module)
        branches[1].operands[0] = original
        func.attributes["ttkernel.thread"] = thread
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "factor_compute_prefix", check)
    assert _compile(_build(shared_prefix), monkeypatch).count("matmul_block(") == 3
    assert observed


@pytest.mark.parametrize("exhausted", [False, True])
def test_broadcast_capacity_fallback(monkeypatch, exhausted):
    artifact = _build(_weights(0.5))
    api = pytest.importorskip("ttl.ttl_api")
    ir = artifact.bindings.ir
    with artifact.context:
        func = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
        func.attributes["fp32_dest_acc_en"] = ir.BoolAttr.get(False)
    pipeline = api.PassManager
    counts = []

    class Manager:
        @staticmethod
        def parse(text, *, context):
            manager = pipeline.parse(text, context=context)
            if "ttl-to-ttkernel-pipeline" not in text:
                return manager
            return Manager(manager)

        def __init__(self, manager):
            self.manager = manager

        def enable_verifier(self, flag):
            self.manager.enable_verifier(flag)

        def run(self, operation):
            counts.append(str(operation).count("ttl.exp2 "))
            if exhausted and len(counts) == 1:
                raise ir.MLIRError("DFB allocation needs another physical index", [])
            self.manager.run(operation)

    monkeypatch.setattr(api, "PassManager", Manager)
    _compile(artifact, monkeypatch)
    assert counts == ([1, 2] if exhausted else [1])


@T.prim_func
def center_rows(A: T.Tensor(TILE, BF), B: T.Tensor(PANEL, BF), C: T.Tensor(PANEL, BF)):
    with T.Kernel(1, 1, threads=1):
        a = T.alloc_shared(TILE, BF)
        b = T.alloc_shared(PANEL, BF)
        x = T.alloc_fragment(PANEL, BF)
        row = T.alloc_fragment((32, 1), BF)
        full = T.alloc_shared(PANEL, BF)
        out = T.alloc_shared(PANEL, BF)
        T.copy(A, a)
        T.copy(B, b)
        T.gemm(a, b, x, clear_accum=True)
        T.reduce_max(x, row, dim=1, clear=True)
        for i, j in T.Tiles(full):
            full[i, j] = row[i, 0]
        for i, j in T.Tiles(out):
            out[i, j] = x[i, j] - full[i, j]
        T.copy(out, C)


def test_bf16_startup_keeps_math_mode_and_synchronization(monkeypatch):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: False)
    original = _compile(_build(center_rows), monkeypatch)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    cpp = _compile(_build(center_rows), monkeypatch)
    assert cpp.count("compute_kernel_hw_startup<") == 1
    assert "init_sfpu(" in original and "binary_op_init_common(" in original
    assert "init_sfpu(" not in cpp and "binary_op_init_common(" not in cpp
    assert cpp.count("_configure_unary_preserve_zero_flag_state_") == 3
    assert cpp.count("_configure_default_zero_flag_state_") == 2
    for code, count in ((original, 2), (cpp, 1)):
        broadcast = next(line for line in code.splitlines() if "unary_bcast_init<" in line)
        assert broadcast.count("get_compile_time_arg_val") == count
    assert cpp.index("_configure_unary_preserve_zero_flag_state_") < cpp.index("reduce_init<")
    assert cpp.index("reduce_uninit()") < cpp.index("_configure_default_zero_flag_state_") < cpp.index("unary_bcast_init<")
    assert cpp.rindex("_configure_default_zero_flag_state_") < cpp.index("sub_tiles_init(")
    assert cpp.index("sub_tiles(") < cpp.rindex("_configure_unary_preserve_zero_flag_state_") < cpp.index("copy_tile_init(")

    def schedule(code):
        rewritten = ("init_sfpu(", "binary_op_init_common(", "unary_bcast_init<", "_zero_flag_state_")
        return [line for line in code.split("void kernel_main()", 1)[1].splitlines() if not any(token in line for token in rewritten)]

    assert schedule(original) == schedule(cpp)


@pytest.mark.parametrize("fault", ["fp32", "unpack", "shape", "dtype", "unknown", "no_startup"])
def test_bf16_startup_requires_compatible_kernel(monkeypatch, fault):
    from types import SimpleNamespace

    from tilelang.tenstorrent.ttkernel_passes import _compute_calls

    reuse = ttlang_adapter.reuse_bf16_startup
    observed = []

    def check(function, ir, configs, **options):
        function = function.operation.clone().operation.opview
        attrs = function.attributes
        if fault == "fp32":
            attrs["fp32_dest_acc_en"] = ir.BoolAttr.get(True, context=function.context)
        elif fault == "unpack":
            attrs["ttl.unpack_to_dest_fp32"] = ir.DenseI32ArrayAttr.get([0], context=function.context)
        elif fault in ("shape", "dtype"):
            cfg = SimpleNamespace(data_format="float32" if fault == "dtype" else BF, tile=(16, 32) if fault == "shape" else TILE)
            configs = [*configs, cfg]
        else:
            calls = _compute_calls(function, ir)
            if fault == "unknown":
                calls[-1][0].attributes["callee"] = ir.StringAttr.get("unsupported_mode", context=function.context)
            else:
                calls[0][0].erase()
        before = str(function)
        reuse(function, ir, configs, **options)
        assert before == str(function)
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "reuse_bf16_startup", check)
    assert "binary_op_init_common(" in _compile(_build(center_rows), monkeypatch)
    assert observed


def test_bf16_startup_cache_identity(monkeypatch):
    artifact = _build(center_rows)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    optimized = ttlang_adapter.stable_program_hash(artifact)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: False)
    assert optimized != ttlang_adapter.stable_program_hash(artifact)


def _weighted_sum(width):
    shape = (32, width)

    @T.prim_func
    def main(A: T.Tensor(TILE, BF), B: T.Tensor(shape, BF), X: T.Tensor(TILE, BF), Y: T.Tensor(TILE, BF), C: T.Tensor(shape, BF)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(TILE, BF)
            b = T.alloc_shared(shape, BF)
            x = T.alloc_shared(TILE, BF)
            y = T.alloc_shared(TILE, BF)
            acc = T.alloc_fragment(shape, BF)
            p = T.alloc_shared(shape, BF)
            out = T.alloc_shared(shape, BF)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(X, x)
            T.copy(Y, y)
            T.gemm(a, b, acc, clear_accum=True)
            T.copy(acc, p)
            for i, j in T.Tiles(out):
                out[i, j] = p[i, j] * x[i, 0] + b[i, j] * y[i, 0]
            T.copy(out, C)

    return main


@pytest.mark.parametrize("width", [192, 256])
def test_broadcast_products_are_opt_in(monkeypatch, width):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    prog = _weighted_sum(width)
    original = _compile(_build(prog), monkeypatch)
    cpp = _compile(_build(prog), monkeypatch, fpu_broadcast_mul=True)
    assert original.count("mul_binary_tile(") == 4 and "mul_tiles_bcast_cols(" not in original
    assert "init_sfpu(" not in original and "init_sfpu(" not in cpp
    assert '#include "api/compute/bcast.h"' in cpp
    assert cpp.count("mul_bcast_cols_init(") == 2 and cpp.count("mul_tiles_bcast_cols(") == 4
    assert "mul_binary_tile(" not in cpp and "unary_bcast<" not in cpp
    for op in ("tile_regs_acquire", "tile_regs_release", "pack_tile", "cb_ctarg_", "add_binary_tile"):
        assert [line for line in original.splitlines() if op in line] == [line for line in cpp.splitlines() if op in line]


@pytest.mark.parametrize("constraint", ["disabled", "fidelity", "headers"])
def test_fpu_broadcast_mul_fallback(monkeypatch, constraint):
    ttl = pytest.importorskip("ttl")
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: constraint != "headers")
    kwargs = {}
    if constraint == "disabled":
        kwargs["compiler_options"] = ttl.CompilerOptions.from_string("--no-ttl-fpu-binary-ops")
    if constraint == "fidelity":
        kwargs["math_fidelity"] = "LoFi"
    cpp = _compile(_build(_weighted_sum(256)), monkeypatch, fpu_broadcast_mul=True, **kwargs)
    assert "mul_tiles_bcast_cols(" not in cpp and "mul_binary_tile(" in cpp


@pytest.mark.parametrize("fault", ["wrong_axis", "read_dead_slot", "overwrite", "side_effect"])
def test_broadcast_product_requires_closed_dst_group(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    match = passes._broadcast_products
    observed = []

    def check(block, ir, default):
        clone = block.owner.operation.clone()
        body = clone.regions[0].blocks[0]
        calls = passes._compute_calls(clone, ir)
        products = [op for op, name in calls if name == "mul_binary_tile"]
        if fault == "wrong_axis":
            bcast = next(op for op, name in calls if name == "unary_bcast")
            bcast.attributes["template_args"] = ir.Attribute.parse('[#emitc.opaque<"BroadcastType::ROW">]', context=clone.context)
        elif fault == "read_dead_slot":
            add = next(op for op, name in calls if name == "add_binary_tile")
            add.operands[0] = products[-1].operands[0]
        elif fault == "overwrite":
            products[1].operands[2] = products[0].operands[2]
        else:
            with ir.InsertionPoint(products[0]):
                ir.Operation.create(
                    "emitc.verbatim", attributes={"value": ir.StringAttr.get("barrier();", context=clone.context)}, loc=clone.location
                )
        before = str(clone)
        match(body, ir, default)
        assert before == str(clone)
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(passes, "_broadcast_products", check)
    _compile(_build(_weighted_sum(256)), monkeypatch, fpu_broadcast_mul=True)
    assert observed


@T.prim_func
def guarded_export(A: T.Tensor(TILE, BF), B: T.Tensor(PANEL, BF), C: T.Tensor(PANEL, BF)):
    with T.Kernel(2, 1, threads=1) as (x, _):
        a = T.alloc_shared(TILE, BF)
        b = T.alloc_shared(PANEL, BF)
        acc = T.alloc_fragment(PANEL, BF)
        local = T.alloc_shared(PANEL, BF)
        out = T.alloc_shared(PANEL, BF)
        T.copy(A, a)
        T.copy(B, b)
        T.gemm(a, b, acc, clear_accum=True)
        T.copy(acc, local)
        if x == 0:
            for i, j in T.Tiles(out):
                out[i, j] = local[i, j] + b[i, j]
            T.copy(out, C)


def test_bf16_export_skips_single_use_reload(monkeypatch):
    cpp = _compile(_build(guarded_export), monkeypatch)
    monkeypatch.setattr(ttlang_adapter, "forward_terminal_copies", lambda *_: None)
    before = _compile(_build(guarded_export), monkeypatch)
    assert before.count("copy_tile(") == cpp.count("copy_tile(") + 4
    assert before.count("pack_tile_block(") == cpp.count("pack_tile_block(") + 1


def test_product_replay_preserves_calls_and_cache_identity(monkeypatch):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: False)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    artifact = _build(_weighted_sum(256))
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_mul_replay", lambda: False)
    control_key = ttlang_adapter.stable_program_hash(artifact)
    control = _compile(artifact, monkeypatch)
    assert "tilelang_mul_rne" not in control
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_mul_replay", lambda: True)
    assert control_key != ttlang_adapter.stable_program_hash(artifact)
    cpp = _compile(_build(_weighted_sum(256)), monkeypatch)
    assert cpp.count("const auto tilelang_mul_rne") == 1
    assert cpp.index("compute_kernel_hw_startup<") < cpp.index("const auto tilelang_mul_rne") < cpp.index("tilelang_mul_rne(")
    begin = cpp.index("TTI_REPLAY(0, 11, 0, 1);")
    end = cpp.index("const auto face", begin)
    instructions = [line.strip().split("(", 1)[0] for line in cpp[begin:end].splitlines()[1:] if line.strip().startswith(("TTI_", "TT_"))]
    assert instructions == [
        "TTI_SFPLOADI",
        "TT_SFPLOADMACRO",
        "TT_SFPLOAD",
        "TTI_SFPMUL",
        "TTI_SFPSETCC",
        "TTI_SFPIADD",
        "TTI_SFPSHFT2",
        "TTI_SFPAND",
        "TTI_SFPIADD",
        "TTI_SFPENCC",
        "TT_SFPSTORE",
    ]
    assert "TTI_SFPLOADI(1, sfpi::SFPLOADI_MOD0_USHORT, 0x7fff);" in cpp[begin:end]
    assert cpp[begin:end].count("TTI_SFPIADD(0, 0, 1, sfpi::SFPIADD_MOD1_CC_NONE);") == 2
    assert "TTI_SFPSHFT2(0xff0, 0, 0, sfpi::SFPSHFT2_MOD1_SHFT_IMM);" in cpp[begin:end]
    assert "TT_SFPSTORE(1, 0, ADDR_MOD_2, out * 64)" in cpp[begin:end]
    assert "TTI_SFPSETCC(0, 3, 12, sfpi::SFPSETCC_MOD1_LREG_NE0);" in cpp[:begin]
    assert "TTI_SFPCONFIG(0x100, 8, 1);" in cpp[:begin]
    assert cpp.count(".set(ADDR_MOD_6)") == cpp.count("TTI_REPLAY(0, 11, 0, 0);") == 1
    assert cpp.count("defined(TT_SFPLOADMACRO) && !defined(DISABLE_SFPLOADMACRO)") == 3
    assert cpp.count("tilelang_mul_setup();") == cpp.count("mul_binary_tile_init();") == 2
    for body in cpp.split("tilelang_mul_setup();")[1:]:
        active, fallback = body.split("TTI_SFPCONFIG(0, 8, 1);", 1)
        assert active.count("tilelang_mul_rne(") == 2
        assert fallback.lstrip().startswith("#else") and fallback.split("#endif", 1)[0].count("mul_binary_tile(") == 2
    expected = [line.strip() for line in control.splitlines() if "mul_binary_tile(" in line]
    assert len(expected) == 4
    assert [
        line.strip().replace("tilelang_mul_rne(", "mul_binary_tile(") for line in cpp.splitlines() if "tilelang_mul_rne(" in line
    ] == expected
    assert [line.strip() for line in cpp.splitlines() if "mul_binary_tile(" in line] == expected
    fast = _compile(_build(_weighted_sum(256)), monkeypatch, fpu_broadcast_mul=True)
    assert "tilelang_mul_rne" not in fast and fast.count("mul_tiles_bcast_cols(") == 4


@pytest.mark.parametrize("interruption", ["statement", "template", "dynamic"])
def test_product_replay_resets_macro_before_interruption(monkeypatch, interruption):
    from tilelang.tenstorrent import ttkernel_passes as passes

    replay = passes._replay_bf16_products

    def check(function, ir, excluded):
        assert not excluded
        clone = function.operation.clone()
        products = [op for op, name in passes._compute_calls(clone, ir) if name == "mul_binary_tile"]
        second = products[1]
        if interruption == "statement":
            with ir.InsertionPoint(second):
                passes._emit_math_code(ir, "barrier();", second.location)
        elif interruption == "template":
            second.attributes["template_args"] = ir.ArrayAttr.get([], context=clone.context)
        else:
            second.operands[0] = second.block.arguments[0]
        replay(clone, ir)
        ops = [view.operation for view in second.block.operations]
        before = ops[: ops.index(second)]
        if interruption == "statement":
            assert before.pop().attributes["value"].value == "barrier();"
        assert before[-1].attributes["value"].value == "#endif"
        assert before[-2] == products[0]
        assert before[-3].attributes["value"].value.strip() == "TTI_SFPCONFIG(0, 8, 1);\n#else"
        assert passes._callee(before[-4]) == "tilelang_mul_rne"
        replay(function, ir)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_mul_replay", lambda: True)
    monkeypatch.setattr(passes, "_replay_bf16_products", check)
    assert "tilelang_mul_setup();" in _compile(_build(_weighted_sum(256)), monkeypatch)


@pytest.mark.parametrize("fault", ["dynamic", "out_of_bounds", "template", "init_template"])
def test_product_replay_requires_standard_dst_indices(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    replay = passes._replay_bf16_products
    observed = []

    def check(function, ir, excluded):
        assert not excluded
        clone = function.operation.clone()
        calls = passes._compute_calls(clone, ir)
        products = [op for op, name in calls if name == "mul_binary_tile"]
        target = "mul_binary_tile_init" if fault == "init_template" else "mul_binary_tile"
        for op, name in calls:
            if name != target:
                continue
            if fault in ("template", "init_template"):
                op.attributes["template_args"] = ir.ArrayAttr.get([], context=clone.context)
            elif fault == "dynamic":
                op.operands[0] = op.block.arguments[0]
            else:
                op.operands[2] = op.block.owner.operands[1]
                assert passes._emitc_integer(op.operands[2], ir) == 8
        replay(clone, ir)
        assert len(products) == 4 and "tilelang_mul_rne" not in str(clone)
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_mul_replay", lambda: True)
    monkeypatch.setattr(passes, "_replay_bf16_products", check)
    _compile(_build(_weighted_sum(256)), monkeypatch)
    assert observed


def _row_binary(width, *, subtract=False):
    shape = (32, width)

    @T.prim_func
    def main(A: T.Tensor(TILE, BF), B: T.Tensor(shape, BF), D: T.Tensor(TILE, BF), C: T.Tensor(shape, BF)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(TILE, BF)
            b = T.alloc_shared(shape, BF)
            d = T.alloc_shared(TILE, BF)
            acc = T.alloc_fragment(shape, BF)
            p = T.alloc_shared(shape, BF)
            out = T.alloc_shared(shape, BF)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(D, d)
            T.gemm(a, b, acc, clear_accum=True)
            T.copy(acc, p)
            for i, j in T.Tiles(out):
                out[i, j] = p[i, j] - d[i, 0] if subtract else p[i, j] / d[i, 0]
            T.copy(out, C)

    return main


def _row_divide(width):
    return _row_binary(width)


def test_group_replay_preserves_calls_and_cache_identity(monkeypatch):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: False)
    artifact = _build(_weighted_sum(256))
    key = ttlang_adapter.stable_program_hash(artifact)
    before = _compile(artifact, monkeypatch)
    assert "TTI_SFPADD(" not in before and "SFPLOADI_MOD0_LOWER" not in before
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: True)
    assert key != ttlang_adapter.stable_program_hash(artifact)
    cpp = _compile(_build(_weighted_sum(256)), monkeypatch)
    assert cpp.count("TTI_SFPADD(") == 2 and "TTI_SFPNOP;" not in cpp
    assert cpp.count("TTI_REPLAY(0, 8, 0, 1);") == cpp.count("TTI_REPLAY(0, 8, 0, 0);") == 2
    assert "TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0);" in cpp
    assert "TTI_SFPSTORE(0, 0, ADDR_MOD_2, 448);" in cpp
    for name in ("fill_tile(", "add_binary_tile(", "tile_regs_", "pack_tile", "cb_ctarg_"):
        assert [l for l in cpp.splitlines() if name in l] == [l for l in before.splitlines() if name in l]


@pytest.mark.parametrize("width,count", [(32, 1), (64, 2), (192, 3), (256, 4)])
def test_subtract_group_uses_one_rhs_load(monkeypatch, width, count):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: True)
    cpp = _compile(_build(_row_binary(width, subtract=True)), monkeypatch)
    assert cpp.count("TTI_SFPMAD(") == count and cpp.count("sub_binary_tile(") == count
    assert cpp.count("TTI_SFPLOAD(") == count + 1
    assert cpp.count("TTI_SFPNOP;") == int(count == 1)
    length = 3 * count + 1 + int(count == 1)
    assert f"TTI_REPLAY(0, {length}, 0, 1);" in cpp


@pytest.mark.parametrize("fault", ["left", "right", "output", "dynamic", "template", "range", "fill_alias", "fill_value"])
def test_group_replay_rejects_unsafe_ops(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    observed = []
    fill = fault.startswith("fill_")
    helper = "_replay_bf16_fills" if fill else "_replay_bf16_add_sub"
    replay = getattr(passes, helper)

    def check(init, ir, *args):
        ops = passes._following(init)
        first, second = ops[:2]
        saved = [(op, list(op.operands)) for op in (first, second)]
        if fill:
            assert passes._callee(first) == passes._callee(second) == "fill_tile"
            if fault == "fill_alias":
                second.operands[0] = first.operands[0]
            else:
                second.operands[1] = first.operands[0]
        elif fault == "template":
            first.attributes["template_args"] = ir.ArrayAttr.get([], context=init.context)
        elif fault == "range":
            first.operands[0] = first.block.owner.operands[1]
            assert passes._emitc_integer(first.operands[0], ir) == 8
        elif fault == "dynamic":
            first.operands[0] = first.block.arguments[0]
        else:
            second.operands[("left", "right", "output").index(fault)] = first.operands[2]
        before = str(init.block)
        replay(init, ir, *args)
        assert str(init.block) == before
        if fault == "template":
            del first.attributes["template_args"]
        for op, operands in saved:
            for index, operand in enumerate(operands):
                op.operands[index] = operand
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: True)
    monkeypatch.setattr(passes, helper, check)
    _compile(_build(_weighted_sum(256)), monkeypatch)
    assert observed


@pytest.mark.parametrize("width,divisions", [(64, 2), (192, 3), (256, 4)])
def test_identical_broadcast_and_reciprocal_sharing(monkeypatch, width, divisions):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_div_pair", lambda: False)
    program = _row_divide(width)
    key = ttlang_adapter.stable_program_hash(_build(program))
    standard = _compile(_build(program), monkeypatch)
    assert standard.count("unary_bcast<") == 1 and "divide_face" not in standard
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_div_pair", lambda: True)
    assert key != ttlang_adapter.stable_program_hash(_build(program))
    cpp = _compile(_build(program), monkeypatch)
    assert cpp.count("sfpu_reciprocal_iter<2>") == divisions // 2
    assert cpp.count("div_binary_tile(") == divisions
    assert cpp.count("tilelang_round_for_store(") == 2 * (divisions // 2)
    assert cpp.count("bits + 0x7fffU + ((bits >> 16) & 1)") == divisions // 2
    assert cpp.count("unary_bcast<") == 1
    assert [l for l in cpp.splitlines() if "div_binary_tile(" in l] == [l for l in standard.splitlines() if "div_binary_tile(" in l]


@pytest.mark.parametrize("fault", ["other_tile", "overwrite", "barrier", "packed", "dynamic"])
def test_broadcast_sharing_requires_live_source(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    share = passes._share_dst_broadcast
    observed = []

    def check(init, ir):
        ops = passes._following(init)
        loads = [op for op in ops if passes._callee(op) == "unary_bcast"]
        a, b = loads[0], loads[-1]
        first_div = next(op for op in ops if passes._callee(op) == "div_binary_tile")
        if fault == "other_tile":
            b.operands[1] = b.operands[2]
        elif fault == "overwrite":
            copy = next(op for op in ops if passes._callee(op) == "copy_tile")
            copy.operands[2] = b.operands[2]
        elif fault == "barrier":
            with ir.InsertionPoint(first_div):
                ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get("barrier();")}, loc=first_div.location)
        elif fault == "dynamic":
            first_div.operands[0] = first_div.block.arguments[0]
        else:
            # Leave the removed slot live and read it during pack.
            for op in ops:
                if passes._callee(op) == "div_binary_tile":
                    op.operands[2] = op.operands[0]
            pack = next(op for op in ops if passes._callee(op) == "pack_tile")
            pack.operands[0] = a.operands[2]
        before = str(init.block)
        share(init, ir)
        assert before == str(init.block)
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(passes, "_share_dst_broadcast", check)
    _compile(_build(_row_divide(256)), monkeypatch)
    assert observed


@pytest.mark.parametrize("fault", ["divisor", "alias_rhs", "alias_lhs", "overwrite", "barrier"])
def test_div_pair_requires_independent_outputs(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    pair = passes._pair_bf16_divisions
    observed = []

    def check(init, ir):
        a, b = passes._binary_group(init, ir, "div_binary_tile")
        if fault == "divisor":
            b.operands[1] = a.operands[0]
        elif fault == "alias_rhs":
            a.operands[2] = b.operands[1]
        elif fault == "alias_lhs":
            a.operands[2] = b.operands[0]
        elif fault == "overwrite":
            b.operands[2] = a.operands[2]
        else:
            with ir.InsertionPoint(b):
                ir.Operation.create("emitc.verbatim", attributes={"value": ir.StringAttr.get("barrier();")}, loc=b.location)
        before = str(init.block)
        pair(init, ir)
        assert before == str(init.block)
        observed.append(True)

    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_div_pair", lambda: True)
    monkeypatch.setattr(passes, "_pair_bf16_divisions", check)
    _compile(_build(_row_divide(64)), monkeypatch)
    assert observed


def _unary(width, scale, exp):
    shape = (32, width)

    @T.prim_func
    def main(
        A: T.Tensor(TILE, BF),
        B: T.Tensor(shape, BF),
        D: T.Tensor(TILE, BF),
        C: T.Tensor(shape, BF),
        Z: T.Tensor(shape, BF),
    ):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(TILE, BF)
            b = T.alloc_shared(shape, BF)
            d = T.alloc_shared(TILE, BF)
            acc = T.alloc_fragment(shape, BF)
            p = T.alloc_shared(shape, BF)
            z = T.alloc_shared(shape, BF)
            out = T.alloc_shared(shape, BF)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(D, d)
            T.gemm(a, b, acc, clear_accum=True)
            T.copy(acc, p)
            for i, j in T.Tiles(z):
                z[i, j] = p[i, j] - d[i, 0]
            T.copy(z, Z)
            for i, j in T.Tiles(out):
                if scale is None:
                    out[i, j] = T.exp2(b[i, j])
                elif exp:
                    out[i, j] = T.exp2(b[i, j] * T.bfloat16(scale))
                else:
                    out[i, j] = b[i, j] * T.bfloat16(scale)
            T.copy(out, C)

    return main


def _enable_unary(monkeypatch, *, exp=True, groups=True):
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_startup", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_group_replay", lambda: groups)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_mul_replay", lambda: True)
    monkeypatch.setattr(ttlang_adapter, "_has_bf16_exp_replay", lambda: exp)


@pytest.mark.parametrize("width,scale,exp", [(32, -0.25, True), (128, 1.006, False), (128, 0.125, True), (64, None, True)])
def test_unary_replay_preserves_calls_and_cache_identity(monkeypatch, width, scale, exp):
    import struct

    program = _unary(width, scale, exp)
    _enable_unary(monkeypatch, exp=False, groups=False)
    standard = _compile(_build(program), monkeypatch)
    assert "tilelang_scale(" not in standard and "tilelang_exp2(" not in standard
    _enable_unary(monkeypatch, exp=False)
    key = ttlang_adapter.stable_program_hash(_build(program))
    _enable_unary(monkeypatch)
    assert key != ttlang_adapter.stable_program_hash(_build(program))
    cpp = _compile(_build(program), monkeypatch)
    tiles = width // 32
    assert cpp.count("tilelang_exp2(") == tiles * exp
    assert cpp.count("tilelang_exp2_setup();") == int(exp)
    assert cpp.count("tilelang_scale(") == tiles * (scale is not None)
    assert "tilelang_mul_rne(" not in cpp
    if exp:
        assert cpp.count("TTI_REPLAY(0, 16, 0, 1);") == 1
        body = cpp.split("TTI_REPLAY(0, 16, 0, 1);")[1].split("};", 1)[0]
        assert body.count("TTI_") == 16 and "TTI_SFPSTORE" not in body
        assert body.index("TTI_SFPMAD") < body.index("SFPEXEXP_MOD1_NODEBIAS") < body.rindex("TTI_SFPMAD")
    if scale is not None:
        literal = struct.unpack("<I", struct.pack("<f", scale))[0] >> 16
        assert f"TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATB, {literal:#06x});" in cpp
        assert cpp.count("tilelang_scale_setup(64);") == 1
    for call in ("fill_tile(", "mul_binary_tile(", "exp2_tile(", "pack_tile<"):
        assert [l.strip() for l in cpp.splitlines() if call in l] == [l.strip() for l in standard.splitlines() if call in l]


@pytest.mark.parametrize(
    "fault", ["late_read", "packed", "different_offsets", "dynamic", "template", "lhs_alias", "barrier", "zero", "tiny"]
)
def test_scale_replay_requires_dead_fill_slots(monkeypatch, fault):
    from tilelang.tenstorrent import ttkernel_passes as passes

    match = passes._scale_group
    observed = []

    def check(init, ir):
        result = match(init, ir)
        if result is None:
            return
        _, products, _, offset = result
        assert len(products) == 4 and offset == 64
        first, second = products[:2]
        tail = passes._following(products[-1])
        exp = next(op for op in tail if passes._callee(op) == "exp2_tile")
        pack = next(op for op in tail if passes._callee(op) == "pack_tile")
        # Make the constants live past the multiply by storing into LHS.
        for op in products:
            op.operands[2] = op.operands[0]
        for op in tail:
            if passes._callee(op) in ("exp2_tile", "pack_tile"):
                src = next(p.operands[0] for p in products if p.operands[1] == op.operands[0])
                op.operands[0] = src
        assert match(init, ir)[3] == 0
        if fault == "late_read":
            exp.operands[0] = first.operands[1]
        elif fault == "packed":
            pack.operands[0] = first.operands[1]
        elif fault == "different_offsets":
            second.operands[2] = second.operands[1]
        elif fault == "dynamic":
            second.operands[1] = pack.operands[1]
        elif fault == "template":
            second.attributes["template_args"] = ir.ArrayAttr.get([], context=init.context)
        elif fault == "lhs_alias":
            first.operands[0] = second.operands[1]
        elif fault == "barrier":
            with ir.InsertionPoint(exp):
                passes._emit_math_code(ir, "barrier();", exp.location)
        else:
            fill = passes._following(init)[0]
            fill.operands[1].owner.attributes["value"] = ir.FloatAttr.get(
                fill.operands[1].type, 0.0 if fault == "zero" else 1e-40, loc=init.location
            )
        assert match(init, ir) is None
        observed.append(True)

    def check_clone(calls, ir, **kwargs):
        clone = calls[0][0].parent
        while clone.name != "func.func":
            clone = clone.parent
        clone = clone.clone()
        for op, name in passes._compute_calls(clone, ir):
            if name == "fill_tile_init":
                check(op, ir)
        return set()

    _enable_unary(monkeypatch)
    monkeypatch.setattr(passes, "_replay_bf16_unary", check_clone)
    _compile(_build(_unary(128, 0.25, True)), monkeypatch)
    assert observed == [True]
