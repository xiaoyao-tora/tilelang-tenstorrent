"""Full-K GEMM transactions inside epilogues and per-Core collectives."""

from dataclasses import replace

import pytest

from testing.python.tenstorrent.workloads import get_workload
from testing.python.tenstorrent.workloads.matmul_bias import make_matmul_bias
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, ttlang_adapter


def _build(program, arch="wormhole_b0"):
    pytest.importorskip("ttl")
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    return codegen.build_ttl_without_compile(device, target)


def _compile(artifact, monkeypatch):
    ttl_api = pytest.importorskip("ttl.ttl_api")
    kernels = []

    def capture(module, *args, **kwargs):
        kernels.append(ttl_api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", capture)
    ttlang_adapter.compile_ttl_module(artifact)
    (source,) = kernels
    return source


@pytest.mark.parametrize("arch", ["blackhole", "wormhole_b0"])
@pytest.mark.parametrize("k", [32, 96])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_rectangular_gemm(arch, k, transpose_rhs, monkeypatch):
    rhs_shape = (64, k) if transpose_rhs else (k, 64)

    @T.prim_func
    def rectangular(a: T.Tensor((32, k), "bfloat16"), b: T.Tensor(rhs_shape, "bfloat16"), out: T.Tensor((32, 64), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, k), "bfloat16")
            y = T.alloc_shared(rhs_shape, "bfloat16")
            acc = T.alloc_fragment((32, 64), "float32")
            dst = T.alloc_shared((32, 64), "bfloat16")
            T.copy(a, x)
            T.copy(b, y)
            T.gemm(x, y, acc, transpose_B=transpose_rhs, clear_accum=True)
            for i, j in T.Tiles(dst):
                dst[i, j] = T.cast(acc[i, j] + 1.0, "bfloat16")
            T.copy(dst, out)

    artifact = _build(rectangular, arch)
    (plan,) = artifact.metadata.dst_gemm.blocks
    assert plan.transpose_rhs == transpose_rhs
    assert (plan.m, plan.n, plan.k) == (1, 2, k // 32)
    assert artifact.inspect_source().count("ttl.tile_store") == 2
    strided = arch == "wormhole_b0" and transpose_rhs and k > 32
    assert _compile(artifact, monkeypatch).count("matmul_block(") == (2 if strided else 1)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_fused_result_subblocks(arch, monkeypatch):
    artifact = _build(make_matmul_bias(size=96), arch)
    assert list(artifact.metadata.dst_gemm.blocks[0].subblocks()) == [(row, 0, 1, 3) for row in range(3)]
    assert _compile(artifact, monkeypatch).count("matmul_block(") == 3


@pytest.mark.parametrize("fault", ["output", "offset", "partial_k"])
def test_verify_subblock_addresses(monkeypatch, fault):
    artifact = _build(make_matmul_bias(size=96))
    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
        ops = list(func.body.blocks[0].operations)
        second = [i for i, op in enumerate(ops) if op.operation.name == "ttkernel.mm_block_init"][1]
        loop = next(op for op in ops[second:] if op.operation.name == "scf.for")
        if fault == "output":
            pack = next(op for op in ops[second:] if op.operation.name == "ttkernel.pack_tile")
            pack.operands[2] = pack.operands[0]
        elif fault == "offset":
            mm = next(op for op in loop.body.operations if op.operation.name == "ttkernel.matmul_block")
            mm.operands[2] = loop.body.arguments[0]
        else:
            loop.operands[1] = loop.operands[2]
        verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(artifact, monkeypatch)


@pytest.mark.parametrize(
    "fault",
    [
        "partial_k",
        "early_pack",
        "width",
        "result",
        "binding",
        "packer",
        "missing",
        "extra",
        "wait",
        "release",
        "acquired",
        "reserve",
        "push",
        "premature_pop",
        "overwrite",
    ],
)
def test_reject_corrupt_fused_schedule(monkeypatch, fault):
    artifact = _build(make_matmul_bias())
    from ttl import ir
    from ttl.dialects import ttkernel

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = list(func.body.blocks[0].operations)
            start = next(i for i, op in enumerate(ops) if op.operation.name == "ttkernel.mm_block_init")
            loop = next(op for op in ops[start:] if op.operation.name == "scf.for")
            mm = next(op for op in loop.body.operations if op.operation.name == "ttkernel.matmul_block")
            pack = next(op for op in ops[start:] if op.operation.name == "ttkernel.pack_tile_block")
            if fault == "partial_k":
                loop.operands[1] = loop.operands[2]
            elif fault == "early_pack":
                with ir.InsertionPoint(mm):
                    ttkernel.pack_tile_block(*pack.operands)
            elif fault == "width":
                func.attributes["fp32_dest_acc_en"] = ir.BoolAttr.get(False)
            elif fault == "result":
                pack.operands[1] = mm.operands[0]
            elif fault == "binding":
                x, y = mm.operands[0].owner, mm.operands[1].owner
                x.attributes["arg_index"], y.attributes["arg_index"] = y.attributes["arg_index"], x.attributes["arg_index"]
            elif fault == "packer":
                with ir.InsertionPoint(ops[start - 1]):
                    ttkernel.pack_reconfig_l1_acc(mm.operands[6])
            elif fault == "acquired":
                with ir.InsertionPoint(ops[start - 1]):
                    ttkernel.tile_regs_acquire()
            elif fault in ("reserve", "push"):
                with ir.InsertionPoint(ops[start - 1]):
                    emit = ttkernel.cb_reserve_back if fault == "reserve" else ttkernel.cb_push_back
                    emit(*ops[start - 1].operands)
            elif fault == "overwrite":
                packs = [op for op in ops if op.operation.name == "ttkernel.pack_tile_block"]
                packs[1].operands[1] = pack.operands[1]
            elif fault == "premature_pop":
                pop = next(op for op in ops if op.operation.name == "ttkernel.cb_pop_front" and op.operands[0] == pack.operands[1])
                wait = next(op for op in ops if op.operation.name == "ttkernel.cb_wait_front" and op.operands[0] == pack.operands[1])
                pop.operation.move_after(wait.operation)
            elif fault == "wait":
                next(op for op in ops[:start] if op.operation.name == "ttkernel.cb_wait_front").operation.erase()
            elif fault == "release":
                next(
                    op for op in ops if op.operation.name == "ttkernel.cb_pop_front" and op.operands[0] == mm.operands[0]
                ).operation.erase()
            elif fault == "missing":
                plan = replace(plan, blocks=plan.blocks * 2)
            elif fault == "extra":
                plan = replace(plan, blocks=())
            verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(artifact, monkeypatch)


@pytest.mark.parametrize("mode", ["all_reduce", "all_gather"])
def test_check_every_guarded_gemm(monkeypatch, mode):
    artifact = _build(get_workload(f"tensor_parallel_linear.{mode}").build())
    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        # Both magnitude ranges on both ranks must cover the original K.
        assert len(plan.blocks) == 4
        assert all(block.slots == block.k == 1 for block in plan.blocks)
        *prefix, last = plan.blocks
        verify(api, module, replace(plan, blocks=(*prefix, replace(last, k=2))))

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="incorrect physical CB format or size"):
        _compile(artifact, monkeypatch)


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("trip_count", "incorrect GEMM loop bounds"),
        ("hoisted_wait", "missing full-panel wait"),
        ("early_pop", "missing full-panel wait"),
        ("transpose", "incorrect ttkernel.matmul_block operand 5"),
        ("rhs_stride", "incorrect ttkernel.matmul_block operand 3"),
        ("partial_k", "incorrect scf.for operand 1"),
        ("second_gemm", "incorrect ttkernel.matmul_block operand 5"),
        ("backedge", "GEMM loop backedge"),
    ],
)
def test_reject_corrupt_loop_gemms(monkeypatch, fault, diagnostic):
    artifact = _build(get_workload("flash_attention.mixed").build())
    from ttl import ir
    from ttl.dialects import ttkernel

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            outer = list(func.body.blocks[0].operations)
            loop = next(op for op in outer if op.operation.name == "scf.for")
            inner = list(loop.body.operations)
            reduction = next(op for op in inner if op.operation.name == "scf.for")
            qk = next(op for op in reduction.body.operations if op.operation.name == "ttkernel.matmul_block")
            pv = next(op for op in inner if op.operation.name == "ttkernel.matmul_block")
            if fault == "trip_count":
                loop.operands[1] = loop.operands[2]
            elif fault == "hoisted_wait":
                # Move the entire K lifetime outside the loop. Counts still balance.
                wait = next(op for op in inner if op.operation.name == "ttkernel.cb_wait_front" and op.operands[0] == qk.operands[1])
                pop = next(op for op in inner if op.operation.name == "ttkernel.cb_pop_front" and op.operands[0] == qk.operands[1])
                wait.operation.move_before(loop.operation)
                pop.operation.move_after(loop.operation)
            elif fault == "early_pop":
                pop = next(op for op in outer if op.operation.name == "ttkernel.cb_pop_front" and op.operands[0] == qk.operands[0])
                pop.operation.move_before(loop.operation)
            elif fault == "transpose":
                qk.operands[5] = pv.operands[5]
            elif fault == "rhs_stride":
                qk.operands[3] = qk.operands[4]
            elif fault == "partial_k":
                reduction.operands[1] = reduction.operands[2]
            elif fault == "second_gemm":
                pv.operands[5] = qk.operands[5]
            elif fault == "backedge":
                with ir.InsertionPoint(inner[-1]):
                    ttkernel.pack_reconfig_l1_acc(qk.operands[5])
            verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match=diagnostic):
        _compile(artifact, monkeypatch)
