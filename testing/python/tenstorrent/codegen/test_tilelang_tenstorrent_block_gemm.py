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
def test_rectangular_gemm(arch, k, monkeypatch):
    @T.prim_func
    def rectangular(a: T.Tensor((32, k), "bfloat16"), b: T.Tensor((k, 64), "bfloat16"), out: T.Tensor((32, 64), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, k), "bfloat16")
            y = T.alloc_shared((k, 64), "bfloat16")
            acc = T.alloc_fragment((32, 64), "float32")
            dst = T.alloc_shared((32, 64), "bfloat16")
            T.copy(a, x)
            T.copy(b, y)
            T.gemm(x, y, acc, clear_accum=True)
            for i, j in T.Tiles(dst):
                dst[i, j] = T.cast(acc[i, j] + 1.0, "bfloat16")
            T.copy(dst, out)

    artifact = _build(rectangular, arch)
    (plan,) = artifact.metadata.dst_gemm.blocks
    assert (plan.m, plan.n, plan.k) == (1, 2, k // 32)
    assert artifact.inspect_source().count("ttl.tile_store") == 2
    assert _compile(artifact, monkeypatch).count("matmul_block(") == 1


def test_fused_result_must_fit_fp32_dst():
    with pytest.raises(NotImplementedError, match="matmul_full_fp32=required"):
        _build(make_matmul_bias(size=96))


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


def test_check_every_guarded_gemm(monkeypatch):
    artifact = _build(get_workload("tensor_parallel_linear.all_reduce").build())
    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        first, second = plan.blocks
        assert first.slots == second.slots == 1
        verify(api, module, replace(plan, blocks=(first, replace(second, k=2))))

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="incorrect physical CB format or size"):
        _compile(artifact, monkeypatch)
