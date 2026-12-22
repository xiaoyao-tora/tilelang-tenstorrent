"""Full-K DST GEMM, from Device IR through the pinned compiler's TTKernel IR."""

import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.dst_summa import make_b_first_summa
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, transform, ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata


def _lower(arch="wormhole_b0", **options):
    config = dict(core_m=1, core_n=1, block_m=64, block_n=64, block_k=64, k_stages=4, accum_dtype="bfloat16", gemm_accumulation="dst")
    program = make_summa(**(config | options))
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target), target


def _compile(monkeypatch, *, device=None, **options):
    ttl_api = pytest.importorskip("ttl.ttl_api")
    artifact = codegen.build_ttl_without_compile(*(device or _lower(**options)))
    assert artifact.metadata.full_fp32_k_tiles is None
    source = artifact.inspect_source()
    assert source.count("ttl.dst_section") == source.count("ttl.tile_matmul_block") == 1
    assert "ttl.compiler_allocated" not in source
    assert source.count("ttl.tile_store") == artifact.metadata.dst_gemm.slots

    captured = None

    def inspect(module, *args, **kwargs):
        nonlocal captured
        captured = ttl_api.ttkernel_to_cpp_by_name(module, "main_trisc"), args[4]

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", inspect)
    ttlang_adapter.compile_ttl_module(artifact)
    assert captured is not None
    return captured


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("stages", [1, 2, 4, 8, 16, 32])
def test_single_core_dst(monkeypatch, arch, stages):
    cpp, cbs = _compile(monkeypatch, arch=arch, k_stages=stages)
    assert len(cbs) == 3
    assert cpp.count("tile_regs_acquire()") == cpp.count("tile_regs_release()") == 1
    assert cpp.index("tile_regs_acquire()") < cpp.index("matmul_block(") < cpp.index("tile_regs_commit()")
    assert cpp.count("pack_tile") == 1
    assert cpp.index("tile_regs_wait()") < cpp.index("pack_tile_block(") < cpp.index("tile_regs_release()")
    assert "copy_tile" not in cpp and "pack_reconfig_l1_acc" not in cpp


def test_accumulation_policy_and_cache_identity():
    default, target = _lower(gemm_accumulation="default")
    dst, _ = _lower()
    assert "tt.gemm_accumulation" not in default.attrs
    assert str(dst.attrs["tt.gemm_accumulation"]) == "dst"
    assert build_module_metadata(default).contract_digest != build_module_metadata(dst).contract_digest
    invalid = make_summa().with_attr("tt.gemm_accumulation", "automatic")
    with pytest.raises(ValueError, match="tt.gemm_accumulation"):
        lower_tenstorrent_ir(tvm.IRModule({"main": invalid}), target)
    with pytest.raises(ValueError, match="tt.gemm_accumulation"):
        transform.VerifyTenstorrentDeviceIR()(dst.with_attr("tt.gemm_accumulation", "automatic"))


def test_bf16_limit(monkeypatch):
    cpp, _ = _compile(monkeypatch, block_n=128)
    assert cpp.count("pack_tile_block(") == 1
    with pytest.raises(ValueError, match="requires 10 DST tiles, available 8"):
        _lower(block_n=160)


@pytest.mark.parametrize("mode", ["nonzero", "intermediate", "duplicate", "transpose", "multiple_updates", "pipelined_transpose"])
def test_invalid_lifetime(mode):
    @T.prim_func
    def invalid(a: T.Tensor((32, 64), "bfloat16"), b: T.Tensor((64, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        T.func_attr({"tt.gemm_accumulation": "dst"})
        with T.Kernel(1, 1, threads=1):
            x = T.alloc_shared((32, 32), "bfloat16")
            y = T.alloc_shared((32, 32), "bfloat16")
            c = T.alloc_fragment((32, 32), "bfloat16")
            if mode == "nonzero":
                T.fill(c, 1)
            else:
                T.clear(c)
            if mode == "pipelined_transpose":
                for k in T.Pipelined(2, num_stages=2):
                    T.copy(a[:, k * 32 : k * 32 + 32], x)
                    T.copy(b[k * 32 : k * 32 + 32, :], y)
                    T.gemm(x, y, c, clear_accum=False, transpose_B=True)
            else:
                for k in T.serial(2):
                    T.copy(a[:, k * 32 : k * 32 + 32], x)
                    T.copy(b[k * 32 : k * 32 + 32, :], y)
                    T.gemm(x, y, c, clear_accum=False, transpose_B=mode == "transpose")
                    if mode == "multiple_updates":
                        T.gemm(x, y, c, clear_accum=False)
                    if mode == "intermediate":
                        T.copy(c, out)
            T.copy(c, out)
            if mode == "duplicate":
                T.copy(c, out)

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    with pytest.raises((ValueError, NotImplementedError), match="accumulat|materializ|T.clear|GEMM"):
        lower_tenstorrent_ir(tvm.IRModule({"main": invalid}), target)


@pytest.mark.parametrize(
    "fault", ["release", "pack", "slot", "stage", "inner_k", "packer", "width", "pack_count", "swapped_operands", "swapped_bindings"]
)
def test_reject_corrupt_ttkernel(monkeypatch, fault):
    pytest.importorskip("ttl")
    from ttl import ir
    from ttl.dialects import ttkernel

    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = {op.operation.name: op for op in func.body.blocks[0].operations}
            outer = ops["scf.for"]
            inner = next(op for op in outer.body.operations if op.operation.name == "scf.for")
            mm = next(op for op in inner.body.operations if op.operation.name == "ttkernel.matmul_block")
            pack = ops["ttkernel.pack_tile_block"]
            with ir.InsertionPoint(mm):
                if fault == "release":
                    ttkernel.tile_regs_release()
                elif fault == "pack":
                    ttkernel.pack_tile_block(*pack.operands)
                elif fault == "slot":
                    mm.operands[4] = inner.induction_variable
                elif fault == "stage":
                    outer.operands[1] = outer.operands[2]
                elif fault == "inner_k":
                    inner.operands[1] = inner.operands[2]
                elif fault == "packer":
                    ttkernel.pack_reconfig_l1_acc(mm.operands[6])
                elif fault == "width":
                    func.attributes["fp32_dest_acc_en"] = ir.BoolAttr.get(not plan.fp32)
                elif fault == "pack_count":
                    pack.operands[2] = outer.operands[2]
                elif fault == "swapped_operands":
                    mm.operands[0], mm.operands[1] = mm.operands[1], mm.operands[0]
                elif fault == "swapped_bindings":
                    # Same-sized panels. Even an internally consistent exchange
                    # of all uses must disagree with the recorded allocation.
                    a, b = mm.operands[0].owner, mm.operands[1].owner
                    a.attributes["arg_index"], b.attributes["arg_index"] = b.attributes["arg_index"], a.attributes["arg_index"]
            verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(monkeypatch, accum_dtype="float32")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize(
    "gx,gy,bm,bn,bk,stages", [(3, 2, 32, 32, 32, 1), (4, 1, 32, 64, 32, 8), (1, 4, 64, 32, 64, 2), (4, 4, 64, 64, 64, 4)]
)
def test_multicore_dst(monkeypatch, arch, schedule, gx, gy, bm, bn, bk, stages):
    options = dict(arch=arch, dm_schedule=schedule, core_m=gy, core_n=gx, block_m=bm, block_n=bn, block_k=bk, k_stages=stages)
    dst, _ = _lower(**options)
    default, _ = _lower(**options, gemm_accumulation="default")
    for symbol in ("main_ncrisc", "main_brisc"):
        tvm.ir.assert_structural_equal(dst[symbol], default[symbol], map_free_vars=True)
    cpp, cbs = _compile(monkeypatch, **options)
    assert len(cbs) == (3 if schedule == "row_col" else 3 + int(gx > 1) + int(gy > 1))
    assert cpp.count("tile_regs_acquire()") == cpp.count("tile_regs_release()") == 1
    assert cpp.count(".wait_front(") == cpp.count(".pop_front(") == 2
    assert cpp.count("pack_tile") == 1 and "copy_tile" not in cpp


def test_reject_overlapping_core_outputs():
    @T.prim_func
    def split_k(a: T.Tensor((32, 128), "bfloat16"), b: T.Tensor((128, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        T.func_attr({"tt.gemm_accumulation": "dst"})
        with T.Kernel(2, 1, threads=1) as (x, y):
            lhs = T.alloc_shared((32, 32), "bfloat16")
            rhs = T.alloc_shared((32, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "bfloat16")
            T.clear(acc)
            for k in T.serial(2):
                offset = x * 64 + k * 32
                T.copy(a[:, offset : offset + 32], lhs)
                T.copy(b[offset : offset + 32, :], rhs)
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, out)

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    with pytest.raises(ValueError, match="Split-K|overlap"):
        lower_tenstorrent_ir(tvm.IRModule({"main": split_k}), target)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("storage", ["bfloat16", "float32"])
@pytest.mark.parametrize("stages", [1, 2, 4, 8, 16, 32])
def test_full_k_fp32(monkeypatch, arch, schedule, storage, stages):
    options = dict(arch=arch, dm_schedule=schedule, input_dtype=storage, accum_dtype="float32", k_stages=stages)
    cpp, cbs = _compile(monkeypatch, core_m=2, core_n=3, **options)
    assert all(cb.data_format == storage for cb in cbs)
    assert cpp.count("pack_tile") == cpp.count("tile_regs_acquire()") == cpp.count("tile_regs_release()") == 1
    assert "copy_tile" not in cpp and "pack_reconfig_l1_acc" not in cpp


def test_default_full_k_fp32(monkeypatch):
    ttl_api = pytest.importorskip("ttl.ttl_api")
    device = _lower(input_dtype="float32", accum_dtype="float32", gemm_accumulation="default", k_stages=1)
    artifact = codegen.build_ttl_without_compile(*device)
    assert artifact.metadata.dst_gemm is None
    assert artifact.metadata.full_fp32_k_tiles == 2

    def inspect(module, *args, **kwargs):
        return ttl_api.ttkernel_to_cpp_by_name(module, "main_trisc")

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", inspect)
    assert "matmul_block(" in ttlang_adapter.compile_ttl_module(artifact)


@pytest.mark.parametrize("storage", ["bfloat16", "float32"])
def test_fp32_limits_and_policy(monkeypatch, storage):
    options = dict(input_dtype=storage, accum_dtype="float32")
    with pytest.raises(ValueError, match="requires 6 DST tiles, available 4"):
        _lower(**options, block_n=96)
    default = _lower(**options, gemm_accumulation="default")
    if storage == "bfloat16":
        with pytest.raises(NotImplementedError, match="matmul_full_fp32=required"):
            codegen.build_ttl_without_compile(*default)
    else:
        pytest.importorskip("ttl.ttl_api")
        artifact = codegen.build_ttl_without_compile(*default)
        assert artifact.metadata.dst_gemm is None
        assert artifact.metadata.full_fp32_k_tiles == 8
        with pytest.raises(NotImplementedError, match="all 8 K tiles in one FP32 DST matmul"):
            ttlang_adapter.compile_ttl_module(artifact)
    _compile(monkeypatch, **options, block_k=32, block_m=32, block_n=32)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("storage,accum", [("bfloat16", "bfloat16"), ("bfloat16", "float32"), ("float32", "float32")])
@pytest.mark.parametrize(
    "gx,gy,bm,bn,bk,stages",
    [(1, 1, 32, 64, 32, 2), (2, 2, 32, 32, 32, 1), (3, 2, 64, 32, 64, 4), (3, 2, 32, 64, 32, 16)],
)
def test_dst_reversed_panel_load_order(monkeypatch, arch, schedule, storage, accum, gx, gy, bm, bn, bk, stages):
    program = make_b_first_summa(
        core_m=gy,
        core_n=gx,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        k_stages=stages,
        input_dtype=storage,
        accum_dtype=accum,
        dm_schedule=schedule,
    )
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    cpp, _ = _compile(monkeypatch, device=(device, target))
    assert cpp.count("matmul_block(") == cpp.count("tile_regs_acquire()") == cpp.count("pack_tile") == 1
    assert "copy_tile" not in cpp


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
def test_dst_physical_cb_permutation(monkeypatch, schedule):
    pytest.importorskip("ttl.ttl_api")
    from ttl import ir

    bind = ttlang_adapter.bind_dst_gemm

    def permute(module, plan):
        # Simulate another allocator that rotates all physical indices. Keep
        # the logical IDs, allocation descriptors and DM bindings consistent.
        with module.context:
            attrs = module.operation.attributes
            allocations = attrs["ttl.dfb_allocations"]

            def rotate(index):
                return ir.IntegerAttr.get(index.type, (int(index) + 1) % len(allocations))

            updated = []
            for entry in allocations:
                fields = {attr.name: attr.attr for attr in entry}
                fields["dfb_index"] = rotate(fields["dfb_index"])
                updated.append(ir.DictAttr.get(fields))
            attrs["ttl.dfb_allocations"] = ir.ArrayAttr.get(updated[-1:] + updated[:-1])
            for func in module.body.operations:
                for op in func.body.blocks[0].operations:
                    if op.operation.name == "ttl.bind_cb":
                        op.attributes["cb_index"] = rotate(op.attributes["cb_index"])
            return bind(module, plan)

    monkeypatch.setattr(ttlang_adapter, "bind_dst_gemm", permute)
    cpp, _ = _compile(monkeypatch, core_m=2, core_n=2, block_m=32, dm_schedule=schedule)
    assert "matmul_block(" in cpp
