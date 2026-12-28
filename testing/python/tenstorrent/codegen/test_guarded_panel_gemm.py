"""Check panel lifetimes and full-K accumulation inside guarded core work."""

import hashlib
from types import SimpleNamespace

import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent import ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.module import emit_ttl

BF = "bfloat16"


def _program(stages, panel, width, *, subtract=False):
    depth = stages * panel

    @T.prim_func
    def main(A: T.Tensor((64, depth), BF), B: T.Tensor((depth, width), BF), C: T.Tensor((32, width), BF)):
        with T.Kernel(2, 1, threads=1) as (x, _):
            a = T.alloc_shared((32, panel), BF)
            b = T.alloc_shared((panel, width), BF)
            acc = T.alloc_fragment((32, width), "float32")
            local = T.alloc_shared((32, width), BF)
            peer = T.alloc_shared((32, width), BF)
            result = T.alloc_shared((32, width), BF)
            T.clear(acc)
            for stage in T.serial(stages):
                k = stage * panel
                T.copy(A[x * 32 : x * 32 + 32, k : k + panel], a)
                T.copy(B[k : k + panel, :], b)
                T.gemm(a, b, acc, clear_accum=False)
            T.copy(acc, local)
            T.comm.transfer(src=local, dst=peer, src_core=(1, 0), dst_cores=(0, 0))
            if x == 0:
                if subtract:
                    for i, j in T.Tiles(result):
                        result[i, j] = peer[i, j] - local[i, j]
                else:
                    for i, j in T.Tiles(result):
                        result[i, j] = local[i, j] + peer[i, j]
                T.copy(result, C)

    return main


def _build(stages=3, panel=64, width=64, arch="wormhole_b0", *, subtract=False):
    pytest.importorskip("ttl")
    mod = lower_and_roundtrip(_program(stages, panel, width, subtract=subtract), symbol="main", arch=arch)
    return emit_ttl(mod.restored_tirx)


def _compile(artifact, monkeypatch):
    api = pytest.importorskip("ttl.ttl_api")
    sources = []

    def capture(module, *args, **kwargs):
        sources.append(api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(api, "_compile_ttnn_kernel", capture)
    ttlang_adapter.compile_ttl_module(artifact)
    return sources[0]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("stages,panel,width", [(2, 32, 32), (3, 64, 64), (4, 32, 128)])
def test_resident_panel_product(stages, panel, width, arch, monkeypatch):
    artifact = _build(stages, panel, width, arch)
    blocks = artifact.metadata.dst_gemm.blocks
    assert len(blocks) == 2
    for block in blocks:
        assert block.stages == stages and block.k * block.stages == stages * panel // 32
        assert set(block.waits) == set(block.releases) == {block.lhs, block.rhs}
    cpp = _compile(artifact, monkeypatch)
    assert cpp.count("matmul_block(") == 2
    assert "llk_pack_reconfig_l1_acc" not in cpp
    if arch == "wormhole_b0":
        for section in cpp.split("matmul_block(")[1:]:
            assert section.index(".pop_front(") < section.index("tile_regs_commit()")
            assert section.count("typecast_tile<") == width // 32
            if width == 32:
                # Single-tile pack has a separate, verified conversion section.
                assert section.index("pack_tile<true>") < section.index("copy_tile(") < section.index("typecast_tile<")
            else:
                assert section.index("typecast_tile<") < section.index("tile_regs_commit()")


@pytest.mark.parametrize("fault", ["stages", "wait", "release", "inner_k", "short_init"])
def test_reject_incomplete_panel_schedule(monkeypatch, fault):
    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
        branch = next(op for op in func.body.blocks[0].operations if op.operation.name == "scf.if")
        loop = next(op for op in branch.then_block.operations if op.operation.name == "scf.for")
        if fault == "short_init":
            init = next(op for op in branch.then_block.operations if op.operation.name == "ttkernel.mm_block_init_short")
            init.operands[0] = init.operands[1]
        elif fault in ("wait", "release"):
            name = "ttkernel.cb_wait_front" if fault == "wait" else "ttkernel.cb_pop_front"
            first, second = [op for op in loop.body.operations if op.operation.name == name]
            second.operands[0] = first.operands[0]
        else:
            if fault == "inner_k":
                loop = next(op for op in loop.body.operations if op.operation.name == "scf.for")
            loop.operands[1] = loop.operands[2]
        verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        _compile(_build(), monkeypatch)


def test_large_panel_reduction_requires_another_schedule():
    with pytest.raises(NotImplementedError, match="matmul_full_fp32"):
        _build(width=160)


@pytest.mark.parametrize(
    "arch,enabled,width,slots",
    [
        ("wormhole_b0", True, 64, 2),
        ("wormhole_b0", True, 96, 3),
        ("wormhole_b0", True, 128, 4),
        ("wormhole_b0", True, 32, 0),
        ("wormhole_b0", False, 128, 0),
        ("blackhole", True, 128, 0),
    ],
)
def test_replay_only_verified_narrowing(arch, enabled, width, slots, monkeypatch):
    monkeypatch.setattr(ttlang_adapter, "_has_wormhole_replay", lambda: enabled)
    cpp = _compile(_build(width=width, arch=arch), monkeypatch)
    if not slots:
        assert "TTI_REPLAY" not in cpp
        assert cpp.count("typecast_tile<") == 2 * (width // 32)
        return
    assert cpp.count("TTI_REPLAY(0, 7, 0, 1)") == 2
    for section in cpp.split("matmul_block(")[1:]:
        before, body = section.split("#if defined(TRISC_MATH) && defined(TTI_REPLAY)")
        assert before.index(".pop_front(") < before.index("typecast_tile_init<")
        fast, fallback = body.split("#else")
        assert fast.index("SFPLOADI_MOD0_SHORT, 0xfff0") < fast.index("TTI_REPLAY(0, 7, 0, 1)")
        record = fast.split("TTI_REPLAY(0, 7, 0, 1);")[1].split("const auto round_face")[0]
        assert record.count("TTI_") == 7 and record.count("TTI_SFPLOAD(") == 1
        assert "TTI_SFPSHFT2(1, 2, 0, sfpi::SFPSHFT2_MOD1_SHFT_LREG)" in record
        assert record.index("TTI_SFPAND(0, 14, 1, 0)") < record.index("TTI_SFPSTORE(1, InstrModLoadStore::FP32")
        assert "TTI_REPLAY(0, 7, 0, 0)" in fast
        assert fast.count("_llk_math_eltwise_unary_sfpu_params_(") == slots
        for slot in range(slots):
            assert fast.count(f"(round_face, {slot}, VectorMode::RC)") == 1
        assert fallback.count("typecast_tile<") == slots
        assert fallback.index("#endif") < fallback.index("tile_regs_commit()") < fallback.index("pack_tile_block(")


def test_replay_rejects_unverified_slot_order(monkeypatch):
    fold = ttlang_adapter.fold_guarded_narrowing

    def swapped_slot(api, module, plan):
        func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
        branch = next(op for op in func.body.blocks[0].operations if op.operation.name == "scf.if")
        a, b = [op for op in branch.then_block.operations if op.operation.name == "ttkernel.typecast_tile"]
        a.operands[0] = b.operands[0]
        return fold(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "fold_guarded_narrowing", swapped_slot)
    monkeypatch.setattr(ttlang_adapter, "_has_wormhole_replay", lambda: True)
    cpp = _compile(_build(), monkeypatch)
    _, first, second = cpp.split("matmul_block(")
    assert "TTI_REPLAY" not in first and "copy_tile(" in first
    assert "TTI_REPLAY" in second and "copy_tile(" not in second


def test_replay_requires_matching_llk(tmp_path, monkeypatch):
    for key in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ttlang_adapter, "_package_version", lambda name: "0.77.0")
    spec = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(ttlang_adapter.importlib.util, "find_spec", lambda name: spec)
    path = tmp_path / ttlang_adapter._CAST_HEADER
    monkeypatch.setattr(ttlang_adapter, "_CAST_DIGEST", hashlib.sha256(b"known").hexdigest())
    assert not ttlang_adapter._has_wormhole_replay()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"known")
    assert not ttlang_adapter._has_wormhole_replay()
    monkeypatch.setattr(ttlang_adapter, "_CAST_API_HEADERS", {"ops.h": hashlib.sha256(b"ops").hexdigest()})
    (tmp_path / "ops.h").write_bytes(b"ops")
    assert ttlang_adapter._has_wormhole_replay()
    for key in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"):
        monkeypatch.setenv(key, str(tmp_path))
        assert not ttlang_adapter._has_wormhole_replay()
        monkeypatch.delenv(key)
    path.write_bytes(b"changed")
    assert not ttlang_adapter._has_wormhole_replay()


def test_replay_changes_program_hash(monkeypatch):
    artifact = _build()
    monkeypatch.setattr(ttlang_adapter, "_has_wormhole_replay", lambda: True)
    optimized = ttlang_adapter.stable_program_hash(artifact)
    monkeypatch.setattr(ttlang_adapter, "_has_wormhole_replay", lambda: False)
    assert optimized != ttlang_adapter.stable_program_hash(artifact)


@pytest.mark.parametrize("width", [64, 96, 128])
@pytest.mark.parametrize("subtract", [False, True])
def test_binary_init_preserves_synchronization(width, subtract, monkeypatch):
    cpp = _compile(_build(width=width, subtract=subtract), monkeypatch)
    binary = "sub_tiles" if subtract else "add_tiles"
    assert cpp.count("matmul_block_init(") == 2
    assert "binary_op_init_common(" not in cpp
    assert cpp.count(f"{binary}(") == width // 32
    before, after = cpp.split(f"{binary}_init(")
    assert before.index("tile_regs_release()") < before.index(".push_back(")
    waits, result = after.split(f"{binary}(", 1)
    assert waits.count(".wait_front(") == 2
    assert waits.rindex(".wait_front(") < waits.index(".reserve_back(") < waits.index("tile_regs_acquire()")
    assert result.index("tile_regs_commit()") < result.index("tile_regs_wait()") < result.index("pack_tile_block(")
    assert result.index("tile_regs_release()") < result.index(".pop_front(") < result.index(".push_back(")


@pytest.mark.parametrize("arch,width", [("blackhole", 128), ("wormhole_b0", 32)])
def test_other_schedules_keep_original_init(arch, width, monkeypatch):
    cpp = _compile(_build(width=width, arch=arch), monkeypatch)
    assert cpp.count("matmul_block_init(") == 4
    assert "binary_op_init_common(" in cpp


@pytest.mark.parametrize("fault", ["format", "shape", "slot", "init_order", "pack"])
def test_binary_config_reuse_requires_a_complete_match(monkeypatch, fault):
    from tilelang.tenstorrent.ttl_codegen import verify_dst

    reuse = verify_dst._reuse_binary_config

    def mismatch(seq, output, slots, configs):
        if seq.name != "ttkernel.cb_wait_front":
            return
        tail = seq.ops[seq.pos :]
        common = next(op for op in tail if op.name == "ttkernel.binary_op_init_common")
        lhs, rhs, dst = common.operands
        if fault in ("format", "shape"):
            index = int(dst.owner.attributes["arg_index"])
            cfg = SimpleNamespace(
                data_format="float32" if fault == "format" else BF, tile=(16, 32) if fault == "shape" else (32, 32), num_tiles=slots
            )
            configs = {**configs, index: cfg}
        elif fault == "init_order":
            op = next(op for op in tail if op.name == "ttkernel.add_tiles_init")
            op.operands[0], op.operands[1] = rhs, lhs
        elif fault == "slot":
            first, second = [op for op in tail if op.name == "ttkernel.add_tiles"]
            second.operands[4] = first.operands[4]
        else:
            op = next(op for op in tail if op.name == "ttkernel.pack_tile_block")
            op.operands[1] = lhs
        reuse(seq, output, slots, configs)

    monkeypatch.setattr(verify_dst, "_reuse_binary_config", mismatch)
    cpp = _compile(_build(), monkeypatch)
    assert "binary_op_init_common(" in cpp
    assert cpp.index("binary_op_init_common(") < cpp.index("add_tiles_init(")
    assert "copy_tile(" not in cpp and cpp.count("matmul_block_init(") == 2
