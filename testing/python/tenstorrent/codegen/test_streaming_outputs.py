"""Check the selected streaming schedule and its physical TRISC transactions."""

import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent.e2e.gemm_variation.kernel import make_balanced_gemm
from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir, ttlang_adapter


def _compile(monkeypatch, program, arch):
    api = pytest.importorskip("ttl.ttl_api")
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(mod, target)
    captured = []

    def inspect(module, *args, **kwargs):
        captured.append(api.ttkernel_to_cpp_by_name(module, "main_trisc"))

    monkeypatch.setattr(api, "_compile_ttnn_kernel", inspect)
    ttlang_adapter.compile_ttl_module(artifact)
    (compute,) = captured
    return artifact.metadata.dst_gemm, compute


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("bn", [64, 128])
def test_small_bf16_matches_explicit_dst(monkeypatch, arch, schedule, bn):
    program = make_summa(core_m=2, core_n=2, block_m=64, block_n=bn, block_k=64, k_stages=4, accum_dtype="bfloat16", dm_schedule=schedule)
    plan, cpp = _compile(monkeypatch, program, arch)
    assert not plan.use_l1 and not plan.fp32
    assert cpp == _compile(monkeypatch, program.with_attr("tt.gemm_accumulation", "dst"), arch)[1]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("stages", [1, 3])
@pytest.mark.parametrize(
    "accum,bm,bn,resident",
    [
        ("bfloat16", 64, 128, True),
        ("bfloat16", 96, 96, False),
        ("float32", 64, 64, True),
        ("float32", 64, 96, False),
    ],
)
def test_nested_output_blocks(monkeypatch, arch, schedule, stages, accum, bm, bn, resident):
    program = make_balanced_gemm(bm * 4, bn * 6, 64 * stages, bm=bm, bn=bn, accum_dtype=accum, dm_schedule=schedule)
    plan, cpp = _compile(monkeypatch, program, arch)
    assert plan.output_loops == (2, 3) and plan.stages == stages
    assert plan.use_l1 != resident and plan.private_partial == (not resident and accum == "float32")
    assert "fill_tile(" not in cpp
    if resident:
        assert "llk_pack_reconfig_l1_acc" not in cpp and "copy_tile(" not in cpp
        assert cpp.count("tile_regs_acquire()") == cpp.count("pack_tile") == 1
    else:
        assert cpp.count("llk_pack_reconfig_l1_acc(") == 3


@pytest.mark.parametrize("bn,gx", [(256, 4), (128, 8)])
def test_balanced_large(monkeypatch, bn, gx):
    program = make_balanced_gemm(10240, 13312, 8192, bm=256, bn=bn, bk=256, grid_x=8, grid_y=8)
    plan, cpp = _compile(monkeypatch, program, "wormhole_b0")
    assert plan.output_loops == (5, 13) and plan.stages == 32 and plan.use_l1
    assert plan.n * 32 * gx * 13 == 13312
    assert "copy_tile(" not in cpp and "fill_tile(" not in cpp
