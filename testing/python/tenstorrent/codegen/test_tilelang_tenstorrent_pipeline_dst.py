"""Pipelined input panels with a single full-K DST lifetime."""

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata
from tvm import tirx


def _lower(arch, *, explicit=False, accum="float32", blocks=3, depth=2, start=0, policy="delayed", width=64):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": depth}

    @T.prim_func
    def program(
        a: T.Tensor((64, blocks * 32), "bfloat16"), b: T.Tensor((blocks * 32, width), "bfloat16"), out: T.Tensor((64, width), "bfloat16")
    ):
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((64, 32), "bfloat16", annotations=metadata)
            rhs = T.alloc_shared((32, width), "bfloat16", annotations=metadata)
            acc = T.alloc_fragment((64, width), accum)
            T.clear(acc)
            for k in T.Pipelined(start, start + blocks, num_stages=depth, annotations={"tt.pipeline_wait_policy": policy}):
                offset = (k - start) * 32
                T.copy(a[:, offset : offset + 32], lhs)
                T.copy(b[offset : offset + 32, :], rhs)
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, out)

    if explicit:
        program = program.with_attr("tt.gemm_accumulation", "dst")
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target), target


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("explicit,accum", [(False, "float32"), (True, "float32"), (False, "bfloat16"), (True, "bfloat16")])
@pytest.mark.parametrize("depth,blocks,start,policy", [(1, 3, 0, "delayed"), (3, 5, -2, "delayed"), (4, 1, 3, "conservative")])
def test_pipeline_dst(monkeypatch, arch, explicit, accum, depth, blocks, start, policy):
    api = pytest.importorskip("ttl.ttl_api")
    device, target = _lower(arch, explicit=explicit, accum=accum, depth=depth, blocks=blocks, start=start, policy=policy)
    artifact = codegen.build_ttl_without_compile(device, target)
    assert ("tt.gemm_accumulation" in device.attrs) == explicit
    plan = artifact.metadata.dst_gemm
    assert (plan.stages, plan.fp32, plan.slots) == (blocks, accum == "float32", 4)
    assert "ttl.compiler_allocated" not in artifact.inspect_source()

    captured = {}

    def inspect(module, *args, **kwargs):
        captured["cb"] = args[4]
        for slot in ("ncrisc", "trisc"):
            captured[slot] = api.ttkernel_to_cpp_by_name(module, f"main_{slot}")

    monkeypatch.setattr(api, "_compile_ttnn_kernel", inspect)
    ttlang_adapter.compile_ttl_module(artifact)
    assert sorted((cb.num_tiles, cb.block_count) for cb in captured["cb"]) == [(2, depth), (2, depth), (4, 1)]
    dma, compute = captured["ncrisc"], captured["trisc"]
    assert dma.count(".push_back(") == 2
    assert dma.rindex(".push_back(") < dma.index(".async_write(")
    assert compute.count("tile_regs_acquire()") == compute.count("tile_regs_release()") == compute.count("pack_tile") == 1
    assert compute.index("tile_regs_acquire()") < compute.index(".wait_front(") < compute.index("matmul_block(")
    assert compute.index("matmul_block(") < compute.rindex(".pop_front(") < compute.index("tile_regs_commit()")
    assert compute.index("tile_regs_wait()") < compute.index("pack_tile") < compute.index("tile_regs_release()")
    assert "copy_tile" not in compute and "pack_reconfig_l1_acc" not in compute


@pytest.mark.parametrize("width,use_l1", [(128, False), (160, True)])
def test_default_pipeline_uses_bf16_capacity(width, use_l1):
    device, _ = _lower("wormhole_b0", accum="bfloat16", width=width)
    plan = build_module_metadata(device).dst_gemm
    assert plan is not None and not plan.fp32 and plan.use_l1 == use_l1


def test_pipeline_dst_capacity():
    with pytest.raises(ValueError, match="requires 6 DST tiles, available 4"):
        _lower("wormhole_b0", explicit=True, width=96)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("depth,blocks,start,policy", [(3, 5, -2, "delayed"), (4, 1, 3, "conservative")])
def test_pipeline_packer_l1(monkeypatch, arch, depth, blocks, start, policy):
    api = pytest.importorskip("ttl.ttl_api")
    device, target = _lower(arch, width=96, depth=depth, blocks=blocks, start=start, policy=policy)
    artifact = codegen.build_ttl_without_compile(device, target)
    plan = artifact.metadata.dst_gemm
    assert plan.private_partial and plan.slots == 6 and plan.stages == blocks

    def inspect(module, *args, **kwargs):
        cbs = sorted((cb.data_format, cb.num_tiles, cb.block_count) for cb in args[4])
        assert cbs == [("bfloat16", 2, depth), ("bfloat16", 3, depth), ("bfloat16", 6, 1), ("float32", 6, 1)]
        cpp = api.ttkernel_to_cpp_by_name(module, "main_trisc")
        assert cpp.count("pack_reconfig_l1_acc") == 3

    monkeypatch.setattr(api, "_compile_ttnn_kernel", inspect)
    ttlang_adapter.compile_ttl_module(artifact)


@pytest.mark.parametrize("explicit,width", [(False, 64), (True, 64), (False, 96)])
def test_pipeline_dst_rechecks_dma_contract(explicit, width):
    device, _ = _lower("wormhole_b0", explicit=explicit, width=width)
    func = device["main_ncrisc"]

    def corrupt(loop):
        attrs = dict(loop.annotations)
        attrs["tt.pipeline_wait_policy"] = "conservative"
        return tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, loop.body, annotations=attrs)

    body = tirx.stmt_functor.ir_transform(func.body, None, corrupt, ["tirx.For"])
    device.update_func(device.get_global_var("main_ncrisc"), func.with_body(body))
    with pytest.raises(ValueError, match="pipeline loop contracts disagree"):
        build_module_metadata(device)
