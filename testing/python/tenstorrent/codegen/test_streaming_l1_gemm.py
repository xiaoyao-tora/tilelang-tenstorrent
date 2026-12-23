"""Stream full K panels through subblocks larger than a single DST lifetime."""

from pathlib import Path

import numpy as np
import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.dst_summa import make_b_first_summa
from testing.python.tenstorrent._support.numeric import compile_numeric, serial_gemm, streaming_inputs
from testing.python.tenstorrent._support.reference import interpret
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, ttlang_adapter
from tilelang.tenstorrent.ttl_codegen.artifact import build_module_metadata


def _lower(program):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target), target


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "storage,accum,output",
    [
        ("bfloat16", "bfloat16", "bfloat16"),
        ("float32", "float32", "float32"),
        ("bfloat16", "float32", "bfloat16"),
        ("bfloat16", "float32", "float32"),
    ],
)
@pytest.mark.parametrize("m,n,panel,stages", [(96, 96, 32, 3), (64, 160, 64, 4), (160, 160, 32, 1)])
def test_streaming_subblocks(arch, storage, accum, output, m, n, panel, stages):
    program = serial_gemm(output, stages, m=m, n=n, panel=panel, storage=storage, accum=accum)
    artifact, adapter = compile_numeric(program, arch)
    plan = artifact.metadata.dst_gemm
    assert plan.use_l1 and plan.slots == m * n // 1024 and plan.stages == stages and plan.k == panel // 32
    assert plan.private_partial == (accum != output)
    source = str(artifact)
    if storage == accum:
        assert "ttl.matmul" in source and "{accumulate}" in source
    else:
        assert "ttl.l1_acc_loop" in source and source.count("ttl.tile_store") == plan.slots
        assert "ttl.typecast" not in source.split("ttl.l1_acc_loop")[0]
    package = adapter.compiled_kernel
    (path,) = (path for path, kind in package.kernel_paths if kind == "compute")
    cpp = Path(path).read_text()
    assert cpp.count("pack_reconfig_l1_acc") == 3
    assert cpp.index("pack_reconfig_l1_acc") < cpp.index("matmul_block(") < cpp.index("pack_tile<true>")
    assert cpp.rindex("pack_reconfig_l1_acc") > cpp.index(".push_back(")
    assert ("typecast_tile_init" in cpp) == plan.private_partial
    if plan.private_partial:
        assert cpp.rindex("pack_reconfig_l1_acc") < cpp.index("init_sfpu(") < cpp.index("typecast_tile_init")
        if arch == "wormhole_b0":
            assert cpp.rindex("pack_reconfig_l1_acc") < cpp.index("pack_reconfig_data_format") < cpp.index("init_sfpu(")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("fmt", ["bfp_bf8", "bfp_bf4"])
def test_streaming_compressed_panels_keep_generic_lowering(arch, fmt):
    @T.prim_func
    def main(A: T.Tensor((96, 96), "bfloat16"), B: T.Tensor((96, 96), "bfloat16"), C: T.Tensor((96, 96), "bfloat16")):
        T.annotate_storage_format({A: fmt, B: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((96, 32), "bfloat16", annotations={"tt.storage_format": fmt})
            b = T.alloc_shared((32, 96), "bfloat16", annotations={"tt.storage_format": fmt})
            acc = T.alloc_fragment((96, 96), "bfloat16")
            T.clear(acc)
            for k in T.serial(3):
                T.copy(A[:, k * 32 : k * 32 + 32], a)
                T.copy(B[k * 32 : k * 32 + 32, :], b)
                T.gemm(a, b, acc, clear_accum=False)
            T.copy(acc, C)

    artifact, _ = compile_numeric(main, arch)
    assert artifact.metadata.dst_gemm is None
    assert "ttl.matmul" in str(artifact) and "{accumulate}" not in str(artifact)


@pytest.mark.parametrize("output", ["bfloat16", "float32"])
def test_streaming_precision_and_budget(output):
    device, _ = _lower(serial_gemm(output, m=96, n=96))
    x, y = streaming_inputs()
    expected = (x.float() @ y.float()).numpy()
    assert (x[:, :64].float() @ y[:64].float()).bfloat16().eq(4096).all()
    for seed in range(3):
        actual, _ = interpret(device, [x.float().numpy(), y.float().numpy(), np.full_like(expected, np.nan)], seed=seed)
        np.testing.assert_array_equal(actual[-1], expected)
    payload = sum(
        int(g.block_count) * int(np.prod(list(map(int, g.block_shape_in_tiles)))) * (4096 if str(g.element_dtype) == "float32" else 2048)
        for g in device.attrs["tt.dfb_storage_groups"]
    )
    budget = payload + (9 * 4096 if output == "bfloat16" else 0)
    assert build_module_metadata(device.with_attr("tt.l1_capacity_bytes", budget)).dst_gemm.use_l1
    with pytest.raises(ValueError, match="L1 logical payload lower bound.*exceeds"):
        build_module_metadata(device.with_attr("tt.l1_capacity_bytes", budget - 1))


@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.parametrize("reverse", [True, False])
def test_multicore_l1(monkeypatch, schedule, reverse):
    api = pytest.importorskip("ttl.ttl_api")
    factory = make_b_first_summa if reverse else make_summa
    program = factory(
        core_m=2,
        core_n=2,
        block_m=96,
        block_n=96,
        block_k=64,
        k_stages=3,
        input_dtype="bfloat16",
        accum_dtype="float32",
        dm_schedule=schedule,
    ).with_attr("tt.gemm_accumulation", "default")
    artifact = codegen.build_ttl_without_compile(*_lower(program))
    plan = artifact.metadata.dst_gemm
    assert plan.private_partial and plan.stages == 3
    # Reversing DMA order changes the DFB IDs, while TRISC still computes A @ B.
    assert (plan.lhs > plan.rhs) == reverse
    monkeypatch.setattr(api, "_compile_ttnn_kernel", lambda *args, **kwargs: None)
    ttlang_adapter.compile_ttl_module(artifact)


@pytest.mark.parametrize("options", [{"maximize_dst": False}, {"use_block_matmul": False}, {"subblock_sync": True}])
def test_incompatible_packer_options(options):
    compiler = pytest.importorskip("ttl.compiler_options")
    program = serial_gemm("float32", m=96, n=96, storage="float32")
    artifact = codegen.build_ttl_without_compile(*_lower(program))
    with pytest.raises(ValueError, match="Packer L1 GEMM requires"):
        ttlang_adapter.compile_ttl_module(artifact, compiler_options=compiler.CompilerOptions(**options))


@pytest.mark.parametrize(
    "fault",
    ["enable", "reset", "guard", "stage", "inner_k", "offset", "panel", "extra_pack", "format", "fence", "narrow", "subblocks", "relative"],
)
def test_reject_corrupt_l1(monkeypatch, fault):
    pytest.importorskip("ttl")
    from ttl import ir
    from ttl.dialects import ttkernel

    if fault in ("subblocks", "relative"):
        program = serial_gemm("float32", m=64, n=160, panel=64, storage="float32")
    else:
        program = serial_gemm("bfloat16", m=96, n=96, panel=64)
    artifact = codegen.build_ttl_without_compile(*_lower(program))
    verify = ttlang_adapter.verify_dst_gemm

    def corrupt(api, module, plan):
        with module.context, ir.Location.unknown(module.context):
            func = next(f for f in module.body.operations if f.attributes["sym_name"].value == plan.symbol)
            ops = {}

            def collect(op):
                ops.setdefault(op.name, []).append(op)
                return ir.WalkResult.ADVANCE

            func.operation.walk(collect, ir.WalkOrder.PRE_ORDER)
            disable, enable, reset = ops["ttkernel.pack_reconfig_l1_acc"]
            outer, inner = ops["scf.for"][:2]
            mm = ops["ttkernel.matmul_block"][0]
            pack = ops["ttkernel.pack_tile"][0]
            if fault == "enable":
                enable.operands[0] = disable.operands[0]
            elif fault == "reset":
                reset.erase()
            elif fault == "guard":
                ops["arith.cmpi"][0].operands[1] = outer.operands[2]
            elif fault == "stage":
                outer.operands[1] = outer.operands[2]
            elif fault in ("inner_k", "subblocks"):
                inner.operands[1] = inner.operands[2]
            elif fault == "relative":
                pack.attributes["out_of_order"] = ir.BoolAttr.get(False)
            elif fault == "offset":
                pack.operands[2] = outer.operands[2]
            elif fault == "panel":
                mm.operands[3] = mm.operands[2]
            elif fault == "extra_pack":
                with ir.InsertionPoint(pack):
                    ttkernel.pack_tile_block(*pack.operands)
            elif fault == "format":
                func.attributes["fp32_dest_acc_en"] = ir.BoolAttr.get(False)
            elif fault == "fence":
                ops["ttkernel.pack_reconfig_data_format"][0].erase()
            elif fault == "narrow":
                ops["ttkernel.copy_tile"][0].operands[1] = outer.operands[2]
            verify(api, module, plan)

    monkeypatch.setattr(ttlang_adapter, "verify_dst_gemm", corrupt)
    with pytest.raises(RuntimeError, match="TTKernel DST GEMM verification failed"):
        ttlang_adapter.compile_ttl_module(artifact)
