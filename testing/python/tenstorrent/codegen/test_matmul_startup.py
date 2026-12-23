"""Check the actual TT-Metal calls after the final TT-Lang lowering."""

from pathlib import Path
import re

import pytest

from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent._support.numeric import mixed_gemm_program, serial_gemm
from testing.python.tenstorrent.hardware.utils import compile_kernel
from testing.python.tenstorrent.workloads import get_workload


def _compute(program, arch):
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    package = compile_kernel(program, arch).adapter.compiled_kernel
    (cpp,) = (Path(p).read_text() for p, kind in package.kernel_paths if kind == "compute")
    assert cpp.count("compute_kernel_hw_startup<") == 1
    start = cpp.index("compute_kernel_hw_startup<SrcOrder::Reverse>(")
    assert not any(op in cpp[:start] for op in ("for (", "if (", "matmul_block_init(", "init_sfpu(", "tile_regs_acquire()"))
    return cpp


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("kind", ["resident", "full", "stream", "summa"])
def test_single_startup_across_subblocks(arch, kind):
    if kind == "resident":
        program, products = serial_gemm("bfloat16"), 1
    elif kind == "full":
        program, products = mixed_gemm_program(96), 3
    elif kind == "stream":
        program, products = serial_gemm("bfloat16", m=64, n=160, panel=64), 4
    else:
        program = make_summa(core_m=2, core_n=2, block_m=256, block_n=256, block_k=64, k_stages=3, dm_schedule="row_col")
        products = 16
    cpp = _compute(program, arch)
    assert cpp.count("matmul_block(") == products
    assert cpp.count("matmul_block_init(") >= products
    assert "reconfig_full_operand" not in cpp


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("fused", [False, True])
def test_loop_reconfigures_operands_without_restarting(arch, fused):
    # A transposed RHS exercises the generic loop-carried CB path even
    # when small native BF16 reductions default to resident DST.
    program = get_workload("flash_attention.mixed").build() if fused else serial_gemm("bfloat16", accum="bfloat16", transpose_rhs=True)
    cpp = _compute(program, arch)
    assert cpp.index("init_sfpu(") < cpp.index("for (") < cpp.index("reconfig_full_operand")
    # The reconfiguration must target the physical inputs of the next MM
    # and its actual output. QK and PV use different triples in the same loop.
    triples = re.findall(
        r"reconfig_full_operand<SrcOrder::Reverse>\(([^,]+), ([^;]+)\);\s*"
        r"pack_reconfig_data_format<true>\(([^;]+)\);\s*matmul_block_init\(\1, \2,",
        cpp,
    )
    assert len(set(triples)) == len(triples) == (2 if fused else 1)
    for _, _, output in triples:
        assert re.search(r"pack_tile(?:_block|<true>)?\([^,]+, " + re.escape(output) + r",", cpp)


def test_fence_last_product_before_narrowing_an_earlier_result():
    cpp = _compute(get_workload("norm_qkv_projection.default").build(), "wormhole_b0")
    # Three FP32 results are published before the first BF16 conversion.
    # The pending pack belongs to V, while the next read is from Q.
    tail = cpp[cpp.rindex("matmul_block(") :]
    last_pack = re.search(r"pack_tile_block\([^,]+, ([^,]+),", tail)
    narrow = re.search(r"init_sfpu\(([^,]+), (get_compile_time_arg_val\(\d+\))\);", tail)
    assert last_pack and narrow and last_pack[1] != narrow[1]
    assert tail[: narrow.start()].rstrip().endswith(f"pack_reconfig_data_format({narrow[2]});")


def test_reject_unknown_startup_order(monkeypatch):
    pytest.importorskip("ttl")
    from tilelang.tenstorrent import ttlang_adapter
    from tilelang.tenstorrent.ttkernel_passes import _compute_calls
    from testing.python.tenstorrent.codegen.test_tilelang_tenstorrent_block_gemm import _build

    normalize = ttlang_adapter.normalize_matmul_startup

    def corrupt(function, ir):
        starts = [op for op, name in _compute_calls(function, ir) if name == "compute_kernel_hw_startup"]
        assert len(starts) == 3
        del starts[-1].attributes["template_args"]
        normalize(function, ir)

    monkeypatch.setattr(ttlang_adapter, "normalize_matmul_startup", corrupt)
    with pytest.raises(RuntimeError, match="startup signature"):
        ttlang_adapter.compile_ttl_module(_build(mixed_gemm_program(96)))
