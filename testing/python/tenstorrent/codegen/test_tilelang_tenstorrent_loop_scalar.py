"""A structured loop index cannot be materialized by a constant tile fill."""

import importlib.util

import pytest
from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION

from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase5_pipeline import make_pipeline


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("start", [0, 4])
def test_loop_scalar_in_tile_expression_reports_source(arch, start):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    program = make_pipeline(stages=3, extent=5, start=start)
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)

    with pytest.raises(NotImplementedError, match=r"loop variable 'k'.*ttl\.fill requires a compile-time constant") as exc:
        codegen.build_ttl_without_compile(device, target)
    assert str(program.span.source_name.name) in str(exc.value)
    assert f":{program.span.line}:" in str(exc.value)
