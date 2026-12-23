"""Pipe schedule budgets count static events at a single logical Core."""

import importlib.util

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, device_ir as D, language as T, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen import records
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import point_transfer


@pytest.fixture(scope="module")
def compiler():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


def _broadcast(width, rounds):
    @T.prim_func
    def main(A: T.Tensor((32 * rounds, 32), "float32"), C: T.Tensor((32 * rounds * width, 32), "float32")):
        with T.Kernel(width, 1, threads=1) as (x, _y):
            src = T.alloc_shared((32, 32), "float32")
            dst = T.alloc_shared((32, 32), "float32")
            for i in T.serial(rounds):
                if x == 0:
                    T.copy(A[i * 32 : (i + 1) * 32, :], src)
                T.comm.broadcast(src=src, dst=dst, src_core=(0, 0), dst_cores=T.comm.CoreRange((0, 0), (width, 1)))
                row = (i * width + x) * 32
                T.copy(dst, C[row : row + 32, :])

    return main


def _net(net, count, source, begin, end):
    return tuple(records.ResolvedPipeRecord(net, i, source, begin, end, "collective") for i in range(count))


@pytest.mark.parametrize("outbound", [1, 2, 3])
def test_schedule_peak_counts_overlapping_domains_across_nets(outbound):
    # The hot Core has 2047 receive post/wait pairs plus its own sends.
    # The two receiver domains overlap but meet the last net at a boundary.
    nets = {
        0: _net(0, 1024, (0, 0), (1, 1), (4, 3)),
        1: _net(1, 1023, (0, 0), (2, 2), (5, 4)),
        2: _net(2, outbound, (3, 2), (5, 2), (6, 4)),
    }
    events = 4094 + outbound
    if events > 4096:
        with pytest.raises(NotImplementedError, match="4097.*core_x=3, core_y=2.*4096"):
            records.check_pipe_schedule_budget(nets)
    else:
        assert records.check_pipe_schedule_budget(nets) == events


def test_disjoint_receivers_can_exceed_4096_records_in_total():
    nets = {i: _net(i, 1024, (0, i), (1, i), (33, i + 1)) for i in range(5)}
    assert records.check_pipe_schedule_budget(nets) == 2048


def test_formation_has_a_separate_record_domain_per_collective_site():
    from testing.python.tenstorrent._support.collective_cases import make_collective

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})

    def lower(width):
        program = make_collective("all_gather", "grid", 1, nx=width, ny=1)
        return lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)

    # Consecutive direct all-to-all sizes straddle Formation's 1024 records
    # per site even though each Core is far below its own event limit.
    nets = records.resolve_transport_records(lower(32))
    assert len(nets[0]) == 32 * 31
    assert records.check_pipe_schedule_budget(nets) == 3 * 31
    with pytest.raises(NotImplementedError, match="record domain for site 0"):
        lower(33)


def test_impossible_grid_budget_fails_before_column_decoding(monkeypatch):
    from testing.python.tenstorrent.device_ir.test_tilelang_tenstorrent_transfer_occurrences import same_endpoints

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": same_endpoints}), target)

    def unexpected(*_args):
        pytest.fail("decoded compact transport columns before checking the aggregate event bound")

    # Two unicast records require at least six static events across two nodes.
    monkeypatch.setattr(records, "_MAX_PIPE_EVENTS_PER_NODE", 2)
    monkeypatch.setattr(records, "_column_values", unexpected)
    with pytest.raises(NotImplementedError, match="2 static Pipe records cannot fit the 2x1 launch grid"):
        records.resolve_transport_records(device)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_repeated_multicast_keeps_one_record_and_two_callbacks(monkeypatch, compiler, arch):
    from ttl.passmanager import PassManager

    def unexpected(*_args, **_kwargs):
        pytest.fail("production transport emission expanded the diagnostic tables")

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    monkeypatch.setattr(D, "expand_current_device_tables", unexpected)
    for width, rounds in [(2, 1), (2, 1024), (16, 1024)]:
        device = lower_tenstorrent_ir(tvm.IRModule({"main": _broadcast(width, rounds)}), target)
        nets = records.resolve_transport_records(device)
        assert len(nets) == len(nets[0]) == 1
        assert nets[0][0].destination_end == (width, 1)
        # The source is also a receiver and therefore contributes three events.
        assert records.check_pipe_schedule_budget(nets) == 3
        artifact = codegen.build_ttl_without_compile(device, target)
        source = artifact.inspect_source()
        assert source.count("ttl.pipenet_foreach_src") == source.count("ttl.pipenet_foreach_dst") == 1
        assert source.count("ttl.copy") == 4
        assert source.count("func.func") == source.count("scf.for") == 3
        with artifact.context:
            manager = PassManager.parse("builtin.module(ttl-verify-pipenet-guards,ttl-verify-pipenet-schedule)", context=artifact.context)
            manager.run(artifact.operation)

    # Exercise the transactional emitter with the same Lower-verified input.
    with monkeypatch.context() as patch:
        patch.setattr(records, "_MAX_PIPE_EVENTS_PER_NODE", 2)
        with pytest.raises(NotImplementedError, match="3.*core_x=0, core_y=0.*2"):
            codegen.build_ttl_without_compile(device, target)
    assert codegen.build_ttl_without_compile(device, target).operation.verify()


def test_pinned_schedule_budget_matches_receiver_post_wait_pairs(compiler):
    from ttl.passmanager import PassManager

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": point_transfer}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        callbacks = []

        def collect(op):
            if op.name in ("ttl.pipenet_foreach_src", "ttl.pipenet_foreach_dst"):
                callbacks.append(op)
            return compiler.ir.WalkResult.ADVANCE

        artifact.operation.walk(collect)
        assert len(callbacks) == 2

        # Only the TT-Lang schedule verifier is under test here. Add independent
        # net IDs directly in TTL to bypass Lower's smaller communication-site domain.
        def add_transfers(net_ids):
            for op in callbacks:
                pipe = compiler.ttl.PipeNetRecordsAttr.maybe_downcast(op.attributes["records"]).pipes[0]
                for net_id in net_ids:
                    clone = op.clone(ip=compiler.ir.InsertionPoint.after(op))
                    clone.attributes["records"] = compiler.ttl.PipeNetRecordsAttr.get(
                        artifact.context, net_id, pipe_net_name=f"test_{net_id}", pipes=[pipe]
                    )

        manager = PassManager.parse("builtin.module(ttl-verify-pipenet-guards,ttl-verify-pipenet-schedule)", context=artifact.context)
        add_transfers(range(1, 2048))
        assert artifact.operation.verify()
        manager.run(artifact.operation)
        add_transfers([2048])
        assert artifact.operation.verify()
        with pytest.raises(compiler.ir.MLIRError, match="more than 4096 pipe events at core_x=1, core_y=0"):
            manager.run(artifact.operation)
