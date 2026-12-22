"""Compare loop-carried FIFOs before and after the pinned TT-Lang sync passes."""

from collections import defaultdict
import importlib.util

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen
from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.loop_cases import make_nested_fragment, make_retained_shared


def _integer(value):
    op = value.owner
    if op.name == "arith.addi":
        return sum(_integer(v) for v in op.operands)
    assert op.name == "arith.constant"
    return int(op.attributes["value"])


def _snapshot(artifact):
    """Collect logical indices and per-iteration events before physical allocation."""
    compute = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_trisc"))
    private, user = {}, {}
    events = defaultdict(list)

    def visit(block, depth):
        for child in block.operations:
            op = child.operation
            if op.name == "ttl.bind_cb":
                index = int(op.attributes["cb_index"])
                blocks = int(op.attributes["block_count"])
                assert index not in user and index not in private
                if "ttl.compiler_allocated" in op.attributes:
                    assert "dfb_id" not in op.attributes
                    private[index] = blocks
                else:
                    assert index == int(op.attributes["dfb_id"])
                    user[index] = blocks
            elif op.name == "scf.for":
                assert not op.results
                for _ in range(*map(_integer, op.operands)):
                    visit(child.body, depth + 1)
            elif op.name == "ttl.compute":
                for region in op.regions:
                    for nested in region.blocks:
                        visit(nested, depth)
            elif op.name in ("ttl.store", "ttl.tile_store"):
                reserved = op.operands[1].owner
                assert reserved.name == "ttl.cb_reserve"
                cb = reserved.operands[0].owner
                events[int(cb.attributes["cb_index"])].append((depth, "store"))
            elif op.name in ("ttl.cb_reserve", "ttl.cb_wait", "ttl.cb_push", "ttl.cb_pop"):
                cb = op.operands[0].owner
                assert cb.name == "ttl.bind_cb"
                events[int(cb.attributes["cb_index"])].append((depth, op.name.removeprefix("ttl.cb_")))

    visit(compute.body.blocks[0], 0)
    return user, private, events


def _snapshots(program, arch):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip("requires the pinned TT-Lang compiler")
    from ttl.passmanager import PassManager

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_and_roundtrip(program, symbol="main", arch=arch).device
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:

        def run(passes):
            manager = PassManager.parse(f"builtin.module({passes})", context=artifact.context)
            manager.enable_verifier(True)
            manager.run(artifact.operation)
            assert artifact.operation.verify()

        # Use the deployed pipeline up to physical allocation. Include any
        # temporary CBs TT-Lang introduced while lowering the compute graph.
        pipeline = str(PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context))
        prefix, sync, rest = pipeline.removeprefix("builtin.module(").partition("func.func(ttl-insert-cb-sync)")
        after, finalize, _ = rest.partition(",ttl-finalize-dfb-indices")
        assert sync and finalize
        initial = _snapshot(artifact)
        run(prefix.rstrip(","))
        before = _snapshot(artifact)
        run(sync + after)
        synced = _snapshot(artifact)

    for user, private, events in (before, synced):
        assert user == initial[0]
        assert initial[1].items() <= private.items()
        for index in user:
            assert events[index] == initial[2][index]
    return device, initial, before, synced


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("outer,inner", [(1, 1), (2, 3)])
def test_nested_fragment_cb_ownership_and_final_pop(arch, outer, inner):
    device, initial, before, synced = _snapshots(make_nested_fragment(outer, inner), arch)
    user, private, events = initial
    assert set(user) == {int(group.storage_group_id) for group in device.attrs["tt.dfb_storage_groups"]}
    assert len(private) == 2 and set(private.values()) == {2}
    levels = {events[index][0][0]: index for index in private}
    assert set(levels) == {0, 1}
    for level, rounds, copies in ((0, outer, 1), (1, inner, outer)):
        index = levels[level]
        seed = [(level, event) for event in ("reserve", "store", "push")]
        update = [(level + 1, event) for event in ("wait", "reserve", "store", "pop", "push")]
        final = [(level, "wait")]
        expected = seed + update * rounds + final
        # The old state remains live until the next store. Auto-sync only
        # owns the last pop for each dynamic invocation of the state loop.
        assert events[index] == before[2][index] == expected * copies
        assert synced[2][index] == (expected + [(level, "pop")]) * copies


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("depth", [1, 2])
def test_user_state_preserves_fifo_and_outer_acquire(arch, depth):
    device, initial, _, _ = _snapshots(make_retained_shared(depth), arch)
    user, private, events = initial
    assert not private
    carried = next(
        int(group.storage_group_id)
        for group in device.attrs["tt.dfb_storage_groups"]
        if group.producer_slot == group.consumer_slot == "trisc" and int(group.transaction_count_or_loop_relation) == 4
    )
    assert user[carried] == depth
    if depth == 1:
        # The temporary carries the result until the original FIFO is free.
        body = ["wait", "pop", "reserve", "store", "push"]
    else:
        # The updated block is also read inside this iteration. Its last
        # use precedes the pop and republication for the next iteration.
        body = ["wait", "reserve", "store", "push", "pop", "wait", "reserve", "store", "pop", "push"]
    seed = [(0, op) for op in ("reserve", "store", "push")]
    assert events[carried] == seed + [(1, op) for op in body] * 3 + [(0, "wait"), (0, "pop")]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_one_block_feedback_carries_each_update(arch):
    import numpy as np
    from testing.python.tenstorrent._support.reference import interpret

    device = lower_and_roundtrip(make_retained_shared(1), symbol="main", arch=arch).device
    source = np.arange(32 * 32, dtype="float32").reshape(32, 32)
    output = np.full((128, 32), np.nan, dtype="float32")
    tensors, _ = interpret(device, [source, output])
    np.testing.assert_array_equal(tensors[1], np.vstack([source + delta for delta in (2, 4, 6, 6)]))
