"""DFB transaction counts must include loops around individual operations."""

import pytest

from tilelang import tvm
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent import lower_tenstorrent_ir, transform
from tvm import ir, tirx

from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import (
    make_stateful_serial_update,
)
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase5_pipeline import make_pipeline


@pytest.fixture(scope="module", params=["wormhole_b0", "blackhole"])
def target(request):
    return tvm.target.Target({"kind": "tenstorrent", "arch": request.param})


@pytest.fixture(scope="module")
def pipeline(target):
    func = make_pipeline(stages=3, extent=5)
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": func}), target)
    transform.VerifyTenstorrentDeviceIR()(mod)
    return mod


def repeat_first(mod, slot, operations):
    pending = {"tl.tt." + name for name in operations}

    def wrap(stmt):
        if not isinstance(stmt.value, tirx.Call):
            return
        name = getattr(stmt.value.op, "name", "")
        if name in pending:
            pending.remove(name)
            return tirx.For(tirx.Var("repeat", "int32"), 0, 2, tirx.ForKind.SERIAL, stmt)

    altered = tvm.IRModule(dict(mod.functions), attrs=mod.attrs)
    for gv, func in mod.functions.items():
        if str(func.attrs["tt.kernel_slot"]) == slot:
            body = tirx.stmt_functor.ir_transform(func.body, None, wrap, ["tirx.Evaluate"])
            altered.update_func(gv, func.with_body(body))
    assert not pending
    return altered


@pytest.mark.parametrize(
    "slot,operations",
    [
        ("ncrisc", ("dfb_reserve",)),
        ("trisc", ("dfb_wait",)),
        ("trisc", ("dfb_release",)),
        ("trisc", ("dfb_wait", "dfb_release")),
        ("trisc", ("dfb_compute",)),
        ("ncrisc", ("tensor_to_dfb_nd",)),
        ("ncrisc", ("dfb_copy_wait",)),
        ("ncrisc", ("tensor_to_dfb_nd", "dfb_copy_wait")),
        ("ncrisc", ("dfb_to_tensor_nd",)),
    ],
)
def test_reject_repeated_lifecycle_operation(pipeline, slot, operations):
    mod = repeat_first(pipeline, slot, operations)
    before = ir.save_json(mod)
    with pytest.raises(ValueError, match=r"DFB stream \d+ .*?(multiplicity|transaction count)"):
        transform.VerifyTenstorrentDeviceIR()(mod)
    assert ir.save_json(mod) == before


def test_loop_carried_dfb_has_a_seed_and_a_final_release(target):
    # The seed is produced before the loop. The last generation is released
    # after the loop, so producer and consumer sites need not align lexically.
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": make_stateful_serial_update(5)}), target)
    transform.VerifyTenstorrentDeviceIR()(mod)


@pytest.mark.parametrize("iterations", [0, 1, 3])
def test_nested_one_block_feedback_after_prior_update(target, iterations):
    import numpy as np
    from testing.python.tenstorrent._support.reference import interpret

    @T.prim_func
    def program(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            state = T.alloc_shared((32, 32), "float32", annotations={"tt.tile_shape": (32, 32), "tt.dfb_block_count": 1})
            T.copy(A, state)
            # Both a previously unused compute result and a prior loop's
            # final acquisition can supply the seed for a nested recurrence.
            for x, y in T.Tiles(state):
                state[x, y] = state[x, y] + T.float32(7)
            if iterations:
                for _i in T.serial(iterations):
                    for x, y in T.Tiles(state):
                        state[x, y] = state[x, y] + T.float32(1)
                    for x, y in T.Tiles(state):
                        state[x, y] = state[x, y] + T.float32(2)
            for _j in T.serial(2):
                for _k in T.serial(3):
                    for x, y in T.Tiles(state):
                        state[x, y] = state[x, y] + T.float32(5)
            T.copy(state, C)

    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    source = np.arange(32 * 32, dtype="float32").reshape(32, 32)
    tensors, _ = interpret(mod, [source, np.full_like(source, np.nan)])
    np.testing.assert_array_equal(tensors[1], source + 7 + iterations * 3 + 2 * 3 * 5)


def test_one_acquisition_allows_many_reads_in_nested_loops(target):
    @T.prim_func
    def program(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "float32")
            c = T.alloc_shared((32, 32), "float32")
            T.copy(A, a)
            for i in T.serial(2):
                for j in T.serial(3):
                    for x, y in T.Tiles(c):
                        c[x, y] = a[x, y] + T.Cast("float32", i) + T.Cast("float32", j)
                    T.copy(c, C)

    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    transform.VerifyTenstorrentDeviceIR()(mod)


def test_split_fifos_cannot_implement_a_loop_backedge(target):
    import inspect

    from tilelang.tenstorrent import device_ir as D
    from testing.python.tenstorrent._support.reference import _calls

    # The single-step update can consume and produce on separate one-block
    # FIFOs. Repeat it and fix the reservation count so the only remaining
    # fault is the missing path back from the new value to the seed.
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": make_stateful_serial_update(1)}), target)
    gv, func = next((gv, f) for gv, f in mod.functions.items() if str(f.attrs["tt.kernel_slot"]) == "trisc")
    operations = [c for c in _calls(func.body) if c.op.name == "tl.tt.dfb_compute"]
    seed, result = (int(c.args[0]) for c in operations[:2])
    assert seed != result and int(operations[1].args[1]) == seed

    def repeat(loop):
        return tirx.For(loop.loop_var, loop.min, 3, loop.kind, loop.body)

    mod.update_func(gv, func.with_body(tirx.stmt_functor.ir_transform(func.body, None, repeat, ["tirx.For"])))
    groups = list(mod.attrs["tt.dfb_storage_groups"])
    fields = {
        field: getattr(groups[result], field)
        for field in inspect.signature(D.DFBStorageGroupDescriptor.__init__).parameters
        if field != "self"
    }
    fields["transaction_count_or_loop_relation"] = 3
    groups[result] = D.DFBStorageGroupDescriptor(**fields)
    mod = mod.with_attr("tt.dfb_storage_groups", groups)
    with pytest.raises(ValueError, match=r"DFB stream .* release multiplicity"):
        transform.VerifyTenstorrentDeviceIR()(mod)
