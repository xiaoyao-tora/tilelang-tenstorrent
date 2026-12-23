"""SUMMA communication placement and same-slot loopback ordering."""

import importlib.util

import pytest

from examples.tenstorrent.summa import make_summa
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir, transform
from tvm import ir, tirx


def lower(arch="wormhole_b0", **config):
    program = make_summa(core_m=2, core_n=3, k_stages=3, **config)
    return lower_tenstorrent_ir(tvm.IRModule({"main": program}), tvm.target.Target({"kind": "tenstorrent", "arch": arch}))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
def test_summa_dm_placement(arch, schedule):
    mod = lower(arch, dm_schedule=schedule)
    slots = {str(f.attrs["tt.kernel_slot"]): f for f in mod.functions.values()}
    tensor_args = {slot: list(map(int, f.attrs["tt.tensor_arg_indices"])) for slot, f in slots.items()}
    if schedule == "row_col":
        assert tensor_args == {"trisc": [], "ncrisc": [0], "brisc": [1, 2]}
    else:
        assert tensor_args == {"trisc": [], "ncrisc": [2], "brisc": [0, 1]}

    for slot in ("ncrisc", "brisc"):
        operations = set()

        def collect(node, operations=operations):
            if isinstance(node, tirx.Call):
                operations.add(node.op.name)

        tirx.stmt_functor.post_order_visit(slots[slot].body, collect)
        assert ("tl.tt.dfb_pipe_send_record" in operations) == (schedule == "row_col" or slot == "brisc")
        assert ("tl.tt.dfb_pipe_recv_record" in operations) == (schedule == "row_col" or slot == "ncrisc")
    transform.VerifyTenstorrentDeviceIR()(ir.load_json(ir.save_json(mod)))


def test_invalid_dm_schedule():
    with pytest.raises(ValueError, match="tt.dm_schedule"):
        lower(dm_schedule="column")


@pytest.mark.parametrize("slot", ["ncrisc", "brisc"])
@pytest.mark.parametrize("accumulation", ["default", "dst"])
@pytest.mark.parametrize("marker", [None, 0])
def test_row_col_send_requires_unpublished_load(slot, accumulation, marker):
    mod = lower(dm_schedule="row_col", accum_dtype="bfloat16", gemm_accumulation=accumulation)
    symbol = f"main_{slot}"
    func = mod[symbol]

    def break_forwarding(call):
        if "tt.forward_reserved" not in call.annotations:
            return None
        assert call.op.name == "tl.tt.dfb_copy_wait"
        attrs = dict(call.annotations)
        if marker is None:
            del attrs["tt.forward_reserved"]
        else:
            attrs["tt.forward_reserved"] = tirx.IntImm("int32", marker)
        return tirx.Call(call.dtype, call.op, call.args, attrs, call.span)

    body = tirx.stmt_functor.ir_transform(func.body, None, break_forwarding, ["tirx.Call"])
    assert not body.same_as(func.body)
    mod.update_func(mod.get_global_var(symbol), func.with_body(body))
    with pytest.raises(ValueError, match=r"tt\.forward_reserved"):
        transform.VerifyTenstorrentDeviceIR()(mod)
    if importlib.util.find_spec("ttl") is not None:
        with pytest.raises(ValueError, match=r"tt\.forward_reserved"):
            codegen.build_ttl_without_compile(mod, func.attrs["target"])


def test_row_col_inout_needs_ordered_tensor_access():
    @T.prim_func
    def inplace(a: T.Tensor((32, 32), "bfloat16")):
        T.func_attr({"tt.dm_schedule": "row_col"})
        with T.Kernel(1, 1, threads=1):
            panel = T.alloc_shared((32, 32), "bfloat16")
            T.copy(a, panel)
            T.copy(panel, a)

    with pytest.raises(NotImplementedError, match="inout access"):
        lower_tenstorrent_ir(tvm.IRModule({"main": inplace}), tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"}))


def line_broadcast(source_x):
    @T.prim_func
    def line(A: T.Tensor((32, 32), "bfloat16"), C: T.Tensor((32, 96), "bfloat16")):
        T.func_attr({"tt.dm_schedule": "row_col"})
        with T.Kernel(3, 1, threads=1) as (x, y):
            panel = T.alloc_shared((32, 32), "bfloat16")
            if x == source_x:
                T.copy(A, panel)
            T.comm.broadcast(src=panel, dst=panel, src_core=(source_x, y), dst_cores=T.comm.CoreRange((0, y), (3, y + 1)))
            T.copy(panel, C[0:32, x * 32 : x * 32 + 32])

    return lower_tenstorrent_ir(tvm.IRModule({"main": line}), tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"}))


@pytest.mark.parametrize(("source", "begin", "end"), [(0, 1, 3), (1, 0, 3), (2, 0, 2)])
def test_line_broadcast_physical_destinations(source, begin, end):
    from tilelang.tenstorrent.ttl_codegen.records import resolve_transport_records

    (record,) = resolve_transport_records(line_broadcast(source))[0]
    assert record.source == (source, 0)
    assert record.destination_begin == (begin, 0)
    assert record.destination_end == (end, 1)


@pytest.mark.parametrize("bad_order", ["send_before_post", "wait_before_send"])
def test_same_slot_loopback_rejects_deadlock(bad_order):
    mod = line_broadcast(1)  # Interior source retains the loopback protocol.
    func = mod["main_ncrisc"]
    changed = False

    def reorder(seq):
        nonlocal changed
        statements = list(seq.seq)
        ops = [s.value if isinstance(s, tirx.Evaluate) and isinstance(s.value, tirx.Call) else None for s in statements]
        posts = [i for i, op in enumerate(ops) if op is not None and op.op.name == "tl.tt.dfb_pipe_recv_record"]
        sends = [i for i, op in enumerate(ops) if op is not None and op.op.name == "tl.tt.dfb_pipe_send_record"]
        if not posts or not sends:
            return None
        post, send = posts[0], sends[0]
        receive_wait = next(
            i
            for i, op in enumerate(ops)
            if op is not None and op.op.name == "tl.tt.dfb_pipe_wait_record" and op.args[1].same_as(ops[post].args[1])
        )
        assert post < send < receive_wait
        if bad_order == "send_before_post":
            statements.insert(send, statements.pop(post))
        else:
            statements.insert(send, statements.pop(receive_wait))
        changed = True
        return tirx.SeqStmt(statements)

    body = tirx.stmt_functor.ir_transform(func.body, None, reorder, ["tirx.SeqStmt"])
    assert changed
    mod.update_func(mod.get_global_var("main_ncrisc"), func.with_body(body))
    with pytest.raises(ValueError, match="dependency cycle"):
        transform.VerifyTenstorrentDeviceIR()(mod)
