"""Device verification of the contributions in each collective result."""

import inspect

import pytest
from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T, lower_tenstorrent_ir, transform
from tvm import tirx

from testing.python.tenstorrent._support.reference import _calls
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import (
    all_gather,
    all_reduce,
    calls,
    local_collective_then_transfer,
)


def _lower(program, arch="wormhole_b0"):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    assert transform.VerifyTenstorrentDeviceIR()(mod).same_as(mod)
    return mod


def _rewrite(mod, op, edit):
    modified = tvm.IRModule(dict(mod.functions), attrs=mod.attrs)
    changes = 0

    def visit(call):
        nonlocal changes
        if getattr(call.op, "name", None) != op:
            return None
        args, annotations = list(call.args), dict(call.annotations)
        if not edit(args, annotations):
            return None
        changes += 1
        return tirx.Call(call.dtype, call.op, args, annotations, call.span)

    for name, func in mod.functions.items():
        body = tirx.stmt_functor.ir_transform(func.body, None, visit, ["tirx.Call"])
        modified.update_func(name, func.with_body(body))
    assert changes
    return modified


def _group_program(nx, ny, *, reduce=False, op="sum"):
    width = 32 if reduce else 32 * nx * ny
    rows = 32 * nx * ny

    @T.prim_func
    def main(A: T.Tensor((3, rows, 32), "float32"), C: T.Tensor((3, rows, width), "float32")):
        with T.Kernel(nx, ny, threads=1) as (x, y):
            src = T.alloc_shared((32, 32), "float32")
            dst = T.alloc_shared((32, width), "float32")
            for i in T.serial(3):
                row = (y * nx + x) * 32
                T.copy(A[i, row : row + 32, 0:32], src)
                if reduce:
                    T.comm.all_reduce(src=src, dst=dst, group=T.comm.CoreRange((0, 0), (nx, ny)), op=op)
                elif ny == 1:
                    T.comm.all_gather(src=src, dst=dst, group=T.comm.CoreRange((0, y), (nx, y + 1)), axis=1)
                else:
                    T.comm.all_gather(src=src, dst=dst, group=T.comm.CoreRange((x, 0), (x + 1, ny)), axis=1)
                T.copy(dst, C[i, row : row + 32, 0:width])

    return main


@pytest.mark.parametrize("nx,ny,reduce", [(2, 1, False), (1, 2, False), (2, 2, True), (1, 1, True)])
def test_collective_group_in_repeated_loop(nx, ny, reduce):
    _lower(_group_program(nx, ny, reduce=reduce))


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "index,value,reason",
    [
        (2, 1, "all_gather axis"),
        (3, 0, "all_gather source rank"),
        (3, 2, "all_gather source rank"),
        (4, 1, "all_gather group size"),
    ],
)
def test_gather_contribution(arch, index, value, reason):
    def edit(args, _):
        if int(args[index]) == value:
            return False
        args[index] = tirx.IntImm("int32", value)
        return True

    malformed = _rewrite(_lower(all_gather, arch), "tl.tt.dfb_gather_copy", edit)
    with pytest.raises(ValueError, match=reason):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_gather_permutation_cannot_publish_the_last_rank_first():
    def edit(args, _):
        args[3] = tirx.IntImm("int32", 1 - int(args[3]))
        return True

    malformed = _rewrite(_lower(all_gather), "tl.tt.dfb_gather_copy", edit)
    with pytest.raises(ValueError, match="all_gather source rank"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_gather_rank_must_hold_on_every_receiving_core():
    def edit(args, annotations):
        if int(args[3]) != 0:
            return False
        # Only Core (1, 0) now sees a duplicate rank.
        args[3] = annotations["tt.core_x"]
        return True

    malformed = _rewrite(_lower(all_gather), "tl.tt.dfb_gather_copy", edit)
    with pytest.raises(ValueError, match="all_gather source rank"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_gather_contributions_cannot_change_site():
    def edit(args, annotations):
        if int(args[3]) != 1:
            return False
        annotations["tt.communication_site"] = tirx.IntImm("int32", 999)
        return True

    malformed = _rewrite(_lower(all_gather), "tl.tt.dfb_gather_copy", edit)
    with pytest.raises(ValueError, match="collective communication site"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_gather_source_must_match_rank_even_when_waits_are_balanced():
    mod = _lower(all_gather)
    first, second = [c.args[0].args[0] for f in mod.functions.values() for c in calls(f.body) if c.op.name == "tl.tt.dfb_gather_copy"]

    def swap(args, _):
        # Swap the streams in the copies and their waits/releases together.
        for old, new in ((first, second), (second, first)):
            if tvm.ir.structural_equal(args[0], old):
                args[0] = new
                return True
        return False

    malformed = _rewrite(mod, "tl.tt.dfb_stream_ref", swap)
    with pytest.raises(ValueError, match="collective (local|remote) contribution"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_singleton_gather_has_no_remote_rank():
    def edit(args, _):
        args[3] = tirx.IntImm("int32", 1)
        return True

    malformed = _rewrite(_lower(local_collective_then_transfer), "tl.tt.dfb_gather_copy", edit)
    with pytest.raises(ValueError, match="all_gather source rank"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("declared,actual", [("sum", "max"), ("max", "min"), ("min", "sum")])
@pytest.mark.parametrize("ny,step", [(1, 0), (2, 0), (2, 1), (2, 2)])
def test_each_reduction_step_matches_the_declared_operator(arch, declared, actual, ny, step):
    mod = _lower(_group_program(2, ny, reduce=True, op=declared), arch)
    assert all(f.prototype.parameter.value == declared for f in mod.attrs["tt.transport_families"])

    def edit(args, _):
        nonlocal step
        assert args[3].value == declared
        step -= 1
        if step != -1:
            return False
        args[3] = tirx.StringImm(actual)
        return True

    malformed = _rewrite(mod, "tl.tt.dfb_collective_reduce", edit)
    with pytest.raises(ValueError, match="all_reduce reduction disagrees"):
        transform.VerifyTenstorrentDeviceIR()(malformed)


def test_unknown_reduction_is_invalid_even_when_the_body_agrees():
    def edit(args, _):
        args[3] = tirx.StringImm("prod")
        return True

    mod = _rewrite(_lower(all_reduce), "tl.tt.dfb_collective_reduce", edit)
    families = []
    for family in mod.attrs["tt.transport_families"]:
        fields = {
            name: getattr(family.prototype, name) for name in inspect.signature(D.PipeDescriptor.__init__).parameters if name != "self"
        }
        fields["parameter"] = tirx.StringImm("prod")
        families.append(D.DeviceIRDescriptorFamily(D.PipeDescriptor(**fields), family.positions, family.fields, family.source_parts))
    with pytest.raises(ValueError, match="transport all_reduce .*reduction"):
        transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.transport_families", families))


@pytest.mark.parametrize("role", ["local", "received", "sent"])
@pytest.mark.parametrize("change", [{"element_dtype": "int32"}, {"element_dtype": "bfloat16"}, {"block_shape_in_tiles": (1, 2)}])
def test_all_reduce_payloads_must_preserve_dtype_and_shape(role, change):
    mod = _lower(all_reduce)
    # Select the logical stream by its role, independent of storage-group IDs.
    compute = next(f for f in mod.functions.values() if f.attrs["tt.kernel_slot"] == "trisc")
    root = list(_calls(compute.body, core=(0, 0)))
    if role == "sent":
        records = D.expand_current_device_tables(mod).attrs["tt.transport_table"]
        stream = next(r.payload_dfb_id for r in records if int(r.src_coord.x) == 1)
    elif role == "received":
        stream = next(c.args[1] for c in root if c.op.name == "tl.tt.dfb_collective_reduce")
    else:
        stream = next(c.args[0] for c in root if c.op.name == "tl.tt.dfb_local_copy")

    groups = list(mod.attrs["tt.dfb_storage_groups"])
    fields = {
        name: getattr(groups[int(stream)], name)
        for name in inspect.signature(D.DFBStorageGroupDescriptor.__init__).parameters
        if name != "self"
    }
    groups[int(stream)] = D.DFBStorageGroupDescriptor(**(fields | change))
    with pytest.raises(ValueError, match="all_reduce requires matching rank-2 BF16 or FP32 payloads"):
        transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.dfb_storage_groups", groups))
