"""Check each folded transfer record against its dynamic device operations."""

import inspect

import pytest
from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T, lower_tenstorrent_ir, transform

from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import point_transfer


@T.prim_func
def nested_broadcast(A: T.Tensor((192, 32), "float32"), C: T.Tensor((384, 32), "float32")):
    with T.Kernel(2, 1, threads=1) as (x, _y):
        src = T.alloc_shared((32, 32), "float32")
        dst = T.alloc_shared((32, 32), "float32")
        for i in T.serial(2):
            for j in T.serial(3):
                if x == 0:
                    T.copy(A[(i * 3 + j) * 32 : (i * 3 + j + 1) * 32, :], src)
                T.comm.broadcast(src=src, dst=dst, src_core=(0, 0), dst_cores=T.comm.CoreRange((0, 0), (2, 1)))
                T.copy(dst, C[(i * 6 + j * 2 + x) * 32 : (i * 6 + j * 2 + x + 1) * 32, :])


@T.prim_func
def same_endpoints(A: T.Tensor((96, 32), "float32"), C: T.Tensor((96, 32), "float32")):
    with T.Kernel(2, 1, threads=1) as (x, _y):
        src = T.alloc_shared((32, 32), "float32")
        dst = T.alloc_shared((32, 32), "float32")
        if x == 0:
            T.copy(A[:32, :], src)
        T.comm.transfer(src=src, dst=dst, src_core=(0, 0), dst_cores=(1, 0))
        if x == 1:
            T.copy(dst, C[:32, :])
        for i in T.serial(2):
            if x == 0:
                T.copy(A[(i + 1) * 32 : (i + 2) * 32, :], src)
            T.comm.transfer(src=src, dst=dst, src_core=(0, 0), dst_cores=(1, 0))
            if x == 1:
                T.copy(dst, C[(i + 1) * 32 : (i + 2) * 32, :])


def _with_extents(mod, replacements):
    families = []
    for family in mod.attrs["tt.transport_families"]:
        prototype = family.prototype
        assert str(prototype.kind) == "transfer"
        fields = {name: getattr(prototype, name) for name in inspect.signature(D.PipeDescriptor.__init__).parameters if name != "self"}
        fields["occurrence_extents"] = replacements[tuple(int(extent) for extent in prototype.occurrence_extents)]
        families.append(D.DeviceIRDescriptorFamily(D.PipeDescriptor(**fields), family.positions, family.fields, family.source_parts))
    assert len(families) == len(replacements)
    return mod.with_attr("tt.transport_families", families)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "program,replacements,error",
    [
        (point_transfer, {(): [2]}, "transfer occurrence multiplicity mismatch"),
        (nested_broadcast, {(2, 3): [2]}, "transfer occurrence multiplicity mismatch"),
        # Swapping the two declarations preserves the total count for this pair of cores.
        (same_endpoints, {(): [2], (2,): []}, "transfer occurrence multiplicity mismatch"),
        (point_transfer, {(): [1 << 30, 1 << 30, 8]}, "transfer occurrence multiplicity overflows"),
    ],
)
def test_transfer_occurrences_match_each_record(arch, program, replacements, error):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    verify = transform.VerifyTenstorrentDeviceIR()
    assert verify(mod).same_as(mod)
    malformed = _with_extents(mod, replacements)
    with pytest.raises(ValueError, match=error):
        verify(malformed)
