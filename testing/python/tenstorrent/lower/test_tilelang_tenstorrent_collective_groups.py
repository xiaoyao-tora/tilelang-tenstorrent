"""Formation must preserve collective groups and remap local DFB operands."""

import pytest
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T

from testing.python.tenstorrent._support.collective_cases import make_collective as _make_collective
from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip


def _expected_edges(kind, group):
    groups = {
        "row": [[(0, y), (1, y)] for y in range(2)],
        "column": [[(x, 0), (x, 1)] for x in range(2)],
        "grid": [[(0, 0), (1, 0), (0, 1), (1, 1)]],
    }
    for members in groups[group]:
        if kind == "all_gather":
            yield from ((src, dst) for src in members for dst in members if src != dst)
        else:
            root, *peers = members
            yield from ((peer, root) for peer in peers)
            yield from ((root, peer) for peer in peers)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("kind", ["all_gather", "all_reduce"])
@pytest.mark.parametrize("group", ["row", "column", "grid"])
@pytest.mark.parametrize("rounds", [1, 2])
def test_collective_records_cover_each_group(arch, kind, group, rounds):
    mod = lower_and_roundtrip(_make_collective(kind, group, rounds), symbol="main", arch=arch).device
    records = D.expand_current_device_tables(mod).attrs["tt.transport_table"]
    edges = list(_expected_edges(kind, group))
    assert len(records) == len(edges)
    for index, (record, (src, dst)) in enumerate(zip(records, edges)):
        assert str(record.kind) == kind
        assert (int(record.pipe_net_id), int(record.record_index)) == (0, index)
        assert (int(record.src_coord.x), int(record.src_coord.y)) == src
        assert (int(record.dst_begin.x), int(record.dst_begin.y)) == dst
        assert (int(record.dst_end.x), int(record.dst_end.y)) == (dst[0] + 1, dst[1] + 1)
        assert [int(extent) for extent in record.occurrence_extents] == [rounds]


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_all_reduce_keeps_local_fragment_contribution(arch):
    group = T.comm.CoreRange((0, 0), (2, 1))

    @T.prim_func
    def main(x: T.Tensor((2, 32, 32), "float32"), y: T.Tensor((2, 32, 32), "float32")):
        with T.Kernel(2, 1, threads=1) as (rank, _):
            src = T.alloc_shared((32, 32), "float32")
            frag = T.alloc_fragment((32, 32), "float32")
            local = T.alloc_shared((32, 32), "float32")
            result = T.alloc_shared((32, 32), "float32")
            T.copy(x[rank, :, :], src)
            for i, j in T.Tiles(frag):
                frag[i, j] = src[i, j] + T.float32(1.0)
            T.copy(frag, local)
            T.comm.all_reduce(src=local, dst=result, group=group, op="sum")
            T.copy(result, y[rank, :, :])

    device = lower_and_roundtrip(main, symbol="main", arch=arch).device
    trisc = next(f for f in device.functions.values() if str(f.attrs["tt.kernel_slot"]) == "trisc")
    source = trisc.script()
    assert source.index("dfb_local_copy(") < source.index("dfb_collective_reduce(")
