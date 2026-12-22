"""Formation must preserve collective groups and remap local DFB operands."""

import pytest
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T

from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip


def _make_collective(kind, group, rounds):
    size = 4 if group == "grid" else 2
    width = 32 * size if kind == "all_gather" else 32

    def group_at(x, y):
        if group == "row":
            return T.comm.CoreRange((0, y), (2, y + 1))
        if group == "column":
            return T.comm.CoreRange((x, 0), (x + 1, 2))
        return T.comm.CoreRange((0, 0), (2, 2))

    @T.prim_func
    def main(A: T.Tensor((128 * rounds, 32), "float32"), C: T.Tensor((128 * rounds, width), "float32")):
        with T.Kernel(2, 2, threads=1) as (x, y):
            src = T.alloc_shared((32, 32), "float32")
            dst = T.alloc_shared((32, width), "float32")
            for i in T.serial(rounds):
                row = (i * 4 + y * 2 + x) * 32
                T.copy(A[row : row + 32, :], src)
                if kind == "all_gather":
                    T.comm.all_gather(src=src, dst=dst, group=group_at(x, y), axis=1)
                else:
                    T.comm.all_reduce(src=src, dst=dst, group=group_at(x, y), op="sum")
                T.copy(dst, C[row : row + 32, :])

    return main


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
