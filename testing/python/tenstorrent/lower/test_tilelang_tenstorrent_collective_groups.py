"""Formation must preserve collective groups and remap local DFB operands."""

import pytest
from tilelang.tenstorrent import device_ir as D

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
