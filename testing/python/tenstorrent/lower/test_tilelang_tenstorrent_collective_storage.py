"""Check finite staging FIFOs against the direct PipeNet rendezvous order."""

from collections import Counter, defaultdict
from graphlib import TopologicalSorter

import pytest
from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T, lower_tenstorrent_ir

from testing.python.tenstorrent._support.reference import _calls


def _program(nx, ny, rounds, capacity):
    rows = 32 * nx * ny * rounds
    width = 32 * nx * ny
    annotations = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": capacity}

    @T.prim_func
    def main(A: T.Tensor((rows, 32), "float32"), C: T.Tensor((rows, width), "float32")):
        with T.Kernel(nx, ny, threads=1) as (x, y):
            src = T.alloc_shared((32, 32), "float32", annotations=annotations)
            dst = T.alloc_shared((32, width), "float32")
            for i in T.serial(rounds):
                row = (i * nx * ny + y * nx + x) * 32
                T.copy(A[row : row + 32, :], src)
                T.comm.all_gather(src=src, dst=dst, group=T.comm.CoreRange((0, 0), (nx, ny)), axis=1)
                T.copy(dst, C[row : row + 32, :])

    return main


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("nx,ny,rounds,capacity", [(3, 1, 1, 1), (1, 3, 2, 2), (2, 2, 3, 1), (2, 2, 3, 2), (2, 2, 3, 4)])
def test_all_gather_staging_allows_every_receiver_to_post(arch, nx, ny, rounds, capacity):
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    mod = lower_tenstorrent_ir(tvm.IRModule({"main": _program(nx, ny, rounds, capacity)}), target)
    groups = mod.attrs["tt.dfb_storage_groups"]
    records = D.expand_current_device_tables(mod).attrs["tt.transport_table"]
    staging = {int(r.payload_dfb_id): int(groups[int(r.payload_dfb_id)].block_count) for r in records}
    assert set(staging.values()) == {capacity}
    graph = TopologicalSorter()
    for rank in range(nx * ny):
        core = rank % nx, rank // nx
        reserves, releases, publishes, waits = (defaultdict(list) for _ in range(4))
        lifecycle = {
            "tl.tt.dfb_reserve": reserves,
            "tl.tt.dfb_release": releases,
            "tl.tt.dfb_copy_wait": publishes,
            "tl.tt.dfb_wait": waits,
        }
        expected = {
            "ncrisc": [i for i, r in enumerate(records) if (int(r.dst_begin.x), int(r.dst_begin.y)) == core],
            "brisc": [i for i, r in enumerate(records) if (int(r.src_coord.x), int(r.src_coord.y)) == core],
        }
        for slot, order in expected.items():
            func = next(f for f in mod.functions.values() if f.attrs["tt.kernel_slot"] == slot)
            occurrences, seen = Counter(), []
            previous = None
            for index, call in enumerate(_calls(func.body, core=core)):
                name = str(call.op.name)
                event = (slot, core, index)
                if name in ("tl.tt.dfb_pipe_send_record", "tl.tt.dfb_pipe_recv_record"):
                    net, record, stream = map(int, call.args)
                    # A blocking send and its matching receive must both be ready.
                    event = net, record, occurrences[record]
                    occurrences[record] += 1
                    seen.append(record)
                    if slot == "brisc":
                        assert stream == int(records[record].payload_dfb_id)
                elif name == "tl.tt.tensor_to_dfb_nd":
                    # Input and transport staging must retain the requested depth.
                    assert int(groups[int(call.args[1])].block_count) == capacity
                elif name in lifecycle:
                    stream = int(call.args[0])
                    if stream in staging:
                        lifecycle[name][stream].append(event)
                if previous is not None:
                    graph.add(event, previous)
                previous = event
            assert len(order) == nx * ny - 1
            assert seen == order * rounds
        by_stream = Counter(int(records[r].payload_dfb_id) for r in expected["brisc"] * rounds)
        assert {stream: len(starts) for stream, starts in reserves.items()} == by_stream
        for stream, starts in reserves.items():
            assert len(starts) == len(publishes[stream]) == len(waits[stream]) == len(releases[stream])
            for wait, publication in zip(waits[stream], publishes[stream]):
                graph.add(wait, publication)
            for reserve, release in zip(starts[staging[stream] :], releases[stream]):
                graph.add(reserve, release)
    # The old single-slot merge creates a cycle before the first receive.
    graph.prepare()
