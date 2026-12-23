"""Row All-Gather using one source-inclusive broadcast per column shard."""

from tilelang.tenstorrent import language as T


def make_gather_row(cores: int, rows: int, cols: int):
    """Build a static schedule of sends and direct writes to each core's replica."""
    if cores not in (2, 4):
        raise ValueError("expected two or four cores")
    if rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ValueError("shard dimensions must be positive multiples of 32")
    group = T.comm.CoreRange((0, 0), (cores, 1))

    @T.macro
    def gather_shard(local, received, output, x, rank):
        T.comm.broadcast(src=local, dst=received, src_core=(rank, 0), dst_cores=group)
        T.copy(received, output[x, 0:rows, rank * cols : (rank + 1) * cols])

    @T.macro
    def gather_row(local, received, output, x):
        # Each source needs a distinct static communication site.
        gather_shard(local, received, output, x, 0)
        gather_shard(local, received, output, x, 1)
        if cores == 4:
            gather_shard(local, received, output, x, 2)
            gather_shard(local, received, output, x, 3)

    return gather_row


def make_all_gather(cores: int, rows: int, cols: int, dtype: str):
    """Gather [cores, rows, cols] into [cores, rows, cores * cols] in rank order."""
    gather_row = make_gather_row(cores, rows, cols)
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def all_gather(
        X: T.Tensor((cores, rows, cols), dtype),
        Y: T.Tensor((cores, rows, cores * cols), dtype),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            local = T.alloc_shared((rows, cols), dtype, annotations=metadata)
            received = T.alloc_shared((rows, cols), dtype, annotations=metadata)
            T.copy(X[x, 0:rows, 0:cols], local)
            gather_row(local, received, Y, x)

    return all_gather
