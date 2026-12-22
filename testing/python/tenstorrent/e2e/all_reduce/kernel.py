"""Sum All-Reduce over a row of cores using one broadcast per source."""

from tilelang.tenstorrent import language as T


def make_reduce_row(cores: int, rows: int, cols: int, dtype: str):
    """Sum the same set of contributions on every core, including the local one."""
    if cores not in (2, 4):
        raise ValueError("expected two or four cores")
    if rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ValueError("shard dimensions must be positive multiples of 32")
    group = T.comm.CoreRange((0, 0), (cores, 1))
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.macro
    def reduce_row(local, output, x):
        first = T.alloc_shared((rows, cols), dtype, annotations=metadata)
        second = T.alloc_shared((rows, cols), dtype, annotations=metadata)
        result = T.alloc_shared((rows, cols), dtype, annotations=metadata)
        T.comm.broadcast(src=local, dst=first, src_core=(0, 0), dst_cores=group)
        T.comm.broadcast(src=local, dst=second, src_core=(1, 0), dst_cores=group)
        if cores == 4:
            third = T.alloc_shared((rows, cols), dtype, annotations=metadata)
            fourth = T.alloc_shared((rows, cols), dtype, annotations=metadata)
            T.comm.broadcast(src=local, dst=third, src_core=(2, 0), dst_cores=group)
            T.comm.broadcast(src=local, dst=fourth, src_core=(3, 0), dst_cores=group)
            for i, j in T.Tiles(result):
                result[i, j] = (first[i, j] + second[i, j]) + (third[i, j] + fourth[i, j])
        else:
            for i, j in T.Tiles(result):
                result[i, j] = first[i, j] + second[i, j]
        T.copy(result, output[x, 0:rows, 0:cols])

    return reduce_row


def make_all_reduce(cores: int, rows: int, cols: int, dtype: str):
    """Replicate the sum of the leading axis into every output shard."""
    reduce_row = make_reduce_row(cores, rows, cols, dtype)
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def all_reduce(
        X: T.Tensor((cores, rows, cols), dtype),
        Y: T.Tensor((cores, rows, cols), dtype),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            local = T.alloc_shared((rows, cols), dtype, annotations=metadata)
            T.copy(X[x, 0:rows, 0:cols], local)
            reduce_row(local, Y, x)

    return all_reduce
