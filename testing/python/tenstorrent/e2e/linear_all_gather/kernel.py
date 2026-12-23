"""Column-parallel GEMM followed by a row All-Gather."""

from tilelang.tenstorrent import language as T

from testing.python.tenstorrent.e2e.all_gather.kernel import make_gather_row


def make_linear_all_gather(cores: int, m: int, n: int, k: int, dtype: str):
    """Compute one [m, n] shard per core and replicate the concatenated output."""
    gather_row = make_gather_row(cores, m, n)
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def linear_all_gather(
        A: T.Tensor((cores, m, k), dtype),
        B: T.Tensor((cores, k, n), dtype),
        Y: T.Tensor((cores, m, cores * n), dtype),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            a = T.alloc_shared((m, k), dtype, annotations=metadata)
            b = T.alloc_shared((k, n), dtype, annotations=metadata)
            local = T.alloc_shared((m, n), dtype, annotations=metadata)
            received = T.alloc_shared((m, n), dtype, annotations=metadata)
            T.copy(A[x, 0:m, 0:k], a)
            T.copy(B[x, 0:k, 0:n], b)
            T.gemm(a, b, local, clear_accum=True)
            gather_row(local, received, Y, x)

    return linear_all_gather
