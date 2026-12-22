"""Row-parallel linear with a sum All-Reduce of local GEMM results."""

from tilelang.tenstorrent import language as T

from testing.python.tenstorrent.e2e.all_reduce.kernel import make_reduce_row


def make_linear_all_reduce(cores: int, m: int, n: int, k: int, dtype: str):
    """Each core owns k columns of A and the corresponding k rows of B."""
    reduce_row = make_reduce_row(cores, m, n, dtype)
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def linear_all_reduce(
        A: T.Tensor((cores, m, k), dtype),
        B: T.Tensor((cores, k, n), dtype),
        Y: T.Tensor((cores, m, n), dtype),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            a = T.alloc_shared((m, k), dtype, annotations=metadata)
            b = T.alloc_shared((k, n), dtype, annotations=metadata)
            partial = T.alloc_shared((m, n), dtype, annotations=metadata)
            T.copy(A[x, 0:m, 0:k], a)
            T.copy(B[x, 0:k, 0:n], b)
            T.gemm(a, b, partial, clear_accum=True)
            reduce_row(partial, Y, x)

    return linear_all_reduce
