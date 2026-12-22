"""Loop kernels shared by the offline and device tests."""

from tilelang.tenstorrent import language as T


def make_pipeline(policy, stages, extent, start):
    rows = 32 * extent
    # Excess storage must not change the requested window.
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": max(4, min(stages, extent))}

    @T.prim_func
    def main(
        A: T.Tensor((rows, 32), "float32"),
        B: T.Tensor((rows, 32), "float32"),
        C: T.Tensor((rows, 32), "float32"),
        D: T.Tensor((rows, 32), "float32"),
    ):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "float32", annotations=metadata)
            b = T.alloc_shared((32, 32), "float32", annotations=metadata)
            c = T.alloc_shared((32, 32), "float32", annotations=metadata)
            d = T.alloc_shared((32, 32), "float32", annotations=metadata)
            for k in T.Pipelined(start, start + extent, num_stages=stages, annotations={"tt.pipeline_wait_policy": policy}):
                row = (k - start) * 32
                T.copy(A[row : row + 32, :], a)
                T.copy(B[row : row + 32, :], b)
                for i, j in T.Tiles(c):
                    c[i, j] = a[i, j] + b[i, j]
                T.copy(c, C[row : row + 32, :])
                for i, j in T.Tiles(d):
                    d[i, j] = a[i, j] - b[i, j]
                T.copy(d, D[row : row + 32, :])

    return main
