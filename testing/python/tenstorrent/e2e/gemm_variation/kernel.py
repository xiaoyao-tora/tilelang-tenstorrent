"""Grid selection and A/B broadcasts shared by the SUMMA examples."""

from tilelang.tenstorrent import language as T


def _even_split(blocks, limit):
    """Use the largest grid dimension that divides the number of blocks."""
    cores = min(blocks, limit)
    while blocks % cores:
        cores -= 1
    return blocks // cores, cores


def balanced_grid(m, n, k, bm, bn, bk, grid_x, grid_y):
    """Return active grid dimensions and output blocks per core."""
    if not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in (m, n, k, bm, bn, bk, grid_x, grid_y)):
        raise ValueError("Dimensions and grid bounds must be positive integers")
    if m % bm or n % bn or k % bk or bm % 32 or bn % 32 or bk % 32:
        raise ValueError("Use exact block multiples and whole 32x32 tiles")
    rows, gy = _even_split(m // bm, grid_y)
    cols, gx = _even_split(n // bn, grid_x)
    return gx, gy, rows, cols


def make_panel_loader(bm, bn, bk, gx, gy):
    """Broadcast one A panel along each row and one B panel down each column."""

    @T.macro
    def load_panels(A, B, a, b, x, y, row, col, stage):
        start = stage * bk
        if x == 0:
            T.copy(A[row : row + bm, start : start + bk], a)
        if gx > 1:
            T.comm.broadcast(src=a, dst=a, src_core=(0, y), dst_cores=T.comm.CoreRange((0, y), (gx, y + 1)))
        if y == 0:
            T.copy(B[start : start + bk, col : col + bn], b)
        if gy > 1:
            T.comm.broadcast(src=b, dst=b, src_core=(x, 0), dst_cores=T.comm.CoreRange((x, 0), (x + 1, gy)))

    return load_panels


def make_balanced_gemm(m=128, n=128, k=256, *, bm=64, bn=64, bk=64, grid_x=2, grid_y=2, accum_dtype="bfloat16", dm_schedule="row_col"):
    """Use an independent BF16 accumulator lifetime for each output block."""
    gx, gy, rows, cols = balanced_grid(m, n, k, bm, bn, bk, grid_x, grid_y)
    load_panels = make_panel_loader(bm, bn, bk, gx, gy)
    panel = {"tt.dfb_block_count": 2, "tt.tile_shape": (32, 32)}

    @T.prim_func
    def balanced_gemm(A: T.Tensor((m, k), "bfloat16"), B: T.Tensor((k, n), "bfloat16"), C: T.Tensor((m, n), "bfloat16")):
        T.func_attr({"tt.dm_schedule": dm_schedule})
        with T.Kernel(gx, gy, threads=1) as (x, y):
            a = T.alloc_shared((bm, bk), "bfloat16", annotations=panel)
            b = T.alloc_shared((bk, bn), "bfloat16", annotations=panel)
            acc = T.alloc_fragment((bm, bn), accum_dtype)

            for mi in T.serial(rows):
                for ni in T.serial(cols):
                    row = (y * rows + mi) * bm
                    col = (x * cols + ni) * bn
                    T.clear(acc)
                    for stage in T.serial(k // bk):
                        load_panels(A, B, a, b, x, y, row, col, stage)
                        T.gemm(a, b, acc, clear_accum=False)
                    T.copy(acc, C[row : row + bm, col : col + bn])

    return balanced_gemm
