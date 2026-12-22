"""Transpose followed by an elementwise add on the transposed fragment."""

from tilelang.tenstorrent import language as T


def make_transpose_copy(rows: int, cols: int, *, block_cols: int, dtype: str):
    """Transpose the whole input or split it into column strips."""
    if min(rows, cols, block_cols) <= 0 or rows % 32 or block_cols % 32 or cols % block_cols:
        raise ValueError("rows and block_cols must be tile aligned and block_cols must divide cols")
    if dtype not in ("bfloat16", "float32"):
        raise ValueError("dtype must be bfloat16 or float32")
    annotations = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}
    one = T.bfloat16(1.0) if dtype == "bfloat16" else T.float32(1.0)

    @T.prim_func
    def transpose_copy(
        A: T.Tensor((rows, cols), dtype),
        Output: T.Tensor((cols, rows), dtype),
    ):
        with T.Kernel(1, 1, threads=1):
            input_shared = T.alloc_shared((rows, block_cols), dtype, annotations=annotations)
            transposed = T.alloc_fragment((block_cols, rows), dtype)
            for block in T.serial(cols // block_cols):
                begin = block * block_cols
                T.copy(A[0:rows, begin : begin + block_cols], input_shared)
                T.transpose(input_shared, transposed)
                for row, col in T.Tiles(transposed):
                    transposed[row, col] = transposed[row, col] + one
                T.copy(transposed, Output[begin : begin + block_cols, 0:rows])

    return transpose_copy
