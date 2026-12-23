"""Small physical tiles for shared GEMM and reduction tests."""

from tilelang.tenstorrent import language as T


def shared_gemm(lhs, rhs, out, *, transpose=False, dtype="bfloat16", output_dtype=None):
    output_dtype = output_dtype or dtype
    m, k = lhs
    n = rhs[0] if transpose else rhs[1]
    a_shape = (2 * m, 2 * k)
    b_shape = (2 * n, 2 * k) if transpose else (2 * k, 2 * n)
    c_shape = (2 * m, 2 * n)

    @T.prim_func
    def main(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor(c_shape, output_dtype)):
        T.annotate_tile_shape({A: lhs, B: rhs, C: out})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(a_shape, dtype, annotations={"tt.tile_shape": lhs})
            b = T.alloc_shared(b_shape, dtype, annotations={"tt.tile_shape": rhs})
            c = T.alloc_shared(c_shape, output_dtype, annotations={"tt.tile_shape": out})
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_B=transpose, clear_accum=True)
            T.copy(c, C)

    return main


def shared_reduce(tile, axis, *, kind="sum", dtype="bfloat16", output_dtype=None, keepdims=True, tile_rows=2):
    output_dtype = output_dtype or dtype
    shape = (tile[0] * tile_rows, tile[1] * 3)
    result = (shape[0], 1) if axis == 1 else (1, shape[1])
    if not keepdims:
        result = (shape[1 - axis],)

    @T.prim_func
    def main(A: T.Tensor(shape, dtype), C: T.Tensor(result, output_dtype)):
        T.annotate_tile_shape(tile)
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, dtype)
            c = T.alloc_shared(result, output_dtype)
            T.copy(A, a)
            T.reduce(a, c, kind, axis, True)
            T.copy(c, C)

    return main


def overlapping_windows():
    @T.prim_func
    def main(A: T.Tensor((2, 48), "uint8"), C: T.Tensor((4, 32), "uint8")):
        T.annotate_tile_shape((1, 16))
        T.annotate_memory_space({A: "l1"})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((2, 32), "uint8")
            for k in T.serial(2):
                T.copy(A[:, k * 16 : k * 16 + 32], a)
                T.copy(a, C[k * 2 : k * 2 + 2, :])

    return main
