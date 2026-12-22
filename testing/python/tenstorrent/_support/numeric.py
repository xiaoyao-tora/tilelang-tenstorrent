"""Single-tile numerical primitives shared by compiler and device tests."""

from tilelang.tenstorrent import language as T


def unary_program(dtype, operation):
    op = getattr(T, operation)

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), C: T.Tensor((32, 32), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), dtype)
            c = T.alloc_shared((32, 32), dtype)
            T.copy(A, a)
            for i, j in T.Tiles(c):
                c[i, j] = op(a[i, j])
            T.copy(c, C)

    return main


def compare_program(dtype, operation):
    op = getattr(T, operation)

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), B: T.Tensor((32, 32), dtype), C: T.Tensor((32, 32), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), dtype)
            b = T.alloc_shared((32, 32), dtype)
            c = T.alloc_shared((32, 32), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Tiles(c):
                c[i, j] = op(a[i, j], b[i, j])
            T.copy(c, C)

    return main


def unpack_program(fmt):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "bfloat16"), C: T.Tensor((64, 64), "float32")):
        T.annotate_storage_format({A: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64, 64), "bfloat16", annotations={"tt.storage_format": fmt})
            c = T.alloc_shared((64, 64), "float32")
            T.copy(A, a)
            for i, j in T.Tiles(c):
                c[i, j] = T.cast(a[i, j], "float32")
            T.copy(c, C)

    return main
