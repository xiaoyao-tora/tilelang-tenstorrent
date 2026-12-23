"""Full logical matrices with partial final TTNN pages."""

from tilelang.tenstorrent import language as T


def tail_add(shape, dtype):
    @T.prim_func
    def main(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype), C: T.Tensor(shape, dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, dtype)
            b = T.alloc_shared(shape, dtype)
            c = T.alloc_shared(shape, dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Tiles(c):
                c[i, j] = a[i, j] + b[i, j]
            T.copy(c, C)

    return main


def tail_reduce(shape, dtype, kind="max", axis=1, keepdims=True, computed=False):
    output = (shape[1 - axis],)
    if keepdims:
        output = (shape[0], 1) if axis == 1 else (1, shape[1])

    @T.prim_func
    def main(A: T.Tensor(shape, dtype), C: T.Tensor(output, dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, dtype)
            c = T.alloc_shared(output, dtype)
            T.copy(A, a)
            if computed:
                b = T.alloc_shared(shape, dtype)
                if kind == "sum":
                    for i, j in T.Tiles(b):
                        b[i, j] = T.exp(a[i, j])
                else:
                    for i, j in T.Tiles(b):
                        b[i, j] = a[i, j] + a[i, j]
                T.reduce(b, c, kind, axis, True)
            else:
                T.reduce(a, c, kind, axis, True)
            T.copy(c, C)

    return main


def tail_gemm(m, n, k, dtype, transpose=False, *, computed=False):
    rhs = (n, k) if transpose else (k, n)

    @T.prim_func
    def main(A: T.Tensor((m, k), dtype), B: T.Tensor(rhs, dtype), C: T.Tensor((m, n), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, k), dtype)
            b = T.alloc_shared(rhs, dtype)
            c = T.alloc_shared((m, n), dtype)
            T.copy(A, a)
            T.copy(B, b)
            if computed:
                x = T.alloc_shared((m, k), dtype)
                y = T.alloc_shared(rhs, dtype)
                for i, j in T.Tiles(x):
                    x[i, j] = a[i, j] + a[i, j]
                for i, j in T.Tiles(y):
                    y[i, j] = b[i, j] + b[i, j]
                T.gemm(x, y, c, transpose_B=transpose, clear_accum=True)
            else:
                T.gemm(a, b, c, transpose_B=transpose, clear_accum=True)
            T.copy(c, C)

    return main


def tail_softmax(shape):
    rows = (shape[0], 1)

    @T.prim_func
    def main(A: T.Tensor(shape, "float32"), C: T.Tensor(shape, "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, "float32")
            high = T.alloc_shared(rows, "float32")
            exp = T.alloc_shared(shape, "float32")
            total = T.alloc_shared(rows, "float32")
            c = T.alloc_shared(shape, "float32")
            T.copy(A, a)
            T.reduce_max(a, high, dim=1, clear=True)
            for i, j in T.Tiles(exp):
                exp[i, j] = T.exp(a[i, j] - high[i, 0])
            T.reduce_sum(exp, total, dim=1, clear=True)
            for i, j in T.Tiles(c):
                c[i, j] = exp[i, j] / total[i, 0]
            T.copy(c, C)

    return main
