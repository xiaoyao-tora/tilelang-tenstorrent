"""Wormhole B0 regression programs shared by offline and device tests."""

from tilelang.tenstorrent import language as T


TRANSPOSE_SIZES = ((64, 96), (256, 384))
GEMM_SIZES = ((32, 32, 32), (64, 64, 128))
# Core count and per-core M, N, K.
FRAGMENT_CASES = ((1, 32, 32, 32), (1, 64, 64, 64), (1, 32, 128, 64), (2, 32, 32, 32), (2, 32, 32, 128), (4, 32, 32, 64))

TILE = 32
_BLOCK_ROWS, _BLOCK_COLS = 64, 32
_DTYPE = "bfloat16"
_DFB_ANNOTATIONS = {"tt.tile_shape": (TILE, TILE), "tt.dfb_block_count": 2}


def transpose_fp32(rows: int, cols: int, *, block_cols: int = _BLOCK_COLS):
    block_rows = _BLOCK_ROWS

    @T.prim_func
    def wormhole_transpose(X: T.Tensor((rows, cols), "float32"), Y: T.Tensor((cols, rows), "float32")):
        with T.Kernel(1, 1, threads=1):
            source = T.alloc_shared((block_rows, block_cols), "float32", annotations=_DFB_ANNOTATIONS)
            transposed = T.alloc_shared((block_cols, block_rows), "float32", annotations=_DFB_ANNOTATIONS)
            for block in T.serial((rows // block_rows) * (cols // block_cols)):
                row = (block // (cols // block_cols)) * block_rows
                col = (block % (cols // block_cols)) * block_cols
                T.copy(X[row : row + block_rows, col : col + block_cols], source)
                T.transpose(source, transposed)
                T.copy(transposed, Y[col : col + block_cols, row : row + block_rows])

    return wormhole_transpose


def copy_fp32(rows: int, cols: int):
    block_rows, block_cols = _BLOCK_ROWS, _BLOCK_COLS

    @T.prim_func
    def wormhole_copy(X: T.Tensor((rows, cols), "float32"), Y: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1, 1, threads=1):
            source = T.alloc_shared((block_rows, block_cols), "float32", annotations=_DFB_ANNOTATIONS)
            for block in T.serial((rows // block_rows) * (cols // block_cols)):
                row = (block // (cols // block_cols)) * block_rows
                col = (block % (cols // block_cols)) * block_cols
                T.copy(X[row : row + block_rows, col : col + block_cols], source)
                T.copy(source, Y[row : row + block_rows, col : col + block_cols])

    return wormhole_copy


def gemm_kernel(m, n, k, *, accum_dtype="float32"):
    """Use one BF16 rounding at the output of the full contraction."""

    @T.prim_func
    def wormhole_gemm(A: T.Tensor((m, k), _DTYPE), B: T.Tensor((k, n), _DTYPE), Y: T.Tensor((m, n), _DTYPE)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, k), _DTYPE, annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            accum = T.alloc_fragment((m, n), accum_dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, accum, clear_accum=True)
            result = T.alloc_shared((m, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            T.copy(accum, result)
            T.copy(result, Y)

    return wormhole_gemm


def gemm_fp32_kernel(m, n, k, *, fragment=False, cores=1):
    @T.prim_func
    def wormhole_gemm_fp32(
        A: T.Tensor((cores * m, k), "float32"),
        B: T.Tensor((k, n), "float32"),
        Y: T.Tensor((cores * m, n), "float32"),
    ):
        with T.Kernel(cores, 1, threads=1) as (x, _):
            row = x * m
            a = T.alloc_shared((m, k), "float32", annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), "float32", annotations=_DFB_ANNOTATIONS)
            if fragment:
                result = T.alloc_fragment((m, n), "float32")
                output = T.alloc_fragment((m, n), "float32")
            else:
                result = T.alloc_shared((m, n), "float32", annotations=_DFB_ANNOTATIONS)
            T.copy(A[row : row + m, 0:k], a)
            T.copy(B, b)
            T.gemm(a, b, result, clear_accum=True)
            if fragment:
                for i, j in T.Tiles(output):
                    output[i, j] = T.Cast("float32", 0.5) * result[i, j]
                T.copy(output, Y[row : row + m, 0:n])
            else:
                T.copy(result, Y[row : row + m, 0:n])

    return wormhole_gemm_fp32


def fused_kernel(m, n, k, column_bias):
    bias_shape = (TILE if column_bias else m, n)

    @T.prim_func
    def wormhole_gemm_scale_bias(
        A: T.Tensor((m, k), _DTYPE), B: T.Tensor((k, n), _DTYPE), Bias: T.Tensor(bias_shape, _DTYPE), Y: T.Tensor((m, n), _DTYPE)
    ):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, k), _DTYPE, annotations=_DFB_ANNOTATIONS)
            b = T.alloc_shared((k, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            bias = T.alloc_shared(bias_shape, _DTYPE, annotations=_DFB_ANNOTATIONS)
            accum = T.alloc_fragment((m, n), _DTYPE)
            result = T.alloc_fragment((m, n), _DTYPE)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Bias, bias)
            T.gemm(a, b, accum, clear_accum=True)
            for i, j in T.Tiles(result):
                result[i, j] = T.Cast(_DTYPE, 0.5) * accum[i, j] + bias[0 if column_bias else i, j]
            T.copy(result, Y)

    return wormhole_gemm_scale_bias


def scale_bias_kernel(m, n, column_bias):
    bias_shape = (TILE if column_bias else m, n)

    @T.prim_func
    def wormhole_scale_bias(P: T.Tensor((m, n), _DTYPE), Bias: T.Tensor(bias_shape, _DTYPE), Y: T.Tensor((m, n), _DTYPE)):
        with T.Kernel(1, 1, threads=1):
            product = T.alloc_shared((m, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            bias = T.alloc_shared(bias_shape, _DTYPE, annotations=_DFB_ANNOTATIONS)
            result = T.alloc_shared((m, n), _DTYPE, annotations=_DFB_ANNOTATIONS)
            T.copy(P, product)
            T.copy(Bias, bias)
            for i, j in T.Tiles(result):
                result[i, j] = T.Cast(_DTYPE, 0.5) * product[i, j] + bias[0 if column_bias else i, j]
            T.copy(result, Y)

    return wormhole_scale_bias
