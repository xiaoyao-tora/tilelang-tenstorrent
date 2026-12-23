"""LayerNorm workload for reduction, broadcast, and SFPU Device lowering."""

from tilelang.tenstorrent import language as T


_TILE = 32


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def make_layer_norm(
    rows: int = 64,
    hidden: int = 64,
    *,
    core_rows: int = 2,
    epsilon: float = 1.0e-5,
):
    """Return an aligned row-parallel LayerNorm PrimFunc.

    Weight and Bias are row-expanded because the current shared-DFB contract
    requires tile-aligned allocation extents. Statistics remain FP32 until the
    final output materialization.
    """
    for name, value in (("rows", rows), ("hidden", hidden), ("core_rows", core_rows)):
        _positive_int(name, value)
    if rows % core_rows:
        raise ValueError(f"rows={rows} must be divisible by core_rows={core_rows}")
    block_rows = rows // core_rows
    if block_rows % _TILE or hidden % _TILE:
        raise ValueError("local row blocks and hidden must be divisible by 32")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon!r}")

    annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}
    parameter_annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 1}
    inv_hidden = T.float32(1.0 / hidden)
    epsilon_value = T.float32(float(epsilon))

    @T.prim_func
    def layer_norm(
        X: T.Tensor((rows, hidden), "bfloat16"),
        Weight: T.Tensor((block_rows, hidden), "bfloat16"),
        Bias: T.Tensor((block_rows, hidden), "bfloat16"),
        Output: T.Tensor((rows, hidden), "bfloat16"),
    ):
        with T.Kernel(1, core_rows, threads=1) as (_core_x, core_y):
            row_begin = core_y * block_rows
            x_shared = T.alloc_shared((block_rows, hidden), "bfloat16", annotations=annotations)
            weight_shared = T.alloc_shared((block_rows, hidden), "bfloat16", annotations=parameter_annotations)
            bias_shared = T.alloc_shared((block_rows, hidden), "bfloat16", annotations=parameter_annotations)
            output_shared = T.alloc_shared((block_rows, hidden), "bfloat16", annotations=annotations)
            centered_square = T.alloc_fragment((block_rows, hidden), "float32")
            row_sum = T.alloc_fragment((block_rows, 1), "float32")
            row_variance_sum = T.alloc_fragment((block_rows, 1), "float32")

            T.copy(X[row_begin : row_begin + block_rows, 0:hidden], x_shared)
            T.copy(Weight, weight_shared)
            T.copy(Bias, bias_shared)

            # Convert before arithmetic so all operands of each broadcast are FP32.
            x_fp = T.alloc_shared((block_rows, hidden), "float32", annotations=annotations)
            for row, col in T.Tiles(x_fp):
                x_fp[row, col] = T.cast(x_shared[row, col], "float32")
            weight_fp = T.alloc_shared((block_rows, hidden), "float32", annotations=annotations)
            for row, col in T.Tiles(weight_fp):
                weight_fp[row, col] = T.cast(weight_shared[row, col], "float32")
            bias_fp = T.alloc_shared((block_rows, hidden), "float32", annotations=annotations)
            for row, col in T.Tiles(bias_fp):
                bias_fp[row, col] = T.cast(bias_shared[row, col], "float32")
            # TT-Lang needs separate unpack modes for reduction and elementwise reads.
            x_for_sum = T.alloc_shared((block_rows, hidden), "float32", annotations=annotations)
            for row, col in T.Tiles(x_for_sum):
                x_for_sum[row, col] = T.cast(x_shared[row, col], "float32")

            T.reduce_sum(x_for_sum, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(centered_square):
                centered_square[row, col] = x_fp[row, col] - row_sum[row, 0] * inv_hidden
            for row, col in T.Tiles(centered_square):
                centered_square[row, col] = centered_square[row, col] * centered_square[row, col]
            T.reduce_sum(centered_square, row_variance_sum, dim=1, clear=True)

            result_fp = T.alloc_shared((block_rows, hidden), "float32", annotations=annotations)
            for row, col in T.Tiles(result_fp):
                result_fp[row, col] = (x_fp[row, col] - row_sum[row, 0] * inv_hidden) * T.rsqrt(
                    row_variance_sum[row, 0] * inv_hidden + epsilon_value
                ) * weight_fp[row, col] + bias_fp[row, col]

            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(result_fp[row, col], "bfloat16")
            T.copy(
                output_shared,
                Output[row_begin : row_begin + block_rows, 0:hidden],
            )

    return layer_norm
