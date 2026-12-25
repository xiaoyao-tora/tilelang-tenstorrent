"""Single-launch BF16 SUMMA with a pointwise epilogue on the same core."""

from testing.python.tenstorrent.e2e.gemm_variation.kernel import make_panel_loader
from tilelang.tenstorrent import language as T


def make_gemm_epilogue(
    epilogue: str,
    *,
    dm_schedule="row_col",
    core_m=2,
    core_n=2,
    block_m=64,
    block_n=64,
    block_k=64,
    k_stages=4,
    blocks_m=1,
    blocks_n=1,
):
    """Apply an activation or residual directly to the completed fragment.

    The native SiLU uses the SFPU intrinsic. The ordinary SiLU uses the
    specified exp/div expression, preserving its intermediate rounding.
    """
    if epilogue not in (
        "relu",
        "silu",
        "silu_native",
        "residual",
        "silu_residual",
        "silu_native_residual",
        "affine",
        "silu_mul",
        "reuse_residual",
    ):
        raise ValueError(f"Unknown GEMM epilogue {epilogue!r}")
    if not all(type(x) is int and x > 0 for x in (core_m, core_n, block_m, block_n, block_k, k_stages, blocks_m, blocks_n)):
        raise ValueError("Block sizes, grid dimensions and stage count must be positive integers")
    if any(size % 32 for size in (block_m, block_n, block_k)):
        raise ValueError("Block sizes must be multiples of 32")

    bm, bn, bk = block_m, block_n, block_k
    m, n, k = core_m * blocks_m * bm, core_n * blocks_n * bn, k_stages * bk
    panel = {"tt.dfb_block_count": 2, "tt.tile_shape": (32, 32)}
    load_panels = make_panel_loader(bm, bn, bk, core_n, core_m)
    has_residual = epilogue.endswith("residual") or epilogue == "affine"

    @T.macro
    def compute(A, B, R, S, C):
        with T.Kernel(core_n, core_m, threads=1) as (x, y):
            a = T.alloc_shared((bm, bk), "bfloat16", annotations=panel)
            b = T.alloc_shared((bk, bn), "bfloat16", annotations=panel)
            acc = T.alloc_fragment((bm, bn), "bfloat16")
            out = T.alloc_fragment((bm, bn), "bfloat16")
            if has_residual:
                skip = T.alloc_shared((bm, bn), "bfloat16", annotations={"tt.dfb_block_count": 1, "tt.tile_shape": (32, 32)})
            if epilogue == "affine":
                bias = T.alloc_shared((bm, bn), "bfloat16")
            if epilogue in ("silu_mul", "reuse_residual"):
                tmp = T.alloc_fragment((bm, bn), "bfloat16")
            for mi in T.serial(blocks_m):
                for ni in T.serial(blocks_n):
                    row, col = (y * blocks_m + mi) * bm, (x * blocks_n + ni) * bn
                    T.clear(acc)
                    for stage in T.serial(k_stages):
                        load_panels(A, B, a, b, x, y, row, col, stage)
                        T.gemm(a, b, acc, clear_accum=False)
                    if has_residual:
                        T.copy(R[row : row + bm, col : col + bn], skip)
                    if epilogue == "affine":
                        T.copy(S[row : row + bm, col : col + bn], bias)
                        for i, j in T.Tiles(out):
                            out[i, j] = acc[i, j] * skip[i, j] + bias[i, j]
                    elif epilogue == "silu_mul":
                        for i, j in T.Tiles(tmp):
                            tmp[i, j] = T.silu(acc[i, j])
                        for i, j in T.Tiles(out):
                            out[i, j] = tmp[i, j] * acc[i, j]
                    elif epilogue == "reuse_residual":
                        for i, j in T.Tiles(tmp):
                            tmp[i, j] = acc[i, j] * skip[i, j]
                        for i, j in T.Tiles(out):
                            out[i, j] = tmp[i, j] + skip[i, j]
                    elif epilogue == "silu":
                        for i, j in T.Tiles(out):
                            out[i, j] = acc[i, j] / (T.bfloat16(1.0) + T.exp(-acc[i, j]))
                    elif epilogue == "silu_native":
                        for i, j in T.Tiles(out):
                            out[i, j] = T.silu(acc[i, j])
                    elif epilogue == "relu":
                        for i, j in T.Tiles(out):
                            out[i, j] = T.max(acc[i, j], T.bfloat16(0))
                    elif epilogue == "silu_native_residual":
                        for i, j in T.Tiles(out):
                            out[i, j] = T.silu(acc[i, j]) + skip[i, j]
                    elif epilogue == "silu_residual":
                        for i, j in T.Tiles(out):
                            out[i, j] = acc[i, j] / (T.bfloat16(1.0) + T.exp(-acc[i, j])) + skip[i, j]
                    else:
                        for i, j in T.Tiles(out):
                            out[i, j] = acc[i, j] + skip[i, j]
                    T.copy(out, C[row : row + bm, col : col + bn])

    if not has_residual:

        @T.prim_func
        def activation(A: T.Tensor((m, k), "bfloat16"), B: T.Tensor((k, n), "bfloat16"), C: T.Tensor((m, n), "bfloat16")):
            T.func_attr({"tt.dm_schedule": dm_schedule})
            compute(A, B, None, None, C)

        return activation

    if epilogue == "affine":

        @T.prim_func
        def affine(
            A: T.Tensor((m, k), "bfloat16"),
            B: T.Tensor((k, n), "bfloat16"),
            R: T.Tensor((m, n), "bfloat16"),
            S: T.Tensor((m, n), "bfloat16"),
            C: T.Tensor((m, n), "bfloat16"),
        ):
            T.func_attr({"tt.dm_schedule": dm_schedule})
            compute(A, B, R, S, C)

        return affine

    @T.prim_func
    def residual(
        A: T.Tensor((m, k), "bfloat16"),
        B: T.Tensor((k, n), "bfloat16"),
        R: T.Tensor((m, n), "bfloat16"),
        C: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tt.dm_schedule": dm_schedule})
        compute(A, B, R, None, C)

    return residual
