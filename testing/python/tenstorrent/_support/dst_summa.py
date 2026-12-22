"""SUMMA variant exercising B-first panel loads without changing GEMM operands."""

from tilelang.tenstorrent import language as T


def make_b_first_summa(*, core_m, core_n, block_m, block_n, block_k, k_stages, input_dtype, accum_dtype, dm_schedule, output_padding=0):
    m, n, k = core_m * block_m, core_n * block_n, k_stages * block_k
    panels = {"tt.dfb_block_count": 2, "tt.tile_shape": (32, 32)}

    @T.prim_func
    def b_first(
        a: T.Tensor((m, k), input_dtype),
        b: T.Tensor((k, n), input_dtype),
        c: T.Tensor((m + output_padding, n + output_padding), input_dtype),
    ):
        T.func_attr({"tt.dm_schedule": dm_schedule, "tt.gemm_accumulation": "dst"})
        with T.Kernel(core_n, core_m, threads=1) as (x, y):
            lhs = T.alloc_shared((block_m, block_k), input_dtype, annotations=panels)
            rhs = T.alloc_shared((block_k, block_n), input_dtype, annotations=panels)
            acc = T.alloc_fragment((block_m, block_n), accum_dtype)
            row, col = y * block_m, x * block_n
            T.clear(acc)
            for stage in T.serial(k_stages):
                start = stage * block_k
                if y == 0:
                    T.copy(b[start : start + block_k, col : col + block_n], rhs)
                if core_m > 1:
                    T.comm.broadcast(src=rhs, dst=rhs, src_core=(x, 0), dst_cores=T.comm.CoreRange((x, 0), (x + 1, core_m)))
                if x == 0:
                    T.copy(a[row : row + block_m, start : start + block_k], lhs)
                if core_n > 1:
                    T.comm.broadcast(src=lhs, dst=lhs, src_core=(0, y), dst_cores=T.comm.CoreRange((0, y), (core_n, y + 1)))
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, c[row : row + block_m, col : col + block_n])

    return b_first
