"""Multicore programs and whole-tensor references for Device IR and TTNN."""

from dataclasses import dataclass
import math

import torch

from tilelang.tenstorrent import language as T
from testing.python.tenstorrent.workloads import get_workload


COMMUNICATION_CASES = ("point", "same-endpoints", "orthogonal", "orthogonal-loop")
FLASH = "flash_attention.multicore"
MIXED_FLASH = "flash_attention.mixed"
MULTICORE_CASES = (*COMMUNICATION_CASES, FLASH, MIXED_FLASH)


@dataclass(frozen=True)
class MulticoreCase:
    program: object
    inputs: tuple[torch.Tensor, ...]
    expected: torch.Tensor
    rounds: int
    rtol: float = 0.0
    atol: float = 0.0
    seed: int | None = None

    def check(self, actual):
        torch.testing.assert_close(actual.float(), self.expected, rtol=self.rtol, atol=self.atol)


def _point(pair):
    height = 64 if pair else 32

    @T.prim_func
    def main(A: T.Tensor((height, 32), "float32"), C: T.Tensor((height, 32), "float32")):
        with T.Kernel(2, 1, threads=1) as (x, _y):
            src = T.alloc_shared((32, 32), "float32")
            dst = T.alloc_shared((32, 32), "float32")
            if pair:
                other_src = T.alloc_shared((32, 32), "float32")
                other_dst = T.alloc_shared((32, 32), "float32")
            if x == 0:
                T.copy(A[:32, :], src)
            T.comm.transfer(src=src, dst=dst, src_core=(0, 0), dst_cores=(1, 0))
            if pair:
                if x == 0:
                    T.copy(A[32:, :], other_src)
                T.comm.transfer(src=other_src, dst=other_dst, src_core=(0, 0), dst_cores=(1, 0))
            if x == 1:
                # Consume in reverse order so both independent payloads must survive.
                if pair:
                    T.copy(other_dst, C[32:, :])
                T.copy(dst, C[:32, :])

    return main


def _orthogonal(rounds):
    @T.prim_func
    def main(A: T.Tensor((128 * rounds, 32), "float32"), C: T.Tensor((256 * rounds, 32), "float32")):
        with T.Kernel(2, 2, threads=1) as (x, y):
            row_src = T.alloc_shared((32, 32), "float32")
            row_dst = T.alloc_shared((32, 32), "float32")
            col_src = T.alloc_shared((32, 32), "float32")
            col_dst = T.alloc_shared((32, 32), "float32")
            for step in T.serial(rounds):
                if x == 0:
                    row = 128 * step + 32 * y
                    T.copy(A[row : row + 32, :], row_src)
                T.comm.broadcast(src=row_src, dst=row_dst, src_core=(0, y), dst_cores=T.comm.CoreRange((0, y), (2, y + 1)))
                if y == 0:
                    col = 128 * step + 64 + 32 * x
                    T.copy(A[col : col + 32, :], col_src)
                T.comm.broadcast(src=col_src, dst=col_dst, src_core=(x, 0), dst_cores=T.comm.CoreRange((x, 0), (x + 1, 2)))
                out = 256 * step + 64 * (2 * y + x)
                T.copy(row_dst, C[out : out + 32, :])
                T.copy(col_dst, C[out + 32 : out + 64, :])

    return main


def _attention(name):
    case = get_workload(name)
    params = dict(case.parameters)
    seed = 17
    generator = torch.Generator().manual_seed(seed)
    width = params["head_dim"]

    def panel(length):
        return torch.randn(params["batch"], params["heads"], length, width, generator=generator).bfloat16()

    q, k, v = panel(params["seq_q"]), panel(params["seq_kv"]), panel(params["seq_kv"])
    # One uniform row, then queries that strongly favor opposite K/V panels.
    q[:, :, :3].zero_()
    q[:, :, 1, 0] = -8
    q[:, :, 2, 0] = 8
    split = params["block_kv"]
    k[:, :, :split, 0] = -1
    k[:, :, split:, 0] = 1
    v[:, :, :split] -= 0.5
    v[:, :, split:] += 0.5
    if name == MIXED_FLASH:
        # On row 3 the first K tile contributes 512 +/- 1, the second
        # contributes -512. Premature BF16 packing makes both scores zero.
        q[..., [1, 2, 32]] = 0
        q[:, :, 3] = 0
        q[:, :, 3, [1, 2, 32]] = 1
        k[..., 1], k[..., 32] = 512, -512
        k[:, :, :split, 2], k[:, :, split:, 2] = -1, 1
    # Compare online attention against one dense FP32 softmax of the actual BF16 inputs.
    scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(width)
    expected = scores.softmax(dim=-1) @ v.float()
    # At seed 17 the rounded Device model differs by up to 0.00942 (all BF16)
    # and 0.00548 (mixed). Keep the same provisional device tolerances.
    return MulticoreCase(case.build(), (q, k, v), expected, params["seq_kv"] // split, rtol=0.03, atol=0.02, seed=seed)


def multicore_case(name):
    if name in (FLASH, MIXED_FLASH):
        return _attention(name)
    if name not in COMMUNICATION_CASES:
        raise ValueError(f"Unknown communication case {name}")
    rounds = 3 if name == "orthogonal-loop" else 1
    tile = (torch.arange(32)[:, None] + 3 * torch.arange(32)[None, :]) % 17
    count = {"point": 1, "same-endpoints": 2}.get(name, 4)
    panels = (tile + torch.arange(rounds * count)[:, None, None] * 17).float()
    source = panels.flatten(0, 1)
    if count != 4:
        return MulticoreCase(_point(count == 2), (source,), source.clone(), rounds)
    # Each Core in row-major order receives its row and its column, including loopback.
    expected = panels.reshape(rounds, 4, 32, 32)[:, [0, 2, 0, 3, 1, 2, 1, 3]].reshape(-1, 32)
    return MulticoreCase(_orthogonal(rounds), (source,), expected, rounds)
