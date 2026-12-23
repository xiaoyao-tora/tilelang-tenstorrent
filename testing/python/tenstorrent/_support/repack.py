"""BRISC scheduling cases and a bounded host replay of generated data movement kernels."""

import os
from pathlib import Path
import re
import shlex
import subprocess

import numpy as np

from tilelang.tenstorrent import language as T


def pages(data, tile):
    """Serialize TTNN pages, then faces, then their rows and columns."""
    h, w = tile
    rows, cols = data.shape
    fh = min(16, h)
    return data.reshape(rows // h, h // fh, fh, cols // w, w // 16, 16).transpose(0, 3, 1, 4, 2, 5).ravel()


def replay_repack(adapter, tmp_path, transfers, *, core_x=0):
    """Each transfer has a source and expected target in physical lane order."""
    sources = [(kind, Path(path).read_text()) for path, kind in adapter.compiled_kernel.kernel_paths]
    (brisc,) = [
        text
        for kind, text in sources
        if kind == "noc" and ".get_read_ptr()" in text and ".get_write_ptr()" in text and "async_" not in text
    ]
    events = re.findall(r"cb_ctarg_(\d+)\.(wait_front|reserve_back|pop_front|push_back)", brisc)
    peers = "\n".join(text for _, text in sources if text != brisc)
    assert events and len(events) % 4 == 0
    for k in range(0, len(events), 4):
        read, write, push, pop = events[k : k + 4]
        assert read[0] != write[0]
        assert (read[1], write[1], pop, push) == ("wait_front", "reserve_back", (read[0], "pop_front"), (write[0], "push_back"))
        assert f"cb_ctarg_{read[0]}.push_back(" in peers
        assert f"cb_ctarg_{write[0]}.wait_front(" in peers
        assert f"cb_ctarg_{write[0]}.pop_front(" in peers
    arrays = []
    for src, dst in transfers:
        assert src.dtype == dst.dtype or (src.dtype == np.uint16 and dst.dtype == np.uint32)
        arrays.append(f"{{{src.nbytes}, {dst.nbytes}}}")
    cpp = (
        f"#define get_absolute_logical_x() {core_x}\n"
        """
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstring>
#define tt_l1_ptr
#define get_compile_time_arg_val(i) i
static size_t sizes[][2] = { """
        + ", ".join(arrays)
        + """ };
static size_t job = 0;
struct CircularBuffer {
  explicit CircularBuffer(int) {}
  uint8_t *data = nullptr;
  void wait_front(int) {
    assert(!data && job < sizeof(sizes) / sizeof(*sizes));
    size_t size = sizes[job][0];
    data = new uint8_t[size];
    assert(fread(data, 1, size, stdin) == size);
  }
  void reserve_back(int) {
    assert(!data);
    size_t size = sizes[job][1];
    data = new uint8_t[size];
    memset(data, 0xa5, size);
  }
  uint8_t *get_read_ptr() { return data; }
  uint8_t *get_write_ptr() { return data; }
  void pop_front(int) { delete[] data; data = nullptr; }
  void push_back(int) {
    fwrite(data, 1, sizes[job++][1], stdout);
    pop_front(0);
  }
};
"""
        + brisc[brisc.index("void kernel_main()") :]
        + """
int main() { kernel_main(); assert(job == sizeof(sizes) / sizeof(*sizes)); }
"""
    )
    binary = tmp_path / "repack"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run([*compiler, "-std=c++17", "-x", "c++", "-", "-o", binary], input=cpp, text=True, check=True, timeout=60)
    actual = subprocess.check_output([binary], input=b"".join(src.tobytes() for src, _ in transfers), timeout=10)
    expected = b"".join(dst.tobytes() for _, dst in transfers)
    np.testing.assert_array_equal(np.frombuffer(actual, dtype=np.uint8), np.frombuffer(expected, dtype=np.uint8))


def masked_transfer(shape, axis, dtype, fill):
    height, width = ((d + 31) // 32 * 32 for d in shape)
    data = np.arange(height * width, dtype="uint16" if dtype == "bfloat16" else "uint32").reshape(height, width)
    # NaNs and nonzero data must be overwritten, even for a sum.
    data.swapaxes(axis, 0)[shape[axis] :] = np.iinfo(data.dtype).max
    target = data.copy()
    target.swapaxes(axis, 0)[shape[axis] :] = fill
    return pages(data, (32, 32)), pages(target, (32, 32))


def panel_transpose(pipelined):
    def iterations():
        return T.Pipelined(4, num_stages=2) if pipelined else T.serial(4)

    @T.prim_func
    def main(A: T.Tensor((128, 64), "float32"), C: T.Tensor((64, 128), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "float32")
            c = T.alloc_shared((64, 32), "float32")
            for k in iterations():
                T.copy(A[k * 32 : k * 32 + 32, :], a)
                T.transpose(a, c)
                T.copy(c, C[:, k * 32 : k * 32 + 32])

    return main


def guarded_transpose():
    @T.prim_func
    def main(A: T.Tensor((64, 64), "float32"), C: T.Tensor((64, 64), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(2, 1, threads=1) as (x, _y):
            a = T.alloc_shared((32, 64), "float32")
            b = T.alloc_shared((64, 32), "float32")
            if x == 0:
                T.copy(A[:32, :], a)
                T.transpose(a, b)
                T.copy(b, C[:, :32])
            else:
                T.copy(A[32:, :], a)
                T.transpose(a, b)
                T.copy(b, C[:, 32:])

    return main


def loop_carried_transpose():
    @T.prim_func
    def main(A: T.Tensor((32, 64), "float32"), C: T.Tensor((32, 64), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "float32")
            b = T.alloc_shared((64, 32), "float32")
            c = T.alloc_shared((64, 32), "float32")
            T.copy(A, a)
            for _ in T.serial(3):
                T.transpose(a, b)
                for i, j in T.Tiles(c):
                    c[i, j] = b[i, j] + b[i, j]
                T.transpose(c, a)
            T.copy(a, C)

    return main


def transpose_transfer():
    @T.prim_func
    def main(A: T.Tensor((32, 64), "float32"), C: T.Tensor((32, 64), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(2, 1, threads=1) as (x, _y):
            a = T.alloc_shared((32, 64), "float32")
            b = T.alloc_shared((64, 32), "float32")
            c = T.alloc_shared((64, 32), "float32")
            d = T.alloc_shared((32, 64), "float32")
            if x == 0:
                T.copy(A, a)
                T.transpose(a, b)
            T.comm.transfer(src=b, dst=c, src_core=(0, 0), dst_cores=(1, 0))
            if x == 1:
                T.transpose(c, d)
                T.copy(d, C)

    return main
