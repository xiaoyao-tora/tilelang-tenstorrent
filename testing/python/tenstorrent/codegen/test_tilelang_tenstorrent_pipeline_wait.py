"""Check serial and pipelined Tensor transfers, including signed loop indices."""

import importlib.util
import operator
from pathlib import Path
import re

import pytest
from tilelang import tvm
from tilelang.tenstorrent import codegen, language as T, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION

from testing.python.tenstorrent._support.loop_cases import make_pipeline
from testing.python.tenstorrent.hardware.utils import compile_kernel


def _index(value, iv=None, iteration=0, *, mask=-1):
    """Evaluate index arithmetic exactly, or mask each operation to replay size_t."""
    if iv is not None and value == iv:
        return iteration
    op = value.owner
    if op.name == "arith.constant":
        return int(op.attributes["value"]) & mask
    if op.name == "arith.index_cast":
        assert str(value.type) == "i32"
        return _index(op.operands[0], iv, iteration, mask=mask) & 0xFFFFFFFF
    if op.name == "arith.select":
        condition, yes, no = op.operands
        selected = yes if _index(condition, iv, iteration, mask=mask) else no
        return _index(selected, iv, iteration, mask=mask)
    lhs, rhs = (_index(arg, iv, iteration, mask=mask) for arg in op.operands)
    if op.name == "arith.cmpi":
        from ttl.dialects.arith import CmpIPredicate

        pred = CmpIPredicate(int(op.attributes["predicate"])).name
        assert str(op.operands[0].type) == "i32"
        if pred.startswith("s"):
            lhs, rhs = (n - (1 << 32) if n & (1 << 31) else n for n in (lhs, rhs))
        return getattr(operator, pred[-2:])(lhs, rhs)
    if op.name in ("arith.floordivsi", "arith.remsi"):
        assert lhs >= 0 and rhs > 0, "the generated size_t operation must preserve signed TIR semantics"
        return lhs // rhs if op.name == "arith.floordivsi" else lhs % rhs
    if op.name in ("arith.minsi", "arith.maxsi"):
        # The pinned TTKernel emitter uses std::min/max<int32_t> for index.
        left, right = ((value + (1 << 31)) % (1 << 32) - (1 << 31) for value in (lhs, rhs))
        return (min(left, right) if op.name == "arith.minsi" else max(left, right)) & mask
    arithmetic = {"arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul}
    return arithmetic[op.name](lhs, rhs) & mask


def _page_program(dtype, compare, limit):
    def page(k):
        return tvm.tirx.Select(compare(T.Cast(dtype, k - 1), tvm.tirx.const(limit, dtype)), 0, 1)

    @T.prim_func
    def main(a: T.Tensor((64, 32), "bfloat16"), out: T.Tensor((160, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            panel = T.alloc_shared((32, 32), "bfloat16")
            for k in T.serial(5):
                T.copy(a[page(k) * 32 : page(k) * 32 + 32, :], panel)
                T.copy(panel, out[k * 32 : (k + 1) * 32, :])

    return main


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize(
    "dtype,compare,limit",
    [
        ("uint32", operator.lt, 2),
        ("uint32", operator.le, 2),
        ("uint32", operator.gt, 2),
        ("uint32", operator.ge, 2),
        # UINT32_MAX distinguishes wrapping at 32 bits from a size_t underflow.
        ("uint32", operator.eq, 0xFFFFFFFF),
        ("uint32", operator.ne, 0xFFFFFFFF),
        ("int32", operator.lt, 2),
        ("int64", operator.lt, 2),
    ],
)
def test_page_comparison(arch, dtype, compare, limit):
    from testing.python.tenstorrent._support.numeric import compile_numeric

    artifact, _ = compile_numeric(_page_program(dtype, compare, limit), arch)
    with artifact.context:
        reader = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        (loop,) = [op for op in reader.body.blocks[0].operations if op.operation.name == "scf.for"]
        row = next(op.operands[1] for op in loop.body.operations if op.operation.name == "ttl.tensor_slice")
        mask = 0xFFFFFFFF if dtype == "uint32" else -1
        expected = [0 if compare((k - 1) & mask, limit) else 1 for k in range(5)]
        for bits in (32, 64):
            assert [_index(row, loop.induction_variable, k, mask=(1 << bits) - 1) for k in range(5)] == expected


def test_reject_wide_page_comparison():
    from testing.python.tenstorrent._support.numeric import compile_numeric

    def compare_square(value, limit):
        # Cross 2**32 inside the loop so Lower cannot fold the predicate.
        x = value + T.int64(65535)
        return x * x < limit

    with pytest.raises(NotImplementedError, match="int64 comparison fits the 32-bit device index"):
        compile_numeric(_page_program("int64", compare_square, 1 << 32), "wormhole_b0")
    with pytest.raises(NotImplementedError, match="uint64 comparison fits the 32-bit device index"):
        compile_numeric(_page_program("uint64", operator.lt, 2), "wormhole_b0")


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("start", [0, 4])
def test_serial_negative_dividends(arch, start):
    pytest.importorskip("ttl")

    @T.prim_func
    def program(a: T.Tensor((32, 96), "bfloat16"), b: T.Tensor((96, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        T.func_attr({"tt.gemm_accumulation": "dst"})
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((32, 32), "bfloat16")
            rhs = T.alloc_shared((32, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), "float32")
            T.clear(acc)
            for k in T.serial(start, start + 5):
                col = (2 - (k - start)) % 3 * 32
                row = ((k - start - 2) // 3 + 1) * 32
                T.copy(a[:, col : col + 32], lhs)
                T.copy(b[row : row + 32, :], rhs)
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, out)

    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        (loop,) = [op for op in ncrisc.body.blocks[0].operations if op.operation.name == "scf.for"]
        a_view, b_view = [op for op in loop.body.operations if op.operation.name == "ttl.tensor_slice"]
        iterations = range(*map(_index, loop.operands))
        for bits in (32, 64):
            for offset, expected in ((a_view.operands[2], [2, 1, 0, 2, 1]), (b_view.operands[1], [0, 0, 1, 1, 1])):
                pages = [_index(offset, loop.induction_variable, k, mask=(1 << bits) - 1) for k in iterations]
                assert pages == expected


@pytest.mark.parametrize("op", [T.min, T.max])
@pytest.mark.parametrize("base", [-(1 << 31) - 2, -2, (1 << 31) - 5, (1 << 31) - 2])
def test_min_max_before_page_remainder(op, base):
    pytest.importorskip("ttl")

    @T.prim_func
    def program(a: T.Tensor((96, 32), "bfloat16"), out: T.Tensor((160, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            panel = T.alloc_shared((32, 32), "bfloat16")
            for k in T.serial(5):
                page = op(T.Cast("int64", k) + base, base + 3) % 3
                T.copy(a[page * 32 : (page + 1) * 32, :], panel)
                T.copy(panel, out[k * 32 : (k + 1) * 32, :])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    if base < -(1 << 31) or base + 4 >= 1 << 31:
        with pytest.raises(NotImplementedError, match="min/max.*signed 32-bit"):
            codegen.build_ttl_without_compile(device, target)
        return
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        (loop,) = [op for op in ncrisc.body.blocks[0].operations if op.operation.name == "scf.for"]
        row = next(op.operands[1] for op in loop.body.operations if op.operation.name == "ttl.tensor_slice")
        reference = min if op is T.min else max
        for bits in (32, 64):
            pages = [_index(row, loop.induction_variable, k, mask=(1 << bits) - 1) for k in range(5)]
            assert pages == [reference(k + base, base + 3) % 3 for k in range(5)]


@pytest.mark.parametrize("start", [(1 << 32) - 6, (1 << 32) - 5, (1 << 32) - 2])
def test_device_loop_exclusive_end(start):
    pytest.importorskip("ttl")

    @T.prim_func
    def program(a: T.Tensor((160, 32), "bfloat16"), out: T.Tensor((160, 32), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            panel = T.alloc_shared((32, 32), "bfloat16")
            for k in T.serial(start, start + 5):
                row = (k - start) * 32
                T.copy(a[row : row + 32, :], panel)
                T.copy(panel, out[row : row + 32, :])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "blackhole"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    if start + 5 >= 1 << 32:
        with pytest.raises(NotImplementedError, match="loop upper bound.*32-bit"):
            codegen.build_ttl_without_compile(device, target)
        return
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        (loop,) = [op for op in ncrisc.body.blocks[0].operations if op.operation.name == "scf.for"]
        for bits in (32, 64):
            iterations = range(*(_index(arg, mask=(1 << bits) - 1) for arg in loop.operands))
            assert list(iterations) == list(range(start, start + 5))


@pytest.mark.parametrize("nx,ny", [(5, 1), (1, 5)])
def test_core_coordinate_dividend(nx, ny):
    pytest.importorskip("ttl")

    @T.prim_func
    def program(a: T.Tensor((96, 32), "float32"), out: T.Tensor((160, 32), "float32")):
        with T.Kernel(nx, ny, threads=1) as (x, y):
            panel = T.alloc_shared((32, 32), "float32")
            core = x if nx > 1 else y
            row = ((2 - core) % 3) * 32
            T.copy(a[row : row + 32, :], panel)
            T.copy(panel, out[core * 32 : (core + 1) * 32, :])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        ops = list(ncrisc.body.blocks[0].operations)
        axis = next(op.result for op in ops if op.operation.name == ("ttl.core_x" if nx > 1 else "ttl.core_y"))
        row = next(op.operands[1] for op in ops if op.operation.name == "ttl.tensor_slice")
        assert [_index(row, axis, k, mask=0xFFFFFFFF) for k in range(5)] == [2, 1, 0, 2, 1]


@pytest.mark.parametrize("start,col_offset,row_offset", [(-2, 0, 0), (-1, 32, 0), (0, 16, 0), (0, 0, 16), (1, 0, 32)])
@pytest.mark.parametrize("accumulation,dtype", [("default", "bfloat16"), ("dst", "bfloat16"), ("dst", "float32")])
@pytest.mark.parametrize("bind_start", [False, True])
def test_serial_gemm_page_indices(start, col_offset, row_offset, accumulation, dtype, bind_start):
    pytest.importorskip("ttl")

    @T.prim_func
    def program(a: T.Tensor((32, 96), "bfloat16"), b: T.Tensor((96, 32), "bfloat16"), out: T.Tensor((32, 32), "bfloat16")):
        T.func_attr({"tt.gemm_accumulation": accumulation})
        with T.Kernel(1, 1, threads=1):
            lhs = T.alloc_shared((32, 32), "bfloat16")
            rhs = T.alloc_shared((32, 32), "bfloat16")
            acc = T.alloc_fragment((32, 32), dtype)
            T.clear(acc)
            lo = T.bind(T.int32(start)) if bind_start else start
            for k in T.serial(lo, lo + 2):
                col = (k - lo) * 32 + col_offset
                row = (k - lo) * 32 + row_offset
                T.copy(a[:, col : col + 32], lhs)
                T.copy(b[row : row + 32, :], rhs)
                T.gemm(lhs, rhs, acc, clear_accum=False)
            T.copy(acc, out)

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    if col_offset % 32 or row_offset % 32:
        # Region normalization now proves alignment before TTL emission.
        with pytest.raises(NotImplementedError, match="Tensor slice.*tile-aligned"):
            lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
        return
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    with artifact.context:
        funcs = {f.sym_name.value: f for f in artifact.body.operations}
        for slot in ("main_ncrisc", "main_trisc"):
            block = funcs[slot].body.blocks[0]
            if slot == "main_trisc" and accumulation == "dst":
                section = next(op for op in block.operations if op.operation.name == "ttl.dst_section")
                block = section.body.blocks[0]
            (loop,) = [op for op in block.operations if op.operation.name == "scf.for"]
            begin, end, step = map(_index, loop.operands)
            # Both slots must execute two iterations after lowering to size_t.
            assert begin >= 0 and step == 1 and end - begin == 2
            if slot == "main_ncrisc":
                a_view, b_view = [op for op in loop.body.operations if op.operation.name == "ttl.tensor_slice"]
                for i, iv in enumerate(range(begin, end)):
                    assert _index(a_view.operands[2], loop.induction_variable, iv) == i + col_offset // 32
                    assert _index(b_view.operands[1], loop.induction_variable, iv) == i + row_offset // 32


def _check_phase(loop, reads, writes):
    begin, end, step = map(_index, loop.operands)
    assert begin >= 0 and step == 1 and end - begin == max(len(reads), len(writes))
    ops = [op.operation for op in loop.body.operations]
    copies = [op for op in ops if op.name == "ttl.copy"]
    assert len(copies) == sum(op.name == "ttl.wait" for op in ops) == 2 * (bool(reads) + bool(writes))
    streams = set()
    for copy in copies:
        load = copy.operands[0].owner.name == "ttl.tensor_slice"
        tensor, cb = copy.operands if load else reversed(list(copy.operands))
        assert cb.owner.name == "ttl.bind_cb" and cb not in streams
        streams.add(cb)
        # Each transfer owns a unique CB acquisition and completion in the same phase.
        acquire, release = ("ttl.cb_reserve", "ttl.cb_push") if load else ("ttl.cb_wait", "ttl.cb_pop")
        (first,) = [i for i, op in enumerate(ops) if op.name == acquire and op.operands[0] == cb]
        (last,) = [i for i, op in enumerate(ops) if op.name == release and op.operands[0] == cb]
        (wait,) = [i for i, op in enumerate(ops) if op.name == "ttl.wait" and op.operands[0] == copy.result]
        assert first < ops.index(copy) < wait < last
        # The scalar indices are affine in these fixtures. Check both ends
        # of every phase, including the final write after the last load.
        expected = reads if load else writes
        offset = tensor.owner.operands[1]
        assert _index(offset, loop.induction_variable, begin) == expected[0]
        assert _index(offset, loop.induction_variable, end - 1) == expected[-1]


def _check_barriers(kernel, delayed):
    # The pinned compiler may coalesce barriers of the same direction.
    path = next(path for path, _ in kernel.adapter.compiled_kernel.kernel_paths if "ncrisc" in str(path))
    events = re.findall(r"\.(async_read_barrier|async_write_barrier|async_read|async_write|push_back|pop_front)\(", Path(path).read_text())
    pending = set()
    for event in events:
        if event in ("async_read", "async_write"):
            pending.add(event)
        elif event.endswith("_barrier"):
            pending.remove(event.removesuffix("_barrier"))
        else:
            assert ("async_read" if event == "push_back" else "async_write") not in pending
    assert not pending
    assert events.count("push_back") == events.count("async_read") > 0
    assert events.count("pop_front") == events.count("async_write") > 0
    # In the steady phase at least one output issues before the read fence.
    assert any(a == "async_read" and b == "async_write" for a, b in zip(events, events[1:])) == delayed


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("policy", ["delayed", "conservative"])
@pytest.mark.parametrize("stages,extent,start", [(1, 5, 0), (8, 1, 0), (8, 3, 4), (3, 5, -2), (3, 5, 0), (32, 1024, 0)])
def test_pipeline_wait_schedule(arch, policy, stages, extent, start, monkeypatch):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    program = make_pipeline(policy, stages, extent, start)
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    lag = min(stages, extent) - 1 if policy == "delayed" else 0
    with artifact.context:
        assert artifact.operation.verify()
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        loops = [op for op in ncrisc.body.blocks[0].operations if op.operation.name == "scf.for"]
        phases = [(range(lag, extent), range(extent - lag))]
        if lag:
            phases.insert(0, (range(lag), ()))
            phases.append(((), range(extent - lag, extent)))
        for loop, (reads, writes) in zip(loops, phases, strict=True):
            _check_phase(loop, reads, writes)

    if importlib.util.find_spec("ttnn") is None:
        pytest.skip("public TTNN JIT requires the ttnn package")
    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    _check_barriers(compile_kernel(program, arch), bool(lag))


@pytest.mark.parametrize("policy", ["delayed", "conservative", "serial"])
def test_negative_index_division_and_ordered_writes(policy):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")

    def iterations():
        if policy == "serial":
            return T.serial(-2, 3)
        return T.Pipelined(-2, 3, num_stages=3, annotations={"tt.pipeline_wait_policy": policy})

    @T.prim_func
    def program(A: T.Tensor((96, 32), "float32"), C: T.Tensor((160, 32), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), "float32")
            b = T.alloc_shared((32, 32), "float32")
            for k in iterations():
                T.copy(A[(k % 3) * 32 : (k % 3 + 1) * 32, :], a)
                T.copy(A[(k // 3 + 1) * 32 : (k // 3 + 2) * 32, :], b)
                T.copy(a, C[(k + 2) * 32 : (k + 3) * 32, :])
                T.copy(b, C[(k + 2) * 32 : (k + 3) * 32, :])

    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), target)
    artifact = codegen.build_ttl_without_compile(device, target)
    reads, writes = [], []
    with artifact.context:
        ncrisc = next(f for f in artifact.body.operations if f.sym_name.value.endswith("_ncrisc"))
        loops = [op for op in ncrisc.body.blocks[0].operations if op.operation.name == "scf.for"]
        for loop in loops:
            begin, end, step = map(_index, loop.operands)
            for iteration in range(begin, end, step):
                pending = None
                for child in loop.body.operations:
                    op = child.operation
                    if op.name == "ttl.copy":
                        if op.operands[0].owner.name == "ttl.tensor_slice":
                            reads.append(_index(op.operands[0].owner.operands[1], loop.induction_variable, iteration))
                        else:
                            assert pending is None, "same-output writes must be serialized"
                            writes.append(_index(op.operands[1].owner.operands[1], loop.induction_variable, iteration))
                            pending = op.result
                    elif op.name == "ttl.wait" and pending is not None and op.operands[0] == pending:
                        pending = None
                assert pending is None
    assert reads == [page for k in range(-2, 3) for page in (k % 3, k // 3 + 1)]
    assert writes == [page for page in range(5) for _ in range(2)]
