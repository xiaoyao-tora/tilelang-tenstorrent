"""Bounded Tensor transfer windows for structured Device pipeline loops."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import tirx


@dataclass(frozen=True)
class _Transfer:
    acquire: tirx.Evaluate
    copy: tirx.Evaluate
    wait: tirx.Evaluate
    release: tirx.Evaluate | None = None


def _operations(stmt):
    if isinstance(stmt, tirx.SeqStmt):
        for child in stmt.seq:
            yield from _operations(child)
    elif isinstance(stmt, tirx.SBlockRealize) and str(stmt.block.name_hint) == "tt_device_stream_work":
        # Core guards must remain around the whole window. Never hoist out of
        # an IfThenElse, a nested loop, or a PipeNet callback.
        if "tt.communication_role" in stmt.block.annotations:
            raise NotImplementedError("delayed pipeline cannot reorder PipeNet transactions")
        yield from _operations(stmt.block.body)
    elif isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        yield stmt
    else:
        raise NotImplementedError("delayed pipeline requires straight-line Tensor transfers")


def _transfers(emitter, body):
    loads, stores = [], []
    streams = set()
    inputs, outputs = set(), set()
    statements = list(_operations(body))
    index = 0
    while index < len(statements):
        load = statements[index].value.op.name == "tl.tt.dfb_reserve"
        names = (
            ("tl.tt.dfb_reserve", "tl.tt.tensor_to_dfb_nd", "tl.tt.dfb_copy_wait")
            if load
            else ("tl.tt.dfb_wait", "tl.tt.dfb_to_tensor_nd", "tl.tt.dfb_copy_wait", "tl.tt.dfb_release")
        )
        group = statements[index : index + len(names)]
        if tuple(stmt.value.op.name for stmt in group) != names:
            raise NotImplementedError("delayed pipeline requires complete Tensor load or export transactions")
        transfer = _Transfer(*group)
        stream = emitter.dfb_id(transfer.acquire.value.args[0])
        if stream in streams or any(emitter.dfb_id(stmt.value.args[1 if load and i == 1 else 0]) != stream for i, stmt in enumerate(group)):
            raise NotImplementedError("delayed pipeline requires one independent DFB per transfer site")
        streams.add(stream)
        tensor = emitter.resource_id(transfer.copy.value.args[0 if load else 1], "tl.tt.tensor_ref")
        (inputs if load else outputs).add(tensor)
        (loads if load else stores).append(transfer)
        index += len(group)
    if inputs & outputs:
        raise NotImplementedError("delayed pipeline cannot prefetch an inout Tensor")
    return loads, stores, len(outputs) == len(stores)


def emit_transfer_window(emitter, loop) -> bool:
    """Issue reads D-1 iterations ahead of writes, with one live copy per CB."""
    stages = int(loop.annotations["tt.pipeline_stages"])
    extent = int(loop.extent)
    lag = min(stages, extent) - 1
    if not lag or str(loop.annotations["tt.pipeline_wait_policy"]) != "delayed":
        return False
    loads, stores, distinct_outputs = _transfers(emitter, loop.body)
    if not loads or not stores:
        # With only one direction the CB capacity already bounds how far its
        # producer can advance, and there is no opposite transfer to overlap.
        return False

    b = emitter.bindings
    constant = emitter.scalar.index_constant
    minimum = int(loop.min)
    previous = emitter.scalar_values.get(loop.loop_var)

    def issue(transfer):
        emitter.emit_statement(transfer.acquire)
        emitter.emit_statement(transfer.copy)

    def complete(transfer):
        emitter.emit_statement(transfer.wait)
        if transfer.release is not None:
            emitter.emit_statement(transfer.release)

    def phase(begin, end, *, read, write):
        operation = b.scf.ForOp(constant(begin), constant(end), constant(1), [])
        with emitter._isolated_transient_state(), b.ir.InsertionPoint(operation.body):
            index = operation.induction_variable
            if minimum:
                index = b.arith.addi(index, constant(minimum))
            if read:
                emitter.scalar_values[loop.loop_var] = index
                for transfer in loads:
                    issue(transfer)
            if write:
                emitter.scalar_values[loop.loop_var] = b.arith.subi(index, constant(lag)) if read else index
                for transfer in stores:
                    issue(transfer)
                    if not distinct_outputs:
                        # Multiple writes to the same Tensor can overlap.
                        complete(transfer)
            if read:
                for transfer in loads:
                    complete(transfer)
            if write and distinct_outputs:
                for transfer in stores:
                    complete(transfer)
            b.scf.YieldOp([])

    try:
        # Publishing each read before its next reserve advances the CB write
        # pointer. Only independent read and write handles overlap in steady
        # state. The first write consumes an already published iteration.
        phase(0, lag, read=True, write=False)
        phase(lag, extent, read=True, write=True)
        phase(extent - lag, extent, read=False, write=True)
    finally:
        if previous is None:
            emitter.scalar_values.pop(loop.loop_var, None)
        else:
            emitter.scalar_values[loop.loop_var] = previous
    return True
