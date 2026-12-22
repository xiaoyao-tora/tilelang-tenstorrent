"""Structured Device statement and control-flow emission."""

from __future__ import annotations

from contextlib import contextmanager

from tvm import tirx

from .pipeline import emit_transfer_window
from .resources import ResourceResolutionError, stream_selector


# Only self-contained sequences can be guarded without an SSA value or CB
# escaping the branch. Each entry specifies the acquire, transfer and release
# or completion operations and their selected DFB operand positions.
_STREAM_TRANSACTIONS = {
    "tl.tt.tensor_to_dfb_nd": ("tl.tt.dfb_reserve", 1, "tl.tt.dfb_copy_wait", 0),
    "tl.tt.dfb_pipe_recv_record": ("tl.tt.dfb_reserve", 1, "tl.tt.dfb_pipe_wait_record", 1),
    "tl.tt.dfb_gather_copy": ("tl.tt.dfb_wait", 0, "tl.tt.dfb_release", 0),
}


def _call(statement):
    if isinstance(statement, tirx.Evaluate) and isinstance(statement.value, tirx.Call):
        return statement.value
    return None


def _transaction(sequence, index, selector):
    if index + 2 < len(sequence):
        first, transfer, last = map(_call, sequence[index : index + 3])
        pattern = _STREAM_TRANSACTIONS.get(str(transfer.op.name)) if transfer is not None else None
        if pattern is not None and last is not None:
            start, operand, end, completion = pattern
            if (
                str(first.op.name) == start
                and str(last.op.name) == end
                and stream_selector(transfer.args[operand]) == selector
                and stream_selector(last.args[completion]) == selector
            ):
                return transfer
    raise ResourceResolutionError("dynamic DFB selection requires a balanced load, receive or gather transaction")


_TRANSIENT_STATE_FACTORIES = {
    "reserved": dict,
    "forward_reserved": set,
    "values": dict,
    "pending_copies": dict,
    "pending_pipe_copies": dict,
    "completed_pipe_transfers": set,
    "assembled": dict,
    "collective_inputs": dict,
    "compute_values": dict,
    "widened_values": dict,
    "loop_counters": dict,
    "loop_states": dict,
    "accumulators": dict,
}


class TTLStatementEmitterMixin:
    def _reset_transient_state(self) -> None:
        for name, factory in _TRANSIENT_STATE_FACTORIES.items():
            setattr(self, name, factory())

    def _emit_pipe_sequence(self, statements, pending=None):
        """Keep a selected record and its transfer handle in scope until the Device wait.

        A row/column broadcast selects one destination record per participating
        core. On its source the send and its wait nest inside the receive.
        """
        for stmt in statements:
            call = stmt.value if isinstance(stmt, tirx.Evaluate) else None
            name = str(call.op.name) if isinstance(call, tirx.Call) else ""
            if name in ("tl.tt.dfb_pipe_recv_record", "tl.tt.dfb_pipe_send_record"):
                net = self.resource_id(call.args[0].args[0], "tl.tt.pipe_net_ref")
                key = (net, self.dfb_id(call.args[1]))
                role = "source" if name == "tl.tt.dfb_pipe_send_record" else "destination"
                # If the load reserved the send block outside the record region,
                # publish in that enclosing block, after all outgoing writes.
                forward = role == "source" and self.reserved.pop(key[1], None) is not None
                with self.pipe_region(net, role):
                    self.emit_statement(stmt)
                    self._emit_pipe_sequence(statements, pending=key)
                if forward:
                    self.bindings.ttl.cb_push(self.cbs[key[1]])
            elif name == "tl.tt.dfb_pipe_wait_record":
                net = self.resource_id(call.args[0].args[0], "tl.tt.pipe_net_ref")
                if pending != (net, self.dfb_id(call.args[1])):
                    raise ValueError("PipeNet completion must match the active transfer")
                self.emit_statement(stmt)
                return
            else:
                self.emit_statement(stmt)
        if pending is not None:
            raise ValueError(f"missing completion for PipeNet transfer {pending}")

    def emit_statement(self, statement) -> None:
        if isinstance(statement, tirx.SeqStmt):
            if str(self.device_mod.attrs.get("tt.dm_schedule", "")) == "row_col" and self.selected_pipe is None:
                self._emit_pipe_sequence(iter(statement.seq))
                return
            self._emit_sequence(list(statement.seq))
            return
        if isinstance(statement, tirx.Bind):
            if isinstance(statement.value, tirx.Call) and str(statement.value.op.name) in {
                "tl.tt.tensor_ref",
                "tl.tt.dfb_stream_ref",
                "tl.tt.pipe_net_ref",
                "tl.tt.accumulator_ref",
                "tl.tt.compute_value_ref",
                "tl.tt.compute_state_ref",
            }:
                return
            raise NotImplementedError(f"TTL statement emitter has no mapping for Device Bind {statement.var.name}")
        if isinstance(statement, tirx.Evaluate):
            if isinstance(statement.value, tirx.IntImm) and int(statement.value) == 0:
                return
            if not isinstance(statement.value, tirx.Call):
                raise NotImplementedError(f"TTL statement emitter requires a Device call, got {statement.value}")
            with self.location(statement.value.span):
                self.emit_call(statement.value)
            return
        if isinstance(statement, tirx.SBlockRealize):
            self.emit_sblock(statement)
            return
        if isinstance(statement, tirx.For):
            with self.scalar.loop_indices(statement):
                if (
                    "tt.pipeline_stages" in statement.annotations
                    and self.function.attrs["tt.kernel_slot"] == "ncrisc"
                    and emit_transfer_window(self, statement)
                ):
                    return
                self.emit_for(statement)
            return
        if isinstance(statement, tirx.IfThenElse):
            self.emit_if(statement)
            return
        raise NotImplementedError(f"TTL statement emitter has no mapping for {type(statement).__name__}")

    def _emit_sequence(self, sequence):
        index = 0
        while index < len(sequence):
            call = _call(sequence[index])
            selector = None
            if call is not None and str(call.op.name) in ("tl.tt.dfb_wait", "tl.tt.dfb_reserve"):
                selector = stream_selector(call.args[0])
            if selector is None:
                self.emit_statement(sequence[index])
                index += 1
                continue
            transfer = _transaction(sequence, index, selector)
            # Guard the effects, so every operand still traces to a static
            # bind_cb and neither a CB nor a pending handle crosses scf.if.
            selected = self.scalar.emit(call.args[0].args[0])
            b = self.bindings
            for identifier in selector.identifiers(self.core_domain):
                condition = b.arith.cmpi(b.arith.CmpIPredicate.eq, selected, self.scalar.index_constant(identifier))
                branch = b.scf.IfOp(cond=condition, results_=[], has_else=False)
                with self._isolated_transient_state(), b.ir.InsertionPoint(branch.then_block):
                    self.selected_stream = (selector, identifier)
                    try:
                        for child in sequence[index : index + 3]:
                            self.emit_statement(child)
                        b.scf.YieldOp([])
                    finally:
                        self.selected_stream = None
            if str(transfer.op.name) == "tl.tt.dfb_gather_copy":
                self.finish_gather(transfer)
            index += 3

    def emit_sblock(self, realize) -> None:
        previous = self.core_domain
        try:
            self.core_domain = realize.block.annotations.get("tt.core_domain", previous)
            self._emit_block_body(realize.block)
        finally:
            self.core_domain = previous

    def _emit_block_body(self, block) -> None:
        name = str(block.name_hint)
        if name in ("root", "tt_device_core_work"):
            self.emit_statement(block.body)
            return
        if name != "tt_device_stream_work":
            raise NotImplementedError(f"TTL statement emitter has no mapping for SBlock {name!r}")
        role_attr = block.annotations.get("tt.communication_role")
        if role_attr is None:
            self.emit_statement(block.body)
            return
        role = str(role_attr)
        pipe_net_ids = tuple(map(int, block.annotations["tt.pipe_net_ids"]))
        if len(pipe_net_ids) != 1:
            raise NotImplementedError("TTL PipeNet stream regions currently require exactly one static PipeNet")
        pipe_net_id = pipe_net_ids[0]
        with self.pipe_region(pipe_net_id, role):
            self.emit_statement(block.body)

    @contextmanager
    def pipe_region(self, pipe_net_id, role):
        try:
            binding = self.pipenet_bindings[pipe_net_id]
        except KeyError as error:
            raise RuntimeError(f"Device communication region references missing PipeNet {pipe_net_id}") from error
        if binding.partitioned:
            # Reserve and publish once under the Device guard. Each leaf copy
            # below selects its own record, including multiple peers at a root.
            yield
            return
        with self._pipe_region(role, pipe_net_id, binding.attributes[0]):
            yield

    @contextmanager
    def _pipe_region(self, role, pipe_net_id, records):
        if role == "source":
            operation = self.bindings.ttl.pipenet_foreach_src(records)
            pipe_type = self.bindings.ttl.SelectedPipeSrcType.get(self.context)
        elif role == "destination":
            operation = self.bindings.ttl.pipenet_foreach_dst(records)
            pipe_type = self.bindings.ttl.SelectedPipeDstType.get(self.context)
        else:
            raise ValueError(f"invalid Device communication role {role!r}")
        region_block = self.bindings.ir.Block.create_at_start(operation.body, [pipe_type])
        previous_pipe, previous_net = self.selected_pipe, self.selected_pipe_net
        try:
            with self.bindings.ir.InsertionPoint(region_block):
                self.selected_pipe = region_block.arguments[0]
                self.selected_pipe_net = pipe_net_id
                yield
                self.bindings.ttl.yield_([])
        finally:
            self.selected_pipe, self.selected_pipe_net = previous_pipe, previous_net

    @contextmanager
    def _isolated_transient_state(self):
        """Fork bookkeeping containers, not SSA values; this does not roll back IR."""
        outer = {name: getattr(self, name) for name in _TRANSIENT_STATE_FACTORIES}
        try:
            for name, value in outer.items():
                setattr(self, name, value.copy())
            yield
        finally:
            for name, value in outer.items():
                setattr(self, name, value)

    def emit_if(self, statement) -> None:
        condition = self.scalar.emit(statement.condition)
        operation = self.bindings.scf.IfOp(
            cond=condition,
            results_=[],
            has_else=statement.else_case is not None,
        )
        with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.then_block):
            self.emit_statement(statement.then_case)
            self.bindings.scf.YieldOp([])
        if statement.else_case is not None:
            with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.else_block):
                self.emit_statement(statement.else_case)
                self.bindings.scf.YieldOp([])

    def _loop_carried_bindings(self, body) -> tuple[tuple[str, int], ...]:
        states = set()
        initialized_states = set()
        accumulators = set()
        initialized_accumulators = set()

        def visit(node):
            if not isinstance(node, tirx.Call) or not hasattr(node.op, "name"):
                return
            name = str(node.op.name)
            if name == "tl.tt.compute_value_state_init":
                initialized_states.add(self.resource_id(node.args[0], "tl.tt.compute_state_ref"))
            elif name in (
                "tl.tt.compute_value_state_input",
                "tl.tt.compute_value_state_yield",
            ):
                position = 1 if name.endswith("_input") else 0
                states.add(self.resource_id(node.args[position], "tl.tt.compute_state_ref"))
            elif name == "tl.tt.accumulator_init":
                initialized_accumulators.add(self.resource_id(node.args[0], "tl.tt.accumulator_ref"))
            elif name == "tl.tt.gemm_update":
                accumulators.add(self.resource_id(node.args[2], "tl.tt.accumulator_ref"))

        tirx.stmt_functor.post_order_visit(body, visit)
        # Include outer state updated by nested loops, but not iteration-local initializers.
        return tuple(("loop_states", identifier) for identifier in sorted(states - initialized_states)) + tuple(
            ("accumulators", identifier) for identifier in sorted(accumulators - initialized_accumulators)
        )

    def bind_private_cb(self, tensor_type, *, block_count):
        tensor_type = self.bindings.ir.RankedTensorType(tensor_type)
        cb_type = self.bindings.ttl.CircularBufferType.get(self.context, list(tensor_type.shape), tensor_type.element_type, block_count)
        with self.bindings.ir.InsertionPoint.at_block_begin(self.entry_block):
            cb = self.bindings.ttl.bind_cb(cb_type, self.next_private_cb, block_count=block_count)
            cb.owner.attributes["ttl.compiler_allocated"] = self.bindings.ir.UnitAttr.get(self.context)
        self.next_private_cb += 1
        return cb

    def emit_for(self, statement) -> None:
        # The pinned compiler lowers SCF indices to size_t. Never use a
        # negative starting index as the unsigned loop counter.
        rebase = int(statement.min) < 0
        lower = self.scalar.index_constant(0) if rebase else self.scalar.emit(statement.min)
        upper = self.bindings.arith.addi(lower, self.scalar.emit(statement.extent))
        step = self.scalar.index_constant(1)
        carried_bindings = self._loop_carried_bindings(statement.body)
        carried = []
        for name, identifier in carried_bindings:
            values = getattr(self, name)
            if identifier not in values:
                kind = "compute loop state" if name == "loop_states" else "accumulator"
                raise RuntimeError(f"{kind} {identifier} has no initializer")
            carried.append(values[identifier])
        state_cbs = []
        # The pinned TT-Lang materializer uses one block although the next
        # state is reserved before the old state is consumed. Own that protocol
        # here so both generations fit and allocation still sees the capacity.
        for value in carried:
            cb = self.bind_private_cb(value.type, block_count=2)
            state_cbs.append(cb)
            reserved = self.bindings.ttl.cb_reserve(value.type, cb)
            self.bindings.ttl.store(value, reserved)
            self.bindings.ttl.cb_push(cb)
        operation = self.bindings.scf.ForOp(lower, upper, step, [])
        previous_scalar = self.scalar_values.get(statement.loop_var)
        outer_values = set(self.values)
        republished = {}
        try:
            with self._isolated_transient_state(), self.bindings.ir.InsertionPoint(operation.body):
                index = operation.induction_variable
                if rebase:
                    index = self.bindings.arith.addi(index, self.scalar.emit(statement.min))
                self.scalar_values[statement.loop_var] = index
                self.loop_counters[statement.loop_var] = (operation.induction_variable, int(statement.min), int(statement.extent))
                for (name, identifier), initial, cb in zip(carried_bindings, carried, state_cbs, strict=True):
                    value = self.bindings.ttl.cb_wait(initial.type, cb)
                    getattr(self, name)[identifier] = self.bindings.ttl.attach_cb(initial.type, value, cb)
                self.emit_statement(statement.body)
                # A retained DFB is a loop-backedge value. Close its wait in
                # this block and republish it; TT-Lang auto-sync otherwise
                # inserts a pop because it cannot pair an outer-scope release.
                for identifier in sorted(self.values.keys() - outer_values):
                    value = self.values[identifier]
                    cb = self.cbs[identifier]
                    if int(self.groups[identifier].block_count) < 2:
                        raise NotImplementedError("loop-carried DFB republishing requires at least two blocks")
                    reserved = self.bindings.ttl.cb_reserve(value.type, cb)
                    self.bindings.ttl.store(value, reserved)
                    self.bindings.ttl.cb_pop(cb)
                    self.bindings.ttl.cb_push(cb)
                    republished[identifier] = value.type
                for (name, identifier), cb in zip(carried_bindings, state_cbs, strict=True):
                    value = getattr(self, name)[identifier]
                    reserved = self.bindings.ttl.cb_reserve(value.type, cb)
                    self.bindings.ttl.store(value, reserved)
                    self.bindings.ttl.cb_pop(cb)
                    self.bindings.ttl.cb_push(cb)
                self.bindings.scf.YieldOp([])
        finally:
            if previous_scalar is None:
                self.scalar_values.pop(statement.loop_var, None)
            else:
                self.scalar_values[statement.loop_var] = previous_scalar
        # The loop-local wait cannot dominate a use after the loop. Acquire
        # the republished generation in the parent scope, where Device IR
        # still owns the final read and release.
        for identifier, tensor_type in republished.items():
            cb = self.cbs[identifier]
            value = self.bindings.ttl.cb_wait(tensor_type, cb)
            self.values[identifier] = self.bindings.ttl.attach_cb(tensor_type, value, cb)
        for (name, identifier), initial, cb in zip(carried_bindings, carried, state_cbs, strict=True):
            # Also handles zero-trip loops: the initializer remains queued.
            value = self.bindings.ttl.cb_wait(initial.type, cb)
            getattr(self, name)[identifier] = self.bindings.ttl.attach_cb(initial.type, value, cb)


__all__ = ["TTLStatementEmitterMixin"]
