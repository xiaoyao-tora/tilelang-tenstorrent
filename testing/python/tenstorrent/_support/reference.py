"""CPU numerical reference models, not a TT runtime or hardware simulator.

The value model preserves immutable snapshots. The composition model additionally
checks bounded DFB storage, asynchronous copies and randomized stream scheduling.
BF16 uses FP32 storage with round-to-nearest, ties-to-even conversion.
"""

import math

import numpy as np
from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tvm import tirx

TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


def _specialize_expr(expr, bindings, core, *, collapse_resource_refs=True):
    expr = tirx.stmt_functor.substitute(expr, bindings)
    reads_tile = False

    def rewrite(node):
        nonlocal reads_tile
        name = node.op.name
        if name in ("tl.tt.dfb_operand", "tl.tt.dfb_load", "tl.tt.compute_value_operand", "tl.tt.compute_value_load"):
            reads_tile = True
        if core is not None and name in ("tl.tt.core_x", "tl.tt.core_y"):
            return tirx.IntImm(node.dtype, core[0 if name == "tl.tt.core_x" else 1])
        return None

    expr = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), rewrite, None, ["tirx.Call"]).value
    # Keep scalar address folding, but evaluate tile comparisons with the actual data (including NaNs).
    if not reads_tile:
        expr = tvm.arith.Analyzer().simplify(expr)
    if collapse_resource_refs:

        def collapse_ref(node):
            if isinstance(node, tirx.Call) and str(node.op.name) in (
                "tl.tt.tensor_ref",
                "tl.tt.dfb_stream_ref",
                "tl.tt.pipe_net_ref",
                "tl.tt.accumulator_ref",
                "tl.tt.compute_value_ref",
                "tl.tt.compute_state_ref",
            ):
                assert len(node.args) == 1 and isinstance(node.args[0], tirx.IntImm)
                return tirx.IntImm("int32", int(node.args[0]))
            return None

        expr = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), collapse_ref, None, ["tirx.Call"]).value
    return expr


def _specialize_call(call, bindings, core, *, collapse_resource_refs=True):
    def specialize(expression):
        if collapse_resource_refs:
            return _specialize_expr(expression, bindings, core)
        return _specialize_expr(
            expression,
            bindings,
            core,
            collapse_resource_refs=False,
        )

    args = [specialize(arg) for arg in call.args]
    annotations = {key: value for key, value in call.annotations.items()}
    if "tt.value_inputs" in annotations:
        annotations["tt.value_inputs"] = [specialize(value) for value in annotations["tt.value_inputs"]]
    if "tt.expression" in annotations:
        annotations["tt.expression"] = specialize(annotations["tt.expression"])
    for key in ("tt.starts", "tt.extents"):
        if key in annotations:
            annotations[key] = [specialize(value) for value in annotations[key]]

    if collapse_resource_refs:
        name = str(call.op.name)
        if name == "tl.tt.compute_value_gemm" and len(args) == 4:
            args.extend([annotations.pop("tt.transpose_a"), annotations.pop("tt.transpose_b")])
        elif name in ("tl.tt.tensor_to_dfb_nd", "tl.tt.dfb_to_tensor_nd") and len(args) == 2:
            starts = annotations.pop("tt.starts")
            extents = annotations.pop("tt.extents")
            assert len(starts) == len(extents)
            for start, extent in zip(starts, extents):
                args.extend([start, extent])
        elif (
            name
            in (
                "tl.tt.dfb_pipe_send_record",
                "tl.tt.dfb_pipe_recv_record",
                "tl.tt.dfb_pipe_wait_record",
            )
            and len(args) == 2
        ):
            record = args[0]
            assert isinstance(record, tirx.Call) and record.op.name == "tl.tt.pipe_record_ref" and len(record.args) == 2
            args = [record.args[0], record.args[1], args[1]]
        annotations.pop("tt.debug_dfb_operands", None)
        annotations.pop("tt.debug_value_operands", None)
    return tirx.Call(call.dtype, call.op, args, annotations, call.span)


def _calls(body, bindings=None, core=None, *, collapse_resource_refs=True):
    bindings = {} if bindings is None else bindings
    if isinstance(body, tirx.SeqStmt):
        nested = dict(bindings)
        for stmt in body.seq:
            if isinstance(stmt, tirx.Bind):
                nested[stmt.var] = _specialize_expr(
                    stmt.value,
                    nested,
                    core,
                    collapse_resource_refs=False,
                )
                continue
            yield from _calls(
                stmt,
                nested,
                core,
                collapse_resource_refs=collapse_resource_refs,
            )
    elif isinstance(body, tirx.Bind):
        bindings[body.var] = _specialize_expr(
            body.value,
            bindings,
            core,
            collapse_resource_refs=False,
        )
    elif isinstance(body, tirx.Evaluate) and isinstance(body.value, tirx.Call):
        yield _specialize_call(
            body.value,
            bindings,
            core,
            collapse_resource_refs=collapse_resource_refs,
        )
    elif isinstance(body, tirx.Evaluate) and int(body.value) == 0:
        return
    elif isinstance(body, tirx.IfThenElse):
        if core is not None:
            predicate = _specialize_expr(body.condition, bindings, core)
            assert isinstance(predicate, tirx.IntImm), "unresolved Device core guard"
            branch = body.then_case if int(predicate) else body.else_case
            if branch is not None:
                yield from _calls(branch, bindings, core, collapse_resource_refs=collapse_resource_refs)
            return
        yield from _calls(
            body.then_case,
            bindings,
            core,
            collapse_resource_refs=collapse_resource_refs,
        )
        if body.else_case is not None:
            yield from _calls(
                body.else_case,
                bindings,
                core,
                collapse_resource_refs=collapse_resource_refs,
            )
    elif isinstance(body, tirx.SBlockRealize):
        domain = body.block.annotations.get("tt.core_domain")
        if domain is not None and core is None:
            for x in range(int(domain.begin.x), int(domain.end.x)):
                for y in range(int(domain.begin.y), int(domain.end.y)):
                    yield from _calls(
                        body.block.body,
                        bindings,
                        (x, y),
                        collapse_resource_refs=collapse_resource_refs,
                    )
        else:
            yield from _calls(
                body.block.body,
                bindings,
                core,
                collapse_resource_refs=collapse_resource_refs,
            )
    elif isinstance(body, tirx.For):
        minimum = int(body.min)
        step = int(body.step) if body.step is not None else 1
        for offset in range(int(body.extent)):
            iteration = tirx.IntImm(body.loop_var.dtype, minimum + offset * step)
            nested = dict(bindings)
            nested[body.loop_var] = iteration
            yield from _calls(
                body.body,
                nested,
                core,
                collapse_resource_refs=collapse_resource_refs,
            )
    else:
        raise AssertionError(f"Unexpected Device statement: {body}")


def _resource_prologue_and_dispatch(func):
    body = func.body
    if isinstance(body, tirx.SBlockRealize) and str(body.block.name_hint) == "root":
        body = body.block.body
    statements = list(body.seq) if isinstance(body, tirx.SeqStmt) else [body]
    split = 0
    while split < len(statements) and isinstance(statements[split], tirx.Bind):
        split += 1
    assert len(statements[split:]) == 1
    return statements[:split], statements[split]


def _core_statements(func):
    _prologue, dispatch = _resource_prologue_and_dispatch(func)
    realize = dispatch.then_case if isinstance(dispatch, tirx.IfThenElse) else dispatch
    assert isinstance(realize, tirx.SBlockRealize)
    body = realize.block.body
    return list(body.seq) if isinstance(body, tirx.SeqStmt) else [body]


def _with_core_statements(func, statements):
    prologue, dispatch = _resource_prologue_and_dispatch(func)
    realize = dispatch.then_case if isinstance(dispatch, tirx.IfThenElse) else dispatch
    assert isinstance(realize, tirx.SBlockRealize)
    block = realize.block
    body = tirx.SeqStmt(statements) if len(statements) != 1 else statements[0]
    updated = tirx.SBlock(
        block.iter_vars,
        block.reads,
        block.writes,
        block.name_hint,
        body,
        init=block.init,
        alloc_buffers=block.alloc_buffers,
        match_buffers=block.match_buffers,
        annotations=block.annotations,
    )
    realize = tirx.SBlockRealize(realize.iter_values, realize.predicate, updated)
    if isinstance(dispatch, tirx.IfThenElse):
        dispatch = tirx.IfThenElse(dispatch.condition, realize, dispatch.else_case)
    else:
        dispatch = realize
    body = [*prologue, dispatch]
    return func.with_body(tirx.SeqStmt(body) if len(body) != 1 else body[0])


def _round(value, dtype):
    if str(dtype) == "bfloat16":
        value = np.asarray(value, dtype=np.float32)
        bits = value.view(np.uint32)
        bits = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        return bits.view(np.float32)
    target = np.dtype(str(dtype))
    if target.kind in "iub" or str(dtype) in ("float16", "float32", "float64"):
        return np.asarray(value).astype(target)
    raise AssertionError(f"Unsupported interpreter dtype: {dtype}")


def _shared_gemm(current_dfb, args, attrs):
    a, b = current_dfb(args[1]), current_dfb(args[2])
    if int(attrs.get("tt.transpose_a", 0)):
        a = a.T
    if int(attrs.get("tt.transpose_b", 0)):
        b = b.T
    product = a @ b
    return product + current_dfb(args[3]) if len(args) == 4 else product


def _reduce(source, attrs, domain):
    reducer = {"sum": np.sum, "max": np.max, "min": np.min}[str(attrs["tt.reduce_kind"].value)]
    return reducer(source, axis=int(attrs["tt.reduce_axis"]), keepdims=len(domain) == source.ndim)


def interpret_values(mod, tensors):
    """Run streams with waits, preserving snapshots after input DFB release."""
    mod = D.expand_current_device_tables(mod)
    arrays = [np.array(value, copy=True) for value in tensors]
    dfbs, acquired, values, loop_states = {}, {}, {}, {}
    descriptors = {int(value.value_id): value for value in mod.attrs.get("tt.compute_value_table", ())}
    dfb_descriptors = {int(dfb.dfb_id): dfb for dfb in mod.attrs["tt.dfb_table"]}
    streams = [list(_calls(func.body)) for func in mod.functions.values()]
    cursors = [0] * len(streams)

    def current_dfb(identifier):
        position = acquired.get(identifier, 0)
        return dfbs[identifier][position - 1 if position else -1]

    def expression(expr, maps):
        if isinstance(expr, (tirx.FloatImm, tirx.IntImm)):
            return _round(expr.value, expr.dtype)
        if isinstance(expr, tirx.Cast):
            return _round(expression(expr.value, maps), expr.dtype)
        if isinstance(expr, tirx.Select):
            return _round(
                np.where(expression(expr.condition, maps), expression(expr.true_value, maps), expression(expr.false_value, maps)),
                expr.dtype,
            )
        if isinstance(expr, tirx.Not):
            return np.logical_not(expression(expr.a, maps))
        if isinstance(expr, tirx.Call):
            name = expr.op.name
            if name in (
                "tl.tt.dfb_operand",
                "tl.tt.compute_value_operand",
                "tl.tt.dfb_load",
                "tl.tt.compute_value_load",
            ):
                identifier = int(expr.args[0])
                if name in ("tl.tt.dfb_operand", "tl.tt.compute_value_operand"):
                    identifier = maps[(name, identifier)]
                return current_dfb(identifier) if name in ("tl.tt.dfb_operand", "tl.tt.dfb_load") else values[identifier]
            if name == "tl.tt.compute_broadcast":
                source = expression(expr.args[0], maps)
                axes = {int(axis) for axis in expr.args[1:]}
                return source[tuple(slice(0, 1) if axis in axes else slice(None) for axis in range(source.ndim))]
            unary = {
                "tirx.exp": np.exp,
                "tirx.exp2": np.exp2,
                "tirx.log": np.log,
                "tirx.log2": np.log2,
                "tirx.sqrt": np.sqrt,
                "tirx.rsqrt": lambda value: 1 / np.sqrt(value),
                "tirx.abs": np.abs,
                "tirx.sigmoid": lambda x: 1 / (1 + np.exp(-x)),
                "tirx.tan": np.tan,
                "tirx.asin": np.arcsin,
                "tirx.acos": np.arccos,
                "tirx.atan": np.arctan,
                "tirx.trunc": np.trunc,
                "tl.tt.neg": np.negative,
                "tl.tt.relu": lambda x: np.maximum(x, 0),
                "tl.tt.recip": np.reciprocal,
                "tl.tt.sign": np.sign,
                "tl.tt.gelu": lambda x: x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2))),
                "tl.tt.silu": lambda x: x / (1 + np.exp(-x)),
                "tl.tt.hardsigmoid": lambda x: np.clip(x / 6 + 0.5, 0, 1),
                "tl.tt.expm1": np.expm1,
                "tl.tt.square": np.square,
                "tl.tt.softsign": lambda x: x / (1 + np.abs(x)),
                "tl.tt.signbit": np.signbit,
                "tl.tt.frac": lambda x: x - np.trunc(x),
            }
            assert name in unary, name
            return _round(unary[name](expression(expr.args[0], maps)), expr.dtype)
        binary = {
            tirx.Add: np.add,
            tirx.Sub: np.subtract,
            tirx.Mul: np.multiply,
            tirx.Div: np.divide,
            tirx.Min: np.minimum,
            tirx.Max: np.maximum,
            tirx.EQ: np.equal,
            tirx.NE: np.not_equal,
            tirx.LT: np.less,
            tirx.LE: np.less_equal,
            tirx.GT: np.greater,
            tirx.GE: np.greater_equal,
            tirx.And: np.logical_and,
            tirx.Or: np.logical_or,
        }
        for cls, operation in binary.items():
            if isinstance(expr, cls):
                result = operation(expression(expr.a, maps), expression(expr.b, maps))
                return result if str(expr.dtype) == "bool" else _round(result, expr.dtype)
        raise AssertionError(f"Unexpected expression: {expr}")

    for _ in range(10000):
        if all(cursor == len(stream) for cursor, stream in zip(cursors, streams)):
            return arrays, values
        advanced = False
        for index, stream in enumerate(streams):
            if cursors[index] == len(stream):
                continue
            call = stream[cursors[index]]
            name, args = call.op.name, list(map(int, call.args))
            if name == "tl.tt.dfb_wait" and len(dfbs.get(args[0], ())) <= acquired.get(args[0], 0):
                continue
            if name == "tl.tt.dfb_to_tensor_nd" and not dfbs.get(args[0]):
                continue
            if name == "tl.tt.tensor_to_dfb_nd":
                region = tuple(slice(args[axis], args[axis] + args[axis + 1]) for axis in range(2, len(args), 2))
                dfbs.setdefault(args[1], []).append(arrays[args[0]][region].copy())
            elif name == "tl.tt.dfb_to_tensor_nd":
                region = tuple(slice(args[axis], args[axis] + args[axis + 1]) for axis in range(2, len(args), 2))
                arrays[args[1]][region] = current_dfb(args[0])
            elif name in ("tl.tt.compute_value", "tl.tt.dfb_compute"):
                attrs = call.annotations
                maps = {
                    ("tl.tt.dfb_load", identifier): tuple(map(int, axes))
                    for identifier, axes in zip(args[1:], attrs.get("tt.access_maps", []))
                }
                maps.update(
                    {
                        ("tl.tt.compute_value_load", int(identifier)): tuple(map(int, axes))
                        for identifier, axes in zip(attrs.get("tt.value_inputs", []), attrs.get("tt.value_access_maps", []))
                    }
                )
                maps.update({("tl.tt.dfb_operand", position): identifier for position, identifier in enumerate(args[1:])})
                maps.update(
                    {
                        ("tl.tt.compute_value_operand", position): int(identifier)
                        for position, identifier in enumerate(attrs.get("tt.value_inputs", []))
                    }
                )
                kind = str(attrs["tt.compute_kind"].value)
                shape = (
                    tuple(
                        map(
                            int,
                            descriptors[args[0]].logical_shape
                            if hasattr(descriptors[args[0]], "logical_shape")
                            else attrs["tt.logical_domain"],
                        )
                    )
                    if name == "tl.tt.compute_value"
                    else tuple(map(int, attrs["tt.logical_domain"]))
                )
                if kind == "copy":
                    result = current_dfb(args[1])
                elif kind == "transpose":
                    result = current_dfb(args[1]).swapaxes(-1, -2).reshape(shape)
                elif kind == "gemm":
                    result = _shared_gemm(current_dfb, args, attrs)
                elif kind == "reduce":
                    result = _reduce(current_dfb(args[1]), attrs, shape)
                else:
                    result = expression(attrs["tt.expression"], maps)
                result = np.broadcast_to(result, shape).copy()
                if name == "tl.tt.compute_value":
                    values[args[0]] = _round(result, descriptors[args[0]].buffer.dtype)
                else:
                    dfbs.setdefault(args[0], []).append(_round(result, dfb_descriptors[args[0]].element_dtype))
            elif name == "tl.tt.compute_value_gemm":
                output, lhs, rhs, old, ta, tb = args
                a, b = current_dfb(lhs), current_dfb(rhs)
                result = (a.T if ta else a) @ (b.T if tb else b)
                if old >= 0:
                    result = result + values[old]
                values[output] = _round(result, descriptors[output].buffer.dtype)
            elif name == "tl.tt.compute_value_store":
                value_dtype = str(descriptors[args[0]].buffer.dtype)
                dfb_dtype = str(dfb_descriptors[args[1]].element_dtype)
                assert value_dtype == dfb_dtype, "compute_value_store must preserve dtype"
                dfbs.setdefault(args[1], []).append(values[args[0]].copy())
            elif name == "tl.tt.dfb_wait":
                acquired[args[0]] = acquired.get(args[0], 0) + 1
            elif name == "tl.tt.dfb_release":
                dfbs[args[0]].pop(0)
                acquired[args[0]] -= 1
            elif name == "tl.tt.compute_value_state_init":
                state, value = args
                loop_states[state] = values[value].copy()
            elif name == "tl.tt.compute_value_state_input":
                value, state = args
                values[value] = loop_states[state].copy()
            elif name == "tl.tt.compute_value_state_yield":
                state, value = args
                loop_states[state] = values[value].copy()
            elif name == "tl.tt.compute_value_state_result":
                value, state = args
                values[value] = loop_states[state].copy()
            else:
                assert name in ("tl.tt.dfb_reserve", "tl.tt.dfb_copy_wait"), name
            cursors[index] += 1
            advanced = True
        assert advanced, "Device streams deadlocked"
    raise AssertionError("Device interpreter exceeded its instruction bound")


def interpret(mod, inputs, seed=0):
    """Execute value, DFB, and point-delivery contracts independently of lowering."""
    mod = D.expand_current_device_tables(mod)
    tensors = [np.array(value, copy=True) for value in inputs]
    deliveries = {}
    record_deliveries, record_receive_cursors = {}, {}
    accumulator_info = {int(a.accumulator_id): a for a in mod.attrs.get("tt.accumulator_table", [])}
    random = np.random.default_rng(seed)
    value_info = {int(value.value_id): value for value in mod.attrs.get("tt.compute_value_table", [])}
    dfb_info = {int(dfb.dfb_id): dfb for dfb in mod.attrs["tt.dfb_table"]}
    # DFB stream IDs are shared by the program, but storage and outstanding
    # transfers belong to a single core across its three slot functions.
    grid = mod.attrs.get("tt.launch_grid")
    cores = [(x, y) for y in range(int(grid.y)) for x in range(int(grid.x))] if grid is not None else [None]
    local = {core: ({}, {}, set(), {}, {}) for core in cores}
    compute = {core: ({}, {}, {}) for core in cores}
    jobs = [(core, func) for core in cores for func in mod.functions.values()]
    streams = [list(_calls(func.body, core=core)) for core, func in jobs]
    explicit_release = any(call.op.name == "tl.tt.dfb_release" for stream in streams for call in stream)
    cursors = [0] * len(streams)
    value_owners = {
        (jobs[index][0], int(call.args[0])): index
        for index, stream in enumerate(streams)
        for call in stream
        if call.op.name in ("tl.tt.compute_value", "tl.tt.compute_value_gemm")
    }
    precision = {}
    asynchronous = {int(call.args[0]) for stream in streams for call in stream if call.op.name == "tl.tt.dfb_copy_wait"}

    def publish(identifier, value):
        assert identifier in reserved, "DFB publication without reserve"
        reserved.remove(identifier)
        dfbs.setdefault(identifier, []).append(value)

    def current_dfb(identifier):
        # A consumer uses its latest acquisition. A producer forwarding a
        # block to a pipe uses the tail, even if another slot holds the head.
        descriptor = dfb_info[identifier]
        if descriptor.producer_slot != descriptor.consumer_slot and func.attrs["tt.kernel_slot"] == descriptor.producer_slot:
            return dfbs[identifier][-1]
        return dfbs[identifier][acquired.get(identifier, 0) - 1]

    def expression(expr, maps):
        if isinstance(expr, (tirx.IntImm, tirx.FloatImm)):
            return _round(expr.value, expr.dtype)
        if isinstance(expr, tirx.Cast):
            return _round(expression(expr.value, maps), expr.dtype)
        if isinstance(expr, tirx.Call):
            if expr.op.name in (
                "tl.tt.dfb_operand",
                "tl.tt.compute_value_operand",
                "tl.tt.dfb_load",
                "tl.tt.compute_value_load",
            ):
                identifier = int(expr.args[0])
                if expr.op.name in ("tl.tt.dfb_operand", "tl.tt.compute_value_operand"):
                    identifier = maps[(expr.op.name, identifier)]
                return current_dfb(identifier) if expr.op.name in ("tl.tt.dfb_operand", "tl.tt.dfb_load") else values[identifier]
            if expr.op.name == "tl.tt.compute_broadcast":
                source = expression(expr.args[0], maps)
                axes = {int(axis) for axis in expr.args[1:]}
                return source[tuple(slice(0, 1) if axis in axes else slice(None) for axis in range(source.ndim))]
            if expr.op.name in ("tirx.exp", "tirx.exp2"):
                fn = np.exp if expr.op.name == "tirx.exp" else np.exp2
                return _round(fn(expression(expr.args[0], maps)), expr.dtype)
            raise AssertionError(expr.op.name)
        binary = {tirx.Add: np.add, tirx.Sub: np.subtract, tirx.Mul: np.multiply, tirx.Div: np.divide, tirx.Max: np.maximum}
        return _round(binary[type(expr)](expression(expr.a, maps), expression(expr.b, maps)), expr.dtype)

    for _ in range(10000):
        if all(cursor == len(stream) for cursor, stream in zip(cursors, streams)):
            for dfbs, pending, reserved, _, gathers in local.values():
                assert not pending, "Copies remain incomplete"
                assert not gathers, "Incomplete AllGather result"
                if explicit_release:
                    assert not reserved and not dfbs, "DFB reservations remain live"
            results = {core: state[0] for core, state in compute.items()}
            return tensors, results[cores[0]] if len(cores) == 1 else results
        advanced = False
        for index in random.permutation(len(streams)):
            stream = streams[index]
            if cursors[index] == len(stream):
                continue
            core, func = jobs[index]
            dfbs, pending, reserved, acquired, gathers = local[core]
            values, accumulators, loop_states = compute[core]
            call = stream[cursors[index]]
            name = call.op.name
            args = [str(arg.value) if isinstance(arg, tirx.StringImm) else int(arg) for arg in call.args]
            if name == "tl.tt.compute_precision":
                assert args[0] in (0, 1)
                precision[index] = args[0]
                # Compute-local values cannot survive a destination precision
                # transition. Only explicit DFB snapshots can reload them.
                for identifier in list(values):
                    if value_owners[core, identifier] == index:
                        del values[identifier]
            if name == "tl.tt.dfb_pipe_recv" and args[0] not in deliveries:
                continue
            if name == "tl.tt.dfb_pipe_recv_record":
                key = tuple(args[:2])
                cursor = record_receive_cursors.get((index, key), 0)
                if cursor >= len(record_deliveries.get(key, ())):
                    continue
            if name == "tl.tt.dfb_reserve":
                resource = args[0]
                if resource in reserved or len(dfbs.get(resource, ())) >= int(dfb_info[resource].block_count):
                    continue
                reserved.add(resource)
            elif name == "tl.tt.dfb_wait":
                resource = args[0]
                position = acquired.get(resource, 0)
                available = len(dfbs.get(resource, ()))
                # A same-slot loop may read its updated block before yielding
                # it to the next iteration. The next wait retains that same
                # acquisition until release. Other slots await a new block.
                if position < available:
                    acquired[resource] = position + 1
                elif not position or dfb_info[resource].producer_slot != dfb_info[resource].consumer_slot:
                    continue
            elif name == "tl.tt.tensor_to_dfb_nd":
                region = tuple(slice(args[i], args[i] + args[i + 1]) for i in range(2, len(args), 2))
                value = tensors[args[0]][region].copy()
                local_rank = len(dfb_info[args[1]].block_shape_in_tiles)
                while value.ndim > local_rank:
                    assert value.shape[0] == 1
                    value = value[0]
                if args[1] in asynchronous:
                    assert args[1] not in pending, "DFB copy already pending"
                    pending[args[1]] = ("load", value)
                else:
                    publish(args[1], value)
            elif name == "tl.tt.dfb_to_tensor_nd":
                region = tuple(slice(args[i], args[i] + args[i + 1]) for i in range(2, len(args), 2))
                if args[0] in asynchronous:
                    assert args[0] not in pending, "DFB copy already pending"
                    pending[args[0]] = ("store", args[1], region, current_dfb(args[0]).copy())
                else:
                    tensors[args[1]][region] = current_dfb(args[0])
            elif name == "tl.tt.dfb_copy_wait":
                action = pending.pop(args[0])
                if action[0] == "load":
                    publish(args[0], action[1])
                else:
                    assert action[0] == "store"
                    tensors[action[1]][action[2]] = action[3]
            elif name == "tl.tt.dfb_pipe_send":
                deliveries[args[0]] = current_dfb(args[1]).copy()
            elif name == "tl.tt.dfb_pipe_recv":
                assert args[1] not in pending, "DFB copy already pending"
                pending[args[1]] = ("recv", deliveries[args[0]].copy())
            elif name == "tl.tt.dfb_pipe_send_record":
                record_deliveries.setdefault(tuple(args[:2]), []).append(current_dfb(args[2]).copy())
            elif name == "tl.tt.dfb_pipe_recv_record":
                key = tuple(args[:2])
                cursor_key = (index, key)
                cursor = record_receive_cursors.get(cursor_key, 0)
                assert args[2] not in pending, "DFB copy already pending"
                pending[args[2]] = ("recv", record_deliveries[key][cursor].copy())
                record_receive_cursors[cursor_key] = cursor + 1
            elif name in ("tl.tt.dfb_pipe_wait", "tl.tt.dfb_pipe_wait_record"):
                resource = args[-1]
                if resource in pending and pending[resource][0] == "recv":
                    publish(resource, pending.pop(resource)[1])
            elif name == "tl.tt.dfb_local_copy":
                src, dst = args
                publish(dst, current_dfb(src).copy())
            elif name == "tl.tt.dfb_gather_copy":
                src, dst, axis, rank, size = args
                parts = gathers.setdefault(dst, [])
                assert rank == len(parts), "AllGather must publish in source rank order"
                parts.append(current_dfb(src).copy())
                if len(parts) == size:
                    publish(dst, np.concatenate(gathers.pop(dst), axis=axis))
            elif name == "tl.tt.dfb_collective_reduce":
                lhs, rhs, dst, op = args
                combine = {"sum": np.add, "max": np.maximum, "min": np.minimum}[op]
                # AllReduce folds into the block initialized by local_copy.
                assert dst == lhs
                dfbs[dst][-1] = _round(combine(current_dfb(lhs), current_dfb(rhs)), dfb_info[dst].element_dtype)
            elif name in ("tl.tt.compute_value", "tl.tt.dfb_compute"):
                attrs = call.annotations
                kind = str(attrs["tt.compute_kind"].value)
                domain = (
                    tuple(
                        map(
                            int,
                            value_info[args[0]].logical_shape
                            if hasattr(value_info[args[0]], "logical_shape")
                            else attrs["tt.logical_domain"],
                        )
                    )
                    if name == "tl.tt.compute_value"
                    else tuple(map(int, attrs["tt.logical_domain"]))
                )
                if kind == "transpose":
                    result = current_dfb(args[1]).swapaxes(-1, -2).reshape(domain)
                elif kind == "gemm":
                    result = _shared_gemm(current_dfb, args, attrs)
                elif kind == "reduce":
                    result = _reduce(current_dfb(args[1]), attrs, domain)
                elif kind == "copy":
                    result = current_dfb(args[1])
                else:
                    maps = {
                        ("tl.tt.dfb_load", identifier): tuple(map(int, axes))
                        for identifier, axes in zip(args[1:], attrs.get("tt.access_maps", []))
                    }
                    maps.update(
                        {
                            ("tl.tt.compute_value_load", int(identifier)): tuple(map(int, axes))
                            for identifier, axes in zip(attrs.get("tt.value_inputs", []), attrs.get("tt.value_access_maps", []))
                        }
                    )
                    maps.update({("tl.tt.dfb_operand", position): identifier for position, identifier in enumerate(args[1:])})
                    maps.update(
                        {
                            ("tl.tt.compute_value_operand", position): int(identifier)
                            for position, identifier in enumerate(attrs.get("tt.value_inputs", []))
                        }
                    )
                    result = expression(attrs["tt.expression"], maps)
                result = np.broadcast_to(result, domain).copy()
                if name == "tl.tt.compute_value":
                    values[args[0]] = _round(result, value_info[args[0]].buffer.dtype)
                else:
                    publish(args[0], _round(result, dfb_info[args[0]].element_dtype))
            elif name == "tl.tt.compute_value_gemm":
                output, lhs, rhs, old, ta, tb = args
                if index in precision:
                    assert precision[index] == (1 if value_info[output].buffer.dtype == "float32" else 0)
                a, b = current_dfb(lhs), current_dfb(rhs)
                result = (a.T if ta else a) @ (b.T if tb else b)
                if old >= 0:
                    result = result + values[old]
                values[output] = _round(result, value_info[output].buffer.dtype)
            elif name == "tl.tt.accumulator_init":
                info = accumulator_info[args[0]]
                accumulators[args[0]] = np.zeros(tuple(int(r.extent) for r in info.accumulator_region.region), "float32")
            elif name == "tl.tt.gemm_update":
                lhs, rhs, identifier, ta, tb = args
                a, b = current_dfb(lhs), current_dfb(rhs)
                result = accumulators[identifier] + (a.T if ta else a) @ (b.T if tb else b)
                accumulators[identifier] = _round(result, accumulator_info[identifier].accumulation_dtype)
            elif name == "tl.tt.accumulator_materialize":
                publish(args[1], _round(accumulators.pop(args[0]), dfb_info[args[1]].element_dtype))
            elif name == "tl.tt.compute_value_store":
                value_dtype = str(value_info[args[0]].buffer.dtype)
                dfb_dtype = str(dfb_info[args[1]].element_dtype)
                assert value_dtype == dfb_dtype, "compute_value_store must preserve dtype"
                publish(args[1], values[args[0]].copy())
            elif name == "tl.tt.compute_value_state_init":
                state, value = args
                loop_states[state] = values[value].copy()
            elif name == "tl.tt.compute_value_state_input":
                value, state = args
                values[value] = loop_states[state].copy()
            elif name == "tl.tt.compute_value_state_yield":
                state, value = args
                loop_states[state] = values[value].copy()
            elif name == "tl.tt.compute_value_state_result":
                value, state = args
                values[value] = loop_states[state].copy()
            elif name == "tl.tt.dfb_release":
                resource = args[0]
                # A pending load fills a future block. Only a store still
                # depends on the front block that is about to be released.
                assert resource not in pending or (dfbs.get(resource) and pending[resource][0] != "store"), "Release before copy completion"
                assert resource in dfbs, "DFB release without publication"
                dfbs[resource].pop(0)
                if acquired.get(resource):
                    acquired[resource] -= 1
                if not dfbs[resource]:
                    del dfbs[resource]
            else:
                assert name == "tl.tt.compute_precision", name
            cursors[index] += 1
            advanced = True
        assert advanced, "Device streams deadlocked"
    raise AssertionError("Device stream instruction bound exceeded")
