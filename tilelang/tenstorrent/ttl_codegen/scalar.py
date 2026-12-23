"""TIR scalar and Core-coordinate expression emission."""

from __future__ import annotations

from contextlib import contextmanager

from tvm import arith as tvm_arith, ir, tirx


class ScalarEmitter:
    def __init__(self, function_emitter) -> None:
        self.function = function_emitter
        self.bindings = function_emitter.bindings
        self.context = function_emitter.context
        self._bounds = tvm_arith.Analyzer()

    @contextmanager
    def loop_indices(self, loop):
        # SCF loops become size_t comparisons. The exclusive upper bound
        # must fit as well as the last index. Negative starts use a zero
        # based counter in emit_for.
        if max(0, int(loop.min)) + int(loop.extent) >= 1 << 32:
            raise NotImplementedError("loop upper bound must fit the 32-bit device index")
        previous = self._bounds
        try:
            self._bounds = self._bounds.clone()
            self._bounds.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
            yield
        finally:
            self._bounds = previous

    def tile_index(self, start, tile: int):
        # A TTL tensor_slice selects whole pages. Rounding a dynamic offset
        # down to the preceding page silently changes the requested elements.
        if tile != 1 and not self._bounds.can_prove(tirx.floormod(start, tile) == 0):
            raise NotImplementedError(f"TTL Tensor copies require tile-aligned starts, cannot prove {start} is a multiple of {tile}")
        if isinstance(start, tirx.IntImm):
            return self.index_constant(int(start) // tile)
        return self.bindings.arith.floordivsi(self.emit(start), self.index_constant(tile))

    def _index_bounds(self, expr):
        # Core coordinates are calls in Device IR. Give the analyzer their
        # grid bounds instead of the entire range of the integer dtype.
        analyzer = self._bounds.clone()

        def bind_core(call):
            if isinstance(call.op, ir.Op) and call.op.name in ("tl.tt.core_x", "tl.tt.core_y"):
                grid = self.function.device_mod.attrs["tt.launch_grid"]
                extent = grid.x if call.op.name == "tl.tt.core_x" else grid.y
                axis = tirx.Var(call.op.name, call.dtype)
                analyzer.bind(axis, ir.Range.from_min_extent(0, int(extent)))
                return axis
            return None

        projected = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, bind_core, ["tirx.Call"])
        return analyzer.const_int_bound(projected.value)

    def _index_division(self, expression, operation):
        # Even a loop starting at zero can have a negative dividend, e.g.
        # (2 - k) % 3. Shift by a multiple of the divisor before the size_t
        # operation and undo the quotient shift for floor division.
        bounds = self._index_bounds(expression.a)
        if not isinstance(expression.b, tirx.IntImm):
            divisor_bounds = self._index_bounds(expression.b)
            if bounds.min_value >= 0 and divisor_bounds.min_value > 0 and max(bounds.max_value, divisor_bounds.max_value) < 1 << 32:
                return operation(self.emit(expression.a), self.emit(expression.b))
            raise NotImplementedError("dynamic index division requires a nonnegative dividend and a positive divisor within 32 bits")
        # TIR can rewrite (6 - k) % 3 to -(k % -3). Negate both operands
        # for a negative divisor, then negate only the remainder.
        negate = int(expression.b) < 0
        divisor = abs(int(expression.b))
        if not 0 < divisor < 1 << 32:
            raise NotImplementedError("index division requires a nonzero divisor with a 32-bit magnitude")
        lower, upper = (-bounds.max_value, -bounds.min_value) if negate else (bounds.min_value, bounds.max_value)
        bias = max(0, -(lower // divisor))
        if max(bias * divisor, upper + bias * divisor) >= 1 << 32:
            raise NotImplementedError("division exceeds the device index range")
        arith = self.bindings.arith
        numerator = self.emit(expression.a)
        if negate:
            numerator = arith.subi(self.index_constant(bias * divisor), numerator)
        elif bias:
            numerator = arith.addi(numerator, self.index_constant(bias * divisor))
        result = operation(numerator, self.index_constant(divisor))
        if bias and isinstance(expression, tirx.FloorDiv):
            result = arith.subi(result, self.index_constant(bias))
        if negate and isinstance(expression, tirx.FloorMod):
            result = arith.subi(self.index_constant(0), result)
        return result

    def index_constant(self, value: int):
        return self.bindings.arith.ConstantOp(self.bindings.ir.IndexType.get(self.context), int(value)).result

    def _compare(self, expression):
        arith = self.bindings.arith
        dtype = str(expression.a.dtype)
        unsigned = dtype.startswith("uint")
        pred = arith.CmpIPredicate
        predicate = {
            tirx.EQ: pred.eq,
            tirx.NE: pred.ne,
            tirx.LT: pred.ult if unsigned else pred.slt,
            tirx.LE: pred.ule if unsigned else pred.sle,
            tirx.GT: pred.ugt if unsigned else pred.sgt,
            tirx.GE: pred.uge if unsigned else pred.sge,
        }[type(expression)]
        if dtype in ("int64", "uint64"):
            # Index arithmetic runs on a 32-bit device. Check cast inputs too:
            # the analyzer can clip a negative lower bound at an unsigned cast.
            def require_fit(value, is_unsigned):
                lo, hi = (0, 1 << 32) if is_unsigned else (-(1 << 31), 1 << 31)
                bound = self._index_bounds(value)
                if bound.min_value < lo or bound.max_value >= hi:
                    raise NotImplementedError(f"cannot prove {dtype} comparison fits the 32-bit device index")

            def check_cast(node):
                if isinstance(node, tirx.Cast):
                    require_fit(node.value, str(node.dtype).startswith("uint"))

            for operand in (expression.a, expression.b):
                tirx.stmt_functor.post_order_visit(operand, check_cast)
                require_fit(operand, unsigned)

        lhs, rhs = self.emit(expression.a), self.emit(expression.b)
        if dtype != "bool":
            # Compare the actual low 32 bits even when the host index is
            # wider. In particular uint32(-1) must equal UINT32_MAX.
            i32 = self.bindings.ir.IntegerType.get_signless(32, self.context)
            lhs, rhs = arith.index_cast(i32, lhs), arith.index_cast(i32, rhs)
        return arith.cmpi(predicate, lhs, rhs)

    def emit(self, expression):
        arith = self.bindings.arith
        if isinstance(expression, tirx.IntImm):
            return self.index_constant(int(expression))
        if isinstance(expression, tirx.Var):
            try:
                return self.function.scalar_values[expression]
            except KeyError as error:
                raise RuntimeError(f"unbound Device scalar {expression.name}") from error
        if isinstance(expression, tirx.Cast):
            value = self.emit(expression.value)
            if str(expression.dtype) in ("int32", "int64", "uint32", "uint64"):
                return value
            raise NotImplementedError(f"TTL scalar cast to {expression.dtype} is not supported")
        if isinstance(expression, tirx.Call) and hasattr(expression.op, "name"):
            name = str(expression.op.name)
            if name == "tl.tt.core_x":
                return self.bindings.ttl.core_x()
            if name == "tl.tt.core_y":
                return self.bindings.ttl.core_y()
            raise NotImplementedError(f"TTL scalar expression has no mapping for {name}")
        binary = {
            tirx.Add: arith.addi,
            tirx.Sub: arith.subi,
            tirx.Mul: arith.muli,
            tirx.FloorDiv: arith.floordivsi,
            tirx.FloorMod: arith.remsi,
            tirx.Min: arith.minsi,
            tirx.Max: arith.maxsi,
            tirx.And: arith.andi,
            tirx.Or: arith.ori,
        }
        operation = binary.get(type(expression))
        if operation is not None:
            if isinstance(expression, (tirx.FloorDiv, tirx.FloorMod)):
                return self._index_division(expression, operation)
            if isinstance(expression, (tirx.Min, tirx.Max)):
                # TT-Lang emits std::min/max<int32_t> even for index operands.
                # Narrowing either side can change which operand is selected.
                for operand in (expression.a, expression.b):
                    bounds = self._index_bounds(operand)
                    if bounds.min_value < -(1 << 31) or bounds.max_value >= 1 << 31:
                        raise NotImplementedError("index min/max requires both operands to fit a signed 32-bit integer")
            return operation(self.emit(expression.a), self.emit(expression.b))
        if isinstance(expression, (tirx.EQ, tirx.NE, tirx.LT, tirx.LE, tirx.GT, tirx.GE)):
            return self._compare(expression)
        if isinstance(expression, tirx.Not):
            return arith.xori(
                self.emit(expression.a),
                arith.ConstantOp(self.bindings.ir.IntegerType.get_signless(1, self.context), 1).result,
            )
        if isinstance(expression, tirx.Select):
            return arith.select(
                self.emit(expression.condition),
                self.emit(expression.true_value),
                self.emit(expression.false_value),
            )
        raise NotImplementedError(f"TTL scalar expression has no mapping for {type(expression).__name__}: {expression}")


__all__ = ["ScalarEmitter"]
