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
        self._signed_indices = False

    @contextmanager
    def loop_indices(self, loop):
        previous = self._bounds, self._signed_indices
        try:
            self._bounds = self._bounds.clone()
            self._bounds.bind(loop.loop_var, ir.Range.from_min_extent(loop.min, loop.extent))
            self._signed_indices = self._signed_indices or int(loop.min) < 0 or "tt.pipeline_stages" in loop.annotations
            yield
        finally:
            self._bounds, self._signed_indices = previous

    def tile_index(self, start, tile: int):
        # A TTL tensor_slice selects whole pages. Rounding a dynamic offset
        # down to the preceding page silently changes the requested elements.
        if tile != 1 and not self._bounds.can_prove(tirx.floormod(start, tile) == 0):
            raise NotImplementedError(f"TTL Tensor copies require tile-aligned starts, cannot prove {start} is a multiple of {tile}")
        if isinstance(start, tirx.IntImm):
            return self.index_constant(int(start) // tile)
        return self.bindings.arith.floordivsi(self.emit(start), self.index_constant(tile))

    def _loop_division(self, expression, operation):
        # TT-Lang lowers index division and remainder to size_t. Add a
        # multiple of d so even the smallest dividend is nonnegative.
        bounds = self._bounds.const_int_bound(expression.a)
        if not isinstance(expression.b, tirx.IntImm) or int(expression.b) <= 0:
            raise NotImplementedError("loop indexing requires a positive static divisor")
        divisor = int(expression.b)
        bias = max(0, -(bounds.min_value // divisor))
        if bounds.max_value + bias * divisor >= 1 << 32:
            raise NotImplementedError("loop division exceeds the device index range")
        numerator = self.emit(expression.a)
        if bias:
            numerator = self.bindings.arith.addi(numerator, self.index_constant(bias * divisor))
        result = operation(numerator, self.index_constant(divisor))
        if bias and isinstance(expression, tirx.FloorDiv):
            result = self.bindings.arith.subi(result, self.index_constant(bias))
        return result

    def index_constant(self, value: int):
        return self.bindings.arith.ConstantOp(self.bindings.ir.IndexType.get(self.context), int(value)).result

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
            if self._signed_indices and isinstance(expression, (tirx.FloorDiv, tirx.FloorMod)):
                return self._loop_division(expression, operation)
            return operation(self.emit(expression.a), self.emit(expression.b))
        predicates = {
            tirx.EQ: arith.CmpIPredicate.eq,
            tirx.NE: arith.CmpIPredicate.ne,
            tirx.LT: arith.CmpIPredicate.slt,
            tirx.LE: arith.CmpIPredicate.sle,
            tirx.GT: arith.CmpIPredicate.sgt,
            tirx.GE: arith.CmpIPredicate.sge,
        }
        predicate = predicates.get(type(expression))
        if predicate is not None:
            return arith.cmpi(predicate, self.emit(expression.a), self.emit(expression.b))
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
