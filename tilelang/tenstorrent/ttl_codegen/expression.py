"""Typed block expressions for verified Device compute values."""

import math

from tvm import tirx

from ..language.numeric import UNARY_INTRINSICS


_BINARY = {tirx.Add: "add", tirx.Sub: "sub", tirx.Mul: "mul", tirx.Div: "div", tirx.Min: "min", tirx.Max: "max"}
# Integer tiles survive TT-Lang lowering only through SFPU integer binary ops and
# the explicit broadcast call; every other primitive is rejected downstream
# (ConvertTTLTileOpsToTTKernel.cpp:427,487).
_INTEGER_BINARY = {tirx.Add, tirx.Sub, tirx.Mul}
_INTEGER_DTYPES = ("int32", "uint32", "uint16")
_FLOAT_DTYPES = ("bfloat16", "float32")
# Small selections need only one scratch CB. For longer loops use three
# counter bits per scratch block, with at most eight static fills per digit.
_DIRECT_LOOP_EXTENT = 32
_LOOP_RADIX = 8
_COMPARISONS = {tirx.EQ: "eq", tirx.NE: "ne", tirx.LT: "lt", tirx.GT: "gt"}
_UNARY = {
    **{f"tl.tt.{name}": name for name in UNARY_INTRINSICS},
    **{f"tirx.{name}": name for name in ("sigmoid", "tan", "asin", "acos", "atan", "trunc")},
    "tirx.exp": "exp",
    "tirx.exp2": "exp2",
    "tirx.log": "log",
    "tirx.log2": "log2",
    "tirx.sqrt": "sqrt",
    "tirx.rsqrt": "rsqrt",
    "tirx.tanh": "tanh",
    "tirx.sin": "sin",
    "tirx.cos": "cos",
    "tirx.fabs": "abs",
    "tirx.floor": "floor",
    "tirx.ceil": "ceil",
}
_LOADS = (
    "tl.tt.dfb_operand",
    "tl.tt.compute_value_operand",
    "tl.tt.dfb_load",
    "tl.tt.compute_value_load",
)


def _comparison_mask(expr):
    # TT-Lang compares return a floating mask, not a general Select.
    predicate = expr.condition
    if (
        type(predicate) not in _COMPARISONS
        or str(expr.dtype) not in _FLOAT_DTYPES
        or predicate.a.dtype != expr.dtype
        or predicate.b.dtype != expr.dtype
        or not isinstance(expr.true_value, tirx.FloatImm)
        or expr.true_value.value != 1
        or not isinstance(expr.false_value, tirx.FloatImm)
        or expr.false_value.value != 0
    ):
        raise NotImplementedError("TTL comparisons require matching BF16/FP32 tiles and a 1/0 Select mask")
    return predicate


def check_expression(expr, scalar_dtype=None):
    """Check the complete expression before loading optional compiler bindings."""
    if isinstance(expr, (tirx.IntImm, tirx.FloatImm)):
        if str(scalar_dtype or expr.dtype) in _INTEGER_DTYPES:
            raise NotImplementedError("TTL integer literal materialization is unsupported")
        return
    if isinstance(expr, tirx.Var):
        return
    dtype = str(expr.dtype)
    if dtype not in _FLOAT_DTYPES and dtype not in _INTEGER_DTYPES:
        raise NotImplementedError(f"TTL block expression dtype {expr.dtype} is not supported")
    if dtype in _INTEGER_DTYPES and not _is_integer_expression_node(expr):
        raise NotImplementedError(
            f"TTL block expression has no integer mapping for {type(expr).__name__}: integer tiles only support "
            "elementwise add, sub, mul and broadcast (ConvertTTLTileOpsToTTKernel.cpp:427,487)"
        )
    if isinstance(expr, tirx.Cast):
        # Without an enclosing statement there is no proof that a Var is
        # a bounded loop counter. Only _loop_tile can make that distinction.
        if dtype in _INTEGER_DTYPES or (str(expr.value.dtype) in _INTEGER_DTYPES and not isinstance(expr.value, tirx.IntImm)):
            raise NotImplementedError("TTL casts involving integer tiles are unsupported")
        check_expression(expr.value, expr.dtype)
    elif isinstance(expr, tirx.Select):
        predicate = _comparison_mask(expr)
        check_expression(predicate.a, expr.dtype)
        check_expression(predicate.b, expr.dtype)
    elif type(expr) in _BINARY:
        check_expression(expr.a, expr.dtype)
        check_expression(expr.b, expr.dtype)
    elif isinstance(expr, tirx.Call) and expr.op.name in _LOADS:
        return
    elif isinstance(expr, tirx.Call) and expr.op.name == "tl.tt.compute_broadcast":
        if len(expr.args) < 2:
            raise ValueError("compute_broadcast requires one value and broadcast axes")
        check_expression(expr.args[0])
    elif isinstance(expr, tirx.Call) and expr.op.name in _UNARY:
        check_expression(expr.args[0])
    else:
        raise NotImplementedError(f"TTL block expression has no mapping for {type(expr).__name__}: {expr}")


def _is_integer_expression_node(expr):
    """Integer scalar DAG leaves and the add/sub/mul/broadcast subset."""
    if isinstance(expr, (tirx.IntImm, tirx.Var, tirx.Cast)) or type(expr) in _INTEGER_BINARY:
        return True
    if isinstance(expr, tirx.Call):
        return expr.op.name in _LOADS or expr.op.name == "tl.tt.compute_broadcast"
    return False


class ExpressionEmitter:
    def __init__(self, emitter, call, result_type, dtype=None):
        self.e = emitter
        self.b = emitter.b
        self.call = call
        self.shape = list(result_type.shape)
        self.result_type = result_type
        self.dtype = str(dtype)
        self.loop_tiles = {}
        tile_type = self.b.ttcore.ir.TileType.maybe_downcast(result_type.element_type)
        if tile_type is None:
            raise ValueError(f"TTL expression result must use a tile element type, got {result_type}")
        self.tile_shape = tuple(map(int, tile_type.shape))

    def tensor_type(self, dtype):
        return self.b.ir.RankedTensorType.get(
            self.shape,
            self.e.type_converter.tile_type(dtype, self.tile_shape),
        )

    def fill(self, value, dtype):
        attr = self.b.ir.FloatAttr.get(self.b.ir.F32Type.get(self.e.ctx), float(value))
        return self.b.ttl.fill(self.tensor_type(dtype), attr)

    def _loop_tile(self, var, dtype):
        """Broadcast the current loop index without cloning the loop body."""
        dtype = str(dtype)
        key = (var, dtype)
        if key in self.loop_tiles:
            return self.loop_tiles[key]

        def unsupported(reason):
            span = var.span or self.call.span or self.e.function.span
            raise NotImplementedError(f"{self.e.location(span)}: TTL cannot broadcast loop variable {var.name!r} to a tile: {reason}")

        if var not in self.e.loop_counters or dtype not in _FLOAT_DTYPES:
            unsupported("requires an enclosing static loop and a floating-point tile")
        counter, start, extent = self.e.loop_counters[var]
        if extent <= 0:
            unsupported("requires a positive loop extent")
        # Avoid relying on device-specific rounding of integer fill values.
        exact = 1 << (8 if dtype == "bfloat16" else 24)
        if start < -exact or start + extent - 1 > exact:
            unsupported(f"loop index outside the exact integer range of {dtype}")
        # emit_for rebases negative starts. Work with the nonnegative
        # trip number so the generated size_t division and remainder agree.
        b = self.b
        const = self.e.scalar.index_constant
        trip = b.arith.subi(counter, const(start)) if start > 0 else counter
        if extent == 1:
            result = self.fill(start, dtype)
        elif extent <= _DIRECT_LOOP_EXTENT:
            result = self._select_loop_digit(trip, extent, 1, start, dtype)
        else:
            # Fold start into the most significant digit. Every partial
            # sum then lies between start and the current logical index,
            # even for loops spanning the entire exact integer interval.
            place = 1
            while place * _LOOP_RADIX < extent:
                place *= _LOOP_RADIX
            high = b.arith.floordivsi(trip, const(place))
            result = self._select_loop_digit(high, 1 + (extent - 1) // place, place, start, dtype)
            while place > 1:
                place //= _LOOP_RADIX
                quotient = b.arith.floordivsi(trip, const(place)) if place > 1 else trip
                digit = b.arith.remsi(quotient, const(_LOOP_RADIX))
                result = b.ttl.add(result, self._select_loop_digit(digit, _LOOP_RADIX, place, 0, dtype))
        self.loop_tiles[key] = result
        return result

    def _select_loop_digit(self, digit, count, place, offset, dtype):
        b = self.b
        tensor = self.tensor_type(dtype)
        cb = self.e.bind_private_cb(tensor, block_count=1)
        reserved = b.ttl.cb_reserve(tensor, cb)

        def select(lo, hi):
            if hi - lo == 1:
                b.ttl.store(self.fill(offset + lo * place, dtype), reserved)
                return
            mid = (lo + hi) // 2
            threshold = self.e.scalar.index_constant(mid)
            cond = b.arith.cmpi(b.arith.CmpIPredicate.slt, digit, threshold)
            branch = b.scf.IfOp(cond, has_else=True)
            for block, left, right in ((branch.then_block, lo, mid), (branch.else_block, mid, hi)):
                with b.ir.InsertionPoint(block):
                    select(left, right)
                    b.scf.YieldOp([])

        select(0, count)
        b.ttl.cb_push(cb)
        # TT-Lang inserts the matching pop after the last use of this block.
        return b.ttl.attach_cb(tensor, b.ttl.cb_wait(tensor, cb), cb)

    def emit_broadcast(self, expr, *, widen=False):
        operand = self.emit(expr.args[0])
        dtype = expr.dtype
        if widen:
            # BF16 -> FP32 is exact and commutes with replication. Convert
            # the source block before changing its tile grid or tile lanes.
            dtype = "float32"
            operand = self.e.widen_block(operand)
        # Equal tile-grid shapes can still require an intra-tile broadcast.
        dims_attr = self.b.ir.DenseI64ArrayAttr.get([int(axis) for axis in expr.args[1:]])
        shape_attr = self.b.ir.DenseI64ArrayAttr.get(self.shape)
        return self.b.ttl.block_broadcast(self.tensor_type(dtype), operand, dims_attr, shape_attr)

    def emit(self, expr, scalar_dtype=None):
        ttl = self.b.ttl
        if isinstance(expr, (tirx.IntImm, tirx.FloatImm)):
            return self.fill(expr.value, scalar_dtype or self.dtype)
        if isinstance(expr, tirx.Var):
            return self._loop_tile(expr, scalar_dtype or self.dtype)
        if isinstance(expr, tirx.Cast):
            # Materialize scalar leaves directly in the requested tile dtype.
            if isinstance(expr.value, (tirx.IntImm, tirx.FloatImm, tirx.Var)):
                return self.emit(expr.value, expr.dtype)
            if str(expr.value.dtype) == "bfloat16" and str(expr.dtype) == "float32":
                if isinstance(expr.value, tirx.Call) and expr.value.op.name == "tl.tt.compute_broadcast":
                    return self.emit_broadcast(expr.value, widen=True)
                if isinstance(expr.value, tirx.Call):
                    if expr.value.op.name == "tl.tt.dfb_operand":
                        return self.e.value_for_dfb_operand(self.call.args[int(expr.value.args[0]) + 1], widen=True)
                    if expr.value.op.name == "tl.tt.dfb_load":
                        return self.e.value_for_dfb_operand(expr.value.args[0], widen=True)
                return self.e.widen_block(self.emit(expr.value))
            return ttl.typecast(self.tensor_type(expr.dtype), self.emit(expr.value))
        if isinstance(expr, tirx.Select):
            predicate = _comparison_mask(expr)
            return getattr(ttl, _COMPARISONS[type(predicate)])(self.emit(predicate.a, expr.dtype), self.emit(predicate.b, expr.dtype))
        if type(expr) in _BINARY:
            return getattr(ttl, _BINARY[type(expr)])(self.emit(expr.a, expr.dtype), self.emit(expr.b, expr.dtype))
        if isinstance(expr, tirx.Call) and expr.op.name in _LOADS:
            index = int(expr.args[0])
            if expr.op.name == "tl.tt.dfb_operand":
                return self.e.value_for_dfb_operand(self.call.args[index + 1])
            if expr.op.name == "tl.tt.compute_value_operand":
                inputs = self.call.annotations.get("tt.value_inputs", [])
                return self.e.value_for_compute_operand(inputs[index])
            if expr.op.name == "tl.tt.dfb_load":
                return self.e.value_for_dfb_operand(expr.args[0])
            return self.e.value_for_compute_operand(expr.args[0])
        if isinstance(expr, tirx.Call) and expr.op.name == "tl.tt.compute_broadcast":
            requirements = self.e.function.attrs.get("tt.compute_requirements")
            if str(expr.dtype) == "bfloat16" and requirements is not None and str(requirements.destination_width) == "bits32_required":
                raise NotImplementedError(
                    "pinned TT-Lang cannot lower BF16 broadcast in a kernel that requires 32-bit destination registers"
                )
            return self.emit_broadcast(expr)
        operation = _UNARY[expr.op.name]
        value = self.emit(expr.args[0])
        if operation == "log2":
            scale = self.b.ir.FloatAttr.get(self.b.ir.F32Type.get(self.e.ctx), 1.0 / math.log(2.0))
            return ttl.mul_unary_const(ttl.log(value), scale)
        return getattr(ttl, operation)(value)
