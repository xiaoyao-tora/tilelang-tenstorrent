"""Tile math not present in the common TIRX namespace."""

from tvm import ir, tirx

UNARY_INTRINSICS = (
    "neg",
    "relu",
    "recip",
    "sign",
    "gelu",
    "silu",
    "hardsigmoid",
    "expm1",
    "square",
    "softsign",
    "signbit",
    "frac",
)


def _unary(name):
    def apply(value):
        if str(value.dtype) not in ("bfloat16", "float32"):
            raise TypeError(f"T.{name} requires a BF16 or FP32 tile")
        return tirx.call_intrin(value.dtype, ir.Op.get("tl.tt." + name), value)

    apply.__name__ = name
    apply.__doc__ = f"Apply TT-Lang {name} elementwise, preserving the input tile dtype."
    return apply


def _comparison(predicate):
    def compare(lhs, rhs):
        dtype = str(lhs.dtype)
        if dtype not in ("bfloat16", "float32") or str(rhs.dtype) != dtype:
            raise TypeError("Tile comparison requires matching BF16 or FP32 operands")
        return tirx.Select(predicate(lhs, rhs), tirx.const(1, dtype), tirx.const(0, dtype))

    compare.__name__ = predicate.__name__.lower()
    compare.__doc__ = f"Return a floating-point 0/1 mask for {predicate.__name__}."
    return compare


for _name in UNARY_INTRINSICS:
    globals()[_name] = _unary(_name)

gt = _comparison(tirx.GT)
lt = _comparison(tirx.LT)
eq = _comparison(tirx.EQ)
ne = _comparison(tirx.NE)
__all__ = (*UNARY_INTRINSICS, "gt", "lt", "eq", "ne")
