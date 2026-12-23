"""Resolve current Device logical DFB streams to finite TTL bindings."""

from __future__ import annotations

from dataclasses import dataclass

from tvm import IRModule, arith, tirx


class ResourceResolutionError(NotImplementedError):
    """A Device resource cannot be resolved to one static logical DFB group."""


_DFB_OPERAND_POSITIONS = {
    "tl.tt.dfb_reserve": (0,),
    "tl.tt.dfb_wait": (0,),
    "tl.tt.dfb_copy_wait": (0,),
    "tl.tt.dfb_release": (0,),
    "tl.tt.dfb_load": (0,),
    "tl.tt.dfb_pipe_send_record": (1,),
    "tl.tt.dfb_pipe_recv_record": (1,),
    "tl.tt.dfb_pipe_wait_record": (1,),
    "tl.tt.tensor_to_dfb_nd": (1,),
    "tl.tt.dfb_to_tensor_nd": (0,),
    "tl.tt.gemm_update": (0, 1),
    "tl.tt.accumulator_materialize": (1,),
    "tl.tt.compute_value_store": (1,),
    "tl.tt.compute_value_gemm": (1, 2),
    "tl.tt.dfb_local_copy": (0, 1),
    "tl.tt.dfb_gather_copy": (0, 1),
    "tl.tt.dfb_collective_reduce": (0, 1, 2),
}

_RESOURCE_REF_NAMES = frozenset(
    {
        "tl.tt.tensor_ref",
        "tl.tt.dfb_stream_ref",
        "tl.tt.pipe_net_ref",
        "tl.tt.accumulator_ref",
        "tl.tt.compute_value_ref",
        "tl.tt.compute_state_ref",
    }
)


@dataclass(frozen=True)
class CoreSelector:
    """Affine identifier in the logical Core coordinates of a shared body."""

    dx: int
    dy: int
    base: int

    @classmethod
    def parse(cls, expr):
        if isinstance(expr, tirx.IntImm):
            return cls(0, 0, int(expr))
        x, y = tirx.Var("x", "int32"), tirx.Var("y", "int32")

        def replace(node):
            if isinstance(node, tirx.Call):
                return {"tl.tt.core_x": x, "tl.tt.core_y": y}.get(str(node.op.name))

        value = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, replace).value
        coefficients = arith.detect_linear_equation(value, [x, y])
        if len(coefficients) != 3 or not all(isinstance(c, tirx.IntImm) for c in coefficients):
            raise ResourceResolutionError(f"expected an affine Core selector, got {expr}")
        return cls(*map(int, coefficients))

    def at(self, x, y):
        return self.base + self.dx * x + self.dy * y

    def identifiers(self, domain):
        if domain is None:
            raise ResourceResolutionError("dynamic DFB selection requires a verified Core domain")
        # Only distinct IDs require guarded operations. Ignore invariant axes.
        ids = {self.base}
        for axis, stride in (("x", self.dx), ("y", self.dy)):
            if stride:
                bounds = range(int(getattr(domain.begin, axis)), int(getattr(domain.end, axis)))
                ids = {i + stride * coordinate for i in ids for coordinate in bounds}
        return tuple(sorted(ids))


def stream_selector(operand):
    if (
        isinstance(operand, tirx.Call)
        and str(operand.op.name) == "tl.tt.dfb_stream_ref"
        and len(operand.args) == 1
        and not isinstance(operand.args[0], tirx.IntImm)
    ):
        return CoreSelector.parse(operand.args[0])
    return None


@dataclass(frozen=True)
class ResolvedDFB:
    storage_group_id: int


@dataclass(frozen=True)
class ResolvedResource:
    kind: str
    identifier: int


class CurrentDFBResolver:
    """Resolve static Device stream IDs without table expansion."""

    def __init__(self, mod: IRModule):
        attrs = mod.attrs
        self._groups = {int(group.storage_group_id): group for group in attrs["tt.dfb_storage_groups"]}

    def resolve(self, dfb_id: int) -> ResolvedDFB:
        if dfb_id not in self._groups:
            raise ResourceResolutionError(f"DFB stream {dfb_id} is missing from current storage groups")
        return ResolvedDFB(dfb_id)

    def resolve_operand(self, operand, aliases) -> ResolvedDFB:
        if isinstance(operand, tirx.Var):
            if operand not in aliases:
                raise ResourceResolutionError(f"unbound DFB resource ref {operand.name}")
            kind, identifier = aliases[operand]
            if kind != "tl.tt.dfb_stream_ref":
                raise ResourceResolutionError(f"resource ref {operand.name} is not a DFB stream")
            return self.resolve(identifier)
        if isinstance(operand, tirx.Call) and str(operand.op.name) == "tl.tt.dfb_stream_ref":
            if len(operand.args) != 1 or not isinstance(operand.args[0], tirx.IntImm):
                raise ResourceResolutionError("DFB stream ref does not contain one static ID")
            return self.resolve(int(operand.args[0]))
        value = arith.Analyzer().simplify(operand)
        if isinstance(value, tirx.IntImm):
            raise ResourceResolutionError("current Device DFB operand is a raw integer instead of a stream ref")
        raise ResourceResolutionError("Device DFB operand is not a static stream ref")

    def groups_for_slot(self, slot: str) -> tuple[int, ...]:
        """Return groups whose typed producer/consumer contract uses ``slot``."""

        return tuple(
            sorted(
                group_id for group_id, group in self._groups.items() if str(group.producer_slot) == slot or str(group.consumer_slot) == slot
            )
        )


def resource_alias_prologue(function):
    aliases = {}
    identities = set()
    prologue_vars = set()
    failure = []
    body = function.body
    if isinstance(body, tirx.SBlockRealize) and str(body.block.name_hint) == "root":
        body = body.block.body
    statements = list(body.seq) if isinstance(body, tirx.SeqStmt) else [body]
    prologue_open = True
    for statement in statements:
        value = statement.value if isinstance(statement, tirx.Bind) else None
        name = str(value.op.name) if isinstance(value, tirx.Call) and hasattr(value.op, "name") else ""
        if name not in _RESOURCE_REF_NAMES:
            prologue_open = False
            continue
        if not prologue_open:
            failure.append(ResourceResolutionError("Device resource aliases must form the PrimFunc prologue"))
            continue
        if len(value.args) != 1 or not isinstance(value.args[0], tirx.IntImm):
            failure.append(ResourceResolutionError(f"resource alias {statement.var.name} has no static ID"))
            continue
        identifier = int(value.args[0])
        identity = (name, identifier)
        if identity in identities:
            failure.append(ResourceResolutionError(f"resource {name}({identifier}) has more than one function alias"))
            continue
        identities.add(identity)
        prologue_vars.add(statement.var)
        aliases[statement.var] = identity

    def reject_non_prologue_alias(node):
        if not isinstance(node, tirx.Bind) or not isinstance(node.value, tirx.Call):
            return
        if str(node.value.op.name) in _RESOURCE_REF_NAMES and node.var not in prologue_vars:
            failure.append(ResourceResolutionError(f"resource alias {node.var.name} is outside the PrimFunc prologue"))

    tirx.stmt_functor.post_order_visit(function.body, reject_non_prologue_alias)
    if failure:
        raise failure[0]
    return aliases


def resolve_resource_operand(operand, aliases, expected_kind: str) -> ResolvedResource:
    if isinstance(operand, tirx.Var):
        if operand not in aliases:
            raise ResourceResolutionError(f"unbound Device resource ref {operand.name}")
        kind, identifier = aliases[operand]
        if kind != expected_kind:
            raise ResourceResolutionError(f"resource ref {operand.name} has kind {kind}, expected {expected_kind}")
        return ResolvedResource(kind, identifier)
    if isinstance(operand, tirx.Call) and str(operand.op.name) == expected_kind:
        if len(operand.args) != 1:
            raise ResourceResolutionError(f"{expected_kind} requires one identifier")
        identifier = arith.Analyzer().simplify(operand.args[0])
        if isinstance(identifier, tirx.IntImm):
            return ResolvedResource(expected_kind, int(identifier))
        raise ResourceResolutionError(
            f"dynamic {expected_kind} family-row selection requires TT-Lang resource-selection support: {identifier}"
        )
    raise ResourceResolutionError(f"Device operand is not a {expected_kind}")


def resolve_current_function_groups(mod: IRModule) -> dict[str, tuple[int, ...]]:
    """Return the finite storage-group bindings required by each kernel slot.

    Device operations directly reference finite typed producer/consumer streams.
    """

    resolver = CurrentDFBResolver(mod)
    result: dict[str, tuple[int, ...]] = {}
    for global_var, function in mod.functions.items():
        slot = str(function.attrs["tt.kernel_slot"])
        groups = set(resolver.groups_for_slot(slot))
        failure: list[ResourceResolutionError] = []
        aliases = resource_alias_prologue(function)

        domains = [None]

        def enter(node, domains=domains):
            if isinstance(node, tirx.SBlockRealize):
                domains.append(node.block.annotations.get("tt.core_domain", domains[-1]))

        def visit(
            node,
            aliases=aliases,
            failure=failure,
            groups=groups,
            global_var=global_var,
            slot=slot,
            domains=domains,
        ):
            if isinstance(node, tirx.SBlockRealize):
                domains.pop()
            if failure:
                return
            if not isinstance(node, tirx.Call) or not hasattr(node.op, "name"):
                return
            name = str(node.op.name)
            positions = _DFB_OPERAND_POSITIONS.get(name, ())
            if name == "tl.tt.dfb_compute":
                positions = range(len(node.args))
            elif name == "tl.tt.compute_value":
                positions = range(1, len(node.args))
            for position in positions:
                try:
                    operand = node.args[position]
                    selector = stream_selector(operand)
                    ids = selector.identifiers(domains[-1]) if selector else (resolver.resolve_operand(operand, aliases).storage_group_id,)
                    for resolved in ids:
                        if resolved in groups:
                            continue
                        failure.append(
                            ResourceResolutionError(
                                f"function {global_var.name_hint} operation {name} uses "
                                f"storage group {resolved} outside slot {slot} ownership"
                            )
                        )
                        return
                except ResourceResolutionError as error:
                    failure.append(error)
                    return

        tirx.stmt_functor.ir_transform(function.body, enter, visit)
        if failure:
            raise failure[0]
        result[str(global_var.name_hint)] = tuple(sorted(groups))
    return result


__all__ = [
    "CurrentDFBResolver",
    "ResolvedDFB",
    "ResourceResolutionError",
    "ResolvedResource",
    "resource_alias_prologue",
    "resolve_resource_operand",
    "resolve_current_function_groups",
]


def column_values(column) -> tuple[int, ...]:
    count = int(column.count)
    values = tuple(map(int, column.values))
    period = int(column.period)
    if period:
        return tuple(values[index % period] + int(column.step) * (index // period) for index in range(count))
    if values:
        return values
    return tuple(int(column.start) + int(column.step) * index for index in range(count))


def family_descriptor_map(mod, attribute: str, field: str):
    result = {}
    for family in mod.attrs.get(attribute, []):
        if field not in family.fields:
            raise ValueError(f"{attribute} family is missing {field}")
        for identifier in column_values(family.fields[field]):
            previous = result.get(identifier)
            if previous is not None and _descriptor_type_signature(previous) != _descriptor_type_signature(family.prototype):
                raise RuntimeError(f"{attribute} has incompatible type descriptors for local ID {identifier}")
            result[identifier] = family.prototype
    return result


def _descriptor_type_signature(descriptor):
    if hasattr(descriptor, "logical_shape"):
        return (
            tuple(map(int, descriptor.logical_shape)),
            tuple(map(int, descriptor.compute_tile_shape)),
            str(descriptor.dtype),
            str(descriptor.value_kind),
            str(descriptor.owner_slot),
        )
    return (
        tuple(int(region.extent) for region in descriptor.accumulator_region.region),
        str(descriptor.input_dtype),
        str(descriptor.accumulation_dtype),
        str(descriptor.output_dtype),
    )
