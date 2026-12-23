"""Resolve current Device transport families to ordered TTL PipeNet records."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from tvm import IRModule, tirx


# TTLVerifyPipeNetGuards.cpp, kMaxPipeScheduleNodesPerLaunchNode.
_MAX_PIPE_EVENTS_PER_NODE = 4096


class RecordResolutionError(NotImplementedError):
    """A current Device transport family cannot be mapped to TTL records."""


@dataclass(frozen=True)
class ResolvedPipeRecord:
    pipe_net_id: int
    record_index: int
    source: tuple[int, int]
    destination_begin: tuple[int, int]
    destination_end: tuple[int, int]
    contract: str


def _column_values(column) -> tuple[int, ...]:
    count = int(column.count)
    values = tuple(map(int, column.values))
    period = int(column.period)
    if count < 0 or period < 0 or period > count:
        raise RecordResolutionError("transport family has an invalid integer column")
    if period:
        if len(values) != period:
            raise RecordResolutionError("periodic transport column has the wrong value count")
        return tuple(values[index % period] + int(column.step) * (index // period) for index in range(count))
    if values:
        if len(values) != count:
            raise RecordResolutionError("explicit transport column has the wrong value count")
        return values
    return tuple(int(column.start) + int(column.step) * index for index in range(count))


def resolve_transport_records(mod: IRModule) -> dict[int, tuple[ResolvedPipeRecord, ...]]:
    """Decode only transport-family rows required by ``PipeNetRecordsAttr``."""

    if mod.attrs is None or "tt.transport_families" not in mod.attrs:
        raise RecordResolutionError("missing tt.transport_families")
    # Even a unicast contributes three events across the grid. Reject an
    # impossible compact row count before allocating any decoded columns.
    families = mod.attrs["tt.transport_families"]
    grid = mod.attrs.get("tt.launch_grid")
    if grid is not None:
        count = sum(int(family.positions.count) for family in families)
        if 3 * count > int(grid.x) * int(grid.y) * _MAX_PIPE_EVENTS_PER_NODE:
            raise NotImplementedError(
                f"{count} static Pipe records cannot fit the {grid.x}x{grid.y} launch grid with {_MAX_PIPE_EVENTS_PER_NODE} events per node"
            )
    records: dict[int, list[ResolvedPipeRecord]] = {}
    required = (
        "pipe_net_id",
        "record_index",
        "source_x",
        "source_y",
        "destination_begin_x",
        "destination_begin_y",
        "destination_end_x",
        "destination_end_y",
    )
    for family in families:
        fields = family.fields
        missing = [name for name in required if name not in fields]
        if missing:
            raise RecordResolutionError("transport family is missing fields: " + ", ".join(missing))
        count = int(family.positions.count)
        if any(int(fields[name].count) != count for name in required):
            raise RecordResolutionError("transport family columns have inconsistent lengths")
        columns = {name: _column_values(fields[name]) for name in required}
        contract = str(family.prototype.contract)
        if contract not in ("point_to_point", "collective"):
            raise RecordResolutionError(f"unsupported transport contract {contract!r}")
        for row in range(count):
            pipe_net = columns["pipe_net_id"][row]
            record = ResolvedPipeRecord(
                pipe_net_id=pipe_net,
                record_index=columns["record_index"][row],
                source=(columns["source_x"][row], columns["source_y"][row]),
                destination_begin=(columns["destination_begin_x"][row], columns["destination_begin_y"][row]),
                destination_end=(columns["destination_end_x"][row], columns["destination_end_y"][row]),
                contract=contract,
            )
            if record.destination_begin[0] >= record.destination_end[0] or record.destination_begin[1] >= record.destination_end[1]:
                raise RecordResolutionError("transport record has an empty destination range")
            source_in_destination = (
                record.destination_begin[0] <= record.source[0] < record.destination_end[0]
                and record.destination_begin[1] <= record.source[1] < record.destination_end[1]
            )
            if source_in_destination and record.contract != "collective":
                raise RecordResolutionError("point-to-point transport record cannot include its source")
            records.setdefault(pipe_net, []).append(record)
    pipe_net_ids = sorted(records)
    if pipe_net_ids != list(range(len(pipe_net_ids))):
        raise RecordResolutionError("PipeNet IDs are not dense")
    result: dict[int, tuple[ResolvedPipeRecord, ...]] = {}
    for pipe_net in pipe_net_ids:
        entries = records[pipe_net]
        ordered = sorted(entries, key=lambda entry: entry.record_index)
        indices = [entry.record_index for entry in ordered]
        if indices != list(range(len(indices))):
            raise RecordResolutionError(f"PipeNet {pipe_net} record indices are not dense")
        result[pipe_net] = tuple(ordered)
    return result


def resolve_row_broadcast_sources(mod: IRModule, record: tirx.Call) -> range | None:
    """Recognize compacted sends where core x owns exactly record zero of PipeNet x."""
    net, index = record.args
    if not isinstance(net, tirx.Call) or str(net.op.name) != "tl.tt.pipe_net_ref":
        return None
    selector = net.args[0]
    if not isinstance(selector, tirx.Call) or str(selector.op.name) != "tl.tt.core_x":
        return None
    if not isinstance(index, tirx.IntImm) or int(index) != 0:
        return None
    grid = mod.attrs["tt.launch_grid"]
    width = int(grid.x)
    if int(grid.y) != 1:
        return None
    records = resolve_transport_records(mod)
    for x in range(width):
        expected = ResolvedPipeRecord(x, 0, (x, 0), (0, 0), (width, 1), "collective")
        if records.get(x) != (expected,):
            return None
    return range(width)


def check_pipe_schedule_budget(nets: dict[int, tuple[ResolvedPipeRecord, ...]]) -> int:
    """Return the peak number of static Pipe events on a single launch node.

    Lower emits one record per lexical transfer relation. TT-Lang specializes
    each foreach at the matching endpoints. Repeating its enclosing scf.for
    changes the execution count of each definition, not the schedule size.
    """
    corners = defaultdict(Counter)

    def add_rectangle(x0, y0, x1, y1, weight):
        corners[x0][y0] += weight
        corners[x0][y1] -= weight
        corners[x1][y0] -= weight
        corners[x1][y1] += weight

    for records in nets.values():
        for record in records:
            # One BRISC send and one NCRISC post/wait pair per receiver.
            # A multicast can also deliver to the sender's own Core.
            x, y = record.source
            add_rectangle(x, y, x + 1, y + 1, 1)
            add_rectangle(*record.destination_begin, *record.destination_end, 2)

    # Sweep only rectangle boundaries. No endpoint list or occurrence table
    # is needed, even for a multicast covering the whole launch grid.
    active = Counter()
    peak = 0
    for x in sorted(corners):
        active.update(corners[x])
        events = 0
        for y in sorted(active):
            events += active[y]
            if events > _MAX_PIPE_EVENTS_PER_NODE:
                raise NotImplementedError(
                    f"TT-Lang Pipe schedule has {events} events at core_x={x}, core_y={y}, "
                    f"exceeding the per-node limit of {_MAX_PIPE_EVENTS_PER_NODE}"
                )
            peak = max(peak, events)
    return peak


@dataclass(frozen=True)
class PipeNetBinding:
    records: tuple[ResolvedPipeRecord, ...]
    attributes: tuple

    @property
    def partitioned(self):
        return len(self.attributes) > 1

    def select(self, selector, domain, send, stream=None):
        """Match each static point record at its own issuing endpoint."""
        matched = []
        for record, attribute in zip(self.records, self.attributes, strict=True):
            x, y = record.source if send else record.destination_begin
            if domain is not None and not (int(domain.begin.x) <= x < int(domain.end.x) and int(domain.begin.y) <= y < int(domain.end.y)):
                continue
            if stream is not None and stream[0].at(x, y) != stream[1]:
                continue
            if selector.at(x, y) == record.record_index:
                matched.append(attribute)
        if not matched:
            raise RecordResolutionError(f"no matching record in PipeNet {self.records[0].pipe_net_id} for {selector}")
        return matched


def build_pipenet_bindings(bindings, context, mod: IRModule, *, partition_points=True):
    nets = resolve_transport_records(mod)
    check_pipe_schedule_budget(nets)
    result = {}
    for pipe_net_id, records in nets.items():
        pipe_records = [
            bindings.ttl.PipeRecordAttr.get(
                context,
                record.source[0],
                record.source[1],
                record.destination_begin[0],
                record.destination_begin[1],
                record.destination_end[0] - 1,
                record.destination_end[1] - 1,
                record.contract == "collective",
            )
            for record in records
        ]
        # A point transaction names one record at each participating Core.
        # A whole-net callback would repeat its body for every incident edge.
        # The pinned transport planner also requires a unique stream per copy.
        point = all(record.contract == "point_to_point" for record in records)
        partitions = [[pipe] for pipe in pipe_records] if partition_points and point else [pipe_records]
        attributes = tuple(
            bindings.ttl.PipeNetRecordsAttr.get(context, pipe_net_id, pipe_net_name=f"tilelang_pipe_net_{pipe_net_id}", pipes=part)
            for part in partitions
        )
        result[pipe_net_id] = PipeNetBinding(records, attributes)
    return result


def build_pipenet_attributes(bindings, context, mod: IRModule):
    """Return the complete ordered record attribute for each logical net."""
    nets = build_pipenet_bindings(bindings, context, mod, partition_points=False)
    return {key: net.attributes[0] for key, net in nets.items()}


__all__ = [
    "build_pipenet_attributes",
    "RecordResolutionError",
    "ResolvedPipeRecord",
    "build_pipenet_bindings",
    "check_pipe_schedule_budget",
    "resolve_transport_records",
]
