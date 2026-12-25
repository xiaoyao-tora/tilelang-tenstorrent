"""Recursive current Device PrimFunc to TTL function emission."""

from __future__ import annotations

from math import gcd

from tvm import tirx

from .attributes import attach_function_attributes
from .bindings import ensure_tensor_dialect
from .block_gemm import BlockGemms, emit_block_gemm, panel_update
from .dst import DstGemm, emit_dst_gemm
from .expression import ExpressionEmitter
from .layout import plan_tensor_slice
from .precision import forward_terminal_copies, separate_compute_consumers
from .records import RecordResolutionError, build_pipenet_bindings, resolve_row_broadcast_sources
from .repack import emit_repack
from .resources import (
    CoreSelector,
    CurrentDFBResolver,
    ResourceResolutionError,
    family_descriptor_map,
    resource_alias_prologue,
    resolve_resource_operand,
    stream_selector,
)
from .scalar import ScalarEmitter
from .stmt import TTLStatementEmitterMixin
from .tails import emit_reader_padding, reader_padding
from .types import TTLTypeConverter, validate_transfer_alignment


def _has_vector_reduction(device_mod):
    found = False

    def visit(node):
        nonlocal found
        if (
            isinstance(node, tirx.Call)
            and "tt.compute_kind" in node.annotations
            and node.annotations["tt.compute_kind"].value in ("reduce", "transpose")
        ):
            found |= len(node.annotations.get("tt.logical_domain", ())) == 1

    for func in device_mod.functions.values():
        tirx.stmt_functor.post_order_visit(func.body, visit)
        if found:
            return True
    return False


class TTLFunctionEmitter(TTLStatementEmitterMixin):
    def __init__(self, bindings, context, device_mod) -> None:
        self.bindings = bindings
        self.b = bindings
        self.context = context
        self.ctx = context
        self.device_mod = device_mod
        self.groups = {int(group.storage_group_id): group for group in device_mod.attrs["tt.dfb_storage_groups"]}
        # Keep copy-only vectors rank one. A computed vector needs a consistent
        # two-dimensional view across TRISC, its CBs and the writer.
        expand_vectors = any(len(group.block_shape_in_tiles) == 1 for group in self.groups.values()) and _has_vector_reduction(device_mod)
        self.type_converter = TTLTypeConverter(bindings, context, expand_vectors=expand_vectors)
        self.tensors = {int(tensor.global_arg_index): tensor for tensor in device_mod.attrs["tt.tensor_table"]}
        self.accumulator_descriptors = family_descriptor_map(device_mod, "tt.accumulator_families", "accumulator_id")
        self.compute_value_descriptors = family_descriptor_map(device_mod, "tt.compute_value_families", "value_id")
        try:
            self.pipenet_bindings = build_pipenet_bindings(bindings, context, device_mod)
        except RecordResolutionError as error:
            raise RuntimeError(f"verified Device transport metadata is inconsistent: {error}") from error
        self.dfb_resolver = CurrentDFBResolver(device_mod)
        self.reader_padding = reader_padding(device_mod, self.groups)
        self.repack_layouts = 0
        self.scalar = ScalarEmitter(self)

    def emit(self, function, dst_gemm=None):
        indices = tuple(map(int, function.attrs["tt.tensor_arg_indices"]))
        operation = self.bindings.func.FuncOp(
            str(function.attrs["global_symbol"]),
            ([self.type_converter.tensor_type(self.tensors[index], self.device_mod.attrs["tt.launch_grid"]) for index in indices], []),
            loc=self.location(function.span),
        )
        attach_function_attributes(
            self.bindings,
            self.context,
            operation,
            function,
            self.device_mod,
            len(self.groups),
        )
        block = operation.add_entry_block()
        self.function = function
        self.aliases = resource_alias_prologue(function)
        self.tensor_arguments = dict(zip(indices, block.arguments))
        self.scalar_values = {}
        self.cbs = {}
        self.next_private_cb = max(self.groups, default=-1) + 1
        self.entry_block = block
        self._reset_transient_state()
        self.core_domain = None
        self.selected_stream = None
        self.selected_pipe = None
        self.selected_pipe_net = None

        slot = str(function.attrs["tt.kernel_slot"])
        plan = dst_gemm if slot == "trisc" and isinstance(dst_gemm, DstGemm) else None
        with self.bindings.ir.InsertionPoint(block):
            for group_id in self.dfb_resolver.groups_for_slot(slot):
                if plan and plan.epilogue and group_id == plan.epilogue.elided:
                    continue
                self._bind_group(group_id)
            self.block_gemms = dst_gemm if slot == "trisc" and isinstance(dst_gemm, BlockGemms) else None
            self.block_index = 0
            if plan:
                with self.location(function.span):
                    emit_dst_gemm(self, plan)
            else:
                self.emit_statement(function.body)
            if self.block_gemms and self.block_index != len(self.block_gemms.blocks):
                raise ValueError("incomplete full-K GEMM emission")
            for group_id in tuple(self.assembled):
                self.publish_assembled(group_id)
            self.bindings.func.ReturnOp([])
        if slot == "trisc":
            separate_compute_consumers(self, operation)
            if self.block_gemms and str(self.device_mod.attrs["tt.target_arch"]) == "wormhole_b0":
                forward_terminal_copies(operation, self.bindings)
        return operation

    def _cast_to_fp32(self, value):
        tile = self.bindings.ttcore.ir.TileType.maybe_downcast(value.type.element_type)
        result_type = self.bindings.ir.RankedTensorType.get(
            list(value.type.shape), self.type_converter.tile_type("float32", tile.shape), value.type.encoding
        )
        return self.bindings.ttl.typecast(result_type, value)

    def widen_block(self, value):
        # Reuse a conversion only for the same SSA input in a dominating scope.
        if value not in self.widened_values:
            self.widened_values[value] = self._cast_to_fp32(value)
        return self.widened_values[value]

    def _bind_group(self, group_id: int) -> None:
        group = self.groups[group_id]
        cb_type = self.type_converter.circular_buffer_type(group)
        attributes = {
            "block_count": int(group.block_count),
            "dfb_id": group_id,
        }
        backing = group.storage_backing
        if backing is not None:
            attributes["tensor_backing"] = self.bindings.ttl.TensorBackingAttr.get(
                self.context,
                int(backing.global_arg_index),
                int(backing.byte_offset),
                int(backing.byte_size),
            )
        with self.location(group.source_span):
            self.cbs[group_id] = self.bindings.ttl.bind_cb(
                cb_type,
                group_id,
                **attributes,
            )

    def location(self, span):
        if span is None or span.source_name is None:
            return self.bindings.ir.Location.unknown(self.context)
        return self.bindings.ir.Location.file(
            str(span.source_name.name),
            max(1, int(span.line)),
            max(1, int(span.column)),
            self.context,
        )

    def resource_id(self, operand, kind: str) -> int:
        try:
            return resolve_resource_operand(operand, self.aliases, kind).identifier
        except ResourceResolutionError as error:
            if "dynamic" in str(error):
                raise
            raise RuntimeError(f"verified Device resource operand is inconsistent: {error}") from error

    def dfb_id(self, operand) -> int:
        selector = stream_selector(operand)
        if selector is None:
            identifier = self.resource_id(operand, "tl.tt.dfb_stream_ref")
        elif self.selected_stream is not None and self.selected_stream[0] == selector:
            identifier = self.selected_stream[1]
        else:
            raise ResourceResolutionError(f"dynamic DFB operand outside a balanced transaction: {operand}")
        if identifier not in self.cbs:
            raise RuntimeError(f"function {self.function.attrs['global_symbol']} references unbound DFB stream {identifier}")
        return identifier

    def compute_value_id(self, operand) -> int:
        return self.resource_id(operand, "tl.tt.compute_value_ref")

    def value_for_dfb_operand(self, operand, *, widen=False):
        identifier = self.dfb_id(operand)
        try:
            value = self.values[identifier]
        except KeyError as error:
            raise RuntimeError(f"DFB stream {identifier} is used without an active wait") from error
        descriptor = self.groups[identifier]
        if widen:
            # BFP B-family values are exactly representable in BF16.
            # An explicit FP32 consumer can convert the physical block directly.
            return self.widen_block(value)
        if str(descriptor.storage_format):
            return self.bindings.ttl.typecast(self.type_converter.logical_block_type(descriptor), value)
        return value

    def value_for_compute_operand(self, operand):
        identifier = self.compute_value_id(operand)
        try:
            return self.compute_values[identifier]
        except KeyError as error:
            raise RuntimeError(f"compute value {identifier} is used before definition") from error

    @staticmethod
    def _annotation_string(call, name: str, default: str = "") -> str:
        value = call.annotations.get(name)
        if value is None:
            return default
        return str(getattr(value, "value", value))

    def _transfer_handle_type(self, direction: str | None = None):
        suffix = "" if direction is None else f"<{direction}>"
        return self.bindings.ir.Type.parse(f"!ttl.transfer_handle{suffix}", self.context)

    def _tensor_slice(self, tensor_id: int, dfb_id: int, starts, extents):
        descriptor = self.tensors[tensor_id]
        block = self.groups[dfb_id].block_shape_in_tiles
        indices = plan_tensor_slice(descriptor.shape, descriptor.tile_shape, starts, extents, block, tile_index=self.scalar.tile_index)
        tensor_type = self.bindings.ir.RankedTensorType(self.tensor_arguments[tensor_id].type)
        if len(descriptor.shape) == 1 and self.type_converter.expand_vectors:
            indices = (self.scalar.index_constant(0), *indices)
        view_type = self.bindings.ir.RankedTensorType.get(
            self.type_converter.physical_shape(block, "DFB block shape"),
            tensor_type.element_type,
            tensor_type.encoding,
        )
        return self.bindings.ttl.tensor_slice(
            view_type,
            self.tensor_arguments[tensor_id],
            indices,
        )

    def store_and_publish(self, dfb_id: int, value) -> None:
        if dfb_id not in self.reserved:
            raise RuntimeError(f"DFB stream {dfb_id} is produced without a reservation")
        storage_type = self.type_converter.block_type(self.groups[dfb_id])
        if str(self.groups[dfb_id].storage_format) and value.type != storage_type:
            value = self.bindings.ttl.typecast(storage_type, value)
        self.bindings.ttl.store(value, self.reserved.pop(dfb_id))
        self.bindings.ttl.cb_push(self.cbs[dfb_id])
        self.assembled.pop(dfb_id, None)

    def materialize_block(self, value):
        """Separate two computations with a private, single-block CB."""
        ttl = self.bindings.ttl
        cb = self.bind_private_cb(value.type, block_count=1)
        ttl.store(value, ttl.cb_reserve(value.type, cb))
        ttl.cb_push(cb)
        # TTLInsertCBSync inserts the pop after the final attached use.
        return ttl.attach_cb(value.type, ttl.cb_wait(value.type, cb), cb)

    def publish_assembled(self, dfb_id: int) -> None:
        if dfb_id in self.assembled:
            self.store_and_publish(dfb_id, self.assembled[dfb_id])
            if dfb_id in self.collective_inputs:
                self.bindings.ttl.cb_pop(self.collective_inputs.pop(dfb_id))

    def emit_call(self, call) -> None:
        name = str(call.op.name)
        ttl = self.bindings.ttl
        if name == "tl.tt.dfb_reserve":
            identifier = self.dfb_id(call.args[0])
            self.reserved[identifier] = ttl.cb_reserve(
                self.type_converter.block_type(self.groups[identifier]),
                self.cbs[identifier],
            )
            return
        if name == "tl.tt.dfb_wait":
            identifier = self.dfb_id(call.args[0])
            self.publish_assembled(identifier)
            value = ttl.cb_wait(
                self.type_converter.block_type(self.groups[identifier]),
                self.cbs[identifier],
            )
            self.values[identifier] = ttl.attach_cb(
                self.type_converter.block_type(self.groups[identifier]),
                value,
                self.cbs[identifier],
            )
            return
        if name == "tl.tt.dfb_release":
            identifier = self.dfb_id(call.args[0])
            ttl.cb_pop(self.cbs[identifier])
            self.values.pop(identifier, None)
            return
        if name in ("tl.tt.tensor_to_dfb_nd", "tl.tt.dfb_to_tensor_nd"):
            read = name == "tl.tt.tensor_to_dfb_nd"
            tensor_operand, dfb_operand = (call.args[0], call.args[1]) if read else (call.args[1], call.args[0])
            tensor_id = self.resource_id(tensor_operand, "tl.tt.tensor_ref")
            validate_transfer_alignment(self.tensors[tensor_id], str(self.device_mod.attrs["tt.target_arch"]), read=read)
            dfb_id = self.dfb_id(dfb_operand)
            starts = list(call.annotations["tt.starts"])
            extents = list(call.annotations["tt.extents"])
            view = self._tensor_slice(tensor_id, dfb_id, starts, extents)
            actual_extents = list(map(int, extents))
            handle_type = self._transfer_handle_type("read" if read else "write")
            handle = ttl.copy(handle_type, view, self.cbs[dfb_id]) if read else ttl.copy(handle_type, self.cbs[dfb_id], view)
            self.pending_copies[dfb_id] = (handle, actual_extents if read else None)
            return
        if name == "tl.tt.dfb_copy_wait":
            identifier = self.dfb_id(call.args[0])
            try:
                handle, loaded_shape = self.pending_copies.pop(identifier)
            except KeyError as error:
                raise RuntimeError(f"DFB stream {identifier} has no pending Tensor copy") from error
            ttl.wait(handle)
            if loaded_shape is not None and identifier in self.reader_padding:
                emit_reader_padding(self, identifier, loaded_shape)
            marker = call.annotations.get("tt.forward_reserved")
            if marker is not None:
                if not isinstance(marker, tirx.IntImm) or int(marker) != 1 or identifier not in self.reserved:
                    raise ValueError("tt.forward_reserved must be 1 on a Tensor load completion")
                self.forward_reserved.add(identifier)
            elif identifier in self.reserved:
                ttl.cb_push(self.cbs[identifier])
                self.reserved.pop(identifier)
            return
        if name == "tl.tt.dfb_compute":
            if self.function.attrs["tt.kernel_slot"] == "brisc":
                emit_repack(self, call)
            else:
                self.emit_dfb_compute(call)
            return
        if name == "tl.tt.compute_value":
            self.emit_compute_value(call)
            return
        if name == "tl.tt.compute_value_store":
            value_id = self.compute_value_id(call.args[0])
            self.store_and_publish(self.dfb_id(call.args[1]), self.compute_values[value_id])
            return
        if name == "tl.tt.compute_value_gemm":
            self.emit_compute_value_gemm(call)
            return
        if name == "tl.tt.compute_value_state_init":
            state = self.resource_id(call.args[0], "tl.tt.compute_state_ref")
            self.loop_states[state] = self.value_for_compute_operand(call.args[1])
            return
        if name == "tl.tt.compute_value_state_input":
            value = self.compute_value_id(call.args[0])
            state = self.resource_id(call.args[1], "tl.tt.compute_state_ref")
            self.compute_values[value] = self.loop_states[state]
            return
        if name == "tl.tt.compute_value_state_yield":
            state = self.resource_id(call.args[0], "tl.tt.compute_state_ref")
            self.loop_states[state] = self.value_for_compute_operand(call.args[1])
            return
        if name == "tl.tt.compute_value_state_result":
            value = self.compute_value_id(call.args[0])
            state = self.resource_id(call.args[1], "tl.tt.compute_state_ref")
            self.compute_values[value] = self.loop_states[state]
            return
        if name == "tl.tt.accumulator_init":
            self.emit_accumulator_init(call)
            return
        if name == "tl.tt.gemm_update":
            self.emit_gemm_update(call)
            return
        if name == "tl.tt.accumulator_materialize":
            accumulator = self.resource_id(call.args[0], "tl.tt.accumulator_ref")
            output = self.dfb_id(call.args[1])
            value = self.accumulators[accumulator]
            # Only the complete full-K result can be rounded for export.
            if self.block_gemms and str(self.groups[output].element_dtype) == "bfloat16":
                value = ttl.typecast(self.type_converter.logical_block_type(self.groups[output]), value)
            self.store_and_publish(output, value)
            return
        if name == "tl.tt.dfb_local_copy":
            source = self.dfb_id(call.args[0])
            destination = self.dfb_id(call.args[1])
            if "tt.communication_pipe_net" not in call.annotations:
                self.store_and_publish(destination, self.values[source])
                return
            # The root of a multi-core reduction must retain its contribution
            # across release(src), without publishing a partial output.
            value = self.value_for_dfb_operand(call.args[0])
            cb = self.bind_private_cb(value.type, block_count=1)
            ttl.store(value, ttl.cb_reserve(value.type, cb))
            ttl.cb_push(cb)
            self.collective_inputs[destination] = cb
            self.assembled[destination] = ttl.attach_cb(value.type, ttl.cb_wait(value.type, cb), cb)
            return
        if name == "tl.tt.dfb_gather_copy":
            self.emit_gather_copy(call)
            return
        if name == "tl.tt.dfb_collective_reduce":
            self.emit_collective_reduce(call)
            return
        if name in (
            "tl.tt.dfb_pipe_send_record",
            "tl.tt.dfb_pipe_recv_record",
            "tl.tt.dfb_pipe_wait_record",
        ):
            self.emit_pipe_call(call)
            return
        raise NotImplementedError(f"TTL statement emitter has no mapping for Device operation {name}")

    def emit_dfb_compute(self, call) -> None:
        output = self.dfb_id(call.args[0])
        result_type = self.type_converter.block_type(self.groups[output])
        kind = self._annotation_string(call, "tt.compute_kind")
        if "tt.expression" in call.annotations:
            value = ExpressionEmitter(
                self,
                call,
                result_type,
                self.groups[output].element_dtype,
            ).emit(call.annotations["tt.expression"])
        elif kind == "copy" and len(call.args) == 2:
            value = self.value_for_dfb_operand(call.args[1])
        elif kind == "gemm" and len(call.args) in (3, 4):
            if bool(int(call.annotations.get("tt.transpose_a", 0))):
                raise NotImplementedError("TTL matmul does not support transpose_a")
            previous = self.value_for_dfb_operand(call.args[3]) if len(call.args) == 4 else None
            if previous is not None and previous.owner.name == "ttl.typecast":
                # TT-Lang folds add into an in-place matmul preload. Fusing
                # the BFP unpack too can load C into a different DST slot.
                previous = self.materialize_block(previous)
            value = self._matmul_value(
                self.type_converter.logical_block_type(self.groups[output]),
                self.value_for_dfb_operand(call.args[1]),
                self.value_for_dfb_operand(call.args[2]),
                transpose_rhs=bool(int(call.annotations.get("tt.transpose_b", 0))),
            )
            if previous is not None:
                value = self.bindings.ttl.add(previous, value)
        elif kind == "reduce" and len(call.args) == 2:
            reduction = self._annotation_string(call, "tt.reduce_kind")
            if int(call.annotations.get("tt.nan_propagate", 0)):
                raise NotImplementedError("TTL reduce cannot represent nan_propagate=true")
            reduce_types = {"sum": 0, "max": 1}
            if reduction not in reduce_types:
                raise NotImplementedError(f"pinned TT-Lang has no TTL reduce mapping for {reduction!r}")
            input_value = self.value_for_dfb_operand(call.args[1])
            output_type = self.type_converter.logical_block_type(self.groups[output])
            if (
                str(self.groups[output].element_dtype) == "float32"
                and str(self.groups[self.dfb_id(call.args[1])].element_dtype) == "bfloat16"
            ):
                if int(self.groups[output].tile_shape[0]) < 16:
                    raise ValueError("Short BF16 reduction is missing its scheduled BRISC widening")
                # ttl.reduce requires matching input, scaler and result tiles.
                # Do not share the default unpack route with SFPU consumers.
                input_value = self._cast_to_fp32(input_value)
            i32 = self.bindings.ir.IntegerType.get_signless(32, self.context)
            reduce_type = self.bindings.ir.IntegerAttr.get(i32, reduce_types[reduction])
            axis = int(call.annotations["tt.reduce_axis"])
            dims = self.bindings.ir.DenseI64ArrayAttr.get([axis], self.context)
            scaler_type = self.bindings.ir.RankedTensorType.get(
                [1, 1],
                input_value.type.element_type,
                input_value.type.encoding,
            )
            one = self.bindings.ir.FloatAttr.get(self.bindings.ir.F32Type.get(self.context), 1.0)
            scaler = self.bindings.ttl.fill(scaler_type, one)
            # Axis 0 already places the surviving values in row zero.
            # Axis 1 leaves them in column zero. A vector needs both the
            # physical lanes and the tile grid transposed before export.
            vector = len(self.groups[output].block_shape_in_tiles) == 1
            transpose = vector and axis == 1
            reduced_type = output_type
            if transpose:
                reduced_type = self.bindings.ir.RankedTensorType.get([input_value.type.shape[0], 1], input_value.type.element_type)
            value = self.bindings.ttl.reduce(
                reduced_type,
                input_value,
                scaler,
                reduce_type,
                dims,
            )
            if transpose:
                value = self.bindings.ttl.transpose(output_type, value)
        elif kind == "transpose" and len(call.args) == 2:
            value = self.bindings.ttl.transpose(
                self.type_converter.logical_block_type(self.groups[output]), self.value_for_dfb_operand(call.args[1])
            )
        else:
            raise NotImplementedError(f"TTL compute kind {kind!r} has no complete mapping")
        self.store_and_publish(output, value)

    def emit_compute_value(self, call) -> None:
        identifier = self.compute_value_id(call.args[0])
        try:
            descriptor = self.compute_value_descriptors[identifier]
        except KeyError as error:
            raise RuntimeError(f"compute value {identifier} has no descriptor") from error
        result_type = self.type_converter.value_type(descriptor)
        self.compute_values[identifier] = ExpressionEmitter(
            self,
            call,
            result_type,
            descriptor.dtype,
        ).emit(call.annotations["tt.expression"])

    def _matmul_value(self, declared_type, lhs, rhs, transpose_rhs: bool):
        """Emit a matmul whose result tile dtype equals its operand dtype.

        Widen both panels before matmul for FP32 consumers. Casting a BF16
        product would round first and can form an illegal mixed ttl.compute.
        """
        tile_type = self.bindings.ttcore.ir.TileType
        result_tile = tile_type.maybe_downcast(declared_type.element_type)
        lhs_tile = tile_type.maybe_downcast(lhs.type.element_type)
        if lhs_tile.data_type_as_int != result_tile.data_type_as_int and result_tile.data_type_as_int == int(
            self.bindings.ttcore.DataType.Float32
        ):
            lhs, rhs = self.widen_block(lhs), self.widen_block(rhs)
            lhs_tile = tile_type.maybe_downcast(lhs.type.element_type)
        # Result geometry is M×N, independent of the M×K left operand.
        operand_type = tile_type.get(self.context, *result_tile.shape, lhs_tile.data_type_as_int)
        matmul_type = self.bindings.ir.RankedTensorType.get(list(map(int, declared_type.shape)), operand_type)
        value = self.bindings.ttl.matmul(
            matmul_type,
            lhs,
            rhs,
            transpose_rhs=transpose_rhs,
        )
        if str(operand_type) != str(declared_type.element_type):
            value = self.bindings.ttl.typecast(declared_type, value)
        return value

    def emit_compute_value_gemm(self, call) -> None:
        if bool(int(call.annotations["tt.transpose_a"])):
            raise NotImplementedError("TTL matmul does not support transpose_a")
        output = self.compute_value_id(call.args[0])
        if self.block_gemms:
            self.compute_values[output] = emit_block_gemm(self, call.args[1], call.args[2])
            return
        descriptor = self.compute_value_descriptors[output]
        result = self._matmul_value(
            self.type_converter.value_type(descriptor),
            self.value_for_dfb_operand(call.args[1]),
            self.value_for_dfb_operand(call.args[2]),
            transpose_rhs=bool(int(call.annotations["tt.transpose_b"])),
        )
        old = self.compute_value_id(call.args[3])
        if old >= 0:
            result = self.bindings.ttl.add(self.compute_values[old], result)
        self.compute_values[output] = result

    def emit_for(self, statement) -> None:
        if self.block_gemms:
            update = panel_update(statement)
            if update is not None:
                if self.block_gemms.blocks[self.block_index].stages != int(statement.extent):
                    raise ValueError("panel count disagrees with the verified full-K plan")
                self.emit_gemm_update(update)
                return
        super().emit_for(statement)

    def emit_accumulator_init(self, call) -> None:
        if self.block_gemms:
            return  # The sole full-K update acquires fresh DST slots.
        identifier = self.resource_id(call.args[0], "tl.tt.accumulator_ref")
        descriptor = self.accumulator_descriptors[identifier]
        accumulation = str(descriptor.accumulation_dtype)
        if accumulation not in ("bfloat16", "float32"):
            raise NotImplementedError("TTL accumulator GEMM does not support this input, accumulation, and output dtype combination")
        shape = [int(region.extent) // 32 for region in descriptor.accumulator_region.region]
        result_type = self.bindings.ir.RankedTensorType.get(
            shape,
            self.type_converter.tile_type(descriptor.input_dtype, (32, 32)),
        )
        zero = self.bindings.ir.FloatAttr.get(self.bindings.ir.F32Type.get(self.context), 0.0)
        self.accumulators[identifier] = self.bindings.ttl.fill(result_type, zero)

    def emit_gemm_update(self, call) -> None:
        if bool(int(call.args[3])):
            raise NotImplementedError("TTL matmul does not support transpose_a")
        accumulator = self.resource_id(call.args[2], "tl.tt.accumulator_ref")
        if self.block_gemms:
            self.accumulators[accumulator] = emit_block_gemm(self, call.args[0], call.args[1])
            return
        current = self.accumulators[accumulator]
        product = self.bindings.ttl.matmul(
            current.type,
            self.value_for_dfb_operand(call.args[0]),
            self.value_for_dfb_operand(call.args[1]),
            transpose_rhs=bool(int(call.args[4])),
        )
        self.accumulators[accumulator] = self.bindings.ttl.add(current, product)

    def emit_gather_copy(self, call) -> None:
        source = self.dfb_id(call.args[0])
        destination = self.dfb_id(call.args[1])
        axis, source_rank = map(int, call.args[2:4])
        value = self.values[source]
        rows, columns = map(int, value.type.shape)
        ensure_tensor_dialect(self.bindings, self.context)
        offset = source_rank * (rows, columns)[axis]
        target = self.reserved[destination]
        # TT-Lang traces one extract_slice when packing a partial store.
        # Keep each store within the smallest getDstCapacity in TTLOpsUtils.h
        # (16 tiles / 2 for double buffering / 2 for FP32), since a second
        # slice from the DST subblocking pass would lose the rank offset.
        max_tiles = 4
        if rows * columns <= max_tiles:
            offsets = [0, 0]
            offsets[axis] = offset
            view = self.bindings.tensor.extract_slice(value.type, target, [], [], [], offsets, [rows, columns], [1, 1])
            self.bindings.ttl.store(value, view)
        else:
            self._store_gather_blocks(value, target, axis, offset, max_tiles)
        if self.selected_stream is None:
            self.finish_gather(call)

    def _store_gather_blocks(self, value, target, axis, offset, max_tiles):
        b = self.bindings
        rows, columns = map(int, value.type.shape)
        # Divisible extents keep both views rectangular, with no tail or
        # code growth proportional to the number of tiles in a contribution.
        width = gcd(columns, max_tiles)
        height = gcd(rows, max_tiles // width)
        shape = [height, width]
        block = b.ir.RankedTensorType.get(shape, value.type.element_type)
        dynamic = [b.ir.ShapedType.get_dynamic_size()] * 2
        index = self.scalar.index_constant
        row = b.scf.ForOp(index(0), index(rows), index(height), [])
        with b.ir.InsertionPoint(row.body):
            column = b.scf.ForOp(index(0), index(columns), index(width), [])
            with b.ir.InsertionPoint(column.body):
                offsets = [row.induction_variable, column.induction_variable]
                part = b.tensor.extract_slice(block, value, offsets, [], [], dynamic, shape, [1, 1])
                offsets[axis] = b.arith.addi(offsets[axis], index(offset))
                view = b.tensor.extract_slice(block, target, offsets, [], [], dynamic, shape, [1, 1])
                b.ttl.store(part, view)
                b.scf.YieldOp([])
            b.scf.YieldOp([])

    def finish_gather(self, call) -> None:
        if int(call.args[3]) + 1 == int(call.args[4]):
            destination = self.dfb_id(call.args[1])
            self.bindings.ttl.cb_push(self.cbs[destination])
            self.reserved.pop(destination)

    def emit_collective_reduce(self, call) -> None:
        left = self.dfb_id(call.args[0])
        right = self.dfb_id(call.args[1])
        output = self.dfb_id(call.args[2])
        lhs = self.assembled.get(left, self.values.get(left))
        rhs = self.values.get(right)
        if lhs is None or rhs is None:
            missing = left if lhs is None else right
            raise ResourceResolutionError(f"collective reduction has no active value for DFB stream {missing}")
        if str(self.groups[left].storage_format):
            logical_type = self.type_converter.logical_block_type(self.groups[left])
            if lhs.type != logical_type:
                lhs = self.bindings.ttl.typecast(logical_type, lhs)
        if str(self.groups[right].storage_format):
            rhs = self.bindings.ttl.typecast(self.type_converter.logical_block_type(self.groups[right]), rhs)
        reduction = str(getattr(call.args[3], "value", call.args[3]))
        operations = {
            "sum": self.bindings.ttl.add,
            "max": self.bindings.ttl.max,
            "min": self.bindings.ttl.min,
        }
        if reduction not in operations:
            raise NotImplementedError(f"TTL collective reduction {reduction!r} is not supported")
        self.assembled[output] = operations[reduction](lhs, rhs)

    def emit_pipe_call(self, call) -> None:
        record = call.args[0]
        if not isinstance(record, tirx.Call) or str(record.op.name) != "tl.tt.pipe_record_ref":
            raise RuntimeError(f"{call.op.name} requires pipe_record_ref")
        if self.selected_pipe is None and str(call.op.name) in ("tl.tt.dfb_pipe_send_record", "tl.tt.dfb_pipe_wait_record"):
            sources = resolve_row_broadcast_sources(self.device_mod, record)
            if sources is not None:
                # foreach_src executes only on the matching sender, so each core
                # sends exactly once even though we emit one region per source.
                for pipe_net in sources:
                    self._emit_pipe_record(call, pipe_net)
                return
        self._emit_pipe_record(call, self.resource_id(record.args[0], "tl.tt.pipe_net_ref"))

    def _emit_pipe_record(self, call, pipe_net: int) -> None:
        record = call.args[0]
        dfb = self.dfb_id(call.args[1])
        binding = self.pipenet_bindings[pipe_net]
        selector = CoreSelector.parse(record.args[1]) if binding.partitioned else None
        key = (pipe_net, selector, dfb)
        name = str(call.op.name)
        if self.selected_pipe is not None and pipe_net != self.selected_pipe_net:
            raise RuntimeError(f"PipeNet stream region selected {self.selected_pipe_net}, operation references {pipe_net}")
        if name == "tl.tt.dfb_pipe_wait_record":
            if key in self.completed_pipe_transfers:
                self.completed_pipe_transfers.remove(key)
                return
            if key not in self.pending_pipe_copies:
                raise RuntimeError(f"PipeNet transfer {key} has no preceding send/receive")
            self.bindings.ttl.wait(self.pending_pipe_copies.pop(key))
            self._publish_receive(dfb)
            return

        send = name == "tl.tt.dfb_pipe_send_record"
        if send:
            # The selected pipe reads the front block after a local wait.
            # Otherwise it reads the write pointer, which must not have advanced.
            if dfb not in self.values and dfb not in self.forward_reserved:
                raise ValueError("Pipe send requires a local dfb_wait or a completed Tensor load with tt.forward_reserved")
            self.forward_reserved.discard(dfb)
        if self.selected_pipe is not None:
            self.pending_pipe_copies[key] = self._pipe_copy(dfb, send)
            return

        attributes = binding.attributes
        if binding.partitioned:
            attributes = binding.select(selector, self.core_domain, send, self.selected_stream)
        for records in attributes:
            with self._pipe_region("source" if send else "destination", pipe_net, records):
                self.bindings.ttl.wait(self._pipe_copy(dfb, send))
                if not send and not binding.partitioned:
                    self._publish_receive(dfb)
        if not send and binding.partitioned:
            self._publish_receive(dfb)
        self.completed_pipe_transfers.add(key)

    def _pipe_copy(self, dfb, send):
        if send:
            return self.bindings.ttl.copy(self._transfer_handle_type("write"), self.cbs[dfb], self.selected_pipe)
        if dfb not in self.reserved:
            raise RuntimeError(f"PipeNet receive into DFB stream {dfb} has no reservation")
        return self.bindings.ttl.copy(self._transfer_handle_type(), self.selected_pipe, self.reserved[dfb])

    def _publish_receive(self, dfb):
        if dfb in self.reserved:
            self.bindings.ttl.cb_push(self.cbs[dfb])
            self.reserved.pop(dfb)


__all__ = ["TTLFunctionEmitter"]
