/*!
 * \file tenstorrent/transform/normalize_regions.cc
 * \brief Normalize Tenstorrent copy regions without lowering transfers.
 */

#include "../../op/copy.h"
#include "../../op/utils.h"
#include "../ir/device_ir.h"
#include "../op/builtin.h"
#include "tile_shape.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_map>
#include <utility>

namespace tvm {
namespace tl {
namespace tenstorrent {

using namespace tirx;

namespace {

constexpr const char *kTransferKind = "tt.transfer_kind";

void ThrowMalformed(const std::string &message) {
  TVM_FFI_THROW(ValueError)
      << "Malformed Tenstorrent transfer region: " << message;
}

void ThrowUnsupported(const std::string &message) {
  TVM_FFI_THROW(NotImplementedError)
      << "Unsupported Tenstorrent transfer region: " << message;
}

bool IsGlobalBuffer(const Buffer &buffer) {
  const std::string scope = buffer.scope();
  return scope.empty() || scope == "global";
}

bool IsDFBBuffer(const Buffer &buffer) {
  const std::string scope = buffer.scope();
  return scope == "shared" || scope == "shared.dyn";
}

int64_t RequireStaticInteger(const PrimExpr &expr, const std::string &field) {
  arith::Analyzer analyzer;
  PrimExpr simplified = analyzer.Simplify(expr);
  const auto *integer = simplified.as<IntImmNode>();
  if (integer == nullptr) {
    ThrowUnsupported(field +
                     " is dynamic; Phase 1 requires statically provable "
                     "copy regions");
  }
  return integer->value;
}

struct NormalizedRegion {
  BufferRegion region;
  bool changed;
};

NormalizedRegion NormalizeRegion(const BufferRegion &region,
                                 const std::string &endpoint,
                                 arith::Analyzer *loop_analyzer = nullptr) {
  const Buffer &buffer = region->buffer;
  if (region->region.size() != buffer->shape.size()) {
    ThrowMalformed(endpoint + " region rank does not match buffer '" +
                   std::string(buffer->name) + "'");
  }

  ffi::Array<Range> normalized;
  bool changed = false;
  for (size_t axis = 0; axis < region->region.size(); ++axis) {
    const Range &range = region->region[axis];
    int64_t shape = RequireStaticInteger(buffer->shape[axis],
                                         endpoint + " buffer shape axis " +
                                             std::to_string(axis));
    PrimExpr minimum_expr =
        loop_analyzer ? loop_analyzer->Simplify(range->min) : range->min;
    int64_t extent = RequireStaticInteger(
        range->extent, endpoint + " extent axis " + std::to_string(axis));
    if (shape <= 0 || extent <= 0) {
      ThrowMalformed(endpoint + " shape and region extents must be positive");
    }
    if (!as_const_int(minimum_expr) && loop_analyzer) {
      // Static pipeline binders will be substituted by formation. Prove the
      // complete range now so delayed specialization cannot hide an invalid
      // iteration or turn a dynamic/runtime index into an accepted transfer.
      arith::ConstIntBound bound = loop_analyzer->const_int_bound(minimum_expr);
      if (SideEffect(minimum_expr) > CallEffectKind::kPure ||
          bound->min_value < 0 || bound->max_value > shape - extent) {
        ThrowMalformed(endpoint +
                       " pipeline region is out of bounds or "
                       "unproven for buffer '" +
                       std::string(buffer->name) + "' on axis " +
                       std::to_string(axis));
      }
      normalized.push_back(Range::FromMinExtent(
          minimum_expr, IntImm(range->extent.dtype(), extent)));
      changed |= !minimum_expr.same_as(range->min) ||
                 !is_const_int(range->extent, extent);
      continue;
    }
    int64_t minimum = RequireStaticInteger(
        minimum_expr, endpoint + " minimum axis " + std::to_string(axis));
    bool axis_changed = minimum < 0;
    changed |= !is_const_int(range->min, minimum) ||
               !is_const_int(range->extent, extent);
    if (axis_changed) {
      minimum += shape;
      changed = true;
    }
    if (minimum < 0 || extent > shape || minimum > shape - extent) {
      ThrowMalformed(endpoint + " region is out of bounds for buffer '" +
                     std::string(buffer->name) + "' on axis " +
                     std::to_string(axis));
    }
    PrimExpr normalized_min = PrimExpr(IntImm(range->min.dtype(), minimum));
    normalized.push_back(Range::FromMinExtent(
        std::move(normalized_min), IntImm(range->extent.dtype(), extent)));
  }
  if (!changed) {
    return {region, false};
  }
  return {BufferRegion(buffer, std::move(normalized)), true};
}

ffi::String ClassifyTransfer(const Buffer &source, const Buffer &destination) {
  if (destination.scope() == "local.fragment" &&
      (IsDFBBuffer(source) || source.scope() == "local.fragment")) {
    return "compute_value_copy";
  }
  if (source.scope() == "local.fragment" &&
      (IsGlobalBuffer(destination) || IsDFBBuffer(destination))) {
    return "accumulator_materialize";
  }
  if (IsGlobalBuffer(source) && IsDFBBuffer(destination)) {
    return "tensor_to_dfb";
  }
  if (IsDFBBuffer(source) && IsGlobalBuffer(destination)) {
    return "dfb_to_tensor";
  }
  if (IsDFBBuffer(source) && IsDFBBuffer(destination)) {
    return "dfb_to_dfb";
  }
  ThrowUnsupported("copy from scope '" + std::string(source.scope()) +
                   "' to scope '" + std::string(destination.scope()) +
                   "' is not a Phase 1 transfer kind");
  return ffi::String();
}

void ValidateMatchingExtents(const BufferRegion &source,
                             const BufferRegion &destination) {
  size_t source_offset = 0;
  size_t destination_offset = 0;
  if (source->region.size() > destination->region.size() &&
      IsGlobalBuffer(source->buffer) && !IsGlobalBuffer(destination->buffer)) {
    source_offset = source->region.size() - destination->region.size();
  } else if (destination->region.size() > source->region.size() &&
             IsGlobalBuffer(destination->buffer) &&
             !IsGlobalBuffer(source->buffer)) {
    destination_offset = destination->region.size() - source->region.size();
  } else if (source->region.size() != destination->region.size()) {
    ThrowMalformed("source and destination region ranks differ; only leading "
                   "singleton Tensor slice axes may be removed");
  }
  // Selecting a batch/head coordinate retains the public Tensor's rank and
  // strides. Only the local payload omits these leading singleton axes; this
  // is not a general reshape, squeeze, or element-count based copy.
  for (size_t axis = 0; axis < source_offset; ++axis) {
    if (!is_one(source->region[axis]->extent))
      ThrowMalformed("source leading Tensor slice axes must have extent one");
  }
  for (size_t axis = 0; axis < destination_offset; ++axis) {
    if (!is_one(destination->region[axis]->extent))
      ThrowMalformed(
          "destination leading Tensor slice axes must have extent one");
  }
  for (size_t axis = 0; axis < source->region.size() - source_offset; ++axis) {
    int64_t source_extent =
        RequireStaticInteger(source->region[axis + source_offset]->extent,
                             "source extent axis " + std::to_string(axis));
    int64_t destination_extent = RequireStaticInteger(
        destination->region[axis + destination_offset]->extent,
        "destination extent axis " + std::to_string(axis));
    if (source_extent != destination_extent) {
      ThrowMalformed("source and destination extents differ on axis " +
                     std::to_string(axis));
    }
  }
}

class RegionNormalizer : public StmtExprMutator {
public:
  explicit RegionNormalizer(const PrimFunc &func)
      : physical_(PhysicalTile(func)),
        tensor_tiles_(func->GetAttr<ffi::Map<Var, ffi::Any>>(kTensorTileShapes)
                          .value_or(ffi::Map<Var, ffi::Any>{})) {}

  Stmt VisitStmt_(const ForNode *original) final {
    // Validate exactly the bounds that will appear in the normalized loop.
    For loop = GetRef<For>(original);
    PrimExpr minimum = loop_analyzer_.Simplify(VisitExpr(original->min));
    PrimExpr extent = loop_analyzer_.Simplify(VisitExpr(original->extent));
    ffi::Optional<PrimExpr> step = original->step;
    if (step.has_value())
      step = loop_analyzer_.Simplify(VisitExpr(step.value()));
    auto *node = loop.CopyOnWrite();
    node->min = minimum;
    node->extent = extent;
    node->step = step;
    const ForNode *op = loop.get();
    if (op->annotations.count("tt.logical_core_axis")) {
      loop_analyzer_.Bind(op->loop_var,
                          Range::FromMinExtent(op->min, op->extent));
      ++symbolic_region_depth_;
      Stmt result = StmtExprMutator::VisitStmt_(op);
      --symbolic_region_depth_;
      return result;
    }
    if (op->annotations.count("num_stages")) {
      int64_t extent = RequireStaticInteger(op->extent, "pipeline extent");
      int64_t minimum = RequireStaticInteger(op->min, "pipeline minimum");
      if (extent <= 0)
        ThrowUnsupported("pipeline extent must be positive");
      if (extent > 1024)
        ThrowUnsupported("pipeline region proof requires extent <= 1024");
      if (op->kind != ForKind::kSerial ||
          (op->step.has_value() && !is_one(op->step.value())))
        ThrowUnsupported("pipeline region proof requires a static serial "
                         "unit-step loop");
      loop_analyzer_.Bind(
          op->loop_var,
          Range::FromMinExtent(IntImm(op->loop_var.dtype(), minimum),
                               IntImm(op->loop_var.dtype(), extent)));
      auto saved_aliases = aliases_;
      ++pipeline_depth_;
      Stmt result = StmtExprMutator::VisitStmt_(op);
      --pipeline_depth_;
      aliases_ = std::move(saved_aliases);
      return result;
    }
    if (op->kind == ForKind::kSerial && op->annotations.empty() &&
        (!op->step.has_value() || is_one(op->step.value()))) {
      int64_t extent = RequireStaticInteger(op->extent, "serial loop extent");
      int64_t minimum = RequireStaticInteger(op->min, "serial loop minimum");
      if (extent <= 0 || extent > 1024)
        ThrowUnsupported("serial region proof requires extent in [1, 1024]");
      loop_analyzer_.Bind(
          op->loop_var,
          Range::FromMinExtent(IntImm(op->loop_var.dtype(), minimum),
                               IntImm(op->loop_var.dtype(), extent)));
      auto saved_aliases = aliases_;
      ++symbolic_region_depth_;
      Stmt result = StmtExprMutator::VisitStmt_(op);
      --symbolic_region_depth_;
      aliases_ = std::move(saved_aliases);
      return result;
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const BindNode *op) final {
    if ((pipeline_depth_ || symbolic_region_depth_) &&
        op->var.dtype().is_int() &&
        SideEffect(op->value) == CallEffectKind::kPure) {
      aliases_[op->var] = VisitExpr(op->value);
      all_aliases_[op->var] = aliases_[op->var];
      return Evaluate(Integer(0), op->span);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    auto found = aliases_.find(ffi::GetRef<Var>(op));
    return found == aliases_.end() ? ffi::GetRef<Var>(op) : found->second;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (!call.same_as(ffi::GetRef<Call>(op)))
      call.CopyOnWrite()->span = op->span;
    return call;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    // Keep rewritten buffers and scalar aliases even when the region bounds
    // are already canonical.
    Evaluate evaluate = Downcast<Evaluate>(StmtExprMutator::VisitStmt_(op));
    const auto *call_node = evaluate->value.as<CallNode>();
    if (call_node == nullptr) {
      return evaluate;
    }
    Call call = ffi::GetRef<Call>(call_node);
    if (call->op.same_as(Copy::Get())) {
      return NormalizeCopy(evaluate, call);
    }
    if (call->op.same_as(tenstorrent::transfer()) ||
        call->op.same_as(tenstorrent::all_gather()) ||
        call->op.same_as(tenstorrent::all_reduce())) {
      return NormalizeCommunication(evaluate, call);
    }
    if (call->op.same_as(tenstorrent::pipe_send())) {
      ValidatePipeRegion(call, 0, kAccessRead, "Pipe source");
    } else if (call->op.same_as(tenstorrent::pipe_recv())) {
      ValidatePipeRegion(call, 1, kAccessWrite, "Pipe destination");
    }
    return evaluate;
  }

  // Attribute references outlive lexical traversal. Keep the same rewritten
  // handles and substitutions used by the body, including after loop exit.
  ffi::ObjectRef RewriteAttribute(const ffi::ObjectRef &value) {
    if (auto expr = value.as<PrimExpr>())
      return VisitExpr(expr.value());
    if (auto buffer = value.as<Buffer>())
      return VisitBufferUse(buffer.value());
    if (auto region = value.as<BufferRegion>()) {
      return BufferRegion(VisitBufferUse(region.value()->buffer),
                          region.value()->region.Map([&](const Range &range) {
                            return Range::FromMinExtent(
                                VisitExpr(range->min),
                                VisitExpr(range->extent));
                          }));
    }
    if (auto metadata = value.as<TTBufferMetadata>()) {
      auto node =
          ffi::make_object<TTBufferMetadataNode>(*metadata.value().get());
      node->buffer = VisitBufferUse(node->buffer);
      return TTBufferMetadata(node);
    }
    if (auto topology = value.as<NormalizedTopologyDescriptor>()) {
      auto node = ffi::make_object<NormalizedTopologyDescriptorNode>(
          *topology.value().get());
      node->source_region =
          Downcast<BufferRegion>(RewriteAttribute(node->source_region));
      node->destination_region =
          Downcast<BufferRegion>(RewriteAttribute(node->destination_region));
      auto rewrite = [&](const PrimExpr &expr) { return VisitExpr(expr); };
      node->source_coord = node->source_coord.Map(rewrite);
      node->group_begin = node->group_begin.Map(rewrite);
      node->group_end = node->group_end.Map(rewrite);
      node->occurrence_extents = node->occurrence_extents.Map(rewrite);
      node->parameter = VisitExpr(node->parameter);
      node->guard = VisitExpr(node->guard);
      return NormalizedTopologyDescriptor(node);
    }
    if (auto array = value.as<ffi::Array<ffi::ObjectRef>>()) {
      return array.value().Map(
          [&](const ffi::ObjectRef &item) { return RewriteAttribute(item); });
    }
    if (auto map = value.as<ffi::Map<ffi::String, ffi::ObjectRef>>()) {
      ffi::Map<ffi::String, ffi::ObjectRef> result;
      for (const auto &item : map.value())
        result.Set(item.first, RewriteAttribute(item.second));
      return result;
    }
    return value;
  }

  void BeginAttributes() { aliases_ = all_aliases_; }

private:
  PhysicalShape physical_;
  ffi::Map<Var, ffi::Any> tensor_tiles_;
  size_t expanded_iterations_{0};
  int pipeline_depth_{0};
  int symbolic_region_depth_{0};
  arith::Analyzer loop_analyzer_;
  std::unordered_map<Var, PrimExpr, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      aliases_;
  std::unordered_map<Var, PrimExpr, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      all_aliases_;

  void ValidateTensorAlignment(const BufferRegion &region) {
    if (!IsGlobalBuffer(region->buffer))
      return;
    // The final two axes use the Tensor's own physical tile. Rank-one
    // vectors use its width. Leading batch axes stay in element units.
    auto physical = physical_;
    if (auto tile = tensor_tiles_.Get(region->buffer->data))
      physical = Downcast<PhysicalShape>(tile.value());
    if (!IsPhysicalTile(physical))
      ThrowUnsupported("Unsupported Tenstorrent physical tile shape");
    const size_t rank = region->region.size();
    const bool allow_tail =
        SupportsTileTail(physical, region->buffer->dtype, rank);
    for (size_t axis = rank > 2 ? rank - 2 : 0; axis < rank; ++axis) {
      const Range &range = region->region[axis];
      PrimExpr tile =
          make_const(range->min.dtype(), TileExtent(physical, rank, axis));
      const PrimExpr &size = region->buffer->shape[axis];
      // Whole singleton axes represent keepdims results. Other partial
      // pages are safe only at the logical boundary of a supported Tensor.
      bool boundary =
          (allow_tail || is_one(size)) &&
          loop_analyzer_.CanProveEqual(range->min, size - range->extent);
      if (!loop_analyzer_.CanProveEqual(floormod(range->min, tile), 0) ||
          (!boundary &&
           !loop_analyzer_.CanProveEqual(floormod(range->extent, tile), 0))) {
        ThrowUnsupported(
            "Tensor slice for buffer '" + std::string(region->buffer->name) +
            "' must be tile-aligned on axis " + std::to_string(axis) +
            ". Partial tiles must end at the Tensor boundary");
      }
    }
  }

  static void ValidatePipeRegion(const Call &call, size_t argument_index,
                                 int access_mask, const std::string &endpoint) {
    if (call->args.size() <= argument_index) {
      ThrowMalformed(endpoint + " operation is missing its BufferRegion");
    }
    BufferRegion region =
        NormalizeToAccessRegion(call->args[argument_index], access_mask).region;
    NormalizedRegion normalized = NormalizeRegion(region, endpoint);
    if (normalized.changed) {
      ThrowUnsupported(endpoint +
                       " negative indexing is not canonicalized until the "
                       "typed Pipe endpoint path is implemented");
    }
    if (!IsDFBBuffer(region->buffer)) {
      ThrowMalformed(endpoint + " payload must use a shared DFB buffer");
    }
  }

  static void RequireCompleteRegion(const BufferRegion &region,
                                    const std::string &endpoint) {
    arith::Analyzer analyzer;
    if (region->region.size() != region->buffer->shape.size())
      ThrowMalformed(endpoint + " rank disagrees with its Buffer");
    for (size_t axis = 0; axis < region->region.size(); ++axis)
      if (!analyzer.CanProveEqual(region->region[axis]->min, Integer(0)) ||
          !analyzer.CanProveEqual(region->region[axis]->extent,
                                  region->buffer->shape[axis]))
        ThrowMalformed(endpoint + " must cover the complete Buffer");
  }

  Stmt NormalizeCommunication(const Evaluate &evaluate, const Call &call) {
    BufferRegion source =
        NormalizeToAccessRegion(call->args[0], kAccessRead).region;
    BufferRegion destination =
        NormalizeToAccessRegion(call->args[1], kAccessWrite).region;
    NormalizedRegion normalized_source =
        NormalizeRegion(source, "communication source");
    NormalizedRegion normalized_destination =
        NormalizeRegion(destination, "communication destination");
    RequireCompleteRegion(normalized_source.region, "communication source");
    RequireCompleteRegion(normalized_destination.region,
                          "communication destination");
    if (source->buffer->dtype != destination->buffer->dtype)
      ThrowMalformed("communication source/destination dtypes differ");
    if (call->op.same_as(tenstorrent::transfer()) ||
        call->op.same_as(tenstorrent::all_reduce())) {
      ValidateMatchingExtents(normalized_source.region,
                              normalized_destination.region);
    } else {
      const auto *axis = call->args[6].as<IntImmNode>();
      if (!axis || axis->value < 0 || axis->value > 1)
        ThrowMalformed("all_gather axis is not normalized");
      arith::Analyzer analyzer;
      PrimExpr members = analyzer.Simplify((call->args[4] - call->args[2]) *
                                           (call->args[5] - call->args[3]));
      for (size_t i = 0; i < source->buffer->shape.size(); ++i) {
        PrimExpr expected =
            source->buffer->shape[i] *
            (i == static_cast<size_t>(axis->value) ? members : Integer(1));
        if (!analyzer.CanProveEqual(destination->buffer->shape[i], expected))
          ThrowMalformed("all_gather destination shape disagrees with group "
                         "rank coverage");
      }
    }
    if (!normalized_source.changed && !normalized_destination.changed)
      return evaluate;
    auto args = call->args;
    args.Set(0, normalized_source.region->ToPrimExpr());
    args.Set(1, normalized_destination.region->ToPrimExpr());
    return Evaluate(
        Call(call->dtype, call->op, args, call->annotations, call->span),
        evaluate->span);
  }

  Stmt NormalizeCopy(const Evaluate &evaluate, const Call &call) {
    if (call->args.size() < 2) {
      ThrowMalformed("T.copy requires source and destination BufferRegions");
    }
    Copy copy = Downcast<Copy>(ParseOperator(call));
    BufferRegion source(copy->src, copy->src_range);
    BufferRegion destination(copy->dst, copy->dst_range);

    arith::Analyzer *analyzer =
        (pipeline_depth_ || symbolic_region_depth_) ? &loop_analyzer_ : nullptr;
    NormalizedRegion normalized_source =
        NormalizeRegion(source, "source", analyzer);
    NormalizedRegion normalized_destination =
        NormalizeRegion(destination, "destination", analyzer);
    ValidateMatchingExtents(normalized_source.region,
                            normalized_destination.region);
    ValidateTensorAlignment(normalized_source.region);
    ValidateTensorAlignment(normalized_destination.region);
    ffi::String transfer_kind =
        ClassifyTransfer(source->buffer, destination->buffer);

    ffi::Map<ffi::String, ffi::ObjectRef> annotations = call->annotations;
    ffi::Array<PrimExpr> args = call->args;
    args.Set(0, normalized_source.region->ToPrimExpr());
    args.Set(1, normalized_destination.region->ToPrimExpr());
    annotations.Set(kTransferKind, StringImm(transfer_kind));
    Call normalized_call(call.dtype(), call->op, std::move(args),
                         std::move(annotations), call->span);
    return Evaluate(std::move(normalized_call), evaluate->span);
  }
};

PrimFunc NormalizeRegions(PrimFunc func) {
  RegionNormalizer normalizer(func);
  Stmt body = normalizer(func->body);
  if (body.same_as(func->body)) {
    return func;
  }
  func.CopyOnWrite()->body = std::move(body);
  normalizer.BeginAttributes();
  for (const char *key : {kBufferMetadataTableAttr, "tt.normalized_topology"}) {
    if (auto value = func->GetAttr<ffi::ObjectRef>(key)) {
      func = WithAttr(std::move(func), key,
                      normalizer.RewriteAttribute(value.value()));
    }
  }
  return func;
}

} // namespace

tvm::transform::Pass NormalizeTenstorrentRegions() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return NormalizeRegions(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.tenstorrent.NormalizeTenstorrentRegions", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.tenstorrent.transform.NormalizeTenstorrentRegions",
                        NormalizeTenstorrentRegions);
}

} // namespace tenstorrent
} // namespace tl
} // namespace tvm
