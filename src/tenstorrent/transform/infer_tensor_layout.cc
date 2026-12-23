/*!
 * \file tenstorrent/transform/infer_tensor_layout.cc
 * \brief Infer the tiled Tenstorrent frontend layout.
 */

#include "../../op/copy.h"
#include "../../op/utils.h"
#include "tensor_layout_utils.h"
#include "tile_shape.h"

#include <unordered_set>
#include <utility>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "../op/builtin.h"

namespace tvm {
namespace tl {
namespace tenstorrent {

using namespace tirx;

namespace {

using BufferSet =
    std::unordered_set<Buffer, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

// The reduction writes row zero or column zero of each physical tile. An
// explicit broadcast on that same axis reads only the defined elements.
int SingletonAxis(const Buffer &buffer) {
  if (buffer->shape.size() != 2 ||
      is_one(buffer->shape[0]) == is_one(buffer->shape[1]))
    return -1;
  return is_one(buffer->shape[0]) ? 0 : 1;
}

// Permit a partial shared tile only if every use of its data is accounted for.
class ReductionStorage : public StmtExprVisitor {
public:
  TileCoveragePolicy Coverage(const TTBufferMetadata &metadata,
                              const PhysicalShape &tile) const {
    if (!metadata.defined() || !metadata->buffer.defined())
      return TileCoveragePolicy::kWholeTiles;
    const auto &buffer = metadata->buffer;
    const bool reduction = reduced_.count(buffer);
    if (reduction && other_uses_.count(buffer->data))
      return TileCoveragePolicy::kWholeTiles;
    // Boundary pages require a real storage use. Detached descriptors and
    // fragments cannot assume a transfer that initializes inactive lanes.
    if (metadata->kind != "compute_fragment" &&
        metadata->storage_format.empty() &&
        SupportsTileTail(tile, buffer->dtype, buffer->shape.size()) &&
        (reduction ||
         (buffer->shape.size() == 2 && other_uses_.count(buffer->data))))
      return TileCoveragePolicy::kBoundaryPages;
    return reduction ? TileCoveragePolicy::kSingletonAxes
                     : TileCoveragePolicy::kWholeTiles;
  }

private:
  void VisitBufferUse(const Buffer &buffer) final {
    other_uses_.insert(buffer->data);
  }

  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle())
      other_uses_.insert(ffi::GetRef<Var>(op));
  }

  // A loop may export a complete reduction into a slice of a larger
  // Tensor. Match the actual transfer, preserving each singleton axis.
  static bool CopiesReduction(const Copy &copy) {
    size_t rank = copy->src->shape.size();
    if (copy->src_range.size() != rank || copy->dst_range.size() != rank)
      return false;
    for (size_t axis = 0; axis < rank; ++axis) {
      const auto &extent = copy->src->shape[axis];
      if (!is_zero(copy->src_range[axis]->min) ||
          !ffi::StructuralEqual()(copy->src_range[axis]->extent, extent) ||
          !ffi::StructuralEqual()(copy->dst_range[axis]->extent, extent) ||
          (is_one(extent) && !is_one(copy->dst->shape[axis])))
        return false;
    }
    return true;
  }

  void VisitExpr_(const CallNode *op) final {
    if (!reduced_.empty() && op->op.same_as(Copy::Get())) {
      Copy copy = Downcast<Copy>(ParseOperator(ffi::GetRef<Call>(op)));
      if (reduced_.count(copy->src) && CopiesReduction(copy)) {
        reduced_.insert(copy->dst);
        return;
      }
    }
    if (in_elementwise_ && op->op.same_as(compute_broadcast()) &&
        op->args.size() == 2) {
      auto load = op->args[0].as<BufferLoad>();
      auto axis = op->args[1].as<IntImm>();
      if (load && axis && axis.value()->value >= 0 &&
          axis.value()->value == SingletonAxis(load.value()->buffer))
        return;
    }
    if (!op->op.same_as(tile_compute()) || op->args.empty()) {
      StmtExprVisitor::VisitExpr_(op);
      return;
    }

    auto kind = op->annotations.Get("tt.compute_kind");
    auto output = op->args[0].as<BufferLoad>();
    if (kind && output) {
      const auto &name = Downcast<StringImm>(*kind)->value;
      if (name == "reduce" && op->args.size() == 2) {
        auto source = op->args[1].as<BufferLoad>();
        auto axis = op->annotations.Get("tt.reduce_axis");
        int singleton = SingletonAxis(output.value()->buffer);
        if (source && source.value()->buffer->shape.size() == 2 &&
            (output.value()->buffer->shape.size() == 1 ||
             (singleton >= 0 && axis &&
              Downcast<IntImm>(*axis)->value == singleton))) {
          reduced_.insert(output.value()->buffer);
          VisitExpr(op->args[1]);
          return;
        }
      }
      auto expr = op->annotations.Get("tt.expression");
      if ((name == "elementwise" || name == "typecast") && expr) {
        // The operands describe read regions. The legalized expression gives
        // the access at every actual use, including intra-tile broadcasts.
        VisitExpr(op->args[0]);
        in_elementwise_ = true;
        VisitExpr(Downcast<PrimExpr>(*expr));
        in_elementwise_ = false;
        return;
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  bool in_elementwise_{false};
  BufferSet reduced_;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> other_uses_;
};

PrimFunc InferLayout(PrimFunc func) {
  auto table =
      func->GetAttr<ffi::Array<TTBufferMetadata>>(kBufferMetadataTableAttr);

  if (!table.has_value())
    TVM_FFI_THROW(ValueError)
        << "InferTenstorrentTensorLayout requires tt.buffer_metadata_table";
  ffi::Array<TTBufferMetadata> inferred;
  const auto physical = PhysicalTile(func);
  ReductionStorage storage;
  storage(func->body);
  for (const TTBufferMetadata &metadata : table.value()) {
    const auto &tile = PerBufferTiles(func) && metadata.defined() &&
                               !metadata->tile_shape.empty()
                           ? metadata->tile_shape
                           : physical;
    if (!IsPhysicalTile(tile))
      TVM_FFI_THROW(NotImplementedError)
          << "Unsupported Tenstorrent physical tile shape";
    inferred.push_back(InferTenstorrentBufferLayout(
        metadata, storage.Coverage(metadata, tile), tile));
  }
  return WithAttr(std::move(func), kBufferMetadataTableAttr,
                  std::move(inferred));
}

} // namespace

tvm::transform::Pass InferTenstorrentTensorLayout() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return InferLayout(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.tenstorrent.InferTenstorrentTensorLayout", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.tenstorrent.transform.InferTenstorrentTensorLayout",
                        InferTenstorrentTensorLayout);
}

} // namespace tenstorrent
} // namespace tl
} // namespace tvm
