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
  TileCoveragePolicy Coverage(const TTBufferMetadata &metadata) const {
    if (metadata.defined() && metadata->buffer.defined() &&
        reduced_.count(metadata->buffer) &&
        !other_uses_.count(metadata->buffer->data))
      return TileCoveragePolicy::kSingletonAxes;
    return TileCoveragePolicy::kWholeTiles;
  }

private:
  void VisitBufferUse(const Buffer &buffer) final {
    other_uses_.insert(buffer->data);
  }

  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle())
      other_uses_.insert(ffi::GetRef<Var>(op));
  }

  void VisitExpr_(const CallNode *op) final {
    // A copy of the full logical reduction result preserves its valid axes.
    if (!reduced_.empty() && op->op.same_as(Copy::Get())) {
      Copy copy = Downcast<Copy>(ParseOperator(ffi::GetRef<Call>(op)));
      if (reduced_.count(copy->src) &&
          ffi::StructuralEqual()(copy->src->shape, copy->dst->shape)) {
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
  for (const auto &metadata : table.value()) {
    if (metadata.defined() && metadata->buffer.defined() &&
        (metadata->buffer->shape.size() == 1 ||
         SingletonAxis(metadata->buffer) >= 0)) {
      storage(func->body);
      break;
    }
  }
  for (const TTBufferMetadata &metadata : table.value()) {
    const auto &tile = PerBufferTiles(func) && metadata.defined() &&
                               !metadata->tile_shape.empty()
                           ? metadata->tile_shape
                           : physical;
    if (!IsPhysicalTile(tile))
      TVM_FFI_THROW(NotImplementedError)
          << "Unsupported Tenstorrent physical tile shape";
    inferred.push_back(
        InferTenstorrentBufferLayout(metadata, storage.Coverage(metadata), tile));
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
