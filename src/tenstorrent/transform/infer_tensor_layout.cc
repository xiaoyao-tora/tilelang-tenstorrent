/*!
 * \file tenstorrent/transform/infer_tensor_layout.cc
 * \brief Infer the basic 32x32 tiled Tenstorrent frontend layout.
 */

#include "tensor_layout_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/transform.h>

#include <utility>

namespace tvm {
namespace tl {
namespace tenstorrent {

using namespace tirx;

namespace {

PrimFunc InferLayout(PrimFunc func) {
  auto table =
      func->GetAttr<ffi::Array<TTBufferMetadata>>(kBufferMetadataTableAttr);

  if (!table.has_value())
    TVM_FFI_THROW(ValueError)
        << "InferTenstorrentTensorLayout requires tt.buffer_metadata_table";
  ffi::Array<TTBufferMetadata> inferred;
  for (const TTBufferMetadata &metadata : table.value()) {
    inferred.push_back(InferTenstorrentBufferLayout(metadata));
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
