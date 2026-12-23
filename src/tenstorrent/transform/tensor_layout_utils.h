/*!
 * \file tenstorrent/transform/tensor_layout_utils.h
 * \brief Shared logical tile geometry, independent of physical allocation.
 */
#ifndef TVM_TL_TENSTORRENT_TRANSFORM_TENSOR_LAYOUT_UTILS_H_
#define TVM_TL_TENSTORRENT_TRANSFORM_TENSOR_LAYOUT_UTILS_H_

#include <string>

#include "../ir/device_ir.h"

namespace tvm {
namespace tl {
namespace tenstorrent {

/*! \brief Singleton coverage requires an existing compute-value contract.
 * Materializing such a value preserves its logical shape; padding is not made
 * available to arbitrary consumers. Boundary pages require a supported
 * transfer that can initialize inactive lanes.
 */
enum class TileCoveragePolicy { kWholeTiles, kSingletonAxes, kBoundaryPages };

/*! \brief Derive tile counts, preserving batch axes and logical validity. */
ffi::Array<PrimExpr>
InferTenstorrentTileGrid(const ffi::Array<PrimExpr> &shape,
                         const ffi::Array<PrimExpr> &tile_shape,
                         TileCoveragePolicy policy, const std::string &label);

/*! \brief Validate and complete metadata without changing Buffer identity.
 * Storage with a proven singleton-axis computation can cover a partial tile.
 * Frontend fragments select singleton coverage by kind.
 */
TTBufferMetadata InferTenstorrentBufferLayout(
    const TTBufferMetadata &metadata,
    TileCoveragePolicy storage_policy = TileCoveragePolicy::kWholeTiles,
    const ffi::Array<PrimExpr> &physical = {});

} // namespace tenstorrent
} // namespace tl
} // namespace tvm

#endif // TVM_TL_TENSTORRENT_TRANSFORM_TENSOR_LAYOUT_UTILS_H_
