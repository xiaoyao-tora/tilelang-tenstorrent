/*!
 * \file tenstorrent/transform/tensor_layout_utils.cc
 * \brief Shared frontend and internal-resource tiled geometry contracts.
 */

#include "tensor_layout_utils.h"

#include "dtype_support.h"
#include "tile_shape.h"

#include <limits>
#include <utility>

#include <tvm/arith/analyzer.h>

namespace tvm {
namespace tl {
namespace tenstorrent {

using namespace tirx;

namespace {

void ThrowMalformed(const std::string &message) {
  TVM_FFI_THROW(ValueError)
      << "Malformed Tenstorrent tensor layout: " << message;
}

void ThrowUnsupported(const std::string &message) {
  TVM_FFI_THROW(NotImplementedError)
      << "Unsupported Tenstorrent tensor layout: " << message;
}

int64_t RequireStaticExtent(const PrimExpr &extent,
                            const std::string &buffer_id, size_t axis) {
  const auto *integer = extent.as<IntImmNode>();
  if (integer == nullptr) {
    ThrowUnsupported("buffer '" + buffer_id + "' shape axis " +
                     std::to_string(axis) + " is dynamic");
  }
  if (integer->value <= 0) {
    ThrowMalformed("buffer '" + buffer_id +
                   "' has a non-positive shape extent");
  }
  return integer->value;
}

} // namespace

ffi::Array<PrimExpr>
InferTenstorrentTileGrid(const ffi::Array<PrimExpr> &shape,
                         const ffi::Array<PrimExpr> &tile_shape,
                         TileCoveragePolicy policy, const std::string &label) {
  if (shape.empty())
    ThrowMalformed(label + " shape must not be empty");
  if (tile_shape.size() != 2)
    ThrowMalformed(label + " tile shape must have rank two");
  for (const PrimExpr &extent : tile_shape) {
    const auto *tile = extent.as<IntImmNode>();
    if (!tile || tile->value <= 0)
      ThrowMalformed(label + " tile extents must be positive static integers");
  }
  if (!IsPhysicalTile(tile_shape))
    ThrowUnsupported(label + " has an unsupported physical tile shape");
  ffi::Array<PrimExpr> grid;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    int64_t extent = RequireStaticExtent(shape[axis], label, axis);
    // Preserve leading batch axes. Rank-one storage uses an implicit row.
    int64_t tile = TileExtent(tile_shape, shape.size(), axis);
    bool singleton =
        policy == TileCoveragePolicy::kSingletonAxes && extent == 1;
    if (policy != TileCoveragePolicy::kBoundaryPages && !singleton &&
        extent % tile != 0)
      ThrowUnsupported(label + " shape axis " + std::to_string(axis) + " (" +
                       std::to_string(extent) +
                       ") requires a padding/mask contract");
    // Division plus remainder avoids overflowing extent + tile - 1.
    grid.push_back(
        IntImm(shape[axis].dtype(), extent / tile + (extent % tile != 0)));
  }
  return grid;
}

TTBufferMetadata InferTenstorrentBufferLayout(const TTBufferMetadata &metadata,
                                              TileCoveragePolicy storage_policy,
                                              const PhysicalShape &physical) {
  if (!metadata.defined() || !metadata->buffer.defined()) {
    ThrowMalformed("'tt.buffer_metadata_table' contains an undefined entry");
  }
  std::string buffer_id = metadata->buffer_id;
  if (metadata->source_span.defined() &&
      metadata->source_span->source_name.defined())
    buffer_id += " at " +
                 std::string(metadata->source_span->source_name->name) + ":" +
                 std::to_string(metadata->source_span->line);

  const std::string kind = metadata->kind;
  if (kind == "scalar_local") {
    return metadata;
  }
  if (kind != "tensor" && kind != "logical_dfb_candidate" &&
      kind != "compute_fragment") {
    ThrowMalformed("buffer '" + buffer_id + "' has unknown kind '" + kind +
                   "'");
  }
  // Bank distribution belongs to the Tensor ABI. A shared allocation is a
  // Core-local stream candidate, and a fragment is a compute-local value.
  // Neither is a bank-distributed Tensor, even when its tiles live in L1/DST.
  ffi::String memory_layout = metadata->memory_layout;
  ffi::String layout_origin = metadata->layout_origin;
  if (kind != "tensor" &&
      (!memory_layout.empty() || metadata->shard_spec.has_value() ||
       layout_origin != "unset")) {
    ThrowMalformed("buffer '" + buffer_id + "' of kind '" + kind +
                   "' cannot carry Tensor bank-distribution metadata");
  }
  if (metadata->shard_spec.has_value()) {
    ThrowUnsupported("sharded layout for buffer '" + buffer_id +
                     "' is not implemented in the Phase 1 basic path");
  }
  if (kind == "tensor") {
    if (memory_layout.empty()) {
      if (layout_origin != "unset")
        ThrowMalformed("Tensor '" + buffer_id +
                       "' has a layout origin without a memory layout");
      memory_layout = "interleaved";
      layout_origin = "inferred";
    } else if (memory_layout != "interleaved") {
      ThrowUnsupported("Tensor '" + buffer_id + "' memory layout '" +
                       std::string(memory_layout) +
                       "' requires a Tensor ABI and bank/shard mapping not "
                       "implemented in the basic path; only interleaved is "
                       "supported");
    }
  }
  const size_t rank = metadata->buffer->shape.size();
  if (rank == 0) {
    ThrowUnsupported("buffer '" + buffer_id +
                     "' must have at least one logical axis");
  }
  arith::Analyzer analyzer;
  const Buffer &buffer = metadata->buffer;
  if (metadata->alias_of.has_value() || !buffer->axis_separators.empty() ||
      !analyzer.CanProveEqual(buffer->elem_offset, 0)) {
    ThrowUnsupported("buffer '" + buffer_id +
                     "' uses a storage alias/view; use the same Buffer for "
                     "supported in-place updates");
  }
  if (!buffer->strides.empty()) {
    if (buffer->strides.size() != rank)
      ThrowMalformed("buffer '" + buffer_id + "' stride rank mismatch");
    int64_t stride = 1;
    for (size_t axis = rank; axis-- > 0;) {
      if (!analyzer.CanProveEqual(buffer->strides[axis],
                                  IntImm(DataType::Int(64), stride)))
        ThrowUnsupported("buffer '" + buffer_id +
                         "' requires compact row-major strides");
      int64_t extent =
          RequireStaticExtent(buffer->shape[axis], buffer_id, axis);
      if (axis != 0) {
        if (stride > std::numeric_limits<int64_t>::max() / extent)
          ThrowUnsupported("buffer '" + buffer_id +
                           "' compact stride overflows int64");
        stride *= extent;
      }
    }
  }

  if (!IsSupportedStorageDType(metadata->buffer->dtype)) {
    ThrowUnsupported(
        "buffer '" + buffer_id +
        "' has an unsupported dtype; Device Lower supports "
        "bfloat16, float32, int32, uint32, uint16 and uint8 (movement only): " +
        DTypeRejectionReason(metadata->buffer->dtype));
  }

  if (kind == "compute_fragment") {
    if (rank != 2 || metadata->dfb_block_count.has_value() ||
        metadata->tensor_backing.has_value())
      ThrowUnsupported("compute fragment requires rank-2 geometry without DFB "
                       "storage metadata");
    // Infer compute geometry only; no DFB capacity or backing is synthesized.
  }

  ffi::Array<PrimExpr> tile_shape = metadata->tile_shape;
  ffi::String tile_shape_origin = metadata->tile_shape_origin;
  if (tile_shape.empty()) {
    tile_shape =
        physical.empty() ? PhysicalShape{Integer(32), Integer(32)} : physical;
    tile_shape_origin = "inferred";
  } else if (!physical.empty() && IsPhysicalTile(tile_shape) &&
             !ffi::StructuralEqual()(tile_shape, physical)) {
    if (!IsDefaultTile(physical))
      ThrowUnsupported(
          "tt.tile_shape must match the kernel physical tile shape");
    ThrowUnsupported("buffer '" + buffer_id +
                     "' does not use the supported 32x32 tile shape");
  }
  if (IsPhysicalTile(tile_shape) && !IsDefaultTile(tile_shape) &&
      (kind == "compute_fragment" ||
       (rank != 2 &&
        !(rank == 1 && storage_policy != TileCoveragePolicy::kWholeTiles))))
    ThrowUnsupported(
        "non-32x32 physical tiles require rank-2 Tensor and shared buffers");
  TileCoveragePolicy policy = kind == "compute_fragment"
                                  ? TileCoveragePolicy::kSingletonAxes
                                  : storage_policy;
  ffi::Array<PrimExpr> tile_grid_shape =
      InferTenstorrentTileGrid(buffer->shape, tile_shape, policy, buffer_id);
  if (!metadata->tile_grid_shape.empty()) {
    if (metadata->tile_grid_shape.size() != tile_grid_shape.size())
      ThrowMalformed("buffer '" + buffer_id + "' tile-grid rank mismatch");
    for (size_t axis = 0; axis < tile_grid_shape.size(); ++axis)
      if (!analyzer.CanProveEqual(metadata->tile_grid_shape[axis],
                                  tile_grid_shape[axis]))
        ThrowMalformed("buffer '" + buffer_id +
                       "' logical shape disagrees with tile-grid metadata");
  }

  ffi::Optional<PrimExpr> block_count = metadata->dfb_block_count;
  ffi::String block_count_origin = metadata->block_count_origin;
  if (kind == "logical_dfb_candidate" && !block_count.has_value()) {
    block_count = IntImm(DataType::Int(32), 1);
    block_count_origin = "inferred";
  }

  if (block_count.has_value()) {
    if (kind != "logical_dfb_candidate")
      ThrowMalformed("buffer '" + buffer_id + "' cannot carry DFB capacity");
    const auto *count = block_count.value().as<IntImmNode>();
    if (!count)
      ThrowUnsupported("buffer '" + buffer_id + "' has dynamic DFB capacity");
    if (count->value <= 0)
      ThrowMalformed("buffer '" + buffer_id +
                     "' DFB capacity must be positive");
  }

  return TTBufferMetadata(
      metadata->buffer_id, metadata->buffer, metadata->kind,
      metadata->global_arg_index, std::move(tile_shape),
      std::move(tile_grid_shape), std::move(memory_layout),
      metadata->shard_spec, std::move(block_count), metadata->tensor_backing,
      metadata->alias_of, std::move(tile_shape_origin),
      std::move(block_count_origin), metadata->tensor_backing_origin,
      std::move(layout_origin), metadata->source_span,
      metadata->storage_format);
}

} // namespace tenstorrent
} // namespace tl
} // namespace tvm
