/*! \file tenstorrent/transform/tile_shape.h
 *  \brief Physical geometry shared by frontend, layout and Device checks.
 */
#ifndef TVM_TL_TENSTORRENT_TRANSFORM_TILE_SHAPE_H_
#define TVM_TL_TENSTORRENT_TRANSFORM_TILE_SHAPE_H_

#include <tvm/tirx/function.h>
#include <tvm/tirx/op.h>

namespace tvm::tl::tenstorrent {
using PhysicalShape = ffi::Array<PrimExpr>;

inline bool IsPhysicalTile(const PhysicalShape &tile) {
  if (tile.size() != 2 || tile[0].dtype().is_bool() ||
      tile[1].dtype().is_bool())
    return false;
  const int64_t *h = tirx::as_const_int(tile[0]);
  const int64_t *w = tirx::as_const_int(tile[1]);
  return h && w && (*w == 16 || *w == 32) &&
         (*h == 1 || *h == 2 || *h == 4 || *h == 8 || *h == 16 || *h == 32);
}

inline bool IsDefaultTile(const PhysicalShape &tile) {
  return IsPhysicalTile(tile) && *tirx::as_const_int(tile[0]) == 32 &&
         *tirx::as_const_int(tile[1]) == 32;
}

// A TTNN tiled Tensor owns the complete boundary page. Native floating
// tiles can have their inactive lanes initialized on the data movement core.
inline bool SupportsTileTail(const PhysicalShape &tile, DataType dtype,
                             size_t rank) {
  return IsDefaultTile(tile) && (rank == 1 || rank == 2) &&
         (dtype == DataType::BFloat(16) || dtype == DataType::Float(32));
}

inline bool SupportsElementwiseTile(const PhysicalShape &tile) {
  return IsPhysicalTile(tile) && (*tirx::as_const_int(tile[0]) >= 16 ||
                                  *tirx::as_const_int(tile[1]) == 32);
}

// Match the operand layouts implemented by TT-Lang's subtile matmul.
// K is the physical inner dimension, including for transposed storage.
inline bool SupportsMatmulTiles(const PhysicalShape &a, const PhysicalShape &b,
                                const PhysicalShape &c, bool ta, bool tb) {
  if (IsDefaultTile(a) && IsDefaultTile(b) && IsDefaultTile(c))
    return true;
  if (ta || !SupportsElementwiseTile(a) || !SupportsElementwiseTile(b) ||
      !SupportsElementwiseTile(c))
    return false;
  int64_t m = *tirx::as_const_int(a[0]), k = *tirx::as_const_int(a[1]);
  int64_t n = *tirx::as_const_int(b[tb ? 0 : 1]);
  if (*tirx::as_const_int(b[tb ? 1 : 0]) != k ||
      *tirx::as_const_int(c[0]) != m || *tirx::as_const_int(c[1]) != n)
    return false;
  if (k == 32)
    return n == 32 || m == 16 || (!tb && m == 32);
  return !tb && m == 32 && n == 32;
}

inline bool SupportsReductionTile(const PhysicalShape &tile, int axis,
                                  bool keepdims) {
  // A squeezed row reduction transposes the first column into a vector.
  // With rectangular tiles this would require a different physical layout.
  if (!SupportsElementwiseTile(tile) || (axis != 0 && axis != 1))
    return false;
  return (keepdims || axis == 0 ||
          *tirx::as_const_int(tile[0]) == *tirx::as_const_int(tile[1])) &&
         (*tirx::as_const_int(tile[0]) >= 16 ||
          (*tirx::as_const_int(tile[0]) == 8 && axis == 1));
}

// Transpose currently preserves the physical tile shape.
inline bool SupportsTileCompute(const PhysicalShape &tile,
                                const ffi::String &kind, DataType dtype) {
  if (IsDefaultTile(tile))
    return true;
  if (!SupportsElementwiseTile(tile))
    return false;
  if (kind == "transpose")
    return (dtype == DataType::BFloat(16) || dtype == DataType::Float(32)) &&
           *tirx::as_const_int(tile[0]) == *tirx::as_const_int(tile[1]);
  return kind == "gemm" || kind == "reduce" || kind == "copy" ||
         kind == "elementwise" || kind == "fill" || kind == "typecast";
}

constexpr const char *kTensorTileShapes = "tt.tensor_tile_shapes";

inline bool PerBufferTiles(const tirx::PrimFunc &func) {
  return func->GetAttr<ffi::Map<tirx::Var, ffi::Any>>(kTensorTileShapes)
      .has_value();
}

inline PhysicalShape PhysicalTile(const tirx::PrimFunc &func) {
  if (PerBufferTiles(func) &&
      func->GetAttr<PhysicalShape>("tt.physical_tile_shape").has_value())
    TVM_FFI_THROW(ValueError)
        << "Cannot combine uniform and per-buffer tile shapes";
  auto shape = func->GetAttr<PhysicalShape>("tt.physical_tile_shape")
                   .value_or(PhysicalShape{Integer(32), Integer(32)});
  if (!IsPhysicalTile(shape))
    TVM_FFI_THROW(NotImplementedError)
        << "Unsupported Tenstorrent physical tile shape " << shape;
  return shape;
}

inline int64_t TileExtent(const PhysicalShape &tile, size_t rank, size_t axis) {
  return axis + 2 < rank ? 1 : *tirx::as_const_int(tile[axis + 2 - rank]);
}
} // namespace tvm::tl::tenstorrent
#endif // TVM_TL_TENSTORRENT_TRANSFORM_TILE_SHAPE_H_
