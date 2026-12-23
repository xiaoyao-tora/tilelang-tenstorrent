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

inline bool SupportsElementwiseTile(const PhysicalShape &tile) {
  return IsPhysicalTile(tile) && (*tirx::as_const_int(tile[0]) >= 16 ||
                                  *tirx::as_const_int(tile[1]) == 32);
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
  return kind == "copy" || kind == "elementwise" || kind == "fill" ||
         kind == "typecast";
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
