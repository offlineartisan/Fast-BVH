#pragma once

#include <FastBVH/Ray.h>
#include <FastBVH/Vector3.h>

#include <cstdint>
#include <limits>
#include <utility>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace FastBVH {

//! \brief Represents an axis-aligned bounding box.
//! This could also be called an AABB.
//! It's used to represent the space occupied
//! by a primitive.
//! \tparam Float The floating point type used
//! by the minimum and maximum point components.
template <typename Float>
struct BBox final {
  //! A simple type definition for a 3D vector.
  using Vec3 = Vector3<Float>;

  //! The minimum point of the bounding box.
  Vec3 min;

  //! The maximum point of the bounding box.
  Vec3 max;

  //! The difference between the max and min
  //! points of the bounding box.
  Vec3 extent;

  //! Constructs an uninitialized bounding box.
  constexpr BBox() noexcept {}

  //! Constructs a bounding box with
  //! a specified minimum and maximum.
  constexpr BBox(const Vec3& min, const Vec3& max) noexcept : min(min), max(max), extent(max - min) {}

  //! Constructs a bounding box around
  //! a single point. The volume occupied
  //! by the box after using this construction
  //! will always be zero.
  constexpr BBox(const Vec3& p) noexcept : BBox(p, p) {}

  //! Expands the volume of the bounding box to fit a new point.
  //! \param p The point to expand the volume for.
  void expandToInclude(const Vec3& p) noexcept {
    min = FastBVH::min(min, p);
    max = FastBVH::max(max, p);
    extent = max - min;
  }

  //! Expands the volume of the bounding box to fit the space of another box.
  //! \param b The box to expand the volume for.
  void expandToInclude(const BBox& b) noexcept {
    min = FastBVH::min(min, b.min);
    max = FastBVH::max(max, b.max);
    extent = max - min;
  }

  //! Gets the center of the bounding box.
  //! \return The center of the bounding box.
  Vec3 getCenter() const noexcept { return (max + min) * Float(0.5); }

  //! Checks for intersection between a ray and the box.
  //! \param ray The ray being traced.
  //! \param tnear The scale to the nearest box hit.
  //! \param tfar The scale to the farthest box hit.
  //! \return True if the ray hits the box, false otherwise.
  bool intersect(const Ray<Float>& ray, Float* tnear, Float* tfar) const noexcept;

  //! Determines the index of the dimension
  //! that has the largest space between the
  //! minimum and maximum points of the box.
  //! \return The index of the dimension that
  //! has the most amount of space between the
  //! minimum and maximum box points. A value of
  //! zero indicates the X-axis, a value of one
  //! indicates the Y-axis, and a value of two
  //! indicates the Z-axis.
  uint32_t maxDimension() const noexcept;

  //! Calculates the surface area of the box.
  //! \return The surface area of the bounding box.
  constexpr Float surfaceArea() const noexcept {
    return Float(2) * ((extent.x * extent.z) + (extent.x * extent.y) + (extent.y * extent.z));
  }
};

template <typename Float>
bool BBox<Float>::intersect(const Ray<Float>& ray, Float* tnear, Float* tfar) const noexcept {
  Float tmin = -std::numeric_limits<Float>::infinity();
  Float tmax = std::numeric_limits<Float>::infinity();

  auto update_slab = [&](Float bmin, Float bmax, Float ro, Float rd, Float inv_rd) noexcept -> bool {
    if (rd == Float(0)) {
      return (ro >= bmin) && (ro <= bmax);
    }
    const Float t0 = (bmin - ro) * inv_rd;
    const Float t1 = (bmax - ro) * inv_rd;
    const Float slab_min = (t0 < t1) ? t0 : t1;
    const Float slab_max = (t0 > t1) ? t0 : t1;
    if (slab_min > tmin) tmin = slab_min;
    if (slab_max < tmax) tmax = slab_max;
    return true;
  };

  if (!update_slab(min.x, max.x, ray.o.x, ray.d.x, ray.inv_d.x) ||
      !update_slab(min.y, max.y, ray.o.y, ray.d.y, ray.inv_d.y) ||
      !update_slab(min.z, max.z, ray.o.z, ray.d.z, ray.inv_d.z)) {
    return false;
  }

  if (tmin > tmax) {
    return false;
  }

  *tnear = tmin;
  *tfar = tmax;

  return true;
}

#if defined(__SSE__)
template <>
inline bool BBox<float>::intersect(const Ray<float>& ray, float* tnear, float* tfar) const noexcept {
  const __m128 ro = _mm_set_ps(0.0f, ray.o.z, ray.o.y, ray.o.x);
  const __m128 inv_d = _mm_set_ps(1.0f, ray.inv_d.z, ray.inv_d.y, ray.inv_d.x);
  const __m128 bmin = _mm_set_ps(0.0f, min.z, min.y, min.x);
  const __m128 bmax = _mm_set_ps(0.0f, max.z, max.y, max.x);

  const __m128 t0 = _mm_mul_ps(_mm_sub_ps(bmin, ro), inv_d);
  const __m128 t1 = _mm_mul_ps(_mm_sub_ps(bmax, ro), inv_d);

  // When an axis-aligned ray lies on a slab face, 0 * +-inf produces NaN.
  // Mask unordered lanes to [-inf, +inf] so the face-coincident slab neither
  // falsely culls the box nor leaks NaN into tnear/tfar.
  const __m128 ordered = _mm_cmpord_ps(t0, t1);
  const __m128 neg_inf = _mm_set1_ps(-std::numeric_limits<float>::infinity());
  const __m128 pos_inf = _mm_set1_ps(std::numeric_limits<float>::infinity());
  const __m128 tmin_v = _mm_or_ps(_mm_and_ps(ordered, _mm_min_ps(t0, t1)), _mm_andnot_ps(ordered, neg_inf));
  const __m128 tmax_v = _mm_or_ps(_mm_and_ps(ordered, _mm_max_ps(t0, t1)), _mm_andnot_ps(ordered, pos_inf));

  const __m128 tymin = _mm_shuffle_ps(tmin_v, tmin_v, _MM_SHUFFLE(1, 1, 1, 1));
  const __m128 tzmin = _mm_shuffle_ps(tmin_v, tmin_v, _MM_SHUFFLE(2, 2, 2, 2));
  const float tmin = _mm_cvtss_f32(_mm_max_ss(tzmin, _mm_max_ss(tymin, tmin_v)));

  const __m128 tymax = _mm_shuffle_ps(tmax_v, tmax_v, _MM_SHUFFLE(1, 1, 1, 1));
  const __m128 tzmax = _mm_shuffle_ps(tmax_v, tmax_v, _MM_SHUFFLE(2, 2, 2, 2));
  const float tmax = _mm_cvtss_f32(_mm_min_ss(tzmax, _mm_min_ss(tymax, tmax_v)));

  if (tmin > tmax) {
    return false;
  }

  *tnear = tmin;
  *tfar = tmax;

  return true;
}
#endif

template <typename Float>
uint32_t BBox<Float>::maxDimension() const noexcept {
  // Assume X axis is longest first
  uint32_t result = 0;

  if (extent[1] > extent[result]) result = 1;

  if (extent[2] > extent[result]) result = 2;

  return result;
}

}  // namespace FastBVH
