#include <FastBVH.h>
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "Primitive.h"

using namespace FastBVH;

namespace {

template <typename T>
class BBoxTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double, long double>;

template <typename Float>
struct BoxIntersector final {
  Intersection<Float, Testing::Primitive<Float>> operator()(const Testing::Primitive<Float>& p,
                                                            const Ray<Float>& ray) const noexcept {
    Intersection<Float, Testing::Primitive<Float>> isect;
    Float tnear = 0;
    Float tfar = 0;
    BBox<Float> box(p.min, p.max);
    if (box.intersect(ray, &tnear, &tfar)) {
      isect.t = tnear;
      isect.object = &p;
    }
    return isect;
  }
};

}  // namespace

TYPED_TEST_CASE(BBoxTest, FloatTypes);

TYPED_TEST(BBoxTest, axisAlignedSlabFaceIntersection) {
  using Float = TypeParam;
  const BBox<Float> box({0, 0, 0}, {1, 1, 1});
  const BBox<Float> flat_x({0, 0, 0}, {0, 1, 1});
  const Float p0 = Float(0.0);
  const Float m0 = -Float(0.0);

  struct Case {
    BBox<Float> b;
    Vector3<Float> o;
    Vector3<Float> d;
    bool expected_hit;
    Float expected_near;
    Float expected_far;
  };

  const std::vector<Case> cases = {
      {box, {0, Float(0.5), -1}, {p0, p0, 1}, true, 1, 2}, {box, {1, Float(0.5), -1}, {p0, p0, 1}, true, 1, 2},
      {box, {Float(0.5), 0, -1}, {p0, p0, 1}, true, 1, 2}, {box, {Float(0.5), 1, -1}, {p0, p0, 1}, true, 1, 2},
      {box, {-1, Float(0.5), 0}, {1, p0, p0}, true, 1, 2}, {box, {-1, Float(0.5), 1}, {1, p0, p0}, true, 1, 2},
      {box, {0, 0, -1}, {p0, p0, 1}, true, 1, 2},          {flat_x, {0, Float(0.5), -1}, {p0, p0, 1}, true, 1, 2},
      {box, {0, Float(0.5), -1}, {m0, p0, 1}, true, 1, 2}, {box, {1, Float(0.5), -1}, {m0, p0, 1}, true, 1, 2},
      {box, {-1, 0, -1}, {p0, p0, 1}, false, 0, 0},        {box, {2, 1, -1}, {p0, p0, 1}, false, 0, 0},
  };

  for (const auto& c : cases) {
    Ray<Float> ray(c.o, c.d);
    Float tnear = -999;
    Float tfar = -999;
    const bool hit = c.b.intersect(ray, &tnear, &tfar);
    EXPECT_EQ(hit, c.expected_hit);
    if (c.expected_hit) {
      EXPECT_FALSE(std::isnan(tnear));
      EXPECT_FALSE(std::isnan(tfar));
      EXPECT_FLOAT_EQ(static_cast<float>(tnear), static_cast<float>(c.expected_near));
      EXPECT_FLOAT_EQ(static_cast<float>(tfar), static_cast<float>(c.expected_far));
    }
  }
}

TYPED_TEST(BBoxTest, traverseAxisAlignedRayOnSlabFaces) {
  using Float = TypeParam;
  std::vector<Testing::Primitive<Float>> primitives;
  // Enough primitives to force multi-level BuildStrategy<Float, 1> splits (leaf_size = 4).
  for (int i = 0; i < 8; ++i) {
    const Float x0 = static_cast<Float>(i * 2);
    primitives.push_back({{x0, 0, 0}, {x0 + 1, 1, 1}});
  }

  Testing::BoxConverter<Float> converter;
  BuildStrategy<Float, 1> builder;
  auto bvh = builder(primitives, converter);

  BoxIntersector<Float> intersector;
  Traverser<Float, Testing::Primitive<Float>, BoxIntersector<Float>> traverser(bvh, intersector);

  // Rays lying directly on min.x and max.x faces of interior and leaf boxes.
  const Ray<Float> ray_min_face({0, Float(0.5), -1}, {Float(0.0), Float(0.0), 1});
  const auto hit_min = traverser.traverse(ray_min_face);
  ASSERT_TRUE(hit_min);
  EXPECT_FALSE(std::isnan(hit_min.t));
  EXPECT_FLOAT_EQ(static_cast<float>(hit_min.t), 1.0f);

  const Ray<Float> ray_max_face({1, Float(0.5), -1}, {Float(0.0), Float(0.0), 1});
  const auto hit_max = traverser.traverse(ray_max_face);
  ASSERT_TRUE(hit_max);
  EXPECT_FALSE(std::isnan(hit_max.t));
  EXPECT_FLOAT_EQ(static_cast<float>(hit_max.t), 1.0f);

  const Ray<Float> ray_edge({4, 0, -2}, {Float(0.0), Float(0.0), 1});
  const auto hit_edge = traverser.traverse(ray_edge);
  ASSERT_TRUE(hit_edge);
  EXPECT_FALSE(std::isnan(hit_edge.t));
  EXPECT_FLOAT_EQ(static_cast<float>(hit_edge.t), 2.0f);
}
