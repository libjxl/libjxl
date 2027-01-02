// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/enc_gaborish.h"

#include <jxl/types.h>

#include <array>
#include <cstddef>
#include <hwy/base.h>
#include <memory>
#include <vector>

#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/rect.h"
#include "lib/jxl/convolve.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/image_test_utils.h"
#include "lib/jxl/render_pipeline/render_pipeline_stage.h"
#include "lib/jxl/render_pipeline/stage_spot.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

// weight1,2 need not be normalized.
WeightsSymmetric3 GaborishKernel(float weight1, float weight2) {
  constexpr float weight0 = 1.0f;

  // Normalize
  const float mul = 1.0f / (weight0 + 4 * (weight1 + weight2));
  const float w0 = weight0 * mul;
  const float w1 = weight1 * mul;
  const float w2 = weight2 * mul;

  const WeightsSymmetric3 w = {{HWY_REP4(w0)}, {HWY_REP4(w1)}, {HWY_REP4(w2)}};
  return w;
}

void ConvolveGaborish(const ImageF& in, float weight1, float weight2,
                      ThreadPool* pool, ImageF* JXL_RESTRICT out) {
  ASSERT_TRUE(SameSize(in, *out));
  ASSERT_TRUE(SlowSymmetric3(in, Rect(in), GaborishKernel(weight1, weight2),
                             pool, out));
}

void TestRoundTrip(const Image3F& in, float max_l1) {
  JXL_TEST_ASSIGN_OR_DIE(
      Image3F fwd,
      Image3F::Create(jxl::test::MemoryManager(), in.xsize(), in.ysize()));
  ThreadPool* null_pool = nullptr;
  ConvolveGaborish(in.Plane(0), 0, 0, null_pool, &fwd.Plane(0));
  ConvolveGaborish(in.Plane(1), 0, 0, null_pool, &fwd.Plane(1));
  ConvolveGaborish(in.Plane(2), 0, 0, null_pool, &fwd.Plane(2));
  float w = 0.92718927264540152f;
  float weights[3] = {
      w,
      w,
      w,
  };
  ASSERT_TRUE(GaborishInverse(&fwd, Rect(fwd), weights, null_pool));
  JXL_TEST_ASSERT_OK(VerifyRelativeError(in, fwd, max_l1, 1E-4f, _));
}

TEST(GaborishTest, TestZero) {
  JXL_TEST_ASSIGN_OR_DIE(Image3F in,
                         Image3F::Create(jxl::test::MemoryManager(), 20, 20));
  ZeroFillImage(&in);
  TestRoundTrip(in, 0.0f);
}

// Disabled: large difference.
#if JXL_FALSE
TEST(GaborishTest, TestDirac) {
  JXL_TEST_ASSIGN_OR_DIE(Image3F in,
                         Image3F::Create(jxl::test::MemoryManager(), 20, 20));
  ZeroFillImage(&in);
  in.PlaneRow(1, 10)[10] = 10.0f;
  TestRoundTrip(in, 0.26f);
}
#endif

TEST(GaborishTest, TestFlat) {
  JXL_TEST_ASSIGN_OR_DIE(Image3F in,
                         Image3F::Create(jxl::test::MemoryManager(), 20, 20));
  FillImage(1.0f, &in);
  TestRoundTrip(in, 1E-5f);
}

TEST(ConvolveSlowTest, EmptyAndSinglePixelRects) {
  JxlMemoryManager* mm = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF in, ImageF::Create(mm, 4, 4));
  JXL_TEST_ASSIGN_OR_DIE(ImageF out, ImageF::Create(mm, 4, 4));
  FillImage(2.0f, &in);
  FillImage(-1.0f, &out);
  const WeightsSymmetric3 weights = GaborishKernel(0.1f, 0.05f);

  // Empty rects previously underflowed `xsize - 1` into row_out[-1].
  EXPECT_TRUE(SlowSymmetric3(in, Rect(0, 0, 0, 4), weights, nullptr, &out));
  EXPECT_TRUE(SlowSymmetric3(in, Rect(0, 0, 4, 0), weights, nullptr, &out));
  EXPECT_TRUE(SlowSymmetric3(in, Rect(0, 0, 0, 0), weights, nullptr, &out));
  EXPECT_FALSE(SlowSymmetric3(in, Rect(0, 0, 5, 4), weights, nullptr, &out));
  EXPECT_FALSE(SlowSymmetric3(in, Rect(0, 0, 4, 4), weights, nullptr, nullptr));

  // 1x1 rect must stay in bounds and preserve constant input.
  JXL_TEST_ASSIGN_OR_DIE(ImageF in1, ImageF::Create(mm, 1, 1));
  JXL_TEST_ASSIGN_OR_DIE(ImageF out1, ImageF::Create(mm, 1, 1));
  FillImage(3.5f, &in1);
  EXPECT_TRUE(SlowSymmetric3(in1, Rect(in1), weights, nullptr, &out1));
  EXPECT_NEAR(out1.Row(0)[0], 3.5f, 1e-5f);
}

TEST(SpotColorStageTest, NullColorAndRowBlending) {
  EXPECT_EQ(GetSpotColorStage(0, nullptr), nullptr);

  // SpotColorStage copies spot_color on construction so caller buffer lifetime
  // does not dangle during ProcessRow.
  std::unique_ptr<RenderPipelineStage> stage;
  {
    const std::array<float, 4> spot = {1.0f, 0.5f, 0.0f, 0.5f};
    stage = GetSpotColorStage(0, spot.data());
  }
  ASSERT_NE(stage, nullptr);

  constexpr size_t kWidth = 4;
  constexpr size_t kBufLen = kRenderPipelineXOffset + kWidth;
  std::array<std::vector<float>, 4> bufs;
  for (auto& buf : bufs) {
    buf.assign(kBufLen, 0.0f);
  }
  for (size_t x = 0; x < kWidth; ++x) {
    bufs[0][kRenderPipelineXOffset + x] = 0.2f;
    bufs[1][kRenderPipelineXOffset + x] = 0.4f;
    bufs[2][kRenderPipelineXOffset + x] = 0.8f;
    bufs[3][kRenderPipelineXOffset + x] = 1.0f;  // full spot mask
  }
  RenderPipelineStage::RowInfo rows(4);
  for (size_t c = 0; c < 4; ++c) {
    rows[c].push_back(bufs[c].data());
  }
  EXPECT_TRUE(stage->ProcessRow(rows, rows, 0, 0, kWidth, 0, 0, 0));
  for (size_t x = 0; x < kWidth; ++x) {
    // mix = scale * s[x] = 0.5
    EXPECT_NEAR(bufs[0][kRenderPipelineXOffset + x], 0.6f, 1e-5f);
    EXPECT_NEAR(bufs[1][kRenderPipelineXOffset + x], 0.45f, 1e-5f);
    EXPECT_NEAR(bufs[2][kRenderPipelineXOffset + x], 0.4f, 1e-5f);
  }
}

}  // namespace
}  // namespace jxl
