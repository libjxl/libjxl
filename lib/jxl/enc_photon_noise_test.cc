// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/enc_photon_noise.h"

#include <jxl/memory_manager.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include "lib/jxl/base/span.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/dec_noise.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_noise.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/noise.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

constexpr double kTolerance = 1e-6;

TEST(EncPhotonNoiseTest, ISO100) {
  EXPECT_ARRAY_NEAR(
      SimulatePhotonNoise(/*xsize=*/6000, /*ysize=*/4000, /*iso=*/100).lut,
      (NoiseParams::Lut{0.00185044, 0.00475817, 0.00445666, 0.00489137,
                        0.00566186, 0.00658993, 0.00759693, 0.00864657}),
      kTolerance);
}

TEST(EncPhotoNoiseTest, ISO800) {
  EXPECT_ARRAY_NEAR(
      SimulatePhotonNoise(/*xsize=*/6000, /*ysize=*/4000, /*iso=*/800).lut,
      (NoiseParams::Lut{0.01480355, 0.01285268, 0.01028639, 0.00923201,
                        0.00892596, 0.00907445, 0.00951939, 0.01016191}),
      kTolerance);
}

TEST(EncPhotoNoiseTest, ISO6400) {
  EXPECT_ARRAY_NEAR(
      SimulatePhotonNoise(/*xsize=*/6000, /*ysize=*/4000, /*iso=*/6400).lut,
      (NoiseParams::Lut{0.11842841, 0.03781911, 0.02844290, 0.02407629,
                        0.02149543, 0.01985800, 0.01882002, 0.01820604}),
      kTolerance);
}

TEST(EncPhotoNoiseTest, ISO6400LowRes) {
  // Lower when measured on a per-pixel basis as there are fewer of them.
  EXPECT_ARRAY_NEAR(
      SimulatePhotonNoise(/*xsize=*/4000, /*ysize=*/3000, /*iso=*/6400).lut,
      (NoiseParams::Lut{0.05921420, 0.02608126, 0.02009425, 0.01721223,
                        0.01559596, 0.01469410, 0.01426560, 0.01417822}),
      kTolerance);
}

TEST(EncNoiseTest, ExtremeAndNonFinitePixelsDoNotUB) {
  JxlMemoryManager* mm = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(Image3F opsin, Image3F::Create(mm, 16, 16));
  ZeroFillImage(&opsin);
  // Large values, NaN, and Inf previously triggered float-cast-overflow UB in
  // NoiseHistogram::Index(float).
  Span<float>(opsin.PlaneRow(0, 0), opsin.xsize())[0] = 1e12f;
  Span<float>(opsin.PlaneRow(1, 0), opsin.xsize())[0] = 1e12f;
  Span<float>(opsin.PlaneRow(0, 2), opsin.xsize())[2] =
      std::numeric_limits<float>::infinity();
  Span<float>(opsin.PlaneRow(1, 4), opsin.xsize())[4] =
      std::numeric_limits<float>::quiet_NaN();
  Span<float>(opsin.PlaneRow(0, 8), opsin.xsize())[8] = -1e12f;

  NoiseParams params;
  params.Clear();
  static_cast<void>(GetNoiseParameter(opsin, &params, 1.0f));
  for (float v : params.lut) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST(EncNoiseTest, SmallImageAndEncodeDecodeRoundtrip) {
  JxlMemoryManager* mm = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(Image3F small, Image3F::Create(mm, 4, 4));
  ZeroFillImage(&small);
  NoiseParams small_params;
  small_params.Clear();
  EXPECT_FALSE(GetNoiseParameter(small, &small_params, 1.0f));

  // Verify EncodeNoise / DecodeNoise roundtrip on finite noise parameters and
  // rejection of non-finite / out-of-range parameters.
  NoiseParams params = SimulatePhotonNoise(6000, 4000, 800);
  BitWriter writer(mm);
  ASSERT_TRUE(EncodeNoise(params, &writer, LayerType::Header, nullptr));
  ASSERT_TRUE(writer.WithMaxBits(8, LayerType::Header, nullptr, [&]() {
    writer.ZeroPadToByte();
    return true;
  }));
  BitReader reader(writer.GetSpan());
  NoiseParams decoded;
  decoded.Clear();
  ASSERT_TRUE(DecodeNoise(&reader, &decoded));
  EXPECT_TRUE(reader.JumpToByteBoundary());
  EXPECT_TRUE(reader.Close());
  for (size_t i = 0; i < NoiseParams::kNumNoisePoints; ++i) {
    EXPECT_NEAR(decoded.lut[i], params.lut[i], 1.0f / kNoisePrecision);
  }

  NoiseParams bad_params = params;
  bad_params.lut[0] = std::numeric_limits<float>::quiet_NaN();
  BitWriter bad_writer(mm);
  EXPECT_FALSE(
      EncodeNoise(bad_params, &bad_writer, LayerType::Header, nullptr));
  bad_params.lut[0] = 1e6f;
  EXPECT_FALSE(
      EncodeNoise(bad_params, &bad_writer, LayerType::Header, nullptr));
}

}  // namespace
}  // namespace jxl
