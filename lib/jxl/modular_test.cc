// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>
#include <jxl/encode.h>
#include <jxl/memory_manager.h>
#include <jxl/types.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "lib/extras/codec.h"
#include "lib/extras/codec_in_out.h"
#include "lib/extras/dec/color_hints.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/dec/jxl.h"
#include "lib/extras/enc/jxl.h"
#include "lib/extras/metrics.h"
#include "lib/extras/packed_image.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/butteraugli/butteraugli.h"
#include "lib/jxl/cms/color_encoding_cms.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/common.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_fields.h"
#include "lib/jxl/enc_params.h"
#include "lib/jxl/enc_toc.h"
#include "lib/jxl/fields.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/headers.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/image_test_utils.h"
#include "lib/jxl/modular/encoding/enc_encoding.h"
#include "lib/jxl/modular/encoding/encoding.h"
#include "lib/jxl/modular/modular_image.h"
#include "lib/jxl/modular/options.h"
#include "lib/jxl/modular/transform/enc_palette.h"
#include "lib/jxl/modular/transform/squeeze_params.h"
#include "lib/jxl/modular/transform/transform.h"
#include "lib/jxl/padded_bytes.h"
#include "lib/jxl/test_image.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

using ::jxl::test::ButteraugliDistance;
using ::jxl::test::ReadTestData;
using ::jxl::test::Roundtrip;
using ::jxl::test::TestImage;

void TestLosslessGroups(size_t group_size_shift) {
  const std::vector<uint8_t> orig = ReadTestData("jxl/flower/flower.png");
  TestImage t;
  ASSERT_TRUE(t.DecodeFromBytes(orig));
  t.ClearMetadata();
  ASSERT_TRUE(t.SetDimensions(t.ppf().xsize() / 4, t.ppf().ysize() / 4));

  extras::JXLCompressParams cparams;
  cparams.distance = 0.0f;
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, group_size_shift);
  extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {{3, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0}};

  extras::PackedPixelFile ppf_out;
  size_t compressed_size =
      Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
  EXPECT_LE(compressed_size, 280000u);
  float disntance2 = test::ComputeDistance2(t.ppf(), ppf_out);
  EXPECT_EQ(0.0f, disntance2);
}

TEST(ModularTest, RoundtripLosslessGroups128) { TestLosslessGroups(0); }

JXL_TSAN_SLOW_TEST(ModularTest, RoundtripLosslessGroups512) {
  TestLosslessGroups(2);
}

JXL_TSAN_SLOW_TEST(ModularTest, RoundtripLosslessGroups1024) {
  TestLosslessGroups(3);
}

void TestLarge(size_t dim, size_t co_dim, size_t group_size_shift) {
  for (bool wide : {true, false}) {
    size_t w = dim;
    size_t h = co_dim;
    if (!wide) std::swap(w, h);
    TestImage t;
    ASSERT_TRUE(t.SetDimensions(w, h));
    JXL_TEST_ASSIGN_OR_DIE(auto frame, t.AddFrame());
    frame.ZeroFill();
    extras::JXLCompressParams cparams;
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, group_size_shift);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, 1);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR, 1);
    extras::JXLDecompressParams dparams;
    extras::PackedPixelFile ppf_out;
    size_t compressed_size =
        Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
    EXPECT_LE(compressed_size, 16384u);
  }
}

TEST(ModularTest, LargeGss0) {
  TestLarge(514 * 1024, 1, 0);
}

TEST(ModularTest, LargeGss1) {
  TestLarge(514 * 1024, 1, 1);
}

TEST(ModularTest, LargeGss2) {
  TestLarge(514 * 1024, 1, 2);
}

TEST(ModularTest, LargeGss3) {
  TestLarge(514 * 1024, 1, 3);
}

TEST(ModularTest, LargeMixedGss0) {
  TestLarge(65 * 1024, 17, 0);
}

TEST(ModularTest, LargeDcGss0) {
  TestLarge(129 * 1024, 64, 0);
}

/* DISABLED: uses 10+GiB memory */
/*
TEST(ModularTest, LargeDcGss1) {
  TestLarge(514 * 1024, 64, 1);
}

TEST(ModularTest, LargeDcGss2) {
  TestLarge(2051 * 1024, 64, 2);
}
*/

TEST(ModularTest, RoundtripLosslessCustomWpPermuteRCT) {
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  TestImage t;
  ASSERT_TRUE(t.DecodeFromBytes(orig));
  t.ClearMetadata();
  ASSERT_TRUE(t.SetDimensions(100, 100));

  extras::JXLCompressParams cparams;
  cparams.distance = 0.0f;
  // 9 = permute to GBR, to test the special case of permutation-only
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_COLOR_SPACE, 9);
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_PREDICTOR,
                    static_cast<int64_t>(Predictor::Weighted));
  // slowest speed so different WP modes are tried
  cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, 9);
  extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {{3, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0}};

  extras::PackedPixelFile ppf_out;
  size_t compressed_size =
      Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
  EXPECT_LE(compressed_size, 10169u);
  EXPECT_EQ(0.0f, test::ComputeDistance2(t.ppf(), ppf_out));
}

// Regression test for #3511: 32-bit (float) input used to skip the palette
// transform entirely, which made lossless HDR/float images much larger.
//
// The underlying problem was not the bit depth as such, but that
// FwdPaletteIteration() built its implicit palette with input.bitdepth while
// the decoder builds it with std::min(input.bitdepth, 24) (see palette.cc).
// At 32 bits the encoder-side computation overflows pixel_type inside
// GetPaletteValue(); commit 27afa5e4 worked around that by refusing to
// palettize such images at all.
TEST(ModularTest, Float32MultiChannelPaletteRegression) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(Image image,
                         Image::Create(memory_manager, 256, 256,
                                       /*bitdepth=*/32, /*nb_chans=*/3));

  auto float_bits = [](float value) -> pixel_type {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<pixel_type>(bits);
  };

  // A handful of distinct HDR colours, stored as the raw IEEE-754 bit patterns
  // that modular carries for float samples.
  constexpr size_t kNumColors = 8;
  const float kColors[kNumColors][3] = {
      {1.0f, 0.5f, 0.25f},     {123.5f, 0.001f, 64.0f}, {-2.5f, 3.5f, 1e-6f},
      {0.0f, 0.0f, 0.0f},      {480.0f, 12.0f, 0.75f},  {1e-8f, 1e8f, 1.0f},
      {-0.125f, -64.0f, 7.0f}, {33.0f, 33.0f, 33.0f}};

  uint32_t state = 0x9e3779b9u;
  for (size_t y = 0; y < image.h; ++y) {
    pixel_type* rows[3] = {image.channel[0].Row(y), image.channel[1].Row(y),
                           image.channel[2].Row(y)};
    for (size_t x = 0; x < image.w; ++x) {
      state = state * 1664525u + 1013904223u;
      const size_t idx = (state >> 28) % kNumColors;
      for (size_t c = 0; c < 3; ++c) {
        rows[c][x] = float_bits(kColors[idx][c]);
      }
    }
  }

  uint32_t nb_colors = 1024;
  uint32_t nb_deltas = 0;
  Predictor predictor = Predictor::Variable;
  weighted::Header wp_header;
  // Before the fix this returned without transforming anything.
  JXL_EXPECT_OK(FwdPalette(image, /*begin_c=*/0, /*end_c=*/2, nb_colors,
                           nb_deltas, /*ordered=*/true, /*lossy=*/false,
                           predictor, wp_header));

  // The palette is prepended as a meta channel and the three colour channels
  // collapse into a single index channel.
  EXPECT_EQ(1u, image.nb_meta_channels);
  EXPECT_EQ(2u, image.channel.size());
  EXPECT_EQ(kNumColors, nb_colors);

  // Every index must address a real palette entry.
  for (size_t y = 0; y < image.h; ++y) {
    const pixel_type* row = image.channel[1].Row(y);
    for (size_t x = 0; x < image.w; ++x) {
      ASSERT_GE(row[x], 0);
      ASSERT_LT(static_cast<uint32_t>(row[x]), nb_colors);
    }
  }
}

TEST(ModularTest, RoundtripLossyDeltaPalette) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.lossy_palette = true;
  cparams.palette_colors = 0;
  extras::JXLDecompressParams dparams;

  auto io = jxl::make_unique<CodecInOut>(memory_manager);

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(io->ShrinkTo(300, 100));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 6800u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.5);
}
TEST(ModularTest, RoundtripLossyDeltaPaletteWP) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.SetLossless();
  cparams.lossy_palette = true;
  cparams.palette_colors = 0;
  // TODO(jon): this is currently ignored, and Avg4 is always used instead
  cparams.options.predictor = jxl::Predictor::Weighted;
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(io->ShrinkTo(300, 100));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 6500u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.5);
}

TEST(ModularTest, RoundtripLossy) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.butteraugli_distance = 2.f;
  cparams.SetCms(*JxlGetDefaultCms());
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 23000u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      3.0);
}

TEST(ModularTest, RoundtripLossy16) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/raw.pixls/DJI-FC6310-16bit_709_v4_krita.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.butteraugli_distance = 2.f;
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(!io->metadata.m.have_preview);
  ASSERT_TRUE(io->frames.size() == 1);
  ASSERT_TRUE(
      io->frames[0].TransformTo(ColorEncoding::SRGB(), *JxlGetDefaultCms()));
  io->metadata.m.color_encoding = ColorEncoding::SRGB();

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 230u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.8);
}

TEST(ModularTest, RoundtripExtraProperties) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kSize = 250;
  JXL_TEST_ASSIGN_OR_DIE(Image image,
                         Image::Create(memory_manager, kSize, kSize,
                                       /*bitdepth=*/8, 3));
  ModularOptions options;
  options.max_properties = 4;
  options.predictor = Predictor::Zero;
  Rng rng(0);
  for (size_t y = 0; y < kSize; y++) {
    for (size_t x = 0; x < kSize; x++) {
      image.channel[0].plane.Row(y)[x] = image.channel[2].plane.Row(y)[x] =
          rng.UniformU(0, 9);
    }
  }
  ZeroFillImage(&image.channel[1].plane);
  BitWriter writer{memory_manager};
  ASSERT_TRUE(ModularGenericCompress(image, options, writer));
  writer.ZeroPadToByte();
  JXL_TEST_ASSIGN_OR_DIE(Image decoded,
                         Image::Create(memory_manager, kSize, kSize,
                                       /*bitdepth=*/8, image.channel.size()));
  for (size_t i = 0; i < image.channel.size(); i++) {
    const Channel& ch = image.channel[i];
    JXL_TEST_ASSIGN_OR_DIE(
        decoded.channel[i],
        Channel::Create(memory_manager, ch.w, ch.h, ch.hshift, ch.vshift));
  }
  Status status = true;
  {
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    ASSERT_TRUE(ModularGenericDecompress(&reader, decoded, /*header=*/nullptr,
                                         /*group_id=*/0, &options));
  }
  ASSERT_TRUE(status);
  ASSERT_EQ(image.channel.size(), decoded.channel.size());
  for (size_t c = 0; c < image.channel.size(); c++) {
    for (size_t y = 0; y < image.channel[c].plane.ysize(); y++) {
      for (size_t x = 0; x < image.channel[c].plane.xsize(); x++) {
        EXPECT_EQ(image.channel[c].plane.Row(y)[x],
                  decoded.channel[c].plane.Row(y)[x])
            << "c = " << c << ", x = " << x << ",  y = " << y;
      }
    }
  }
}

struct RoundtripLosslessConfig {
  int bitdepth;
  int responsive;
};
class ModularTestParam
    : public ::testing::TestWithParam<RoundtripLosslessConfig> {};

std::vector<RoundtripLosslessConfig> GenerateLosslessTests() {
  std::vector<RoundtripLosslessConfig> all;
  for (int responsive = 0; responsive <= 1; responsive++) {
    for (int bitdepth = 1; bitdepth < 32; bitdepth++) {
      if (responsive && bitdepth > 30) continue;
      all.push_back({bitdepth, responsive});
    }
  }
  return all;
}
std::string LosslessTestDescription(
    const testing::TestParamInfo<ModularTestParam::ParamType>& info) {
  std::stringstream name;
  name << info.param.bitdepth << "bit";
  if (info.param.responsive) name << "Squeeze";
  return name.str();
}

JXL_GTEST_INSTANTIATE_TEST_SUITE_P(RoundtripLossless, ModularTestParam,
                                   testing::ValuesIn(GenerateLosslessTests()),
                                   LosslessTestDescription);

TEST_P(ModularTestParam, RoundtripLossless) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  RoundtripLosslessConfig config = GetParam();
  int bitdepth = config.bitdepth;
  int responsive = config.responsive;

  Rng generator(123);
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  extras::PackedPixelFile ppf1;
  ASSERT_TRUE(DecodeBytes(Bytes(orig), extras::ColorHints(), &ppf1));

  // vary the dimensions a bit, in case of bugs related to
  // even vs odd width or height.
  size_t xsize = 423 + bitdepth;
  size_t ysize = 467 + bitdepth;

  auto io = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  ASSERT_TRUE(io->SetSize(xsize, ysize));
  io->metadata.m.color_encoding = jxl::ColorEncoding::SRGB(false);
  io->metadata.m.SetUintSamples(bitdepth);

  double factor = ((1lu << bitdepth) - 1lu);
  double ifactor = 1.0 / factor;
  JXL_TEST_ASSIGN_OR_DIE(Image3F noise_added,
                         Image3F::Create(memory_manager, xsize, ysize));

  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      float* out = noise_added.PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        // make the least significant bits random
        float f = *ppf1.frames[0].color.const_pixels(y, x, c) +
                  generator.UniformF(0.0f, 1.f / 255.f);
        if (f > 1.f) f = 1.f;
        // quantize to the bitdepth we're testing
        unsigned int u = static_cast<unsigned int>(std::lround(f * factor));
        out[x] = u * ifactor;
      }
    }
  }
  ASSERT_TRUE(io->SetFromImage(std::move(noise_added),
                               jxl::ColorEncoding::SRGB(false)));

  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.butteraugli_distance = 0.f;
  cparams.options.predictor = {Predictor::Zero};
  cparams.speed_tier = SpeedTier::kThunder;
  cparams.responsive = responsive;
  extras::JXLDecompressParams dparams;
  auto io2 = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io2.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, bitdepth * xsize * ysize / 3.0 * 1.1);
  EXPECT_LE(0, ComputeDistance2(io->Main(), io2->Main(), *JxlGetDefaultCms()));
  size_t different = 0;
  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      const float* in = io->Main().color()->PlaneRow(c, y);
      const float* out = io2->Main().color()->PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        uint32_t uin = std::lround(in[x] * factor);
        uint32_t uout = std::lround(out[x] * factor);
        // check that the integer values are identical
        if (uin != uout) different++;
      }
    }
  }
  EXPECT_EQ(different, 0u);
}

TEST(ModularTest, RoundtripLosslessCustomFloat) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto io = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t xsize = 100;
  size_t ysize = 300;
  ASSERT_TRUE(io->SetSize(xsize, ysize));
  io->metadata.m.bit_depth.bits_per_sample = 18;
  io->metadata.m.bit_depth.exponent_bits_per_sample = 6;
  io->metadata.m.bit_depth.floating_point_sample = true;
  io->metadata.m.modular_16_bit_buffer_sufficient = false;
  ColorEncoding color_encoding;
  color_encoding.Tf().SetTransferFunction(TransferFunction::kLinear);
  color_encoding.SetColorSpace(ColorSpace::kRGB);
  JXL_TEST_ASSIGN_OR_DIE(Image3F testimage,
                         Image3F::Create(memory_manager, xsize, ysize));
  float factor = 1.f / (1 << 14);
  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      float* const JXL_RESTRICT row = testimage.PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        row[x] = factor * (x ^ y);
      }
    }
  }
  ASSERT_TRUE(io->SetFromImage(std::move(testimage), color_encoding));
  io->metadata.m.color_encoding = color_encoding;
  io->metadata.m.SetIntensityTarget(255);

  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.butteraugli_distance = 0.f;
  cparams.options.predictor = {Predictor::Zero};
  cparams.speed_tier = SpeedTier::kThunder;
  cparams.decoding_speed_tier = 2;
  extras::JXLDecompressParams dparams;

  auto io2 = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io2.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 23000u);
  JXL_EXPECT_OK(SamePixels(*io->Main().color(), *io2->Main().color(), _));
}

void WriteHeaders(BitWriter* writer, size_t xsize, size_t ysize) {
  ASSERT_TRUE(writer->WithMaxBits(16, LayerType::Header, nullptr, [&] {
    writer->Write(8, 0xFF);
    writer->Write(8, kCodestreamMarker);
    return true;
  }));
  auto metadata = jxl::make_unique<CodecMetadata>();
  EXPECT_TRUE(metadata->size.Set(xsize, ysize));
  EXPECT_TRUE(
      WriteSizeHeader(metadata->size, writer, LayerType::Header, nullptr));
  metadata->m.color_encoding = ColorEncoding::LinearSRGB(/*is_gray=*/true);
  metadata->m.xyb_encoded = false;
  metadata->m.SetUintSamples(31);
  EXPECT_TRUE(
      WriteImageMetadata(metadata->m, writer, LayerType::Header, nullptr));
  metadata->transform_data.nonserialized_xyb_encoded = metadata->m.xyb_encoded;
  EXPECT_TRUE(Bundle::Write(metadata->transform_data, writer, LayerType::Header,
                            nullptr));
  writer->ZeroPadToByte();
  FrameHeader frame_header(metadata.get());
  frame_header.encoding = FrameEncoding::kModular;
  frame_header.loop_filter.gab = false;
  frame_header.loop_filter.epf_iters = 0;
  EXPECT_TRUE(WriteFrameHeader(frame_header, writer, nullptr));
}

// Tree with single node, zero predictor, offset is 1 and multiplier is 1,
// entropy code is prefix tree with alphabet size 256 and all bits lengths 8.
void WriteHistograms(BitWriter* writer) {
  writer->Write(1, 1);  // default DC quant
  writer->Write(1, 1);  // has_tree
  // tree histograms
  writer->Write(1, 0);         // LZ77 disabled
  writer->Write(3, 1);         // simple context map
  writer->Write(1, 1);         // prefix code
  writer->Write(7, 0x63);      // UnintConfig(3, 2, 1)
  writer->Write(12, 0xfef);    // alphabet_size = 256
  writer->Write(32, 0x10003);  // all bit lengths 8
  // tree tokens
  writer->Write(8, 0);   // tree leaf
  writer->Write(8, 0);   // zero predictor
  writer->Write(8, 64);  // offset = UnpackSigned(ReverseBits(64)) = 1
  writer->Write(16, 0);  // multiplier = 1
  // histograms
  writer->Write(1, 0);         // LZ77 disabled
  writer->Write(1, 1);         // prefix code
  writer->Write(7, 0x63);      // UnintConfig(3, 2, 1)
  writer->Write(12, 0xfef);    // alphabet_size = 256
  writer->Write(32, 0x10003);  // all bit lengths 8
}

TEST(ModularTest, PredictorIntegerOverflow) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const size_t xsize = 1;
  const size_t ysize = 1;
  BitWriter writer{memory_manager};
  WriteHeaders(&writer, xsize, ysize);
  std::vector<std::unique_ptr<BitWriter>> group_codes;
  group_codes.emplace_back(jxl::make_unique<BitWriter>(memory_manager));
  {
    std::unique_ptr<BitWriter>& bw = group_codes[0];
    ASSERT_TRUE(bw->WithMaxBits(1 << 20, LayerType::Header, nullptr, [&] {
      WriteHistograms(bw.get());
      GroupHeader header;
      header.use_global_tree = true;
      EXPECT_TRUE(Bundle::Write(header, bw.get(), LayerType::Header, nullptr));
      // After UnpackSigned this becomes (1 << 31) - 1, the largest pixel_type,
      // and after adding the offset we get -(1 << 31).
      bw->Write(8, 119);
      bw->Write(28, 0xfffffff);
      bw->ZeroPadToByte();
      return true;
    }));
  }
  std::vector<size_t> sizes_0;
  for (const auto& bw : group_codes) {
    sizes_0.push_back(bw->BitsWritten() / kBitsPerByte);
  }
  EXPECT_TRUE(WriteTocPermutation({}, &writer, nullptr));
  EXPECT_TRUE(WriteTocSizes(sizes_0, &writer, nullptr));
  ASSERT_TRUE(writer.AppendByteAligned(group_codes));

  PaddedBytes compressed = std::move(writer).TakeBytes();
  extras::PackedPixelFile ppf;
  extras::JXLDecompressParams params;
  params.accepted_formats.push_back({1, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0});
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), params,
                             nullptr, &ppf));
  ASSERT_EQ(1u, ppf.frames.size());
  const auto& img = ppf.frames[0].color;
  const auto* pixels = reinterpret_cast<const float*>(img.pixels());
  EXPECT_EQ(-1.0f, pixels[0]);
}

TEST(ModularTest, UnsqueezeIntegerOverflow) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  // Image width is 9 so we can test both the SIMD and non-vector code paths.
  const size_t xsize = 9;
  const size_t ysize = 2;
  BitWriter writer{memory_manager};
  WriteHeaders(&writer, xsize, ysize);
  std::vector<std::unique_ptr<BitWriter>> group_codes;
  group_codes.emplace_back(jxl::make_unique<BitWriter>(memory_manager));
  {
    std::unique_ptr<BitWriter>& bw = group_codes[0];
    ASSERT_TRUE(bw->WithMaxBits(1 << 20, LayerType::Header, nullptr, [&] {
      WriteHistograms(bw.get());
      GroupHeader header;
      header.use_global_tree = true;
      header.transforms.emplace_back();
      header.transforms[0].id = TransformId::kSqueeze;
      SqueezeParams params;
      params.horizontal = false;
      params.in_place = true;
      params.begin_c = 0;
      params.num_c = 1;
      header.transforms[0].squeezes.emplace_back(params);
      EXPECT_TRUE(Bundle::Write(header, bw.get(), LayerType::Header, nullptr));
      for (size_t i = 0; i < xsize * ysize; ++i) {
        // After UnpackSigned and adding offset, this becomes (1 << 31) - 1,
        // both in the image and in the residual channels, and unsqueeze makes
        // them ~(3 << 30) and (1 << 30) (in pixel_type_w) and the first wraps
        // around to about -(1 << 30).
        bw->Write(8, 119);
        bw->Write(28, 0xffffffe);
      }
      bw->ZeroPadToByte();
      return true;
    }));
  }
  std::vector<size_t> sizes_1;
  for (const auto& bw : group_codes) {
    sizes_1.push_back(bw->BitsWritten() / kBitsPerByte);
  }
  EXPECT_TRUE(WriteTocPermutation({}, &writer, nullptr));
  EXPECT_TRUE(WriteTocSizes(sizes_1, &writer, nullptr));
  ASSERT_TRUE(writer.AppendByteAligned(group_codes));

  PaddedBytes compressed = std::move(writer).TakeBytes();
  extras::PackedPixelFile ppf;
  extras::JXLDecompressParams params;
  params.accepted_formats.push_back({1, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0});
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), params,
                             nullptr, &ppf));
  ASSERT_EQ(1u, ppf.frames.size());
  const auto& img = ppf.frames[0].color;
  const float* pixels = reinterpret_cast<const float*>(img.pixels());
  for (size_t x = 0; x < xsize; ++x) {
    EXPECT_NEAR(-0.5f, pixels[x], 1e-10);
    EXPECT_NEAR(0.5f, pixels[xsize + x], 1e-10);
  }
}

TEST(ModularTest, RoundtripLosslessFloat32MixedSign) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto from_bits = [](uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
  };
  auto to_bits = [](float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
  };

  auto check_roundtrip = [&](size_t xsize, size_t ysize, bool is_gray,
                             const std::vector<float>& samples,
                             SpeedTier speed_tier,
                             int decoding_speed_tier = 0) {
    auto io = jxl::make_unique<CodecInOut>(memory_manager);
    ASSERT_TRUE(io->SetSize(xsize, ysize));
    ColorEncoding color_encoding = ColorEncoding::LinearSRGB(is_gray);
    io->metadata.m.bit_depth.bits_per_sample = 32;
    io->metadata.m.bit_depth.exponent_bits_per_sample = 8;
    io->metadata.m.bit_depth.floating_point_sample = true;
    io->metadata.m.color_encoding = color_encoding;
    io->metadata.m.xyb_encoded = false;
    io->metadata.m.SetIntensityTarget(255);

    const size_t num_channels = is_gray ? 1 : 3;
    JXL_TEST_ASSIGN_OR_DIE(Image3F img,
                           Image3F::Create(memory_manager, xsize, ysize));
    for (size_t y = 0; y < ysize; ++y) {
      for (size_t x = 0; x < xsize; ++x) {
        for (size_t c = 0; c < 3; ++c) {
          const size_t src_c = is_gray ? 0 : c;
          img.PlaneRow(c, y)[x] =
              samples[(y * xsize + x) * num_channels + src_c];
        }
      }
    }
    ASSERT_TRUE(io->SetFromImage(std::move(img), color_encoding));

    CompressParams cparams;
    cparams.SetLossless();
    cparams.speed_tier = speed_tier;
    cparams.decoding_speed_tier = decoding_speed_tier;
    extras::JXLDecompressParams dparams;
    auto io2 = jxl::make_unique<CodecInOut>(memory_manager);
    std::stringstream failures;
    ASSERT_TRUE(Roundtrip(io.get(), cparams, dparams, io2.get(), failures))
        << failures.str() << "xsize=" << xsize << " ysize=" << ysize
        << " gray=" << is_gray << " speed_tier=" << static_cast<int>(speed_tier)
        << " decoding_speed_tier=" << decoding_speed_tier;

    const Image3F* orig = io->Main().color();
    const Image3F* decoded = io2->Main().color();
    for (size_t c = 0; c < num_channels; ++c) {
      for (size_t y = 0; y < ysize; ++y) {
        const float* in_row = orig->PlaneRow(c, y);
        const float* out_row = decoded->PlaneRow(c, y);
        for (size_t x = 0; x < xsize; ++x) {
          ASSERT_EQ(to_bits(in_row[x]), to_bits(out_row[x]))
              << "c=" << c << " x=" << x << " y=" << y << " xsize=" << xsize
              << " ysize=" << ysize
              << " speed_tier=" << static_cast<int>(speed_tier)
              << " decoding_speed_tier=" << decoding_speed_tier;
        }
      }
    }
  };

  // Neighboring opposite-sign float32 values whose raw int32 bit patterns
  // differ by more than INT32_MAX (e.g. +1.0f - (-0.5f) = 2155872256).
  const std::vector<SpeedTier> tiers = {
      SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
      SpeedTier::kCheetah,   SpeedTier::kHare,    SpeedTier::kWombat,
      SpeedTier::kSquirrel,  SpeedTier::kKitten,  SpeedTier::kTortoise,
      SpeedTier::kGlacier,
  };
  for (SpeedTier tier : tiers) {
    check_roundtrip(2, 1, /*is_gray=*/true, {-0.5f, 1.0f}, tier);
    check_roundtrip(2, 2, /*is_gray=*/true, {-0.5f, 1.0f, -0.5f, 1.0f}, tier);
    check_roundtrip(2, 1, /*is_gray=*/true, {-0.0f, 0.0f}, tier);
  }

  // 32x32 image (> 512 pixels) ensures fixed gradient/WP trees have multiple
  // leaves and exercise the LUT-based `is_gradient_only` and `is_wp_only`
  // fast paths as well as extreme float32 bit patterns (including signed zero,
  // subnormals, and +/-FLT_MAX).
  const float pattern[] = {
      -0.5f,
      1.0f,
      -0.0f,
      0.0f,
      from_bits(0xc42020ffu),  // -640.51556f (-1004527361)
      from_bits(0x65202020u),  // huge positive (1696604192)
      from_bits(0x80000000u),  // -0.0f (INT32_MIN)
      from_bits(0x37800000u),  // ~1.5e-5f (931135488)
      -std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max(),
      -std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::denorm_min(),
  };
  constexpr size_t kPatternLen = sizeof(pattern) / sizeof(pattern[0]);
  std::vector<float> gray_32x32(32 * 32);
  for (size_t i = 0; i < gray_32x32.size(); ++i) {
    gray_32x32[i] = pattern[i % kPatternLen];
  }
  for (SpeedTier tier :
       {SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
        SpeedTier::kHare, SpeedTier::kSquirrel, SpeedTier::kTortoise}) {
    check_roundtrip(32, 32, /*is_gray=*/true, gray_32x32, tier);
  }
  // Exercise decoding_speed_tier paths (gradient-only fixed/no-MA tree).
  for (int dst : {1, 2, 3, 4}) {
    check_roundtrip(32, 32, /*is_gray=*/true, gray_32x32, SpeedTier::kSquirrel,
                    dst);
  }

  // RGB mixed-sign float32 (also exercises EstimateCost/EstimateWPCost).
  std::vector<float> rgb_8x8(8 * 8 * 3);
  for (size_t i = 0; i < rgb_8x8.size(); ++i) {
    rgb_8x8[i] = pattern[(i * 5 + 1) % kPatternLen];
  }
  for (SpeedTier tier :
       {SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
        SpeedTier::kSquirrel, SpeedTier::kKitten, SpeedTier::kTortoise}) {
    check_roundtrip(8, 8, /*is_gray=*/false, rgb_8x8, tier);
  }
}

TEST(ModularTest, GradientFastPathProperty9Wrap) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 4;
  JXL_TEST_ASSIGN_OR_DIE(Image img,
                         Image::Create(memory_manager, kWidth, kHeight, 32, 1));
  // Fill positive 32-bit samples such that at (1, 1):
  //   topleft = 0, top = 0x40000000 (2.0f), left = 0x40000000 (2.0f)
  // so top + left - topleft = +0x80000000 in int64_t, which wraps to
  // INT32_MIN (-0x80000000) when stored in PropertyVal (int32_t).
  // Differences (r[x] - guess) stay within int32_t.
  for (size_t y = 0; y < kHeight; ++y) {
    pixel_type* row = img.channel[0].Row(y);
    for (size_t x = 0; x < kWidth; ++x) {
      row[x] = ((x + y) & 1) ? 0x40000000 : 0;
    }
  }
  // Gradient-only MA tree splitting solely on property 9 (kGradientProp =
  // left + top - topleft) at splitval 0, which qualifies for `is_gradient_only`
  // LUT fast path in both encoder and decoder.
  Tree tree;
  tree.push_back(PropertyDecisionNode::Split(
      /*p=*/9, /*split_val=*/0, /*lchild=*/1, /*rchild=*/2));
  tree.push_back(PropertyDecisionNode::Leaf(Predictor::Gradient, /*offset=*/0,
                                            /*multiplier=*/1));
  tree.back().lchild = 0;
  tree.push_back(PropertyDecisionNode::Leaf(Predictor::Gradient, /*offset=*/0,
                                            /*multiplier=*/1));
  tree.back().lchild = 1;

  // Verify encoder fast path emits the exact same contexts as the slow path.
  ModularOptions fast_opts;
  fast_opts.skip_encoder_fast_path = false;
  ModularOptions slow_opts;
  slow_opts.skip_encoder_fast_path = true;

  GroupHeader fast_header, slow_header;
  std::vector<Token> fast_tokens, slow_tokens;
  size_t fast_width = 0, slow_width = 0;
  ASSERT_TRUE(ModularCompress(img, fast_opts, /*group_id=*/0, tree, fast_header,
                              fast_tokens, &fast_width));
  ASSERT_TRUE(ModularCompress(img, slow_opts, /*group_id=*/0, tree, slow_header,
                              slow_tokens, &slow_width));
  ASSERT_EQ(fast_tokens.size(), slow_tokens.size());
  for (size_t i = 0; i < fast_tokens.size(); ++i) {
    EXPECT_EQ(fast_tokens[i].context, slow_tokens[i].context) << "i=" << i;
    EXPECT_EQ(fast_tokens[i].value, slow_tokens[i].value) << "i=" << i;
  }

  // Verify encoder slow-path bitstream decodes identically via the decoder's
  // is_gradient_only fast path.
  constexpr size_t kSize = 32;
  JXL_TEST_ASSIGN_OR_DIE(Image big,
                         Image::Create(memory_manager, kSize, kSize, 32, 1));
  for (size_t y = 0; y < kSize; ++y) {
    pixel_type* row = big.channel[0].Row(y);
    for (size_t x = 0; x < kSize; ++x) {
      if (y < kSize / 2) {
        row[x] = ((x + y) & 1) ? 0x40000000 : static_cast<pixel_type>(x * 3);
      } else {
        row[x] = static_cast<pixel_type>(0x30000000 + ((x * 17 + y * 31) & 15));
      }
    }
  }
  ModularOptions roundtrip_opts;
  roundtrip_opts.predictor = Predictor::Gradient;
  roundtrip_opts.tree_kind = ModularOptions::TreeKind::kGradientFixedDC;
  roundtrip_opts.skip_encoder_fast_path = true;
  BitWriter writer(memory_manager);
  ASSERT_TRUE(ModularGenericCompress(big, roundtrip_opts, writer));
  writer.ZeroPadToByte();
  PaddedBytes bytes = std::move(writer).TakeBytes();

  JXL_TEST_ASSIGN_OR_DIE(Image decoded,
                         Image::Create(memory_manager, kSize, kSize, 32, 1));
  BitReader reader(bytes);
  Status dec_status = ModularGenericDecompress(
      &reader, decoded, /*header=*/nullptr, /*group_id=*/0, &roundtrip_opts);
  ASSERT_TRUE(reader.Close());
  ASSERT_TRUE(dec_status);
  for (size_t y = 0; y < kSize; ++y) {
    const pixel_type* expected = big.channel[0].Row(y);
    const pixel_type* actual = decoded.channel[0].Row(y);
    for (size_t x = 0; x < kSize; ++x) {
      ASSERT_EQ(expected[x], actual[x]) << "x=" << x << " y=" << y;
    }
  }
}

}  // namespace
}  // namespace jxl
