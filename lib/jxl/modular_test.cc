// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>
#include <jxl/decode.h>
#include <jxl/decode_cxx.h>
#include <jxl/encode.h>
#include <jxl/encode_cxx.h>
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
#include "lib/jxl/jpeg/dec_jpeg_data_writer.h"
#include "lib/jxl/jpeg/enc_jpeg_data.h"
#include "lib/jxl/modular/encoding/enc_encoding.h"
#include "lib/jxl/modular/encoding/encoding.h"
#include "lib/jxl/modular/modular_image.h"
#include "lib/jxl/modular/options.h"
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
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE,
                      group_size_shift);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, 1);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR, 1);
    extras::JXLDecompressParams dparams;
    extras::PackedPixelFile ppf_out;
    size_t compressed_size =
        Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
    EXPECT_LE(compressed_size, 16384u);
  }
}

TEST(ModularTest, LargeGss0) { TestLarge(514 * 1024, 1, 0); }

TEST(ModularTest, LargeGss1) { TestLarge(514 * 1024, 1, 1); }

TEST(ModularTest, LargeGss2) { TestLarge(514 * 1024, 1, 2); }

TEST(ModularTest, LargeGss3) { TestLarge(514 * 1024, 1, 3); }

TEST(ModularTest, LargeMixedGss0) { TestLarge(65 * 1024, 17, 0); }

TEST(ModularTest, LargeDcGss0) { TestLarge(129 * 1024, 64, 0); }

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
    io->metadata.m.SetFloat32Samples();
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

std::vector<uint8_t> FinishAndVerifyDecode(JxlEncoder* enc,
                                           bool* modular_16bit = nullptr) {
  JxlEncoderCloseInput(enc);
  std::vector<uint8_t> compressed(4096);
  uint8_t* next_out = compressed.data();
  size_t avail_out = compressed.size();
  for (;;) {
    JxlEncoderStatus st = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
    if (st == JXL_ENC_SUCCESS) {
      compressed.resize(next_out - compressed.data());
      break;
    }
    EXPECT_EQ(st, JXL_ENC_NEED_MORE_OUTPUT);
    size_t offset = next_out - compressed.data();
    compressed.resize(compressed.size() * 2);
    next_out = compressed.data() + offset;
    avail_out = compressed.size() - offset;
  }
  if (modular_16bit) {
    Span<const uint8_t> cs(compressed);
    std::vector<uint8_t> cs_buf;
    if (compressed.size() >= 12 &&
        memcmp(compressed.data() + 4, "JXL ", 4) == 0) {
      for (size_t pos = 0; pos + 8 <= compressed.size();) {
        uint32_t sz = (uint32_t{compressed[pos]} << 24) |
                      (compressed[pos + 1] << 16) | (compressed[pos + 2] << 8) |
                      compressed[pos + 3];
        if (sz < 8 || pos + sz > compressed.size()) break;
        if (memcmp(compressed.data() + pos + 4, "jxlc", 4) == 0) {
          cs = Span<const uint8_t>(compressed.data() + pos + 8, sz - 8);
          break;
        }
        if (memcmp(compressed.data() + pos + 4, "jxlp", 4) == 0 && sz > 12) {
          cs_buf.insert(cs_buf.end(), compressed.data() + pos + 12,
                        compressed.data() + pos + sz);
        }
        pos += sz;
      }
      if (!cs_buf.empty()) cs = Span<const uint8_t>(cs_buf);
    }
    EXPECT_GE(cs.size(), 2u);
    BitReader br(Span<const uint8_t>(cs.data() + 2, cs.size() - 2));
    SizeHeader size_header;
    ImageMetadata metadata;
    EXPECT_TRUE(ReadSizeHeader(&br, &size_header));
    EXPECT_TRUE(ReadImageMetadata(&br, &metadata));
    EXPECT_TRUE(br.Close());
    *modular_16bit = metadata.modular_16_bit_buffer_sufficient;
  }
  JxlDecoderPtr dec = JxlDecoderMake(nullptr);
  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_FULL_IMAGE));
  EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderSetInput(dec.get(), compressed.data(),
                                                compressed.size()));
  JxlDecoderCloseInput(dec.get());
  std::vector<uint8_t> pixels;
  for (;;) {
    JxlDecoderStatus st = JxlDecoderProcessInput(dec.get());
    if (st == JXL_DEC_NEED_IMAGE_OUT_BUFFER) {
      JxlPixelFormat fmt = {4, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0};
      size_t sz = 0;
      EXPECT_EQ(JXL_DEC_SUCCESS,
                JxlDecoderImageOutBufferSize(dec.get(), &fmt, &sz));
      pixels.resize(sz);
      EXPECT_EQ(JXL_DEC_SUCCESS, JxlDecoderSetImageOutBuffer(
                                     dec.get(), &fmt, pixels.data(), sz));
    } else if (st == JXL_DEC_FULL_IMAGE || st == JXL_DEC_SUCCESS) {
      if (st == JXL_DEC_SUCCESS) break;
    } else {
      ADD_FAILURE() << "Unexpected decoder status: " << st;
      break;
    }
  }
  return compressed;
}

template <typename ConfigureFn>
bool EncodeDecodeAndCheck16Bit(size_t w, size_t h, uint32_t bits_per_sample,
                               uint32_t exp_bits, bool uses_original_profile,
                               bool pq, JxlDataType data_type,
                               const void* pixels, size_t pixels_bytes,
                               int level, uint32_t num_extra_channels,
                               const void* ec_data, size_t ec_bytes,
                               ConfigureFn configure) {
  JxlEncoderPtr enc = JxlEncoderMake(nullptr);
  if (level >= 0) {
    EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), level));
  }
  JxlBasicInfo info;
  JxlEncoderInitBasicInfo(&info);
  info.xsize = w;
  info.ysize = h;
  info.bits_per_sample = bits_per_sample;
  info.exponent_bits_per_sample = exp_bits;
  info.uses_original_profile = uses_original_profile ? JXL_TRUE : JXL_FALSE;
  info.num_extra_channels = num_extra_channels;
  if (pq) info.intensity_target = 10000.0f;
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetBasicInfo(enc.get(), &info));
  JxlColorEncoding ce;
  if (exp_bits > 0) {
    JxlColorEncodingSetToLinearSRGB(&ce, JXL_FALSE);
    if (pq) ce.transfer_function = JXL_TRANSFER_FUNCTION_PQ;
  } else {
    JxlColorEncodingSetToSRGB(&ce, JXL_FALSE);
  }
  EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetColorEncoding(enc.get(), &ce));
  for (uint32_t i = 0; i < num_extra_channels; ++i) {
    JxlExtraChannelInfo eci;
    JxlEncoderInitExtraChannelInfo(JXL_CHANNEL_OPTIONAL, &eci);
    eci.bits_per_sample = bits_per_sample;
    EXPECT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderSetExtraChannelInfo(enc.get(), i, &eci));
  }
  JxlEncoderFrameSettings* fs =
      JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
  configure(enc.get(), fs);
  JxlPixelFormat fmt = {3, data_type, JXL_NATIVE_ENDIAN, 0};
  EXPECT_EQ(JXL_ENC_SUCCESS,
            JxlEncoderAddImageFrame(fs, &fmt, pixels, pixels_bytes));
  if (ec_data != nullptr) {
    JxlPixelFormat ec_fmt = {1, data_type, JXL_NATIVE_ENDIAN, 0};
    for (uint32_t i = 0; i < num_extra_channels; ++i) {
      EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetExtraChannelBuffer(
                                     fs, &ec_fmt, ec_data, ec_bytes, i));
    }
  }
  bool modular_16bit = false;
  FinishAndVerifyDecode(enc.get(), &modular_16bit);
  return modular_16bit;
}

TEST(ModularTest, Strict16BitLargePalette) {
  constexpr size_t kW = 256, kH = 160;
  std::vector<uint16_t> pixels(kW * kH * 3);
  for (size_t i = 0; i < kW * kH; ++i) {
    pixels[i * 3 + 0] = static_cast<uint16_t>((i & 0xff) << 4);
    pixels[i * 3 + 1] = static_cast<uint16_t>(((i >> 8) & 0x3ff) << 2);
    pixels[i * 3 + 2] = static_cast<uint16_t>(i & 0xfff);
  }
  for (int effort : {7, 11}) {
    EXPECT_TRUE(EncodeDecodeAndCheck16Bit(
        kW, kH, 12, 0, true, false, JXL_TYPE_UINT16, pixels.data(),
        pixels.size() * sizeof(uint16_t), -1, 0, nullptr, 0,
        [&](JxlEncoder* enc, JxlEncoderFrameSettings* fs) {
          if (effort == 11) JxlEncoderAllowExpertOptions(enc);
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameLossless(fs, JXL_TRUE));
          EXPECT_EQ(JXL_ENC_SUCCESS,
                    JxlEncoderFrameSettingsSetOption(
                        fs, JXL_ENC_FRAME_SETTING_EFFORT, effort));
          EXPECT_EQ(JXL_ENC_SUCCESS,
                    JxlEncoderFrameSettingsSetOption(
                        fs, JXL_ENC_FRAME_SETTING_PALETTE_COLORS, 70000));
        }));
  }
}

TEST(ModularTest, Strict16Bit12BitLosslessLevels) {
  constexpr size_t kW = 64, kH = 64;
  std::vector<uint16_t> pixels(kW * kH * 3);
  for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = (i * 137) % 4096;
  std::vector<uint16_t> ec(kW * kH, 4095);
  for (int level : {-1, 5, 10}) {
    uint32_t num_ec = (level == 10) ? 5 : 0;
    EXPECT_TRUE(EncodeDecodeAndCheck16Bit(
        kW, kH, 12, 0, true, false, JXL_TYPE_UINT16, pixels.data(),
        pixels.size() * sizeof(uint16_t), level, num_ec, ec.data(),
        ec.size() * sizeof(uint16_t),
        [&](JxlEncoder*, JxlEncoderFrameSettings* fs) {
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameLossless(fs, JXL_TRUE));
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                         fs, JXL_ENC_FRAME_SETTING_MODULAR, 1));
          EXPECT_EQ(JXL_ENC_SUCCESS,
                    JxlEncoderFrameSettingsSetOption(
                        fs, JXL_ENC_FRAME_SETTING_RESPONSIVE, 1));
        }));
  }
}

TEST(ModularTest, Strict16Bit12BitLossyModular) {
  constexpr size_t kW = 64, kH = 64;
  std::vector<uint16_t> pixels(kW * kH * 3);
  for (size_t y = 0; y < kH; ++y) {
    for (size_t x = 0; x < kW; ++x) {
      size_t i = (y * kW + x) * 3;
      pixels[i + 0] = ((x ^ y) & 1) ? 4095 : 0;
      pixels[i + 1] = ((x + y) & 1) ? 0 : 4095;
      pixels[i + 2] = (y & 1) ? 4095 : 0;
    }
  }
  for (float dist : {10.0f, 25.0f}) {
    EXPECT_TRUE(EncodeDecodeAndCheck16Bit(
        kW, kH, 12, 0, true, false, JXL_TYPE_UINT16, pixels.data(),
        pixels.size() * sizeof(uint16_t), -1, 0, nullptr, 0,
        [&](JxlEncoder*, JxlEncoderFrameSettings* fs) {
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, dist));
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderFrameSettingsSetOption(
                                         fs, JXL_ENC_FRAME_SETTING_MODULAR, 1));
          EXPECT_EQ(JXL_ENC_SUCCESS,
                    JxlEncoderFrameSettingsSetOption(
                        fs, JXL_ENC_FRAME_SETTING_RESPONSIVE, 1));
        }));
  }
}

TEST(ModularTest, Strict16BitModularXYBHDR) {
  constexpr size_t kW = 64, kH = 64;
  for (bool pq : {true, false}) {
    for (int responsive : {0, 1}) {
      std::vector<float> pixels(kW * kH * 3);
      for (size_t i = 0; i < kW * kH; ++i) {
        pixels[i * 3 + 0] = (i & 1) ? (pq ? 1.0f : 1000.0f) : 0.0f;
        pixels[i * 3 + 1] = (i & 2) ? (pq ? 1.0f : 1000.0f) : 0.0f;
      }
      EXPECT_TRUE(EncodeDecodeAndCheck16Bit(
          kW, kH, 32, 8, false, pq, JXL_TYPE_FLOAT, pixels.data(),
          pixels.size() * sizeof(float), -1, 0, nullptr, 0,
          [&](JxlEncoder*, JxlEncoderFrameSettings* fs) {
            EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, 0.5f));
            EXPECT_EQ(JXL_ENC_SUCCESS,
                      JxlEncoderFrameSettingsSetOption(
                          fs, JXL_ENC_FRAME_SETTING_MODULAR, 1));
            EXPECT_EQ(JXL_ENC_SUCCESS,
                      JxlEncoderFrameSettingsSetOption(
                          fs, JXL_ENC_FRAME_SETTING_RESPONSIVE, responsive));
          }));
    }
  }
}

TEST(ModularTest, Strict16BitVarDCTDC) {
  auto run_case = [](size_t dim, bool pq, float peak, float dist, int effort,
                     int prog_dc, int buffering) {
    std::vector<float> pixels(dim * dim * 3, 0.0f);
    for (size_t y = dim / 2; y < dim; ++y) {
      for (size_t x = 0; x < dim; ++x) {
        size_t i = (y * dim + x) * 3;
        pixels[i + 0] = ((x + y) & 1) ? peak : 0.0f;
        pixels[i + 1] = peak;
      }
    }
    EXPECT_TRUE(EncodeDecodeAndCheck16Bit(
        dim, dim, 32, 8, false, pq, JXL_TYPE_FLOAT, pixels.data(),
        pixels.size() * sizeof(float), -1, 0, nullptr, 0,
        [&](JxlEncoder*, JxlEncoderFrameSettings* fs) {
          EXPECT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetFrameDistance(fs, dist));
          EXPECT_EQ(JXL_ENC_SUCCESS,
                    JxlEncoderFrameSettingsSetOption(
                        fs, JXL_ENC_FRAME_SETTING_EFFORT, effort));
          if (prog_dc > 0) {
            EXPECT_EQ(JXL_ENC_SUCCESS,
                      JxlEncoderFrameSettingsSetOption(
                          fs, JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC, prog_dc));
          }
          if (buffering >= 0) {
            EXPECT_EQ(JXL_ENC_SUCCESS,
                      JxlEncoderFrameSettingsSetOption(
                          fs, JXL_ENC_FRAME_SETTING_BUFFERING, buffering));
          }
        }));
  };
  run_case(32, true, 1.0f, 0.05f, 7, 0, -1);
  run_case(32, true, 1.0f, 0.1f, 7, 0, -1);
  run_case(32, false, 100.0f, 0.1f, 7, 0, -1);
  run_case(32, false, 10000.0f, 1.0f, 7, 0, -1);
  run_case(64, false, 1000.0f, 1.0f, 7, 1, -1);
  run_case(64, false, 1000.0f, 1.0f, 7, 2, -1);
  run_case(1024, true, 1.0f, 0.1f, 3, 0, 3);
}

JXL_TRANSCODE_JPEG_TEST(ModularTest, Strict16BitJpeg16BitDQT) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("jxl/flower/flower.png.im_q85_420.jpg");
  JXL_TEST_ASSIGN_OR_DIE(std::unique_ptr<jxl::jpeg::JPEGData> jpeg_data,
                         jxl::jpeg::ParseJPG(memory_manager, jxl::Bytes(orig)));
  ASSERT_FALSE(jpeg_data->quant.empty());
  for (auto& q : jpeg_data->quant) {
    q.precision = 1;
    q.values[63] = 40000;
  }
  std::vector<uint8_t> jpeg_16bit;
  ASSERT_TRUE(jxl::jpeg::WriteJpeg(
      *jpeg_data, [&](const uint8_t* buf, size_t len) -> size_t {
        jpeg_16bit.insert(jpeg_16bit.end(), buf, buf + len);
        return len;
      }));
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    JxlEncoderFrameSettings* fs =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    ASSERT_EQ(JXL_ENC_SUCCESS,
              JxlEncoderAddJPEGFrame(fs, jpeg_16bit.data(), jpeg_16bit.size()));
    bool modular_16bit = true;
    FinishAndVerifyDecode(enc.get(), &modular_16bit);
    EXPECT_FALSE(modular_16bit);
  }
  {
    JxlEncoderPtr enc = JxlEncoderMake(nullptr);
    ASSERT_EQ(JXL_ENC_SUCCESS, JxlEncoderSetCodestreamLevel(enc.get(), 5));
    JxlEncoderFrameSettings* fs =
        JxlEncoderFrameSettingsCreate(enc.get(), nullptr);
    EXPECT_EQ(JXL_ENC_ERROR,
              JxlEncoderAddJPEGFrame(fs, jpeg_16bit.data(), jpeg_16bit.size()));
  }
}

}  // namespace
}  // namespace jxl
