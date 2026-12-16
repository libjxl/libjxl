// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/extras/dec/pgx.h"

#include <jxl/memory_manager.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "lib/extras/packed_image.h"
#include "lib/extras/packed_image_convert.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace extras {
namespace {

Span<const uint8_t> MakeSpan(const char* str) {
  return Bytes(reinterpret_cast<const uint8_t*>(str), strlen(str));
}

TEST(CodecPGXTest, Test8bits) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  std::string pgx = "PG ML + 8 2 3\npixels";

  PackedPixelFile ppf;
  ThreadPool* pool = nullptr;

  EXPECT_TRUE(DecodeImagePGX(MakeSpan(pgx.c_str()), ColorHints(), &ppf));
  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  EXPECT_TRUE(ConvertPackedPixelFileToCodecInOut(ppf, pool, io.get()));

  ScaleImage(255.f, io->Main().color());

  EXPECT_FALSE(io->metadata.m.bit_depth.floating_point_sample);
  EXPECT_EQ(8u, io->metadata.m.bit_depth.bits_per_sample);
  EXPECT_TRUE(io->metadata.m.color_encoding.IsGray());
  EXPECT_EQ(2u, io->xsize());
  EXPECT_EQ(3u, io->ysize());

  float eps = 1e-5;
  std::array<std::array<char, 2>, 3> expected = {
      {{'p', 'i'}, {'x', 'e'}, {'l', 's'}}};
  for (size_t y = 0; y < 3; ++y) {
    for (size_t x = 0; x < 2; ++x) {
      EXPECT_NEAR(expected[y][x], io->Main().color()->Plane(0).Row(y)[x], eps);
    }
  }
}

TEST(CodecPGXTest, Test16bits) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  std::string pgx = "PG ML + 16 2 3\np_i_x_e_l_s_";

  PackedPixelFile ppf;
  ThreadPool* pool = nullptr;

  EXPECT_TRUE(DecodeImagePGX(MakeSpan(pgx.c_str()), ColorHints(), &ppf));
  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  EXPECT_TRUE(ConvertPackedPixelFileToCodecInOut(ppf, pool, io.get()));

  ScaleImage(255.f, io->Main().color());

  EXPECT_FALSE(io->metadata.m.bit_depth.floating_point_sample);
  EXPECT_EQ(16u, io->metadata.m.bit_depth.bits_per_sample);
  EXPECT_TRUE(io->metadata.m.color_encoding.IsGray());
  EXPECT_EQ(2u, io->xsize());
  EXPECT_EQ(3u, io->ysize());

  // Comparing ~16-bit numbers in floats, only ~7 bits left.
  float eps = 1e-3;
  std::array<std::array<char, 2>, 3> expected = {
      {{'p', 'i'}, {'x', 'e'}, {'l', 's'}}};
  for (size_t y = 0; y < 3; ++y) {
    for (size_t x = 0; x < 2; ++x) {
      float expected_value = 256.0f * expected[y][x] + '_';
      EXPECT_NEAR(expected_value, io->Main().color()->Plane(0).Row(y)[x] * 257,
                  eps);
    }
  }
}

// Crafted PGX with > 19 digit dimension: without the ParseUnsigned overflow
// guard, the size_t multiplication during ASCII parsing silently wraps. The
// decoder must reject this before any size arithmetic runs.
TEST(CodecPGXTest, RejectsDimensionsThatOverflowParseUnsigned) {
  std::string pgx = "PG ML + 8 99999999999999999999999 2\np";
  PackedPixelFile ppf;
  EXPECT_FALSE(DecodeImagePGX(MakeSpan(pgx.c_str()), ColorHints(), &ppf));
}

// Crafted PGX whose individual dimensions fit in size_t but whose product
// xsize*ysize wraps. Without SafeMul on the data-size check, the data-too-
// small test can be bypassed and the decoder relies entirely on
// VerifyDimensions to catch it. With SafeMul, the parser rejects up front.
TEST(CodecPGXTest, RejectsDimensionProductOverflow) {
  // 2^33 * 2^33 = 2^66, wraps to 0 in size_t (on 64-bit). On 32-bit either
  // dimension alone already overflows ParseUnsigned and is rejected there.
  std::string pgx = "PG ML + 8 8589934592 8589934592\n";
  PackedPixelFile ppf;
  EXPECT_FALSE(DecodeImagePGX(MakeSpan(pgx.c_str()), ColorHints(), &ppf));
}

// The two-byte "PG" signature was read before any range check, relying on a
// minimum input size enforced in a different translation unit
// (extras/dec/decode.cc). DecodeImagePGX does not enforce that itself, so a
// caller reaching it directly - as these tests do - read past the end of the
// buffer. ParseHeader must enforce its own precondition.
//
// The buffers are heap-allocated at exactly the tested length so sanitizer
// builds observe any overread; a string literal would hide it inside the
// terminating NUL. Length 1 is checked first because it is the case a
// sanitizer reports precisely - for length 0 an empty vector may yield a null
// data() pointer, whose behaviour is not guaranteed across standard libraries.
TEST(CodecPGXTest, RejectsInputShorterThanSignature) {
  PackedPixelFile ppf;
  for (const size_t len : {static_cast<size_t>(1), static_cast<size_t>(0)}) {
    const std::vector<uint8_t> bytes(len, static_cast<uint8_t>('P'));
    EXPECT_FALSE(
        DecodeImagePGX(Bytes(bytes.data(), bytes.size()), ColorHints(), &ppf));
  }
}

TEST(CodecPGXTest, AcceptsCrLfAndLittleEndian) {
  std::string pgx = "PG LM + 8 2 2\r\nabcd";
  PackedPixelFile ppf;
  EXPECT_TRUE(DecodeImagePGX(MakeSpan(pgx.c_str()), ColorHints(), &ppf));
  ASSERT_EQ(ppf.frames.size(), 1u);
  const auto* px =
      reinterpret_cast<const uint8_t*>(ppf.frames[0].color.pixels());
  EXPECT_EQ(px[0], 'a');
  EXPECT_EQ(px[3], 'd');
}

TEST(CodecPGXTest, RejectsTruncatedHeaderAndPayload) {
  PackedPixelFile ppf;
  for (const char* bad : {"PG", "PG ", "PG M", "PG ML", "PG ML ", "PG ML +",
                          "PG ML + 8 2 2\r", "PG ML + 8 2 2\nabc"}) {
    EXPECT_FALSE(DecodeImagePGX(MakeSpan(bad), ColorHints(), &ppf)) << bad;
  }
}

}  // namespace
}  // namespace extras
}  // namespace jxl
