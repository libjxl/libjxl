// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/extras/dec/pnm.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "lib/extras/dec/color_hints.h"
#include "lib/extras/packed_image.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace extras {
namespace {

Span<const uint8_t> MakeSpan(const char* str) {
  return Bytes(reinterpret_cast<const uint8_t*>(str), strlen(str));
}

// The two-byte "P<type>" signature was read before any range check, relying on
// a minimum input size enforced in a different translation unit
// (extras/dec/decode.cc). DecodeImagePNM does not enforce that itself, so a
// caller reaching it directly - as these tests do - read past the end of the
// buffer. The out-of-bounds byte then selected the header variant in the switch
// that follows. ParseHeader must enforce its own precondition.
//
// The buffers are heap-allocated at exactly the tested length so sanitizer
// builds observe any overread; a string literal would hide it inside the
// terminating NUL. Length 1 is checked first because it is the case a
// sanitizer reports precisely - for length 0 an empty vector may yield a null
// data() pointer, whose behaviour is not guaranteed across standard libraries.
TEST(CodecPNMTest, RejectsInputShorterThanSignature) {
  PackedPixelFile ppf;
  for (const size_t len : {static_cast<size_t>(1), static_cast<size_t>(0)}) {
    const std::vector<uint8_t> bytes(len, static_cast<uint8_t>('P'));
    EXPECT_FALSE(
        DecodeImagePNM(Bytes(bytes.data(), bytes.size()), ColorHints(), &ppf));
  }
}

// A complete signature with nothing after it must still be rejected, and must
// not read beyond the two bytes it consumed.
TEST(CodecPNMTest, RejectsSignatureOnly) {
  PackedPixelFile ppf;
  const std::string pnm = "P6";
  EXPECT_FALSE(DecodeImagePNM(MakeSpan(pnm.c_str()), ColorHints(), &ppf));
}

TEST(CodecPNMTest, RejectsOutOfRangeSampleValue) {
  // 10-bit PGM (MaxVal = 1023 = 0x03FF): sample 0x0400 exceeds MaxVal.
  std::string hdr = "P5\n2 1\n1023\n";
  std::vector<uint8_t> data(hdr.begin(), hdr.end());
  data.insert(data.end(), {0x03, 0xFF, 0x04, 0x00});
  PackedPixelFile ppf;
  EXPECT_FALSE(
      DecodeImagePNM(Bytes(data.data(), data.size()), ColorHints(), &ppf));
}

TEST(CodecPNMTest, DecodesValidPamWithExtraChannel) {
  std::string hdr =
      "P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\n"
      "TUPLTYPE RGB\nTUPLTYPE Depth\nENDHDR\n";
  std::vector<uint8_t> data(hdr.begin(), hdr.end());
  // 2 pixels x (3 RGB + 1 Depth) = 8 bytes.
  data.insert(data.end(), {10, 20, 30, 99, 40, 50, 60, 88});
  PackedPixelFile ppf;
  EXPECT_TRUE(
      DecodeImagePNM(Bytes(data.data(), data.size()), ColorHints(), &ppf));
  ASSERT_EQ(ppf.frames.size(), 1u);
  ASSERT_EQ(ppf.frames[0].extra_channels.size(), 1u);
  const auto* color =
      reinterpret_cast<const uint8_t*>(ppf.frames[0].color.pixels());
  const auto* ec = reinterpret_cast<const uint8_t*>(
      ppf.frames[0].extra_channels[0].pixels());
  EXPECT_EQ(color[0], 10);
  EXPECT_EQ(color[3], 40);
  EXPECT_EQ(ec[0], 99);
  EXPECT_EQ(ec[1], 88);
}

TEST(CodecPNMTest, RejectsUnknownLongPamKeywordWithoutOverread) {
  // Keyword longer than 20 bytes must be truncated safely without overreading.
  std::string pam = "P7\nABCDEFGHIJKLMNOPQRSTUVWXYZ123456 1\nENDHDR\n";
  PackedPixelFile ppf;
  EXPECT_FALSE(DecodeImagePNM(MakeSpan(pam.c_str()), ColorHints(), &ppf));
}

TEST(CodecPNMTest, RejectsTruncatedPixelPayload) {
  std::string hdr = "P6\n2 2\n255\n";
  std::vector<uint8_t> data(hdr.begin(), hdr.end());
  data.insert(data.end(), 11, 0x42);  // Needs 12 bytes, provide 11.
  PackedPixelFile ppf;
  EXPECT_FALSE(
      DecodeImagePNM(Bytes(data.data(), data.size()), ColorHints(), &ppf));
}

TEST(CodecPNMTest, RejectsTruncatedPamHeadersAtPrefixAndEndhdr) {
  for (const char* raw : {"P7\n", "P7\nENDH", "P7\nENDHDR", "P7\nWID"}) {
    const size_t len = strlen(raw);
    const std::vector<uint8_t> bytes(raw, raw + len);
    PackedPixelFile ppf;
    EXPECT_FALSE(
        DecodeImagePNM(Bytes(bytes.data(), bytes.size()), ColorHints(), &ppf));
  }
}

TEST(CodecPNMTest, ChunkedPNMDecoderReadsTilesAndRejectsOutOfBounds) {
  const std::string path = ::testing::TempDir() + "chunked_pnm_test.ppm";
  {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out.good());
    const std::string hdr = "P6\n2 2\n255\n";
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    const uint8_t pixels[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    out.write(reinterpret_cast<const char*>(pixels), sizeof(pixels));
    ASSERT_TRUE(out.good());
  }
  auto dec_or = ChunkedPNMDecoder::Init(path.c_str());
  ASSERT_TRUE(dec_or.ok());
  ChunkedPNMDecoder dec = std::move(dec_or).value_();
  PackedPixelFile ppf;
  ASSERT_TRUE(dec.InitializePPF(ColorHints(), &ppf));
  ASSERT_EQ(ppf.chunked_frames.size(), 1u);

  JxlChunkedFrameInputSource src = ppf.chunked_frames[0].GetInputSource();
  size_t row_offset = 0;
  const auto* full = static_cast<const uint8_t*>(
      src.get_color_channel_data_at(src.opaque, 0, 0, 2, 2, &row_offset));
  ASSERT_NE(full, nullptr);
  EXPECT_EQ(row_offset, 6u);
  EXPECT_EQ(full[0], 1);
  EXPECT_EQ(full[11], 12);

  const auto* sub = static_cast<const uint8_t*>(
      src.get_color_channel_data_at(src.opaque, 1, 1, 1, 1, &row_offset));
  ASSERT_NE(sub, nullptr);
  EXPECT_EQ(sub[0], 10);
  EXPECT_EQ(sub[1], 11);
  EXPECT_EQ(sub[2], 12);

  EXPECT_EQ(src.get_color_channel_data_at(src.opaque, 2, 0, 1, 1, &row_offset),
            nullptr);
  EXPECT_EQ(src.get_color_channel_data_at(src.opaque, 0, 2, 1, 1, &row_offset),
            nullptr);
  EXPECT_EQ(src.get_color_channel_data_at(src.opaque, 1, 0, 2, 1, &row_offset),
            nullptr);
  EXPECT_EQ(src.get_color_channel_data_at(src.opaque, 0, 1, 1, 2, &row_offset),
            nullptr);

  std::remove(path.c_str());
}

}  // namespace
}  // namespace extras
}  // namespace jxl
