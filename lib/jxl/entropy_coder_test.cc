// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// TODO(deymo): Move these tests to dec_ans.h and common.h

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/base/random.h"
#include "lib/jxl/dec_ans.h"
#include "lib/jxl/jpeg/enc_jpeg_huffman_decode.h"
#include "lib/jxl/jpeg/jpeg_data.h"
#include "lib/jxl/pack_signed.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

TEST(EntropyCoderTest, PackUnpack) {
  for (int32_t i = -31; i < 32; ++i) {
    uint32_t packed = PackSigned(i);
    EXPECT_LT(packed, 63u);
    int32_t unpacked = UnpackSigned(packed);
    EXPECT_EQ(i, unpacked);
  }
}

struct MockBitReader {
  uint32_t nbits, bits;
  void Consume(uint32_t n) {}
  uint32_t PeekBits(uint32_t n) const {
    EXPECT_EQ(n, nbits);
    return bits;
  }
};

void HybridUintRoundtrip(HybridUintConfig config, size_t limit = 1 << 24) {
  Rng rng(0);
  constexpr size_t kNumIntegers = 1 << 20;
  std::vector<uint32_t> integers(kNumIntegers);
  std::vector<uint32_t> token(kNumIntegers);
  std::vector<uint32_t> nbits(kNumIntegers);
  std::vector<uint32_t> bits(kNumIntegers);
  for (size_t i = 0; i < kNumIntegers; i++) {
    integers[i] = rng.UniformU(0, limit + 1);
    config.Encode(integers[i], &token[i], &nbits[i], &bits[i]);
  }
  for (size_t i = 0; i < kNumIntegers; i++) {
    MockBitReader br{nbits[i], bits[i]};
    EXPECT_EQ(integers[i],
              ANSSymbolReader::ReadHybridUintConfig(config, token[i], &br));
  }
}

TEST(HybridUintTest, Test000) {
  HybridUintRoundtrip(HybridUintConfig{0, 0, 0});
}
TEST(HybridUintTest, Test411) {
  HybridUintRoundtrip(HybridUintConfig{4, 1, 1});
}
TEST(HybridUintTest, Test420) {
  HybridUintRoundtrip(HybridUintConfig{4, 2, 0});
}
TEST(HybridUintTest, Test421) {
  HybridUintRoundtrip(HybridUintConfig{4, 2, 1}, 256);
}

TEST(JpegHuffmanDecodeTest, SingleSymbolTable) {
  std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1> counts = {};
  std::array<uint32_t, jpeg::kJpegHuffmanAlphabetSize + 1> symbols = {};
  counts[1] = 1;
  symbols[0] = 42;
  std::vector<jpeg::HuffmanTableEntry> lut(jpeg::kJpegHuffmanLutSize);

  jpeg::BuildJpegHuffmanTable(counts.data(), symbols.data(), lut.data());
  for (size_t i = 0; i < (size_t{1} << jpeg::kJpegHuffmanRootTableBits); ++i) {
    EXPECT_EQ(lut[i].bits, 0u);
    EXPECT_EQ(lut[i].value, 42u);
  }
}

TEST(JpegHuffmanDecodeTest, RootAndSecondLevelLookup) {
  // Standard JPEG luminance DC table (ITU-T T.81 Table K.3) plus sentinel.
  std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1> counts = {
      0, 0, 1, 5, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0};
  std::array<uint32_t, jpeg::kJpegHuffmanAlphabetSize + 1> symbols = {};
  for (uint32_t i = 0; i < 12; ++i) {
    symbols[i] = i;
  }
  symbols[12] = jpeg::kJpegHuffmanAlphabetSize;  // sentinel

  std::vector<jpeg::HuffmanTableEntry> lut(jpeg::kJpegHuffmanLutSize);
  jpeg::BuildJpegHuffmanTable(counts.data(), symbols.data(), lut.data());

  // Symbol 0 has 2-bit code 00 -> root entries [0..63].
  EXPECT_EQ(lut[0].bits, 2u);
  EXPECT_EQ(lut[0].value, 0u);
  EXPECT_EQ(lut[63].bits, 2u);
  EXPECT_EQ(lut[63].value, 0u);

  // Symbol 11 and sentinel have 9-bit codes 111111110 and 111111111.
  // Root entry 0xFF must point to a 1-bit sub-table (bits = 9).
  EXPECT_EQ(lut[0xFF].bits, 9u);
  const size_t sub_idx = 0xFF + lut[0xFF].value;
  ASSERT_LT(sub_idx + 1, lut.size());
  EXPECT_EQ(lut[sub_idx].bits, 1u);
  EXPECT_EQ(lut[sub_idx].value, 11u);
  EXPECT_EQ(lut[sub_idx + 1].bits, 1u);
  EXPECT_EQ(lut[sub_idx + 1].value, jpeg::kJpegHuffmanAlphabetSize);
}

TEST(JpegHuffmanDecodeTest, OversubscribedAndMalformedCountsStayInBounds) {
  std::array<uint32_t, jpeg::kJpegHuffmanAlphabetSize + 1> symbols = {};
  for (size_t i = 0; i < symbols.size(); ++i) {
    symbols[i] = static_cast<uint32_t>(i);
  }

  // Null arguments must be ignored safely.
  jpeg::BuildJpegHuffmanTable(nullptr, symbols.data(), nullptr);

  // Allocate LUT with canary entries immediately past kJpegHuffmanLutSize to
  // verify no out-of-bounds writes occur on oversubscribed histograms.
  constexpr size_t kCanaryCount = 64;
  auto check_in_bounds =
      [&](const std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1>&
              counts) {
        std::vector<jpeg::HuffmanTableEntry> buf(jpeg::kJpegHuffmanLutSize +
                                                 kCanaryCount);
        for (size_t i = 0; i < kCanaryCount; ++i) {
          buf[jpeg::kJpegHuffmanLutSize + i].bits = 0xAA;
          buf[jpeg::kJpegHuffmanLutSize + i].value = 0xBEEF;
        }
        jpeg::BuildJpegHuffmanTable(counts.data(), symbols.data(), buf.data());
        for (size_t i = 0; i < kCanaryCount; ++i) {
          EXPECT_EQ(buf[jpeg::kJpegHuffmanLutSize + i].bits, 0xAAu);
          EXPECT_EQ(buf[jpeg::kJpegHuffmanLutSize + i].value, 0xBEEFu);
        }
      };

  // Empty histogram.
  check_in_bounds({});

  // Oversubscribed root table (4 length-1 codes need 512 > 256 root entries).
  {
    std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1> counts = {};
    counts[1] = 4;
    check_in_bounds(counts);
  }

  // Total symbol count exceeding kJpegHuffmanAlphabetSize + 1.
  {
    std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1> counts = {};
    counts[16] = 300;
    check_in_bounds(counts);
  }

  // Oversubscribed 16-bit codes overflowing 2nd-level LUT capacity.
  {
    std::array<uint32_t, jpeg::kJpegHuffmanMaxBitLength + 1> counts = {};
    counts[9] = 200;
    counts[16] = 57;
    check_in_bounds(counts);
  }
}

}  // namespace
}  // namespace jxl
