// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// TODO(deymo): Move these tests to dec_ans.h and common.h

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/common.h"
#include "lib/jxl/dec_ans.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/dec_context_map.h"
#include "lib/jxl/dec_huffman.h"
#include "lib/jxl/jpeg/dec_jpeg_data.h"
#include "lib/jxl/jpeg/jpeg_data.h"
#include "lib/jxl/pack_signed.h"
#include "lib/jxl/test_memory_manager.h"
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

TEST(EntropyCoderTest, HuffmanRejectsZeroAndOversizedAlphabet) {
  const std::vector<uint8_t> empty_bytes(4, 0);
  BitReader br(Bytes(empty_bytes.data(), empty_bytes.size()));
  HuffmanDecodingData huff;
  EXPECT_FALSE(huff.ReadFromBitStream(0, &br));
  EXPECT_FALSE(huff.ReadFromBitStream((1u << 15) + 1u, &br));
  EXPECT_TRUE(br.Close());
}

TEST(EntropyCoderTest, DecodeContextMapRejectsEmptyMap) {
  const std::vector<uint8_t> bytes(4, 0);
  BitReader br(Bytes(bytes.data(), bytes.size()));
  std::vector<uint8_t> context_map;
  size_t num_htrees = 0;
  EXPECT_FALSE(DecodeContextMap(jxl::test::MemoryManager(), &context_map,
                                &num_htrees, &br));
  EXPECT_TRUE(br.Close());
}

#if JPEGXL_ENABLE_TRANSCODE_JPEG
TEST(EntropyCoderTest, DecodeJPEGDataRejectsTruncatedStream) {
  const std::vector<uint8_t> truncated(4, 0);
  jpeg::JPEGData jpeg_data;
  EXPECT_FALSE(jpeg::DecodeJPEGData(Bytes(truncated.data(), truncated.size()),
                                    &jpeg_data));
}
#endif  // JPEGXL_ENABLE_TRANSCODE_JPEG

}  // namespace
}  // namespace jxl
