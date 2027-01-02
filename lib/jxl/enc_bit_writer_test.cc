// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/enc_bit_writer.h"

#include <jxl/memory_manager.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/dec_huffman.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_fields.h"
#include "lib/jxl/enc_huffman.h"
#include "lib/jxl/enc_huffman_tree.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

struct BitPatch {
  size_t len;
  uint64_t bits;
};

TEST(BitWriterTest, RandomSequence) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();

  auto mt = jxl::make_unique<std::mt19937>(42);
  std::uniform_int_distribution<> num_bits_dist(1, BitWriter::kMaxBitsPerCall);
  constexpr size_t kNumSequences = 1024 * 1024;
  std::vector<BitPatch> content;
  content.reserve(kNumSequences);
  size_t total_bits = 0;
  for (size_t i = 0; i < kNumSequences; ++i) {
    size_t len = num_bits_dist(*mt);
    uint64_t mask = (static_cast<uint64_t>(1) << len) - 1;
    uint64_t bits = (*mt)() & mask;
    content.emplace_back(BitPatch{len, bits});
    total_bits += len;
  }

  BitWriter writer{memory_manager};
  auto write_content = [&content, &writer]() -> Status {
    for (auto& patch : content) {
      writer.Write(patch.len, patch.bits);
    }
    writer.ZeroPadToByte();
    return true;
  };
  EXPECT_TRUE(writer.WithMaxBits(RoundUpBitsToByteMultiple(total_bits),
                                 LayerType::Header, nullptr, write_content));

  size_t num_mismatches = 0;
  BitReader reader(writer.GetSpan());
  for (auto& patch : content) {
    uint64_t bits = reader.ReadBits(patch.len);
    uint64_t expected_bits = patch.bits;
    if (bits != expected_bits) num_mismatches++;
  }
  EXPECT_TRUE(reader.JumpToByteBoundary());
  EXPECT_TRUE(reader.Close());
  EXPECT_EQ(num_mismatches, 0u);
}

TEST(BitWriterTest, AllotmentOverflowRejected) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  // Values near SIZE_MAX previously wrapped DivCeil(max_bits, 8) to 0.
  EXPECT_FALSE(writer.WithMaxBits(std::numeric_limits<size_t>::max(),
                                  LayerType::Header, nullptr,
                                  []() -> Status { return true; }));
  EXPECT_FALSE(writer.WithMaxBits(std::numeric_limits<size_t>::max() - 5,
                                  LayerType::Header, nullptr,
                                  []() -> Status { return true; }));
  EXPECT_EQ(writer.BitsWritten(), 0u);
}

TEST(BitWriterTest, AppendByteAlignedAndZeroBitWrite) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  // Writing 0 bits before any allotment must be a safe no-op.
  writer.Write(0, 0);
  EXPECT_EQ(writer.BitsWritten(), 0u);

  const std::array<uint8_t, 3> chunk1 = {0x12, 0x34, 0x56};
  const std::array<uint8_t, 2> chunk2 = {0xAB, 0xCD};
  EXPECT_TRUE(writer.AppendByteAligned(Span<const uint8_t>(chunk1)));
  EXPECT_TRUE(writer.AppendByteAligned(Span<const uint8_t>(chunk2)));
  EXPECT_EQ(writer.BitsWritten(), 40u);

  std::vector<std::unique_ptr<BitWriter>> others;
  others.push_back(jxl::make_unique<BitWriter>(memory_manager));
  EXPECT_TRUE(others.back()->WithMaxBits(8, LayerType::Header, nullptr, [&]() {
    others.back()->Write(8, 0xEF);
    return true;
  }));
  EXPECT_TRUE(writer.AppendByteAligned(others));
  EXPECT_EQ(writer.BitsWritten(), 48u);

  Span<const uint8_t> out = writer.GetSpan();
  ASSERT_EQ(out.size(), 6u);
  EXPECT_EQ(out[0], 0x12);
  EXPECT_EQ(out[1], 0x34);
  EXPECT_EQ(out[2], 0x56);
  EXPECT_EQ(out[3], 0xAB);
  EXPECT_EQ(out[4], 0xCD);
  EXPECT_EQ(out[5], 0xEF);
}

TEST(HuffmanTreeTest, EmptyAndAllZeroHistograms) {
  std::vector<uint32_t> zeros(16, 0);
  std::vector<uint8_t> depths(16, 0);
  // All-zero histogram previously underflowed `n - 1` when n == 0.
  CreateHuffmanTree(Span<const uint32_t>(zeros), 15,
                    Span<uint8_t>(depths.data(), depths.size()));
  for (uint8_t d : depths) {
    EXPECT_EQ(d, 0u);
  }

  CreateHuffmanTree(Span<const uint32_t>(), 15, Span<uint8_t>());

  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  std::vector<uint16_t> bits(16, 0);
  // Empty alphabet must fail cleanly rather than underflowing `length - 1`.
  EXPECT_FALSE(BuildAndStoreHuffmanTree(zeros.data(), 0, depths.data(),
                                        bits.data(), &writer));
  EXPECT_FALSE(BuildAndStoreHuffmanTree(nullptr, 16, depths.data(), bits.data(),
                                        &writer));
}

TEST(HuffmanTreeTest, EncodeDecodeRoundtripVariousSizes) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  // Exercise 1-symbol, 2..4 simple codes, and larger RLE-encoded trees
  // (including runs of 7 and 11 zeros/non-zeros).
  const std::vector<std::vector<uint32_t>> histograms = {
      {10, 0, 0, 0},
      {5, 3, 0, 0},
      {5, 3, 2, 0},
      {10, 5, 3, 1},
      {100, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 50,
       25,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
       0,   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8},
  };

  for (const auto& hist : histograms) {
    std::vector<uint8_t> depths(hist.size(), 0);
    std::vector<uint16_t> bits(hist.size(), 0);
    BitWriter writer{memory_manager};
    ASSERT_TRUE(writer.WithMaxBits(
        hist.size() * 32 + 256, LayerType::Header, nullptr, [&]() -> Status {
          JXL_RETURN_IF_ERROR(BuildAndStoreHuffmanTree(
              hist.data(), hist.size(), depths.data(), bits.data(), &writer));
          for (size_t s = 0; s < hist.size(); ++s) {
            if (hist[s] > 0) {
              writer.Write(depths[s], bits[s]);
            }
          }
          writer.ZeroPadToByte();
          return true;
        }));

    BitReader reader(writer.GetSpan());
    HuffmanDecodingData decoder;
    ASSERT_TRUE(decoder.ReadFromBitStream(hist.size(), &reader));
    for (size_t s = 0; s < hist.size(); ++s) {
      if (hist[s] > 0) {
        reader.Refill();
        EXPECT_EQ(decoder.ReadSymbol(&reader), s);
      }
    }
    EXPECT_TRUE(reader.JumpToByteBoundary());
    EXPECT_TRUE(reader.Close());
  }
}

}  // namespace
}  // namespace jxl
