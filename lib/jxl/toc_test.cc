// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/toc.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/coeff_order_fwd.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_toc.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

void Roundtrip(size_t num_entries, bool permute, Rng* rng) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  // Generate a random permutation.
  std::vector<coeff_order_t> permutation;
  std::vector<coeff_order_t> inv_permutation(num_entries);
  for (size_t i = 0; i < num_entries; i++) {
    inv_permutation[i] = i;
  }
  if (permute) {
    permutation.resize(num_entries);
    for (size_t i = 0; i < num_entries; i++) {
      permutation[i] = i;
    }
    rng->Shuffle(permutation.data(), permutation.size());
    for (size_t i = 0; i < num_entries; i++) {
      inv_permutation[permutation[i]] = i;
    }
  }

  // Generate num_entries groups of random (byte-aligned) length
  std::vector<std::unique_ptr<BitWriter>> group_codes;
  group_codes.reserve(num_entries);
  for (size_t i = 0; i < num_entries; ++i) {
    group_codes.emplace_back(jxl::make_unique<BitWriter>(memory_manager));
  }
  for (std::unique_ptr<BitWriter>& writer : group_codes) {
    const size_t max_bits = (*rng)() & 0xFFF;
    AuxOut aux_out;
    ASSERT_TRUE(writer->WithMaxBits(
        max_bits + kBitsPerByte, LayerType::Header, &aux_out, [&] {
          size_t i = 0;
          for (; i + BitWriter::kMaxBitsPerCall < max_bits;
               i += BitWriter::kMaxBitsPerCall) {
            writer->Write(BitWriter::kMaxBitsPerCall, 0);
          }
          for (; i < max_bits; i += 1) {
            writer->Write(/*n_bits=*/1, 0);
          }
          writer->ZeroPadToByte();
          return true;
        }));
  }

  BitWriter writer{memory_manager};
  AuxOut aux_out;
  std::vector<size_t> sizes;
  for (const auto& bw : group_codes) {
    sizes.push_back(bw->BitsWritten() / kBitsPerByte);
  }
  ASSERT_TRUE(WriteTocPermutation(permutation, &writer, &aux_out));
  ASSERT_TRUE(WriteTocSizes(sizes, &writer, &aux_out));

  BitReader reader(writer.GetSpan());
  std::vector<uint64_t> group_offsets;
  std::vector<uint32_t> group_sizes;
  uint64_t total_size;
  ASSERT_TRUE(ReadGroupOffsets(memory_manager, num_entries, &reader,
                               &group_offsets, &group_sizes, &total_size));
  ASSERT_EQ(num_entries, group_offsets.size());
  ASSERT_EQ(num_entries, group_sizes.size());
  EXPECT_TRUE(reader.Close());

  uint64_t prefix_sum = 0;
  for (size_t i = 0; i < num_entries; ++i) {
    EXPECT_EQ(prefix_sum, group_offsets[inv_permutation[i]]);

    EXPECT_EQ(0u, group_codes[i]->BitsWritten() % kBitsPerByte);
    prefix_sum += group_codes[i]->BitsWritten() / kBitsPerByte;

    if (i + 1 < num_entries) {
      EXPECT_EQ(
          group_offsets[inv_permutation[i]] + group_sizes[inv_permutation[i]],
          group_offsets[inv_permutation[i + 1]]);
    }
  }
  EXPECT_EQ(prefix_sum, total_size);
}

TEST(TocTest, Test) {
  Rng rng(0);
  for (size_t num_entries = 1; num_entries < 10; ++num_entries) {
    for (bool permute : std::vector<bool>{false, true}) {
      Roundtrip(num_entries, permute, &rng);
    }
  }
}

TEST(TocTest, RejectsInvalidEntryCounts) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> bytes(16, 0);
  std::vector<uint32_t> sizes;
  std::vector<uint64_t> offsets;
  std::vector<coeff_order_t> permutation;
  uint64_t total_size = 0;

  {
    BitReader reader(bytes);
    EXPECT_FALSE(ReadToc(memory_manager, /*toc_entries=*/0, &reader, &sizes,
                         &permutation));
    EXPECT_TRUE(reader.Close());
  }
  {
    BitReader reader(bytes);
    EXPECT_FALSE(ReadGroupOffsets(memory_manager, /*toc_entries=*/0, &reader,
                                  &offsets, &sizes, &total_size));
    EXPECT_TRUE(reader.Close());
  }
  {
    BitReader reader(bytes);
    EXPECT_FALSE(ReadToc(memory_manager, /*toc_entries=*/65537, &reader, &sizes,
                         &permutation));
    EXPECT_TRUE(reader.Close());
  }
}

TEST(TocTest, ClearsStalePermutationWhenNotPresent) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  AuxOut aux_out;
  const std::vector<coeff_order_t> no_perm;
  const std::vector<size_t> group_sizes = {10, 20};
  ASSERT_TRUE(WriteTocPermutation(no_perm, &writer, &aux_out));
  ASSERT_TRUE(WriteTocSizes(group_sizes, &writer, &aux_out));

  // Pre-populate permutation with stale out-of-range values to verify ReadToc
  // clears it when the bitstream does not signal a permutation.
  std::vector<uint32_t> decoded_sizes;
  std::vector<coeff_order_t> decoded_permutation = {99, 100, 101};
  BitReader reader(writer.GetSpan());
  ASSERT_TRUE(ReadToc(memory_manager, group_sizes.size(), &reader,
                      &decoded_sizes, &decoded_permutation));
  EXPECT_TRUE(reader.Close());
  EXPECT_TRUE(decoded_permutation.empty());
  ASSERT_EQ(decoded_sizes.size(), group_sizes.size());
  EXPECT_EQ(decoded_sizes[0], 10u);
  EXPECT_EQ(decoded_sizes[1], 20u);
}

TEST(TocTest, RejectsTruncatedToc) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> one_byte = {0};
  std::vector<uint32_t> sizes;
  std::vector<uint64_t> offsets;
  std::vector<coeff_order_t> permutation;
  uint64_t total_size = 0;

  {
    BitReader reader(one_byte);
    EXPECT_FALSE(ReadToc(memory_manager, /*toc_entries=*/4, &reader, &sizes,
                         &permutation));
    EXPECT_TRUE(reader.Close());
  }
  {
    BitReader reader(one_byte);
    EXPECT_FALSE(ReadGroupOffsets(memory_manager, /*toc_entries=*/4, &reader,
                                  &offsets, &sizes, &total_size));
    EXPECT_TRUE(reader.Close());
  }
}

}  // namespace
}  // namespace jxl
