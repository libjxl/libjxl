// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/memory_manager.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "lib/jxl/ans_params.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/huffman_table.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

TEST(BitReaderTest, ExtendsWithZeroes) {
  for (size_t size = 4; size < 32; ++size) {
    std::vector<uint8_t> data(size, 0xff);

    for (size_t n_bytes = 0; n_bytes < size; n_bytes++) {
      BitReader br(Bytes(data.data(), n_bytes));
      // Read all the bits
      for (size_t i = 0; i < n_bytes * kBitsPerByte; i++) {
        ASSERT_EQ(br.ReadBits(1), 1u) << "n_bytes=" << n_bytes << " i=" << i;
      }

      // PEEK more than the declared size - all will be zero. Cannot consume.
      for (size_t i = 0; i < BitReader::kMaxBitsPerCall; i++) {
        ASSERT_EQ(br.PeekBits(i), 0u)
            << "size=" << size << "n_bytes=" << n_bytes << " i=" << i;
      }

      EXPECT_TRUE(br.Close());
    }
  }
}

struct Symbol {
  uint32_t num_bits;
  uint32_t value;
};

// Reading from output gives the same values.
TEST(BitReaderTest, TestRoundTrip) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  test::ThreadPoolForTests pool(8);
  const auto do_test = [&memory_manager](const uint32_t task,
                                         size_t /* thread */) -> Status {
    constexpr size_t kMaxBits = 8000;
    BitWriter writer{memory_manager};
    std::vector<Symbol> symbols;
    symbols.reserve(1000);
    JXL_RETURN_IF_ERROR(
        writer.WithMaxBits(kMaxBits, LayerType::Header, nullptr, [&] {
          Rng rng(55537 + 129 * task);

          for (;;) {
            const uint32_t num_bits = rng.UniformU(1, 33);
            if (writer.BitsWritten() + num_bits > kMaxBits) break;
            const uint32_t value = rng.UniformU(0, 1ULL << num_bits);
            symbols.push_back({num_bits, value});
            writer.Write(num_bits, value);
          }

          writer.ZeroPadToByte();
          return true;
        }));
    BitReader reader(writer.GetSpan());
    for (const Symbol& s : symbols) {
      EXPECT_EQ(s.value, reader.ReadBits(s.num_bits));
    }
    JXL_RETURN_IF_ERROR(reader.Close());
    return true;
  };
  EXPECT_TRUE(RunOnPool(pool.get(), 0, 1000, ThreadPool::NoInit, do_test,
                        "TestTBitReaderRoundTrip"));
}

// SkipBits is the same as reading that many bits.
TEST(BitReaderTest, TestSkip) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  test::ThreadPoolForTests pool(8);
  const auto do_test = [&memory_manager](const uint32_t task,
                                         size_t /* thread */) -> Status {
    constexpr size_t kSize = 100;

    for (size_t skip = 0; skip < 128; ++skip) {
      BitWriter writer{memory_manager};
      AuxOut aux_out;
      JXL_RETURN_IF_ERROR(writer.WithMaxBits(
          kSize * kBitsPerByte, LayerType::Header, &aux_out, [&] {
            // Start with "task" 1-bits.
            for (size_t i = 0; i < task; ++i) {
              writer.Write(1, 1);
            }

            // Write 0-bits that we will skip over
            for (size_t i = 0; i < skip; ++i) {
              writer.Write(1, 0);
            }

            // Write terminator bits '101'
            writer.Write(3, 5);
            EXPECT_EQ(task + skip + 3, writer.BitsWritten());
            writer.ZeroPadToByte();
            return true;
          }));
      EXPECT_LT(aux_out.layer(LayerType::Header).total_bits, kSize * 8);

      Bytes bytes = writer.GetSpan();
      BitReader reader1(bytes);
      BitReader reader2(bytes);
      // Verify initial 1-bits
      for (size_t i = 0; i < task; ++i) {
        EXPECT_EQ(1u, reader1.ReadBits(1));
        EXPECT_EQ(1u, reader2.ReadBits(1));
      }

      // SkipBits or manually read "skip" bits
      reader1.SkipBits(skip);
      for (size_t i = 0; i < skip; ++i) {
        EXPECT_EQ(0u, reader2.ReadBits(1)) << " skip=" << skip << " i=" << i;
      }
      EXPECT_EQ(reader1.TotalBitsConsumed(), reader2.TotalBitsConsumed());

      // Ensure both readers see the terminator bits.
      EXPECT_EQ(5u, reader1.ReadBits(3));
      EXPECT_EQ(5u, reader2.ReadBits(3));

      JXL_RETURN_IF_ERROR(reader1.Close());
      JXL_RETURN_IF_ERROR(reader2.Close());
    }
    return true;
  };
  EXPECT_TRUE(
      RunOnPool(pool.get(), 0, 96, ThreadPool::NoInit, do_test, "TestSkip"));
}

// Verifies byte order and different groupings of bits.
TEST(BitReaderTest, TestOrder) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kMaxBits = 16;

  // u(1) - bits written into LSBs of first byte
  {
    BitWriter writer{memory_manager};
    ASSERT_TRUE(writer.WithMaxBits(kMaxBits, LayerType::Header, nullptr, [&] {
      for (size_t i = 0; i < 5; ++i) {
        writer.Write(1, 1);
      }
      for (size_t i = 0; i < 5; ++i) {
        writer.Write(1, 0);
      }
      for (size_t i = 0; i < 6; ++i) {
        writer.Write(1, 1);
      }

      writer.ZeroPadToByte();
      return true;
    }));
    BitReader reader(writer.GetSpan());
    EXPECT_EQ(0x1Fu, reader.ReadFixedBits<8>());
    EXPECT_EQ(0xFCu, reader.ReadFixedBits<8>());
    EXPECT_TRUE(reader.Close());
  }

  // u(8) - get bytes in the same order
  {
    BitWriter writer{memory_manager};
    ASSERT_TRUE(writer.WithMaxBits(kMaxBits, LayerType::Header, nullptr, [&] {
      writer.Write(8, 0xF8);
      writer.Write(8, 0x3F);

      writer.ZeroPadToByte();
      return true;
    }));
    BitReader reader(writer.GetSpan());
    EXPECT_EQ(0xF8u, reader.ReadFixedBits<8>());
    EXPECT_EQ(0x3Fu, reader.ReadFixedBits<8>());
    EXPECT_TRUE(reader.Close());
  }

  // u(16) - little-endian bytes
  {
    BitWriter writer{memory_manager};
    ASSERT_TRUE(writer.WithMaxBits(kMaxBits, LayerType::Header, nullptr, [&] {
      writer.Write(16, 0xF83F);

      writer.ZeroPadToByte();
      return true;
    }));
    BitReader reader(writer.GetSpan());
    EXPECT_EQ(0x3Fu, reader.ReadFixedBits<8>());
    EXPECT_EQ(0xF8u, reader.ReadFixedBits<8>());
    EXPECT_TRUE(reader.Close());
  }

  // Non-byte-aligned, mixed sizes
  {
    BitWriter writer{memory_manager};
    ASSERT_TRUE(writer.WithMaxBits(kMaxBits, LayerType::Header, nullptr, [&] {
      writer.Write(1, 1);
      writer.Write(3, 6);
      writer.Write(8, 0xDB);
      writer.Write(4, 8);

      writer.ZeroPadToByte();
      return true;
    }));
    BitReader reader(writer.GetSpan());
    EXPECT_EQ(0xBDu, reader.ReadFixedBits<8>());
    EXPECT_EQ(0x8Du, reader.ReadFixedBits<8>());
    EXPECT_TRUE(reader.Close());
  }
}

TEST(BitReaderTest, TotalCountersTest) {
  uint8_t buf[8] = {1, 2, 3, 4};
  BitReader reader(Bytes(buf, sizeof(buf)));

  EXPECT_EQ(sizeof(buf), reader.TotalBytes());
  EXPECT_EQ(0u, reader.TotalBitsConsumed());
  reader.ReadFixedBits<1>();
  EXPECT_EQ(1u, reader.TotalBitsConsumed());

  reader.ReadFixedBits<10>();
  EXPECT_EQ(11u, reader.TotalBitsConsumed());

  reader.ReadFixedBits<4>();
  EXPECT_EQ(15u, reader.TotalBitsConsumed());

  reader.ReadFixedBits<1>();
  EXPECT_EQ(16u, reader.TotalBitsConsumed());

  reader.ReadFixedBits<16>();
  EXPECT_EQ(32u, reader.TotalBitsConsumed());

  EXPECT_TRUE(reader.Close());
}

TEST(BitReaderTest, MoveTest) {
  uint8_t buf[8] = {1, 2, 3, 4};
  BitReader reader2;
  {
    BitReader reader1(Bytes(buf, sizeof(buf)));

    EXPECT_EQ(0u, reader1.TotalBitsConsumed());
    reader1.ReadFixedBits<16>();
    EXPECT_EQ(16u, reader1.TotalBitsConsumed());

    reader2 = std::move(reader1);
    // From this point reader1 is invalid, but can continue to access reader2
    // and we don't need to call Close() on reader1.
  }

  EXPECT_EQ(16u, reader2.TotalBitsConsumed());
  EXPECT_EQ(3U, reader2.ReadFixedBits<8>());
  EXPECT_EQ(24u, reader2.TotalBitsConsumed());

  EXPECT_TRUE(reader2.Close());
}

TEST(BitReaderTest, EmptyNullSpanDoesNotDereferenceNull) {
  BitReader reader(Bytes(nullptr, 0));
  EXPECT_EQ(0u, reader.TotalBytes());
  EXPECT_EQ(0u, reader.TotalBitsConsumed());
  EXPECT_EQ(0u, reader.PeekFixedBits<8>());
  EXPECT_TRUE(reader.AllReadsWithinBounds());
  EXPECT_EQ(0u, reader.ReadFixedBits<1>());
  EXPECT_FALSE(reader.AllReadsWithinBounds());
  EXPECT_TRUE(reader.Close());
}

TEST(BitReaderTest, ShortSpansUnderEightBytes) {
  const uint8_t bytes[7] = {0xA5, 0x5A, 0x3C, 0xC3, 0xF0, 0x0F, 0x99};
  // Non-null empty span must also be safe without forming bytes - 8.
  {
    BitReader reader(Bytes(bytes, 0));
    EXPECT_EQ(0u, reader.TotalBytes());
    EXPECT_TRUE(reader.AllReadsWithinBounds());
    reader.SkipBits(16);
    EXPECT_FALSE(reader.AllReadsWithinBounds());
    EXPECT_TRUE(reader.Close());
  }
  for (size_t len = 0; len <= sizeof(bytes); ++len) {
    BitReader reader(Bytes(len == 0 ? nullptr : bytes, len));
    EXPECT_EQ(len, reader.TotalBytes());
    for (size_t i = 0; i < len; ++i) {
      EXPECT_EQ(bytes[i], reader.ReadFixedBits<8>());
    }
    EXPECT_TRUE(reader.AllReadsWithinBounds());
    EXPECT_EQ(0u, reader.PeekFixedBits<16>());
    EXPECT_TRUE(reader.Close());
  }
}

TEST(HuffmanTableTest, RejectsUndersizedTableAndInvalidInputs) {
  // Single-symbol valid table requires at least (1 << root_bits) entries.
  std::vector<uint8_t> code_lengths = {1};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> counts = {};
  counts[1] = 1;
  std::vector<HuffmanCode> small_table(16);
  EXPECT_EQ(0u, BuildHuffmanTable(
                    Span<HuffmanCode>(small_table.data(), small_table.size()),
                    5, Span<const uint8_t>(code_lengths),
                    Span<uint16_t>(counts.data(), counts.size())));

  // Invalid root_bits (<= 0 or > PREFIX_MAX_BITS) must fail.
  std::vector<HuffmanCode> table(32);
  EXPECT_EQ(0u,
            BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()), 0,
                              Span<const uint8_t>(code_lengths),
                              Span<uint16_t>(counts.data(), counts.size())));
  EXPECT_EQ(0u, BuildHuffmanTable(
                    Span<HuffmanCode>(table.data(), table.size()),
                    PREFIX_MAX_BITS + 1, Span<const uint8_t>(code_lengths),
                    Span<uint16_t>(counts.data(), counts.size())));

  // Single-symbol length-15 code succeeds and fills the root table.
  std::vector<uint8_t> max_single = {PREFIX_MAX_BITS};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> max_single_counts = {};
  max_single_counts[PREFIX_MAX_BITS] = 1;
  EXPECT_EQ(16u,
            BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()), 4,
                              Span<const uint8_t>(max_single),
                              Span<uint16_t>(max_single_counts.data(),
                                             max_single_counts.size())));
  for (size_t i = 0; i < 16; ++i) {
    EXPECT_EQ(0u, table[i].bits);
    EXPECT_EQ(0u, table[i].value);
  }

  // Incomplete multi-symbol tree ({2, 2} covers only 1/2 of Kraft space) must
  // fail rather than leaving uninitialized table entries.
  std::vector<uint8_t> incomplete_lengths = {2, 2};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> incomplete_counts = {};
  incomplete_counts[2] = 2;
  EXPECT_EQ(0u, BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()),
                                  4, Span<const uint8_t>(incomplete_lengths),
                                  Span<uint16_t>(incomplete_counts.data(),
                                                 incomplete_counts.size())));

  // Out-of-range code length (> PREFIX_MAX_BITS) must fail.
  std::vector<uint8_t> bad_lengths = {PREFIX_MAX_BITS + 1};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> bad_counts = {};
  bad_counts[1] = 1;
  EXPECT_EQ(0u, BuildHuffmanTable(
                    Span<HuffmanCode>(table.data(), table.size()), 5,
                    Span<const uint8_t>(bad_lengths),
                    Span<uint16_t>(bad_counts.data(), bad_counts.size())));

  // 2-level table exceeding root_table capacity must return 0 without OOB.
  // Construct a complete prefix code with lengths {1, 2, 3, 4, 5, 6, 7, 8, 8}
  // using root_bits = 4: root table needs 16 entries plus a 2nd-level table of
  // 16 entries (32 total). Supplying only 20 entries must fail cleanly.
  std::vector<uint8_t> deep_lengths = {1, 2, 3, 4, 5, 6, 7, 8, 8};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> deep_counts = {};
  for (uint8_t l : deep_lengths) ++deep_counts[l];
  std::vector<HuffmanCode> undersized_2nd(20);
  EXPECT_EQ(0u,
            BuildHuffmanTable(
                Span<HuffmanCode>(undersized_2nd.data(), undersized_2nd.size()),
                4, Span<const uint8_t>(deep_lengths),
                Span<uint16_t>(deep_counts.data(), deep_counts.size())));

  // All-zero histogram must fail instead of returning uninitialized entries.
  std::vector<uint8_t> empty_lengths = {0, 0};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> zero_counts = {};
  EXPECT_EQ(0u, BuildHuffmanTable(
                    Span<HuffmanCode>(table.data(), table.size()), 4,
                    Span<const uint8_t>(empty_lengths),
                    Span<uint16_t>(zero_counts.data(), zero_counts.size())));

  // Over-subscribed histogram (3 codes of length 1) must fail.
  std::vector<uint8_t> oversub_lengths = {1, 1, 1};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> oversub_counts = {};
  oversub_counts[1] = 3;
  EXPECT_EQ(0u, BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()),
                                  4, Span<const uint8_t>(oversub_lengths),
                                  Span<uint16_t>(oversub_counts.data(),
                                                 oversub_counts.size())));

  // Mismatched count histogram vs code_lengths must fail.
  std::vector<uint8_t> mismatch_lengths = {1, 2, 2};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> mismatch_counts = {};
  mismatch_counts[1] = 2;
  mismatch_counts[2] = 1;
  EXPECT_EQ(0u, BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()),
                                  4, Span<const uint8_t>(mismatch_lengths),
                                  Span<uint16_t>(mismatch_counts.data(),
                                                 mismatch_counts.size())));

  // Re-initialize counts (BuildHuffmanTable mutates count) and verify
  // sufficient capacity succeeds, returns exact size 32, and populates both
  // 1st-level and 2nd-level lookup entries accurately.
  deep_counts.fill(0);
  for (uint8_t l : deep_lengths) ++deep_counts[l];
  std::vector<HuffmanCode> exact_2nd(32);
  EXPECT_EQ(32u, BuildHuffmanTable(
                     Span<HuffmanCode>(exact_2nd.data(), exact_2nd.size()), 4,
                     Span<const uint8_t>(deep_lengths),
                     Span<uint16_t>(deep_counts.data(), deep_counts.size())));

  // Canonical reversed bit prefixes for lengths {1, 2, 3, 4, 5, 6, 7, 8, 8}:
  // sym 0: 0b0 (len 1), sym 1: 0b01 (len 2), sym 2: 0b011 (len 3),
  // sym 3: 0b0111 (len 4), and 0b1111 points to the 2nd-level table where
  // sym 4..8 have sub-codes 0b0, 0b01, 0b011, 0b0111, 0b1111.
  for (uint32_t bits = 0; bits < 256; ++bits) {
    const HuffmanCode* entry = &exact_2nd[bits & 0xF];
    uint32_t total_bits = entry->bits;
    if (total_bits > 4) {
      const uint32_t sub_bits = total_bits - 4;
      entry += entry->value + ((bits >> 4) & ((1u << sub_bits) - 1));
      total_bits = 4 + entry->bits;
    }
    // Count trailing 1-bits (capped at 8) to determine the expected symbol.
    uint32_t expected_sym = 0;
    while (expected_sym < 8 && ((bits >> expected_sym) & 1u) != 0) {
      ++expected_sym;
    }
    EXPECT_EQ(expected_sym, entry->value) << "bits=" << bits;
    EXPECT_EQ(deep_lengths[expected_sym], total_bits) << "bits=" << bits;
  }
}

}  // namespace
}  // namespace jxl
