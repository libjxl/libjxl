// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/coeff_order.h"

#include <jxl/memory_manager.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>  // iota
#include <utility>
#include <vector>

#include "lib/jxl/ac_strategy.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/coeff_order_fwd.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_ans.h"
#include "lib/jxl/enc_ans_params.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_coeff_order.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

void RoundtripPermutation(Span<const coeff_order_t> perm,
                          Span<coeff_order_t> out, size_t* size,
                          size_t skip = 0) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      EncodePermutation(perm, skip, &writer, LayerType::Header, nullptr));
  writer.ZeroPadToByte();
  Status status = true;
  Bytes bytes = writer.GetSpan();
  {
    BitReader reader(bytes);
    BitReaderScopedCloser closer(reader, status);
    ASSERT_TRUE(DecodePermutation(memory_manager, skip, out, &reader));
  }
  ASSERT_TRUE(status);
  *size = bytes.size();
}

enum Permutation { kIdentity, kFewSwaps, kFewSlides, kRandom };

constexpr size_t kSwaps = 32;

void TestPermutation(Permutation kind, size_t len) {
  std::vector<coeff_order_t> perm(len);
  std::iota(perm.begin(), perm.end(), 0);
  Rng rng(0);
  if (kind == kFewSwaps) {
    for (size_t i = 0; i < kSwaps; i++) {
      size_t a = rng.UniformU(0, len - 1);
      size_t b = rng.UniformU(0, len - 1);
      std::swap(perm[a], perm[b]);
    }
  }
  if (kind == kFewSlides) {
    for (size_t i = 0; i < kSwaps; i++) {
      size_t a = rng.UniformU(0, len - 1);
      size_t b = rng.UniformU(0, len - 1);
      size_t from = std::min(a, b);
      size_t to = std::max(a, b);
      size_t start = perm[from];
      for (size_t j = from; j < to; j++) {
        perm[j] = perm[j + 1];
      }
      perm[to] = start;
    }
  }
  if (kind == kRandom) {
    rng.Shuffle(perm.data(), perm.size());
  }
  std::vector<coeff_order_t> out(len);
  size_t size = 0;
  RoundtripPermutation(Span<const coeff_order_t>(perm),
                       Span<coeff_order_t>(out.data(), out.size()), &size);
  for (size_t idx = 0; idx < len; idx++) {
    EXPECT_EQ(perm[idx], out[idx]);
  }
  printf("Encoded size: %" PRIuS "\n", size);
}

TEST(CoeffOrderTest, IdentitySmall) { TestPermutation(kIdentity, 256); }
TEST(CoeffOrderTest, FewSlidesSmall) { TestPermutation(kFewSlides, 256); }
TEST(CoeffOrderTest, FewSwapsSmall) { TestPermutation(kFewSwaps, 256); }
TEST(CoeffOrderTest, RandomSmall) { TestPermutation(kRandom, 256); }

TEST(CoeffOrderTest, IdentityMedium) { TestPermutation(kIdentity, 1 << 12); }
TEST(CoeffOrderTest, FewSlidesMedium) { TestPermutation(kFewSlides, 1 << 12); }
TEST(CoeffOrderTest, FewSwapsMedium) { TestPermutation(kFewSwaps, 1 << 12); }
TEST(CoeffOrderTest, RandomMedium) { TestPermutation(kRandom, 1 << 12); }

TEST(CoeffOrderTest, IdentityBig) { TestPermutation(kIdentity, 1 << 16); }
TEST(CoeffOrderTest, FewSlidesBig) { TestPermutation(kFewSlides, 1 << 16); }
TEST(CoeffOrderTest, FewSwapsBig) { TestPermutation(kFewSwaps, 1 << 16); }
TEST(CoeffOrderTest, RandomBig) { TestPermutation(kRandom, 1 << 16); }

TEST(CoeffOrderTest, NonZeroSkipRoundtrip) {
  constexpr size_t kLen = 256;
  constexpr size_t kSkip = 4;
  std::vector<coeff_order_t> perm(kLen);
  std::iota(perm.begin(), perm.end(), 0);
  Rng rng(42);
  // Leave the first kSkip elements fixed (as required by skip).
  rng.Shuffle(perm.data() + kSkip, kLen - kSkip);
  std::vector<coeff_order_t> out(kLen);
  size_t size = 0;
  RoundtripPermutation(Span<const coeff_order_t>(perm),
                       Span<coeff_order_t>(out.data(), out.size()), &size,
                       kSkip);
  EXPECT_EQ(perm, out);
}

// Regression test: encoding a delta of UINT32_MAX with skip > 0 used to wrap
// `uint32_t end = ReadHybridUint(...) + skip` past 2^32 to `< size`, silently
// bypassing the `end > size` bounds check.
TEST(CoeffOrderTest, RejectsWrappedEndDelta) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kSize = 64;
  constexpr size_t kSkip = 1;
  std::vector<std::vector<Token>> tokens(1);
  tokens[0].emplace_back(CoeffOrderContext(kSize),
                         std::numeric_limits<uint32_t>::max());

  BitWriter writer{memory_manager};
  EntropyEncodingData codes;
  ASSERT_TRUE(BuildAndEncodeHistograms(memory_manager, HistogramParams(),
                                       kPermutationContexts, tokens, &codes,
                                       &writer, LayerType::Header, nullptr)
                  .ok());
  ASSERT_TRUE(
      WriteTokens(tokens[0], codes, 0, &writer, LayerType::Header, nullptr));
  writer.ZeroPadToByte();

  std::vector<coeff_order_t> out(kSize);
  Status status = true;
  {
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodePermutation(memory_manager, kSkip,
                                   Span<coeff_order_t>(out.data(), out.size()),
                                   &reader));
  }
}

TEST(CoeffOrderTest, RejectsInvalidPermutationParams) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  std::vector<coeff_order_t> perm(16);
  std::iota(perm.begin(), perm.end(), 0);
  BitWriter writer{memory_manager};
  ASSERT_TRUE(EncodePermutation(Span<const coeff_order_t>(perm), /*skip=*/0,
                                &writer, LayerType::Header, nullptr));
  writer.ZeroPadToByte();

  // Empty output span.
  {
    Status status = true;
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodePermutation(memory_manager, /*skip=*/0,
                                   Span<coeff_order_t>(), &reader));
  }

  // skip > order.size().
  {
    std::vector<coeff_order_t> out(16);
    Status status = true;
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodePermutation(memory_manager, /*skip=*/17,
                                   Span<coeff_order_t>(out.data(), out.size()),
                                   &reader));
  }
}

TEST(CoeffOrderTest, DecodeCoeffOrdersBoundsChecks) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();

  // Empty order span with no used AC strategies and no custom orders succeeds.
  {
    const std::vector<uint8_t> empty_bytes(4, 0);
    Status status = true;
    BitReader reader(empty_bytes);
    BitReaderScopedCloser closer(reader, status);
    EXPECT_TRUE(DecodeCoeffOrders(memory_manager, /*used_orders=*/0,
                                  /*used_acs=*/0, Span<coeff_order_t>(),
                                  &reader));
    EXPECT_TRUE(status);
  }

  // Out-of-range used_orders bitmask (>= 1 << kNumOrders) is rejected.
  {
    const std::vector<uint8_t> empty_bytes(4, 0);
    std::vector<coeff_order_t> orders(kCoeffOrderMaxSize);
    Status status = true;
    BitReader reader(empty_bytes);
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodeCoeffOrders(
        memory_manager, static_cast<uint16_t>(1u << kNumOrders),
        /*used_acs=*/1u, Span<coeff_order_t>(orders.data(), orders.size()),
        &reader));
    EXPECT_EQ(reader.TotalBitsConsumed(), 0u);
  }

  // Undersized output span on the default natural-order copy path (DCT8 needs
  // 3 * 64 = 192 entries) is rejected cleanly instead of overflowing.
  {
    const std::vector<uint8_t> empty_bytes(4, 0);
    std::vector<coeff_order_t> too_small(3 * kDCTBlockSize - 1);
    Status status = true;
    BitReader reader(empty_bytes);
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodeCoeffOrders(
        memory_manager, /*used_orders=*/0, /*used_acs=*/1u,
        Span<coeff_order_t>(too_small.data(), too_small.size()), &reader));
  }

  // Encode a valid custom DCT8 coefficient order and verify both exact-size
  // decoding and undersized-buffer rejection.
  std::vector<coeff_order_t> enc_orders(kCoeffOrderMaxSize, 0);
  AcStrategy dct8 = AcStrategy::FromRawStrategy(0);
  std::vector<coeff_order_t> natural(kDCTBlockSize);
  dct8.ComputeNaturalCoeffOrder(natural.data());
  for (size_t c = 0; c < 3; ++c) {
    size_t offset = CoeffOrderOffset(0, c);
    for (size_t k = 0; k < kDCTBlockSize; ++k) {
      enc_orders[offset + k] = natural[k];
    }
    std::swap(enc_orders[offset + 1], enc_orders[offset + 2]);
  }
  BitWriter writer{memory_manager};
  ASSERT_TRUE(EncodeCoeffOrders(/*used_orders=*/1u, enc_orders.data(), &writer,
                                LayerType::Header, nullptr));
  writer.ZeroPadToByte();

  // Exact-sized buffer (3 * 64 entries) decodes and matches.
  {
    std::vector<coeff_order_t> dec_orders(3 * kDCTBlockSize, 0);
    Status status = true;
    {
      BitReader reader(writer.GetSpan());
      BitReaderScopedCloser closer(reader, status);
      ASSERT_TRUE(DecodeCoeffOrders(
          memory_manager, /*used_orders=*/1u, /*used_acs=*/1u,
          Span<coeff_order_t>(dec_orders.data(), dec_orders.size()), &reader));
    }
    EXPECT_TRUE(status);
    for (size_t i = 0; i < dec_orders.size(); ++i) {
      EXPECT_EQ(enc_orders[i], dec_orders[i]);
    }
  }

  // Undersized buffer on the custom-order decode path is rejected cleanly.
  {
    std::vector<coeff_order_t> too_small(3 * kDCTBlockSize - 1, 0);
    Status status = true;
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    EXPECT_FALSE(DecodeCoeffOrders(
        memory_manager, /*used_orders=*/1u, /*used_acs=*/1u,
        Span<coeff_order_t>(too_small.data(), too_small.size()), &reader));
  }
}

}  // namespace
}  // namespace jxl
