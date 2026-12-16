// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/lehmer_code.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

template <typename PermutationT>
struct WorkingSet {
  explicit WorkingSet(size_t max_n)
      : padded_n(1ull << CeilLog2Nonzero(max_n + 1)),
        permutation(max_n),
        temp(padded_n),
        lehmer(max_n),
        decoded(max_n) {}

  size_t padded_n;
  std::vector<PermutationT> permutation;
  std::vector<uint32_t> temp;
  std::vector<LehmerT> lehmer;
  std::vector<PermutationT> decoded;
};

template <typename PermutationT>
void Roundtrip(uint32_t n, WorkingSet<PermutationT>* ws) {
  EXPECT_TRUE(n != 0);
  const size_t padded_n = 1ull << CeilLog2Nonzero(n);

  Rng rng(static_cast<uint64_t>(n) * 65537 + 13);

  // Ensure indices fit into PermutationT
  EXPECT_LE(n, 1ULL << (sizeof(PermutationT) * 8));

  std::iota(ws->permutation.begin(), ws->permutation.begin() + n, 0);

  // For various random permutations:
  for (size_t rep = 0; rep < 3; ++rep) {
    rng.Shuffle(ws->permutation.data(), n);

    // Must decode to the same permutation
    EXPECT_TRUE(
        ComputeLehmerCode(Span<const PermutationT>(ws->permutation.data(), n),
                          Span<uint32_t>(ws->temp.data(), n + 1),
                          Span<LehmerT>(ws->lehmer.data(), n)));
    memset(ws->temp.data(), 0, padded_n * 4);
    EXPECT_TRUE(DecodeLehmerCode(Span<const LehmerT>(ws->lehmer.data(), n),
                                 Span<uint32_t>(ws->temp.data(), padded_n),
                                 Span<PermutationT>(ws->decoded.data(), n)));

    for (size_t i = 0; i < n; ++i) {
      EXPECT_EQ(ws->permutation[i], ws->decoded[i]);
    }
  }
}

// Preallocates arrays and tests n = [begin, end).
template <typename PermutationT>
void RoundtripSizeRange(ThreadPool* pool, uint32_t begin, uint32_t end) {
  ASSERT_NE(0u, begin);  // n = 0 not allowed.
  std::vector<WorkingSet<PermutationT>> working_sets;

  const auto init = [&working_sets, end](const size_t num_threads) -> Status {
    for (size_t i = 0; i < num_threads; i++) {
      working_sets.emplace_back(end - 1);
    }
    return true;
  };
  const auto do_roundtrip = [&working_sets](const uint32_t n,
                                            const size_t thread) -> Status {
    Roundtrip(n, &working_sets[thread]);
    return true;
  };
  ASSERT_TRUE(RunOnPool(pool, begin, end, init, do_roundtrip, "lehmer test"));
}

TEST(LehmerCodeTest, TestRoundtrips) {
  test::ThreadPoolForTests pool(8);

  RoundtripSizeRange<uint16_t>(pool.get(), 1, 1026);

  // Ensures PermutationT can fit > 16 bit values.
  RoundtripSizeRange<uint32_t>(pool.get(), 65536, 65540);
}

TEST(LehmerCodeTest, RejectsInvalidComputeInputs) {
  std::vector<uint32_t> temp(8);
  std::vector<LehmerT> code(4);

  // Empty permutation.
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(),
                                 Span<uint32_t>(temp.data(), temp.size()),
                                 Span<LehmerT>()));

  // Mismatched code buffer size.
  const std::vector<uint32_t> valid = {2, 0, 3, 1};
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(valid),
                                 Span<uint32_t>(temp.data(), temp.size()),
                                 Span<LehmerT>(code.data(), 3)));

  // Scratch buffer must hold at least n + 1 elements.
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(valid),
                                 Span<uint32_t>(temp.data(), valid.size()),
                                 Span<LehmerT>(code.data(), code.size())));

  // Element out of range (>= n).
  const std::vector<uint32_t> out_of_range = {0, 1, 4, 2};
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(out_of_range),
                                 Span<uint32_t>(temp.data(), temp.size()),
                                 Span<LehmerT>(code.data(), code.size())));

  // Duplicate elements (both zero and non-zero).
  const std::vector<uint32_t> dup_zero = {0, 0, 1, 2};
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(dup_zero),
                                 Span<uint32_t>(temp.data(), temp.size()),
                                 Span<LehmerT>(code.data(), code.size())));

  const std::vector<uint32_t> dup_nonzero = {1, 1};
  std::vector<LehmerT> code2(2);
  EXPECT_FALSE(ComputeLehmerCode(Span<const uint32_t>(dup_nonzero),
                                 Span<uint32_t>(temp.data(), temp.size()),
                                 Span<LehmerT>(code2.data(), code2.size())));
}

TEST(LehmerCodeTest, RejectsInvalidDecodeInputs) {
  std::vector<uint32_t> temp(8);
  std::vector<uint32_t> perm(4);

  // Empty code.
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(),
                                Span<uint32_t>(temp.data(), temp.size()),
                                Span<uint32_t>()));

  // Mismatched output permutation buffer size.
  const std::vector<LehmerT> valid_code = {0, 0, 0, 0};
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(valid_code),
                                Span<uint32_t>(temp.data(), temp.size()),
                                Span<uint32_t>(perm.data(), 3)));

  // Undersized scratch buffer (needs 1 << CeilLog2Nonzero(5) == 8 elements).
  const std::vector<LehmerT> code5(5, 0);
  std::vector<uint32_t> perm5(5);
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(code5),
                                Span<uint32_t>(temp.data(), 7),
                                Span<uint32_t>(perm5.data(), perm5.size())));

  // Lehmer code element out of bounds (code[i] >= n - i).
  const std::vector<LehmerT> oob_code = {0, 3, 0, 0};
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(oob_code),
                                Span<uint32_t>(temp.data(), temp.size()),
                                Span<uint32_t>(perm.data(), perm.size())));

  // Near-UINT32_MAX element that would wrap an additive `code[i] + i < n`
  // check.
  const std::vector<LehmerT> wrap_code = {
      0, std::numeric_limits<LehmerT>::max(), 0, 0};
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(wrap_code),
                                Span<uint32_t>(temp.data(), temp.size()),
                                Span<uint32_t>(perm.data(), perm.size())));

  // Output type capacity check: 256 fits in uint8_t [0..255], 257 does not.
  const std::vector<LehmerT> code256(256, 0);
  std::vector<uint32_t> temp512(512);
  std::vector<uint8_t> perm256(256);
  EXPECT_TRUE(DecodeLehmerCode(Span<const LehmerT>(code256),
                               Span<uint32_t>(temp512.data(), temp512.size()),
                               Span<uint8_t>(perm256.data(), perm256.size())));

  const std::vector<LehmerT> code257(257, 0);
  std::vector<uint8_t> perm257(257);
  EXPECT_FALSE(DecodeLehmerCode(Span<const LehmerT>(code257),
                                Span<uint32_t>(temp512.data(), temp512.size()),
                                Span<uint8_t>(perm257.data(), perm257.size())));
}

}  // namespace
}  // namespace jxl
