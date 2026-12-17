// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/base/common.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "lib/jxl/testing.h"

namespace jxl {
namespace {

// These tests pin the numerical contract of the checked-arithmetic helpers:
// the returned verdict and, on success, the computed value. The value written
// to the output argument when a helper reports overflow is deliberately not
// asserted; callers must not rely on it.

constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();

template <typename U>
void CheckSafeAddBoundaries() {
  constexpr U kMax = std::numeric_limits<U>::max();
  U sum = 0;

  EXPECT_TRUE(SafeAdd<U>(0, 0, sum));
  EXPECT_EQ(static_cast<U>(0), sum);

  EXPECT_TRUE(SafeAdd<U>(kMax, 0, sum));
  EXPECT_EQ(kMax, sum);
  EXPECT_TRUE(SafeAdd<U>(0, kMax, sum));
  EXPECT_EQ(kMax, sum);

  // Largest representable sum.
  EXPECT_TRUE(SafeAdd<U>(kMax - 1, 1, sum));
  EXPECT_EQ(kMax, sum);
  EXPECT_TRUE(SafeAdd<U>(kMax / 2, kMax / 2 + 1, sum));
  EXPECT_EQ(kMax, sum);

  // One past it, in either argument order.
  EXPECT_FALSE(SafeAdd<U>(kMax, 1, sum));
  EXPECT_FALSE(SafeAdd<U>(1, kMax, sum));
  EXPECT_FALSE(SafeAdd<U>(kMax / 2 + 1, kMax / 2 + 1, sum));
  EXPECT_FALSE(SafeAdd<U>(kMax, kMax, sum));
}

TEST(CommonTest, SafeAddSize) { CheckSafeAddBoundaries<size_t>(); }
TEST(CommonTest, SafeAddUint64) { CheckSafeAddBoundaries<uint64_t>(); }
TEST(CommonTest, SafeAddUint32) { CheckSafeAddBoundaries<uint32_t>(); }

// For types narrower than int, `a + b` is computed after integer promotion and
// then narrowed when stored; overflow must still be reported.
TEST(CommonTest, SafeAddUint16) { CheckSafeAddBoundaries<uint16_t>(); }
TEST(CommonTest, SafeAddUint8) { CheckSafeAddBoundaries<uint8_t>(); }

TEST(CommonTest, SafeMulZeroOperand) {
  size_t product = 1234;
  EXPECT_TRUE(SafeMul(0, kMaxSize, product));
  EXPECT_EQ(0u, product);

  product = 1234;
  EXPECT_TRUE(SafeMul(kMaxSize, 0, product));
  EXPECT_EQ(0u, product);

  product = 1234;
  EXPECT_TRUE(SafeMul(0, 0, product));
  EXPECT_EQ(0u, product);
}

TEST(CommonTest, SafeMulIdentity) {
  size_t product = 0;
  EXPECT_TRUE(SafeMul(1, kMaxSize, product));
  EXPECT_EQ(kMaxSize, product);
  EXPECT_TRUE(SafeMul(kMaxSize, 1, product));
  EXPECT_EQ(kMaxSize, product);
}

TEST(CommonTest, SafeMulSmallValues) {
  size_t product = 0;
  EXPECT_TRUE(SafeMul(6, 7, product));
  EXPECT_EQ(42u, product);
}

// Boundaries are derived from the width of size_t so the test is meaningful on
// both 32-bit and 64-bit targets.
TEST(CommonTest, SafeMulBoundaries) {
  size_t product = 0;

  // kMaxSize = 2^N - 1 is divisible by 3 for even N.
  EXPECT_TRUE(SafeMul(3, kMaxSize / 3, product));
  EXPECT_EQ(kMaxSize, product);
  EXPECT_FALSE(SafeMul(3, kMaxSize / 3 + 1, product));
  EXPECT_FALSE(SafeMul(kMaxSize / 3 + 1, 3, product));

  EXPECT_TRUE(SafeMul(2, kMaxSize / 2, product));
  EXPECT_EQ(kMaxSize - 1, product);
  EXPECT_FALSE(SafeMul(2, kMaxSize / 2 + 1, product));
  EXPECT_FALSE(SafeMul(kMaxSize / 2 + 1, 2, product));

  // h = 2^(N/2): (h - 1) * (h + 1) = 2^N - 1 fits, h * h = 2^N does not.
  const size_t h = static_cast<size_t>(1)
                   << (std::numeric_limits<size_t>::digits / 2);
  EXPECT_TRUE(SafeMul(h - 1, h + 1, product));
  EXPECT_EQ(kMaxSize, product);
  EXPECT_FALSE(SafeMul(h, h, product));

  EXPECT_FALSE(SafeMul(kMaxSize, kMaxSize, product));
}

// Documented: `align <= 1` means no rounding.
TEST(CommonTest, SafeRoundUpToTrivialAlignment) {
  for (size_t align : {static_cast<size_t>(0), static_cast<size_t>(1)}) {
    size_t result = 1234;
    EXPECT_TRUE(SafeRoundUpTo(17, align, result));
    EXPECT_EQ(17u, result);
    EXPECT_TRUE(SafeRoundUpTo(0, align, result));
    EXPECT_EQ(0u, result);
    EXPECT_TRUE(SafeRoundUpTo(kMaxSize, align, result));
    EXPECT_EQ(kMaxSize, result);
  }
}

TEST(CommonTest, SafeRoundUpToAlreadyAligned) {
  size_t result = 1234;
  EXPECT_TRUE(SafeRoundUpTo(0, 16, result));
  EXPECT_EQ(0u, result);
  EXPECT_TRUE(SafeRoundUpTo(64, 16, result));
  EXPECT_EQ(64u, result);
  EXPECT_TRUE(SafeRoundUpTo(kMaxSize, kMaxSize, result));
  EXPECT_EQ(kMaxSize, result);
}

TEST(CommonTest, SafeRoundUpToRoundsUp) {
  size_t result = 0;
  EXPECT_TRUE(SafeRoundUpTo(1, 16, result));
  EXPECT_EQ(16u, result);
  EXPECT_TRUE(SafeRoundUpTo(17, 16, result));
  EXPECT_EQ(32u, result);
  // Any alignment works, not only powers of two.
  EXPECT_TRUE(SafeRoundUpTo(10, 3, result));
  EXPECT_EQ(12u, result);
  EXPECT_TRUE(SafeRoundUpTo(1, 7, result));
  EXPECT_EQ(7u, result);
}

// Agrees with the unchecked RoundUpTo wherever the latter does not overflow.
TEST(CommonTest, SafeRoundUpToMatchesRoundUpTo) {
  for (size_t align = 1; align <= 17; ++align) {
    for (size_t what = 0; what <= 64; ++what) {
      size_t result = 0;
      ASSERT_TRUE(SafeRoundUpTo(what, align, result));
      EXPECT_EQ(RoundUpTo(what, align), result)
          << "what=" << what << " align=" << align;
    }
  }
}

TEST(CommonTest, SafeRoundUpToNearMax) {
  size_t result = 0;

  // kMaxSize = 2^N - 1, so the largest multiple of 16 is kMaxSize - 15.
  const size_t last_multiple_of_16 = kMaxSize - 15;
  EXPECT_TRUE(SafeRoundUpTo(last_multiple_of_16, 16, result));
  EXPECT_EQ(last_multiple_of_16, result);
  EXPECT_TRUE(SafeRoundUpTo(last_multiple_of_16 - 1, 16, result));
  EXPECT_EQ(last_multiple_of_16, result);
  EXPECT_FALSE(SafeRoundUpTo(last_multiple_of_16 + 1, 16, result));
  EXPECT_FALSE(SafeRoundUpTo(kMaxSize, 16, result));

  // kMaxSize is odd, so rounding it to an even alignment cannot fit.
  EXPECT_FALSE(SafeRoundUpTo(kMaxSize, 2, result));

  EXPECT_TRUE(SafeRoundUpTo(kMaxSize - 1, kMaxSize, result));
  EXPECT_EQ(kMaxSize, result);
  EXPECT_TRUE(SafeRoundUpTo(1, kMaxSize, result));
  EXPECT_EQ(kMaxSize, result);
  EXPECT_FALSE(SafeRoundUpTo(kMaxSize, kMaxSize - 1, result));
}

}  // namespace
}  // namespace jxl
