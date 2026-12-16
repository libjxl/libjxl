// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_LEHMER_CODE_H_
#define LIB_JXL_LEHMER_CODE_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"

namespace jxl {

// Permutation <=> factorial base representation (Lehmer code).

using LehmerT = uint32_t;

// Maximum supported permutation length:
// - On 32-bit platforms, `padded_n = 1 << CeilLog2Nonzero(n)` and
//   `2 * padded_n` must not overflow `size_t` during Fenwick updates.
// - On 64-bit platforms, `padded_n` must fit in `uint32_t` (stored in `temp`)
//   and `code[i] + 1` must fit in `uint32_t`.
constexpr size_t kMaxLehmerN =
    (sizeof(size_t) <= 4) ? (size_t{1} << 30) : (size_t{1} << 31);

template <typename T>
constexpr T ValueOfLowest1Bit(T t) {
  static_assert(std::is_unsigned<T>::value,
                "ValueOfLowest1Bit requires an unsigned integer type");
  return static_cast<T>(t & (static_cast<T>(~t) + static_cast<T>(1)));
}

// Computes the Lehmer (factorial basis) code of permutation, an array of n
// unique indices in [0..n), and stores it in code[0..n). N*logN time.
// temp must have at least n + 1 elements but need not be initialized.
template <typename PermutationT>
Status ComputeLehmerCode(Span<const PermutationT> permutation,
                         Span<uint32_t> temp, Span<LehmerT> code) {
  static_assert(std::is_unsigned<PermutationT>::value,
                "PermutationT must be an unsigned integer type");
  const size_t n = permutation.size();
  if (n == 0) {
    return JXL_FAILURE("Empty permutation");
  }
  if (code.size() != n) {
    return JXL_FAILURE("Mismatched Lehmer code buffer size");
  }
  if (n > kMaxLehmerN) {
    return JXL_FAILURE("Permutation size too large");
  }
  if (temp.size() <= n) {
    return JXL_FAILURE("Insufficient scratch buffer for ComputeLehmerCode");
  }

  for (size_t idx = 0; idx <= n; ++idx) {
    temp[idx] = 0;
  }

  for (size_t idx = 0; idx < n; ++idx) {
    const PermutationT s = permutation[idx];
    if (s >= n) {
      return JXL_FAILURE("Permutation element out of range");
    }

    const size_t pos = static_cast<size_t>(s) + 1;
    // Detect duplicate elements via single-element Fenwick query.
    uint32_t seen_count = temp[pos];
    const size_t parent = pos & (pos - 1);
    for (size_t j = pos - 1; j != parent; j &= j - 1) {
      seen_count -= temp[j];
    }
    if (seen_count != 0) {
      return JXL_FAILURE("Duplicate element in permutation");
    }

    // Compute sum in Fenwick tree.
    uint32_t penalty = 0;
    size_t i = pos;
    while (i != 0) {
      penalty += temp[i];
      i &= i - 1;  // clear lowest bit
    }
    if (s < penalty || static_cast<size_t>(s - penalty) >= n - idx) {
      return JXL_FAILURE("Invalid permutation");
    }
    code[idx] = static_cast<LehmerT>(s - penalty);
    i = pos;
    // Add operation in Fenwick tree.
    while (i <= n) {
      temp[i] += 1;
      i += ValueOfLowest1Bit(i);
    }
  }
  return true;
}

// Decodes the Lehmer code in code[0..n) into permutation[0..n).
// temp must have at least 1 << CeilLog2Nonzero(n) elements but need not be
// initialized.
template <typename PermutationT>
Status DecodeLehmerCode(Span<const LehmerT> code, Span<uint32_t> temp,
                        Span<PermutationT> permutation) {
  static_assert(std::is_unsigned<PermutationT>::value,
                "PermutationT must be an unsigned integer type");
  const size_t n = code.size();
  if (n == 0) {
    return JXL_FAILURE("Empty Lehmer code");
  }
  if (permutation.size() != n) {
    return JXL_FAILURE("Mismatched permutation buffer size");
  }
  if (n > kMaxLehmerN ||
      n - 1 > static_cast<size_t>(std::numeric_limits<PermutationT>::max())) {
    return JXL_FAILURE("Permutation size too large");
  }
  const size_t log2n = CeilLog2Nonzero(n);
  const size_t padded_n = size_t{1} << log2n;
  if (temp.size() < padded_n) {
    return JXL_FAILURE("Insufficient scratch buffer for DecodeLehmerCode");
  }

  for (size_t i = 0; i < padded_n; i++) {
    temp[i] = static_cast<uint32_t>(ValueOfLowest1Bit(i + 1));
  }

  for (size_t i = 0; i < n; i++) {
    if (code[i] >= n - i) {
      return JXL_FAILURE("Invalid Lehmer code");
    }
    uint32_t rank = code[i] + 1;

    // Extract i-th unused element via implicit order-statistics tree.
    size_t bit = padded_n;
    size_t next = 0;
    for (size_t b = 0; b <= log2n; b++) {
      const size_t cand = next + bit;
      JXL_ENSURE(cand >= 1 && cand <= padded_n);
      bit >>= 1;
      if (temp[cand - 1] < rank) {
        next = cand;
        rank -= temp[cand - 1];
      }
    }

    if (next >= n) {
      return JXL_FAILURE("Invalid Lehmer code");
    }
    permutation[i] = static_cast<PermutationT>(next);

    // Mark as used.
    next += 1;
    while (next <= padded_n) {
      temp[next - 1] -= 1;
      next += ValueOfLowest1Bit(next);
    }
  }
  return true;
}

}  // namespace jxl

#endif  // LIB_JXL_LEHMER_CODE_H_
