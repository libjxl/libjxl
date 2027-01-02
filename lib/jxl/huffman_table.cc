// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/huffman_table.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "lib/jxl/ans_params.h"
#include "lib/jxl/base/span.h"

namespace jxl {

/* Returns reverse(reverse(key, len) + 1, len), where reverse(key, len) is the
   bit-wise reversal of the len least significant bits of key. */
static inline size_t GetNextKey(size_t key, size_t len) {
  size_t step = size_t{1} << (len - 1);
  while (key & step) {
    step >>= 1;
  }
  return (key & (step - 1)) + step;
}

/* Stores code in table[start], table[start + step], ... while index <
 * table_end. */
static inline bool ReplicateValue(Span<HuffmanCode> table, size_t start,
                                  size_t step, size_t table_end,
                                  HuffmanCode code) {
  if (step == 0 || start >= table_end || table_end > table.size()) return false;
  for (size_t idx = start; idx < table_end;) {
    table[idx] = code;
    if (step > table_end - idx) break;
    idx += step;
  }
  return true;
}

/* Returns the table width of the next 2nd level table. count is the histogram
   of bit lengths for the remaining symbols, len is the code length of the next
   processed symbol */
static inline size_t NextTableBitSize(Span<const uint16_t> count, size_t len,
                                      size_t root_bits) {
  size_t left = size_t{1} << (len - root_bits);
  while (len < PREFIX_MAX_BITS) {
    if (left <= count[len]) break;
    left -= count[len];
    ++len;
    left <<= 1;
  }
  return len - root_bits;
}

uint32_t BuildHuffmanTable(Span<HuffmanCode> root_table, int root_bits,
                           Span<const uint8_t> code_lengths,
                           Span<uint16_t> count) {
  if (root_bits < 1 || root_bits > PREFIX_MAX_BITS) return 0;
  const size_t root_bits_u = static_cast<size_t>(root_bits);
  if (code_lengths.size() > (size_t{1} << PREFIX_MAX_BITS)) return 0;
  if (count.size() <= PREFIX_MAX_BITS) return 0;

  const size_t root_size = size_t{1} << root_bits_u;
  if (root_table.size() < root_size) return 0;

  /* offsets in sorted table for each length */
  std::array<uint16_t, PREFIX_MAX_BITS + 1> offset = {};
  std::array<uint16_t, PREFIX_MAX_BITS + 1> bucket_end = {};
  size_t max_length = 1;

  /* generate offsets into sorted symbol table by code length */
  {
    size_t sum = 0;
    size_t left = 1;
    for (size_t len = 1; len <= PREFIX_MAX_BITS; ++len) {
      left <<= 1;
      if (count[len] > left) return 0;
      left -= count[len];
      if (sum > code_lengths.size()) return 0;
      offset[len] = static_cast<uint16_t>(sum);
      if (count[len]) {
        if (count[len] > code_lengths.size() - sum) return 0;
        sum += count[len];
        max_length = len;
      }
      bucket_end[len] = static_cast<uint16_t>(sum);
    }
    if (sum == 0 || (sum > 1 && left != 0)) return 0;
  }

  /* symbols sorted by code length */
  std::vector<uint16_t> sorted(code_lengths.size());

  /* sort symbols by length, by symbol order within each length */
  for (size_t symbol = 0; symbol < code_lengths.size(); ++symbol) {
    const uint8_t len = code_lengths[symbol];
    if (len != 0) {
      if (len > PREFIX_MAX_BITS || offset[len] >= bucket_end[len]) return 0;
      sorted[offset[len]++] = static_cast<uint16_t>(symbol);
    }
  }
  for (size_t len = 1; len <= PREFIX_MAX_BITS; ++len) {
    if (offset[len] != bucket_end[len]) return 0;
  }

  size_t table_offset = 0;
  size_t table_bits = root_bits_u;
  size_t table_size = size_t{1} << table_bits;
  size_t total_size = table_size;

  /* special case code with only one value */
  if (offset[PREFIX_MAX_BITS] == 1) {
    if (sorted.empty()) return 0;
    HuffmanCode code = {};
    code.bits = 0;
    code.value = sorted[0];
    for (size_t key = 0; key < total_size; ++key) {
      root_table[key] = code;
    }
    return static_cast<uint32_t>(total_size);
  }

  /* fill in root table */
  /* let's reduce the table size to a smaller size if possible, and */
  /* create the repetitions by copying if possible in the coming loop */
  if (table_bits > max_length) {
    table_bits = max_length;
    table_size = size_t{1} << table_bits;
  }
  size_t key = 0;
  size_t symbol = 0;
  HuffmanCode code = {};
  code.bits = 1;
  size_t step = 2;
  do {
    for (; count[code.bits] != 0; --count[code.bits]) {
      if (symbol >= sorted.size()) return 0;
      code.value = sorted[symbol++];
      if (!ReplicateValue(root_table, key, step, table_size, code)) return 0;
      key = GetNextKey(key, code.bits);
    }
    step <<= 1;
  } while (++code.bits <= table_bits);

  /* if root_bits != table_bits we only created one fraction of the */
  /* table, and we need to replicate it now. */
  while (total_size != table_size) {
    if (table_size > total_size - table_size) return 0;
    std::copy_n(root_table.begin(), table_size,
                root_table.begin() + table_size);
    table_size <<= 1;
  }

  /* fill in 2nd level tables and add pointers to root table */
  const size_t mask = total_size - 1;
  size_t low = std::numeric_limits<size_t>::max();
  for (size_t len = root_bits_u + 1, sub_step = 2; len <= max_length;
       ++len, sub_step <<= 1) {
    for (; count[len] != 0; --count[len]) {
      if ((key & mask) != low) {
        if (table_size > root_table.size() - table_offset) return 0;
        table_offset += table_size;
        table_bits = NextTableBitSize(
            Span<const uint16_t>(count.data(), count.size()), len, root_bits_u);
        if (table_bits > PREFIX_MAX_BITS - root_bits_u) return 0;
        table_size = size_t{1} << table_bits;
        if (table_size > root_table.size() - table_offset) return 0;
        total_size = table_offset + table_size;
        low = key & mask;
        if (table_offset < low ||
            table_offset - low > std::numeric_limits<uint16_t>::max()) {
          return 0;
        }
        root_table[low].bits = static_cast<uint8_t>(table_bits + root_bits_u);
        root_table[low].value = static_cast<uint16_t>(table_offset - low);
      }
      if (symbol >= sorted.size()) return 0;
      code.bits = static_cast<uint8_t>(len - root_bits_u);
      code.value = sorted[symbol++];
      const size_t sub_key = key >> root_bits_u;
      if (sub_key >= table_size) return 0;
      if (!ReplicateValue(root_table, table_offset + sub_key, sub_step,
                          table_offset + table_size, code)) {
        return 0;
      }
      key = GetNextKey(key, len);
    }
  }

  return static_cast<uint32_t>(total_size);
}

}  // namespace jxl
