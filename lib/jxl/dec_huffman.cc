// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/dec_huffman.h"

#include <jxl/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/ans_params.h"
#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/huffman_table.h"

namespace jxl {

static const size_t kCodeLengthCodes = 18;
static const std::array<uint8_t, kCodeLengthCodes> kCodeLengthCodeOrder = {{
    1,
    2,
    3,
    4,
    0,
    5,
    17,
    6,
    16,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
}};
static const uint8_t kDefaultCodeLength = 8;
static const uint8_t kCodeLengthRepeatCode = 16;

namespace {

JXL_BOOL ReadHuffmanCodeLengths(Span<const uint8_t> code_length_code_lengths,
                                Span<uint8_t> code_lengths, BitReader* br) {
  size_t symbol = 0;
  uint8_t prev_code_len = kDefaultCodeLength;
  int repeat = 0;
  uint8_t repeat_code_len = 0;
  int space = 32768;
  std::array<HuffmanCode, 32> table = {};

  std::array<uint16_t, PREFIX_MAX_BITS + 1> counts = {};
  for (size_t i = 0; i < code_length_code_lengths.size(); ++i) {
    if (code_length_code_lengths[i] >= counts.size()) {
      return JXL_FALSE;
    }
    ++counts[code_length_code_lengths[i]];
  }
  if (!BuildHuffmanTable(Span<HuffmanCode>(table.data(), table.size()), 5,
                         code_length_code_lengths,
                         Span<uint16_t>(counts.data(), counts.size()))) {
    return JXL_FALSE;
  }

  while (symbol < code_lengths.size() && space > 0) {
    br->Refill();
    const HuffmanCode& entry = table[br->PeekFixedBits<5>()];
    br->Consume(entry.bits);
    const uint8_t code_len = static_cast<uint8_t>(entry.value);
    if (code_len < kCodeLengthRepeatCode) {
      repeat = 0;
      code_lengths[symbol++] = code_len;
      if (code_len != 0) {
        prev_code_len = code_len;
        space -= 32768u >> code_len;
      }
    } else {
      const int extra_bits = code_len - 14;
      int old_repeat;
      int repeat_delta;
      uint8_t new_len = 0;
      if (code_len == kCodeLengthRepeatCode) {
        new_len = prev_code_len;
      }
      if (repeat_code_len != new_len) {
        repeat = 0;
        repeat_code_len = new_len;
      }
      old_repeat = repeat;
      if (repeat > 0) {
        repeat -= 2;
        repeat <<= extra_bits;
      }
      repeat += static_cast<int>(br->ReadBits(extra_bits) + 3);
      repeat_delta = repeat - old_repeat;
      if (repeat_delta < 0 ||
          static_cast<size_t>(repeat_delta) > code_lengths.size() - symbol) {
        return JXL_FALSE;
      }
      std::fill_n(code_lengths.begin() + symbol,
                  static_cast<size_t>(repeat_delta), repeat_code_len);
      symbol += static_cast<size_t>(repeat_delta);
      if (repeat_code_len != 0) {
        space -= repeat_delta << (15 - repeat_code_len);
      }
    }
  }
  if (space != 0) {
    return JXL_FALSE;
  }
  std::fill(code_lengths.begin() + symbol, code_lengths.end(), 0);
  return JXL_TRUE;
}

JXL_INLINE bool ReadSimpleCode(size_t alphabet_size, BitReader* br,
                               Span<HuffmanCode> table) {
  const size_t goal_size = size_t{1} << kHuffmanTableBits;
  if (table.size() < goal_size) return false;

  size_t max_bits =
      (alphabet_size > 1u) ? FloorLog2Nonzero(alphabet_size - 1u) + 1 : 0;

  size_t num_symbols = br->ReadFixedBits<2>() + 1;

  std::array<uint16_t, 4> symbols = {};
  for (size_t i = 0; i < num_symbols; ++i) {
    uint16_t symbol = static_cast<uint16_t>(br->ReadBits(max_bits));
    if (symbol >= alphabet_size) {
      return false;
    }
    symbols[i] = symbol;
  }

  for (size_t i = 0; i < num_symbols - 1; ++i) {
    for (size_t j = i + 1; j < num_symbols; ++j) {
      if (symbols[i] == symbols[j]) return false;
    }
  }

  // 4 symbols have an option to encode.
  if (num_symbols == 4) num_symbols += br->ReadFixedBits<1>();

  const auto swap_symbols = [&symbols](size_t i, size_t j) {
    uint16_t t = symbols[j];
    symbols[j] = symbols[i];
    symbols[i] = t;
  };

  size_t table_size = 1;
  switch (num_symbols) {
    case 1:
      table[0] = {0, symbols[0]};
      break;
    case 2:
      if (symbols[0] > symbols[1]) swap_symbols(0, 1);
      table[0] = {1, symbols[0]};
      table[1] = {1, symbols[1]};
      table_size = 2;
      break;
    case 3:
      if (symbols[1] > symbols[2]) swap_symbols(1, 2);
      table[0] = {1, symbols[0]};
      table[2] = {1, symbols[0]};
      table[1] = {2, symbols[1]};
      table[3] = {2, symbols[2]};
      table_size = 4;
      break;
    case 4: {
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = i + 1; j < 4; ++j) {
          if (symbols[i] > symbols[j]) swap_symbols(i, j);
        }
      }
      table[0] = {2, symbols[0]};
      table[2] = {2, symbols[1]};
      table[1] = {2, symbols[2]};
      table[3] = {2, symbols[3]};
      table_size = 4;
      break;
    }
    case 5: {
      if (symbols[2] > symbols[3]) swap_symbols(2, 3);
      table[0] = {1, symbols[0]};
      table[1] = {2, symbols[1]};
      table[2] = {1, symbols[0]};
      table[3] = {3, symbols[2]};
      table[4] = {1, symbols[0]};
      table[5] = {2, symbols[1]};
      table[6] = {1, symbols[0]};
      table[7] = {3, symbols[3]};
      table_size = 8;
      break;
    }
    default: {
      // Unreachable.
      return false;
    }
  }

  while (table_size != goal_size) {
    std::copy_n(table.begin(), table_size, table.begin() + table_size);
    table_size <<= 1;
  }

  return true;
}

}  // namespace

bool HuffmanDecodingData::ReadFromBitStream(size_t alphabet_size,
                                            BitReader* br) {
  if (alphabet_size == 0 || alphabet_size > (size_t{1} << PREFIX_MAX_BITS)) {
    return false;
  }

  /* simple_code_or_skip is used as follows:
     1 for simple code;
     0 for no skipping, 2 skips 2 code lengths, 3 skips 3 code lengths */
  uint32_t simple_code_or_skip = static_cast<uint32_t>(br->ReadFixedBits<2>());
  if (simple_code_or_skip == 1u) {
    table_.resize(size_t{1} << kHuffmanTableBits);
    return ReadSimpleCode(alphabet_size, br,
                          Span<HuffmanCode>(table_.data(), table_.size()));
  }

  std::vector<uint8_t> code_lengths(alphabet_size, 0);
  std::array<uint8_t, kCodeLengthCodes> code_length_code_lengths = {};
  int space = 32;
  int num_codes = 0;
  /* Static Huffman code for the code length code lengths */
  static const std::array<HuffmanCode, 16> huff = {{
      {2, 0},
      {2, 4},
      {2, 3},
      {3, 2},
      {2, 0},
      {2, 4},
      {2, 3},
      {4, 1},
      {2, 0},
      {2, 4},
      {2, 3},
      {3, 2},
      {2, 0},
      {2, 4},
      {2, 3},
      {4, 5},
  }};
  for (size_t i = simple_code_or_skip; i < kCodeLengthCodes && space > 0; ++i) {
    const size_t code_len_idx = kCodeLengthCodeOrder[i];
    br->Refill();
    const HuffmanCode& entry = huff[br->PeekFixedBits<4>()];
    br->Consume(entry.bits);
    const uint8_t v = static_cast<uint8_t>(entry.value);
    code_length_code_lengths[code_len_idx] = v;
    if (v != 0) {
      space -= (32u >> v);
      ++num_codes;
    }
  }
  bool ok = (num_codes == 1 || space == 0) &&
            FROM_JXL_BOOL(ReadHuffmanCodeLengths(
                Span<const uint8_t>(code_length_code_lengths),
                Span<uint8_t>(code_lengths.data(), code_lengths.size()), br));

  if (!ok) return false;
  std::array<uint16_t, PREFIX_MAX_BITS + 1> counts = {};
  for (size_t i = 0; i < alphabet_size; ++i) {
    if (code_lengths[i] >= counts.size()) return false;
    ++counts[code_lengths[i]];
  }
  table_.resize(alphabet_size + 376);
  uint32_t table_size =
      BuildHuffmanTable(Span<HuffmanCode>(table_.data(), table_.size()),
                        kHuffmanTableBits, Span<const uint8_t>(code_lengths),
                        Span<uint16_t>(counts.data(), counts.size()));
  table_.resize(table_size);
  return (table_size > 0);
}

}  // namespace jxl
