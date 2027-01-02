// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/jpeg/enc_jpeg_huffman_decode.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/jpeg/jpeg_data.h"

namespace jxl {
namespace jpeg {

namespace {

// Returns the table width of the next 2nd level table, count is the histogram
// of bit lengths for the remaining symbols, len is the code length of the next
// processed symbol.
int NextTableBitSize(Span<const int> count, size_t len) {
  int left = 1 << (len - kJpegHuffmanRootTableBits);
  while (len < kJpegHuffmanMaxBitLength && len < count.size()) {
    left -= count[len];
    if (left <= 0) break;
    ++len;
    left <<= 1;
  }
  return static_cast<int>(len) - kJpegHuffmanRootTableBits;
}

Status BuildJpegHuffmanTableImpl(Span<const uint32_t> counts_span,
                                 Span<const uint32_t> symbols_span,
                                 Span<HuffmanTableEntry> lut_span) {
  constexpr size_t kMaxSymbols =
      static_cast<size_t>(kJpegHuffmanAlphabetSize) + 1;
  constexpr size_t kRootTableSize = size_t{1} << kJpegHuffmanRootTableBits;

  // Make a local copy of the input bit length histogram.
  std::array<int, kJpegHuffmanMaxBitLength + 1> tmp_count = {};
  size_t total_count = 0;
  for (size_t len = 1; len <= kJpegHuffmanMaxBitLength; ++len) {
    const uint32_t c = counts_span[len];
    if (c > kMaxSymbols - total_count) {
      return JXL_FAILURE("Oversubscribed JPEG Huffman symbol count");
    }
    tmp_count[len] = static_cast<int>(c);
    total_count += c;
  }

  // Special case code with only one value.
  if (total_count == 1) {
    HuffmanTableEntry code;
    code.bits = 0;
    code.value = static_cast<uint16_t>(symbols_span[0]);
    for (size_t key = 0; key < kRootTableSize; ++key) {
      lut_span[key] = code;
    }
    return true;
  }

  // Fill in root table.
  size_t key = 0;
  size_t idx = 0;
  for (size_t len = 1; len <= static_cast<size_t>(kJpegHuffmanRootTableBits);
       ++len) {
    for (; tmp_count[len] > 0; --tmp_count[len]) {
      if (idx >= symbols_span.size()) {
        return JXL_FAILURE("JPEG Huffman symbol index out of range");
      }
      HuffmanTableEntry code;
      code.bits = static_cast<uint8_t>(len);
      code.value = static_cast<uint16_t>(symbols_span[idx++]);
      const size_t reps = size_t{1} << (kJpegHuffmanRootTableBits - len);
      if (reps > kRootTableSize - key) {
        return JXL_FAILURE("Oversubscribed JPEG Huffman root table");
      }
      for (size_t r = 0; r < reps; ++r) {
        lut_span[key++] = code;
      }
    }
  }

  // Fill in 2nd level tables and add pointers to root table.
  size_t table_offset = kRootTableSize;
  size_t table_size = 0;
  size_t low = 0;
  int table_bits = 0;
  Span<HuffmanTableEntry> table;
  for (size_t len = static_cast<size_t>(kJpegHuffmanRootTableBits) + 1;
       len <= kJpegHuffmanMaxBitLength; ++len) {
    for (; tmp_count[len] > 0; --tmp_count[len]) {
      // Start a new sub-table if the previous one is full.
      if (low >= table_size) {
        size_t next_offset = 0;
        if (!SafeAdd(table_offset, table_size, next_offset) ||
            key >= kRootTableSize) {
          return JXL_FAILURE("JPEG Huffman sub-table offset out of range");
        }
        table_offset = next_offset;
        table_bits = NextTableBitSize(
            Span<const int>(tmp_count.data(), tmp_count.size()), len);
        if (table_bits <= 0 ||
            table_bits > static_cast<int>(kJpegHuffmanMaxBitLength) -
                             kJpegHuffmanRootTableBits) {
          return JXL_FAILURE("Invalid JPEG Huffman sub-table bit width");
        }
        table_size = size_t{1} << table_bits;
        JXL_ASSIGN_OR_RETURN(table, lut_span.subspan(table_offset, table_size));
        low = 0;
        lut_span[key].bits =
            static_cast<uint8_t>(table_bits + kJpegHuffmanRootTableBits);
        lut_span[key].value = static_cast<uint16_t>(table_offset - key);
        ++key;
      }
      if (idx >= symbols_span.size()) {
        return JXL_FAILURE("JPEG Huffman symbol index out of range");
      }
      HuffmanTableEntry code;
      code.bits = static_cast<uint8_t>(len - kJpegHuffmanRootTableBits);
      code.value = static_cast<uint16_t>(symbols_span[idx++]);
      if (static_cast<int>(code.bits) > table_bits) {
        return JXL_FAILURE("Oversubscribed JPEG Huffman sub-table");
      }
      const size_t reps = size_t{1} << (table_bits - code.bits);
      if (reps > table.size() - low) {
        return JXL_FAILURE("JPEG Huffman sub-table entry overflow");
      }
      for (size_t r = 0; r < reps; ++r) {
        table[low++] = code;
      }
    }
  }
  return true;
}

}  // namespace

void BuildJpegHuffmanTable(const uint32_t* count, const uint32_t* symbols,
                           HuffmanTableEntry* lut) {
  if (count == nullptr || symbols == nullptr || lut == nullptr) {
    return;
  }
  constexpr size_t kMaxSymbols =
      static_cast<size_t>(kJpegHuffmanAlphabetSize) + 1;
  static_cast<void>(BuildJpegHuffmanTableImpl(
      Span<const uint32_t>(count, kJpegHuffmanMaxBitLength + 1),
      Span<const uint32_t>(symbols, kMaxSymbols),
      Span<HuffmanTableEntry>(lut, kJpegHuffmanLutSize)));
}

}  // namespace jpeg
}  // namespace jxl
