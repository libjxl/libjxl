// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/enc_huffman.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_huffman_tree.h"

namespace jxl {

namespace {

constexpr size_t kCodeLengthCodes = 18;

Status StoreHuffmanTreeOfHuffmanTreeToBitMask(
    const int num_codes, Span<const uint8_t> code_length_bitdepth,
    BitWriter* writer) {
  JXL_ENSURE(code_length_bitdepth.size() >= kCodeLengthCodes);
  static constexpr std::array<uint8_t, kCodeLengthCodes> kStorageOrder = {
      1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  // The bit lengths of the Huffman code over the code length alphabet
  // are compressed with the following static Huffman code:
  //   Symbol   Code
  //   ------   ----
  //   0          00
  //   1        1110
  //   2         110
  //   3          01
  //   4          10
  //   5        1111
  static constexpr std::array<uint8_t, 6> kHuffmanBitLengthHuffmanCodeSymbols =
      {0, 7, 3, 2, 1, 15};
  static constexpr std::array<uint8_t, 6>
      kHuffmanBitLengthHuffmanCodeBitLengths = {2, 4, 3, 2, 2, 4};

  // Throw away trailing zeros:
  size_t codes_to_store = kCodeLengthCodes;
  if (num_codes > 1) {
    for (; codes_to_store > 0; --codes_to_store) {
      if (code_length_bitdepth[kStorageOrder[codes_to_store - 1]] != 0) {
        break;
      }
    }
  }
  size_t skip_some = 0;  // skips none.
  if (code_length_bitdepth[kStorageOrder[0]] == 0 &&
      code_length_bitdepth[kStorageOrder[1]] == 0) {
    skip_some = 2;  // skips two.
    if (code_length_bitdepth[kStorageOrder[2]] == 0) {
      skip_some = 3;  // skips three.
    }
  }
  writer->Write(2, skip_some);
  for (size_t i = skip_some; i < codes_to_store; ++i) {
    size_t l = code_length_bitdepth[kStorageOrder[i]];
    JXL_ENSURE(l < kHuffmanBitLengthHuffmanCodeBitLengths.size());
    writer->Write(kHuffmanBitLengthHuffmanCodeBitLengths[l],
                  kHuffmanBitLengthHuffmanCodeSymbols[l]);
  }
  return true;
}

Status StoreHuffmanTreeToBitMask(Span<const uint8_t> huffman_tree,
                                 Span<const uint8_t> huffman_tree_extra_bits,
                                 Span<const uint8_t> code_length_bitdepth,
                                 Span<const uint16_t> code_length_bitdepth_syms,
                                 BitWriter* writer) {
  JXL_ENSURE(huffman_tree.size() <= huffman_tree_extra_bits.size());
  JXL_ENSURE(code_length_bitdepth.size() >= kCodeLengthCodes);
  JXL_ENSURE(code_length_bitdepth_syms.size() >= kCodeLengthCodes);
  for (size_t i = 0; i < huffman_tree.size(); ++i) {
    size_t ix = huffman_tree[i];
    JXL_ENSURE(ix < kCodeLengthCodes);
    writer->Write(code_length_bitdepth[ix], code_length_bitdepth_syms[ix]);
    // Extra bits
    switch (ix) {
      case 16:
        writer->Write(2, huffman_tree_extra_bits[i]);
        break;
      case 17:
        writer->Write(3, huffman_tree_extra_bits[i]);
        break;
      default:
        // no-op
        break;
    }
  }
  return true;
}

Status StoreSimpleHuffmanTree(Span<const uint8_t> depths,
                              std::array<size_t, 4>& symbols,
                              size_t num_symbols, size_t max_bits,
                              BitWriter* writer) {
  JXL_ENSURE(num_symbols >= 2 && num_symbols <= symbols.size());
  for (size_t i = 0; i < num_symbols; ++i) {
    JXL_ENSURE(symbols[i] < depths.size());
  }
  // value of 1 indicates a simple Huffman code
  writer->Write(2, 1);
  writer->Write(2, num_symbols - 1);  // NSYM - 1

  // Sort
  for (size_t i = 0; i < num_symbols; i++) {
    for (size_t j = i + 1; j < num_symbols; j++) {
      if (depths[symbols[j]] < depths[symbols[i]]) {
        std::swap(symbols[j], symbols[i]);
      }
    }
  }

  if (num_symbols == 2) {
    writer->Write(max_bits, symbols[0]);
    writer->Write(max_bits, symbols[1]);
  } else if (num_symbols == 3) {
    writer->Write(max_bits, symbols[0]);
    writer->Write(max_bits, symbols[1]);
    writer->Write(max_bits, symbols[2]);
  } else {
    writer->Write(max_bits, symbols[0]);
    writer->Write(max_bits, symbols[1]);
    writer->Write(max_bits, symbols[2]);
    writer->Write(max_bits, symbols[3]);
    // tree-select
    writer->Write(1, depths[symbols[0]] == 1 ? 1 : 0);
  }
  return true;
}

// depths = symbol depths
Status StoreHuffmanTree(Span<const uint8_t> depths, BitWriter* writer) {
  const size_t num = depths.size();
  size_t arena_size = 0;
  if (!SafeMul(num, static_cast<size_t>(2), arena_size)) {
    return JXL_FAILURE("Huffman tree arena size overflow");
  }
  // Write the Huffman tree into the compact representation.
  auto arena = jxl::make_uninitialized_vector<uint8_t>(arena_size);
  Span<uint8_t> arena_span(arena.data(), arena.size());
  JXL_ASSIGN_OR_RETURN(Span<uint8_t> huffman_tree, arena_span.subspan(0, num));
  JXL_ASSIGN_OR_RETURN(Span<uint8_t> huffman_tree_extra_bits,
                       arena_span.subspan(num, num));
  size_t huffman_tree_size = 0;
  WriteHuffmanTree(depths, &huffman_tree_size, huffman_tree,
                   huffman_tree_extra_bits);
  JXL_ASSIGN_OR_RETURN(Span<uint8_t> huffman_tree_used,
                       huffman_tree.subspan(0, huffman_tree_size));
  JXL_ASSIGN_OR_RETURN(Span<uint8_t> huffman_tree_extra_used,
                       huffman_tree_extra_bits.subspan(0, huffman_tree_size));

  // Calculate the statistics of the Huffman tree in the compact representation.
  std::array<uint32_t, kCodeLengthCodes> huffman_tree_histogram = {};
  for (size_t i = 0; i < huffman_tree_used.size(); ++i) {
    const uint8_t sym = huffman_tree_used[i];
    JXL_ENSURE(sym < kCodeLengthCodes);
    ++huffman_tree_histogram[sym];
  }

  int num_codes = 0;
  size_t code = 0;
  for (size_t i = 0; i < kCodeLengthCodes; ++i) {
    if (huffman_tree_histogram[i]) {
      if (num_codes == 0) {
        code = i;
        num_codes = 1;
      } else if (num_codes == 1) {
        num_codes = 2;
        break;
      }
    }
  }

  // Calculate another Huffman tree to use for compressing both the
  // earlier Huffman tree with.
  std::array<uint8_t, kCodeLengthCodes> code_length_bitdepth = {};
  std::array<uint16_t, kCodeLengthCodes> code_length_bitdepth_symbols = {};
  CreateHuffmanTree(
      Span<const uint32_t>(huffman_tree_histogram), 5,
      Span<uint8_t>(code_length_bitdepth.data(), code_length_bitdepth.size()));
  ConvertBitDepthsToSymbols(
      Span<const uint8_t>(code_length_bitdepth),
      Span<uint16_t>(code_length_bitdepth_symbols.data(),
                     code_length_bitdepth_symbols.size()));

  // Now, we have all the data, let's start storing it
  JXL_RETURN_IF_ERROR(StoreHuffmanTreeOfHuffmanTreeToBitMask(
      num_codes, Span<const uint8_t>(code_length_bitdepth), writer));

  if (num_codes == 1) {
    code_length_bitdepth[code] = 0;
  }

  // Store the real huffman tree now.
  JXL_RETURN_IF_ERROR(StoreHuffmanTreeToBitMask(
      Span<const uint8_t>(huffman_tree_used.data(), huffman_tree_used.size()),
      Span<const uint8_t>(huffman_tree_extra_used.data(),
                          huffman_tree_extra_used.size()),
      Span<const uint8_t>(code_length_bitdepth),
      Span<const uint16_t>(code_length_bitdepth_symbols), writer));
  return true;
}

}  // namespace

Status BuildAndStoreHuffmanTree(const uint32_t* histogram, const size_t length,
                                uint8_t* depth, uint16_t* bits,
                                BitWriter* writer) {
  if (length == 0 || histogram == nullptr || depth == nullptr ||
      bits == nullptr || writer == nullptr) {
    return JXL_FAILURE("Invalid Huffman tree arguments");
  }
  Span<const uint32_t> histogram_span(histogram, length);
  Span<uint8_t> depth_span(depth, length);
  Span<uint16_t> bits_span(bits, length);

  size_t count = 0;
  std::array<size_t, 4> s4 = {};
  for (size_t i = 0; i < histogram_span.size(); i++) {
    if (histogram_span[i]) {
      if (count < s4.size()) {
        s4[count] = i;
      } else if (count > s4.size()) {
        break;
      }
      count++;
    }
  }

  size_t max_bits_counter = length - 1;
  size_t max_bits = 0;
  while (max_bits_counter) {
    max_bits_counter >>= 1;
    ++max_bits;
  }
  JXL_ENSURE(max_bits <= BitWriter::kMaxBitsPerCall);

  if (count <= 1) {
    // Output symbol bits and depths are initialized with 0, nothing to do.
    writer->Write(4, 1);
    writer->Write(max_bits, s4[0]);
    return true;
  }

  CreateHuffmanTree(histogram_span, 15, depth_span);
  Span<const uint8_t> const_depth_span(depth_span.data(), depth_span.size());
  ConvertBitDepthsToSymbols(const_depth_span, bits_span);

  if (count <= 4) {
    JXL_RETURN_IF_ERROR(
        StoreSimpleHuffmanTree(const_depth_span, s4, count, max_bits, writer));
  } else {
    JXL_RETURN_IF_ERROR(StoreHuffmanTree(const_depth_span, writer));
  }
  return true;
}

}  // namespace jxl
