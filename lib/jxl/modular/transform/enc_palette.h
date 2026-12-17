// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_MODULAR_TRANSFORM_ENC_PALETTE_H_
#define LIB_JXL_MODULAR_TRANSFORM_ENC_PALETTE_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/base/status.h"
#include "lib/jxl/modular/encoding/context_predict.h"
#include "lib/jxl/modular/modular_image.h"
#include "lib/jxl/modular/options.h"

namespace jxl {

namespace palette_internal {

// Marks an empty slot of PackedColorTable; packed keys use at most 63 bits.
// Not a static data member: binding one to a reference (as std::vector::assign
// does) would need an out-of-line definition before C++17.
static constexpr uint64_t kEmptyColorKey = ~uint64_t{0};

// Memoizes the per-pixel std::map lookups of the lossless palette search.
// A color is packed into 63 bits from its per-channel offsets to the channel
// minimum and mapped to a slot of an open-addressing table that is never more
// than half full. Declared here so that it can be tested directly.
class PackedColorTable {
 public:
  // Prepares the table for a search over channels begin_c .. begin_c + nb - 1
  // that inserts at most nb_colors + 1 explicit and kImplicitPaletteSize
  // implicit colors. Returns false, and the table must not be used, if nb > 4,
  // if that is more than 2^16 colors, or if the channel ranges (max - min)
  // need more than 63 bits in total.
  bool Init(const Image &input, uint32_t begin_c, uint32_t nb,
            uint32_t nb_colors);
  // Packed key of the color at x; p[c] points to the row of channel c.
  uint64_t Key(const std::vector<const pixel_type *> &p, size_t x) const {
    uint64_t key = 0;
    for (uint32_t c = 0; c < nb_; c++) {
      key |= static_cast<uint64_t>(static_cast<int64_t>(p[c][x]) - min_[c])
             << shift_[c];
    }
    return key;
  }
  // Returns the slot of key, inserting it if absent (*found = false).
  size_t Find(uint64_t key, bool *found) {
    const size_t mask = keys_.size() - 1;
    size_t i =
        static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> (64 - log_size_));
    while (keys_[i] != kEmptyColorKey && keys_[i] != key) i = (i + 1) & mask;
    *found = keys_[i] == key;
    keys_[i] = key;
    return i;
  }
  size_t size() const { return keys_.size(); }

 private:
  std::vector<uint64_t> keys_;
  int64_t min_[4] = {};
  int shift_[4] = {};
  uint32_t nb_ = 0;
  int log_size_ = 1;
};

}  // namespace palette_internal

Status FwdPalette(Image &input, uint32_t begin_c, uint32_t end_c,
                  uint32_t &nb_colors, uint32_t &nb_deltas, bool ordered,
                  bool lossy, Predictor &predictor,
                  const weighted::Header &wp_header);

}  // namespace jxl

#endif  // LIB_JXL_MODULAR_TRANSFORM_ENC_PALETTE_H_
