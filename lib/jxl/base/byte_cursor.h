// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_BASE_BYTE_CURSOR_H_
#define LIB_JXL_BASE_BYTE_CURSOR_H_

// Fail-closed, bounds-checked cursor over a contiguous byte range.
//
// Every read, skip and seek is checked against the size of the
// underlying range before any byte is touched. A request that does not fit
// returns false and leaves the cursor position unchanged, so callers that
// forget to check a result still never observe bytes from outside the range.
// Position arithmetic is expressed as "remaining bytes" comparisons
// (n <= size - pos), never as pos + n, so it cannot wrap on any size_t width.
//
// ByteCursor reads a Bytes (Span<const uint8_t>). MutableByteCursor adds
// in-place writes over a Span<uint8_t>.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "lib/jxl/base/byte_order.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"

namespace jxl {

template <typename T>
class BasicByteCursor {
  static_assert(
      std::is_same<typename std::remove_const<T>::type, uint8_t>::value,
      "BasicByteCursor only supports byte spans.");

 public:
  BasicByteCursor() = default;

  explicit BasicByteCursor(Span<T> bytes) : bytes_(bytes) {}

  // Position of the next byte to read, counted from the start of the range.
  size_t pos() const { return pos_; }

  // Total size of the underlying range.
  size_t size() const { return bytes_.size(); }

  // Number of bytes between the current position and the end of the range.
  size_t remaining() const { return bytes_.size() - pos_; }

  // True if the cursor is at the end of the range (no bytes remain).
  bool empty() const { return remaining() == 0; }

  // True if at least n bytes can be read from the current position.
  bool CanRead(size_t n) const { return n <= remaining(); }

  // Moves the cursor to an absolute position. Positions up to and including
  // size() are valid (size() means "at the end").
  JXL_MUST_USE_RESULT bool Seek(size_t pos) {
    if (pos > bytes_.size()) return false;
    pos_ = pos;
    return true;
  }

  // Advances the cursor by n bytes.
  JXL_MUST_USE_RESULT bool Skip(size_t n) {
    if (!CanRead(n)) return false;
    pos_ += n;
    return true;
  }

  JXL_MUST_USE_RESULT bool ReadU8(uint8_t* value) {
    if (!CanRead(1)) return false;
    *value = bytes_[pos_];
    pos_ += 1;
    return true;
  }

  JXL_MUST_USE_RESULT bool ReadU16(bool big_endian, uint16_t* value) {
    if (!CanRead(2)) return false;
    const uint8_t* p = bytes_.data() + pos_;
    *value = static_cast<uint16_t>(big_endian ? LoadBE16(p) : LoadLE16(p));
    pos_ += 2;
    return true;
  }

  JXL_MUST_USE_RESULT bool ReadU32(bool big_endian, uint32_t* value) {
    if (!CanRead(4)) return false;
    const uint8_t* p = bytes_.data() + pos_;
    *value = big_endian ? LoadBE32(p) : LoadLE32(p);
    pos_ += 4;
    return true;
  }

  JXL_MUST_USE_RESULT bool ReadU64(bool big_endian, uint64_t* value) {
    if (!CanRead(8)) return false;
    const uint8_t* p = bytes_.data() + pos_;
    *value = big_endian ? LoadBE64(p) : LoadLE64(p);
    pos_ += 8;
    return true;
  }

  // Reads a 32-bit little-endian word without interpreting byte order from
  // the data itself; useful for signature checks.
  JXL_MUST_USE_RESULT bool ReadLE32(uint32_t* value) {
    return ReadU32(false, value);
  }

  // Returns a view of the next n bytes and advances past them.
  JXL_MUST_USE_RESULT bool ReadBytes(size_t n, Span<T>* out) {
    if (!CanRead(n)) return false;
    *out = Span<T>(bytes_.data() + pos_, n);
    pos_ += n;
    return true;
  }

  // Returns a view of the n bytes starting at absolute offset, without moving
  // the cursor.
  JXL_MUST_USE_RESULT bool Slice(size_t offset, size_t n, Span<T>* out) const {
    if (offset > bytes_.size() || n > bytes_.size() - offset) return false;
    *out = Span<T>(bytes_.data() + offset, n);
    return true;
  }

  // Overwrites the 16-bit value at absolute offset. Only available on
  // MutableByteCursor. Does not move the cursor.
  template <typename U = T>
  JXL_MUST_USE_RESULT typename std::enable_if<
      std::is_same<U, T>::value && !std::is_const<U>::value, bool>::type
  WriteU16At(size_t offset, bool big_endian, uint16_t value) {
    if (offset > bytes_.size() || 2 > bytes_.size() - offset) return false;
    uint8_t* p = bytes_.data() + offset;
    if (big_endian) {
      StoreBE16(value, p);
    } else {
      StoreLE16(value, p);
    }
    return true;
  }

 private:
  Span<T> bytes_;
  size_t pos_ = 0;
};

using ByteCursor = BasicByteCursor<const uint8_t>;
using MutableByteCursor = BasicByteCursor<uint8_t>;

inline ByteCursor MakeByteCursor(const std::vector<uint8_t>& bytes) {
  return ByteCursor(Bytes(bytes.data(), bytes.size()));
}

// Cursors are non-owning views; refuse temporaries so a cursor can never
// outlive the vector it points into.
ByteCursor MakeByteCursor(const std::vector<uint8_t>&&) = delete;

inline MutableByteCursor MakeMutableByteCursor(std::vector<uint8_t>& bytes) {
  return MutableByteCursor(Span<uint8_t>(bytes.data(), bytes.size()));
}

MutableByteCursor MakeMutableByteCursor(std::vector<uint8_t>&&) = delete;

}  // namespace jxl

#endif  // LIB_JXL_BASE_BYTE_CURSOR_H_
