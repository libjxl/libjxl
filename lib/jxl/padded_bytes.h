// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_BASE_PADDED_BYTES_H_
#define LIB_JXL_BASE_PADDED_BYTES_H_

// std::vector replacement with padding to reduce bounds checks in WriteBits

#include <jxl/memory_manager.h>

#include <algorithm>  // max
#include <cstddef>
#include <cstdint>
#include <cstring>  // memcpy
#include <functional>
#include <initializer_list>
#include <utility>  // swap

#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/memory_manager_internal.h"

namespace jxl {

// Provides a subset of the std::vector interface with some differences:
// - allows BitWriter to write 64 bits at a time without bounds checking;
// - ONLY zero-initializes the first byte (required by BitWriter);
// - ensures cache-line alignment.
class PaddedBytes {
 public:
  // Required for output params.
  explicit PaddedBytes(JxlMemoryManager* memory_manager)
      : memory_manager_(memory_manager), size_(0), capacity_(0) {}

  static StatusOr<PaddedBytes> WithInitialSpace(
      JxlMemoryManager* memory_manager, size_t size) {
    PaddedBytes result(memory_manager);
    JXL_RETURN_IF_ERROR(result.Init(size));
    return result;
  }

  // Deleting copy constructor and copy assignment operator to prevent copying
  PaddedBytes(const PaddedBytes&) = delete;
  PaddedBytes& operator=(const PaddedBytes&) = delete;

  // default is not OK - need to set other.size_ to 0!
  PaddedBytes(PaddedBytes&& other) noexcept
      : memory_manager_(other.memory_manager_),
        size_(other.size_),
        capacity_(other.capacity_),
        data_(std::move(other.data_)) {
    other.size_ = other.capacity_ = 0;
  }
  PaddedBytes& operator=(PaddedBytes&& other) noexcept {
    if (&other == this) return *this;
    memory_manager_ = other.memory_manager_;
    size_ = other.size_;
    capacity_ = other.capacity_;
    data_ = std::move(other.data_);
    other.size_ = other.capacity_ = 0;
    return *this;
  }

  JxlMemoryManager* memory_manager() const { return memory_manager_; }

  void swap(PaddedBytes& other) noexcept {
    std::swap(memory_manager_, other.memory_manager_);
    std::swap(size_, other.size_);
    std::swap(capacity_, other.capacity_);
    std::swap(data_, other.data_);
  }

  // If current capacity is greater than requested, then no-op. Otherwise
  // copies existing data to newly allocated "data_".
  // The new capacity will be at least 1.5 times the old capacity. This ensures
  // that we avoid quadratic behaviour.
  Status reserve(size_t capacity) {
    if (capacity <= capacity_) return true;

    size_t new_capacity;
    if (!SafeAdd(capacity_, capacity_ / 2, new_capacity)) {
      new_capacity = capacity;
    } else {
      new_capacity = std::max(capacity, new_capacity);
    }

    return change_capacity(new_capacity);
  }

  Status shrink_to_fit() { return change_capacity(size_); }

  // NOTE: unlike vector, this does not initialize the new data!
  // However, we guarantee that write_bits can safely append after
  // the resize, as we zero-initialize the first new byte of data.
  // If size < capacity(), does not invalidate the memory.
  Status resize(size_t size) {
    JXL_RETURN_IF_ERROR(reserve(size));
    size_ = size;
    return true;
  }

  // resize(size) plus explicit initialization of the new data with `value`.
  Status resize(size_t size, uint8_t value) {
    size_t old_size = size_;
    JXL_RETURN_IF_ERROR(resize(size));
    if (size_ > old_size) {
      Span<uint8_t> storage = data_.bytes();
      memset(&storage[old_size], value, size_ - old_size);
    }
    return true;
  }

  // Amortized constant complexity due to exponential growth.
  Status push_back(uint8_t x) {
    if (size_ == capacity_) {
      size_t target_capacity;
      if (!SafeAdd(capacity_, static_cast<size_t>(1), target_capacity)) {
        return JXL_FAILURE("PaddedBytes push_back: capacity overflow");
      }
      JXL_RETURN_IF_ERROR(reserve(target_capacity));
    }

    data_.bytes()[size_++] = x;
    return true;
  }

  size_t size() const { return size_; }
  size_t capacity() const { return capacity_; }

  uint8_t* data() { return data_.address<uint8_t>(); }
  const uint8_t* data() const { return data_.address<uint8_t>(); }

  Span<uint8_t> span() { return Span<uint8_t>(data(), size_); }
  Bytes bytes() const { return Bytes(data(), size_); }

  // std::vector operations implemented in terms of the public interface above.

  void clear() {
    // Not passing on the Status, because resizing to 0 cannot fail.
    static_cast<void>(resize(0));
  }
  bool empty() const { return size() == 0; }

  Status assign(std::initializer_list<uint8_t> il) {
    JXL_RETURN_IF_ERROR(resize(il.size()));
    if (il.size() != 0) {
      memcpy(data(), il.begin(), il.size());
    }
    return true;
  }

  uint8_t* begin() { return data(); }
  const uint8_t* begin() const { return data(); }
  uint8_t* end() { return span().end(); }
  const uint8_t* end() const { return bytes().end(); }

  uint8_t& operator[](const size_t i) {
    BoundsCheck(i);
    return data_.bytes()[i];
  }
  const uint8_t& operator[](const size_t i) const {
    BoundsCheck(i);
    return data_.bytes()[i];
  }

  Status append(Bytes other) {
    if (other.empty()) return true;
    if (other.data() == nullptr) {
      return JXL_FAILURE("PaddedBytes append: null pointer");
    }
    const size_t old_size = size();
    const size_t add_size = other.size();
    size_t new_size;
    if (!SafeAdd(old_size, add_size, new_size)) {
      return JXL_FAILURE("PaddedBytes append: overflow");
    }
    const uint8_t* const self_begin = data();
    const uint8_t* const self_end = data_.bytes().end();
    const std::less_equal<const uint8_t*> ptr_le;
    const std::less<const uint8_t*> ptr_lt;
    const bool aliases_self = self_begin != nullptr &&
                              ptr_le(self_begin, other.data()) &&
                              ptr_lt(other.data(), self_end);
    if (aliases_self) {
      const size_t alias_offset =
          static_cast<size_t>(other.data() - self_begin);
      if (alias_offset <= old_size && add_size <= old_size - alias_offset) {
        JXL_RETURN_IF_ERROR(resize(new_size));
        Span<uint8_t> storage = data_.bytes();
        memmove(&storage[old_size], &storage[alias_offset], add_size);
      } else {
        JXL_ASSIGN_OR_RETURN(AlignedMemory copy,
                             AlignedMemory::Create(memory_manager_, add_size));
        memcpy(copy.bytes().data(), other.data(), add_size);
        JXL_RETURN_IF_ERROR(resize(new_size));
        Span<uint8_t> storage = data_.bytes();
        memcpy(&storage[old_size], copy.bytes().data(), add_size);
      }
      return true;
    }
    JXL_RETURN_IF_ERROR(resize(new_size));
    Span<uint8_t> storage = data_.bytes();
    memcpy(&storage[old_size], other.data(), add_size);
    return true;
  }

  template <typename T>
  Status append(const T& other) {
    return append(Bytes(other));
  }

  Status append(const uint8_t* begin, const uint8_t* end) {
    if (begin == end) return true;
    if (begin == nullptr || end == nullptr) {
      return JXL_FAILURE("PaddedBytes append: null pointer");
    }
    if (end > begin) {
      return append(Bytes(begin, static_cast<size_t>(end - begin)));
    }
    return true;
  }

 private:
  Status Init(size_t size) {
    JXL_RETURN_IF_ERROR(reserve(size));
    size_ = size;
    return true;
  }

  void BoundsCheck(size_t i) const {
    // <= is safe due to padding and required by BitWriter, provided storage
    // has been allocated (data_.size() > size_).
    JXL_DASSERT(i <= size() && i < data_.size());
  }

  Status change_capacity(size_t new_capacity) {
    JXL_DASSERT(new_capacity >= size_);

    new_capacity = std::max<size_t>(64, new_capacity);

    // BitWriter writes up to 7 bytes past the end.
    size_t padded_capacity;
    if (!SafeAdd(new_capacity, static_cast<size_t>(8), padded_capacity)) {
      return JXL_FAILURE("PaddedBytes capacity too large");
    }
    JXL_ASSIGN_OR_RETURN(
        AlignedMemory new_data,
        AlignedMemory::Create(memory_manager_, padded_capacity));

    Span<uint8_t> new_span = new_data.bytes();
    if (data_.address<void>() == nullptr) {
      // First allocation: ensure first byte is initialized (won't be copied).
      new_span[0] = 0;
    } else {
      // Subsequent resize: copy existing data to new location.
      if (size_ > 0) {
        memmove(new_span.data(), data_.address<void>(), size_);
      }
      // Ensure that the first new byte is initialized, to allow write_bits to
      // safely append to the newly-resized PaddedBytes.
      new_span[size_] = 0;
    }

    capacity_ = new_capacity;
    data_ = std::move(new_data);
    return true;
  }

  JxlMemoryManager* memory_manager_;
  size_t size_;
  size_t capacity_;
  AlignedMemory data_;
};

}  // namespace jxl

#endif  // LIB_JXL_BASE_PADDED_BYTES_H_
