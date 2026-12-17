// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/padded_bytes.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/memory_manager_internal.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

struct TrackedElement {
  static int live_count;
  std::vector<uint8_t> payload;
  TrackedElement() : payload(256, 0x5Au) { ++live_count; }
  ~TrackedElement() { --live_count; }
};
int TrackedElement::live_count = 0;

void* DummyAlloc(void* /*opaque*/, size_t /*size*/) { return nullptr; }
void DummyFree(void* /*opaque*/, void* /*address*/) {}

TEST(PaddedBytesTest, TestNonEmptyFirstByteZero) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(PaddedBytes pb,
                         PaddedBytes::WithInitialSpace(memory_manager, 1));
  EXPECT_EQ(0, pb[0]);
  // Even after resizing..
  EXPECT_TRUE(pb.resize(20));
  EXPECT_EQ(0, pb[0]);
  // And reserving.
  EXPECT_TRUE(pb.reserve(200));
  EXPECT_EQ(0, pb[0]);
}

TEST(PaddedBytesTest, TestEmptyFirstByteZero) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(PaddedBytes pb,
                         PaddedBytes::WithInitialSpace(memory_manager, 0));
  // After resizing - new zero is written despite there being nothing to copy.
  ASSERT_TRUE(pb.resize(20));
  EXPECT_EQ(0, pb[0]);
}

TEST(PaddedBytesTest, TestFillWithoutReserve) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  for (size_t i = 0; i < 170u; ++i) {
    EXPECT_TRUE(pb.push_back(i));
  }
  EXPECT_EQ(170u, pb.size());
  EXPECT_GE(pb.capacity(), 170u);
}

TEST(PaddedBytesTest, TestFillWithExactReserve) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  EXPECT_TRUE(pb.reserve(170));
  for (size_t i = 0; i < 170u; ++i) {
    EXPECT_TRUE(pb.push_back(i));
  }
  EXPECT_EQ(170u, pb.size());
  EXPECT_EQ(pb.capacity(), 170u);
}

TEST(PaddedBytesTest, TestFillWithMoreReserve) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  EXPECT_TRUE(pb.reserve(171));
  for (size_t i = 0; i < 170u; ++i) {
    EXPECT_TRUE(pb.push_back(i));
  }
  EXPECT_EQ(170u, pb.size());
  EXPECT_GT(pb.capacity(), 170u);
}

TEST(PaddedBytesTest, TestAssignEmptyAndNonEmpty) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  // Assigning an empty initializer_list to an unallocated PaddedBytes must not
  // pass nullptr to memcpy.
  EXPECT_TRUE(pb.assign({}));
  EXPECT_TRUE(pb.empty());

  ASSERT_TRUE(pb.assign({1, 2, 3, 4}));
  ASSERT_EQ(pb.size(), 4u);
  EXPECT_EQ(pb[0], 1u);
  EXPECT_EQ(pb[3], 4u);

  EXPECT_TRUE(pb.assign({}));
  EXPECT_TRUE(pb.empty());
}

TEST(PaddedBytesTest, TestSelfAppendAcrossReallocation) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  for (size_t i = 0; i < 64u; ++i) {
    ASSERT_TRUE(pb.push_back(static_cast<uint8_t>(i)));
  }
  ASSERT_EQ(pb.capacity(), 64u);
  // Appending `*this` forces reallocation; must not use-after-free.
  ASSERT_TRUE(pb.append(pb));
  ASSERT_EQ(pb.size(), 128u);
  for (size_t i = 0; i < 128u; ++i) {
    EXPECT_EQ(pb[i], static_cast<uint8_t>(i % 64u));
  }

  // Sub-slice self-append across another reallocation.
  ASSERT_TRUE(pb.resize(pb.capacity(), 0xEEu));
  const size_t before_size = pb.size();
  JXL_TEST_ASSIGN_OR_DIE(Bytes slice, pb.bytes().subspan(10, 40));
  ASSERT_TRUE(pb.append(slice));
  ASSERT_EQ(pb.size(), before_size + 40u);
  for (size_t i = 0; i < 40u; ++i) {
    EXPECT_EQ(pb[before_size + i], pb[10u + i]);
  }

  // Shrink then append a slice referencing spare capacity beyond size() to
  // exercise the AlignedMemory::Create temporary-copy fallback path.
  ASSERT_GE(pb.size(), 80u);
  JXL_TEST_ASSIGN_OR_DIE(Bytes spare_slice, pb.bytes().subspan(40, 32));
  ASSERT_TRUE(pb.resize(16));
  ASSERT_TRUE(pb.append(spare_slice));
  ASSERT_EQ(pb.size(), 48u);
  for (size_t i = 0; i < 32u; ++i) {
    EXPECT_EQ(pb[16u + i], static_cast<uint8_t>((40u + i) % 64u));
  }
}

TEST(PaddedBytesTest, TestAppendErrorsAndOverflow) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  PaddedBytes pb{memory_manager};
  ASSERT_TRUE(pb.assign({0x10, 0x20}));

  EXPECT_FALSE(pb.append(Bytes(nullptr, 4)));
  EXPECT_FALSE(pb.append(nullptr, pb.data()));
  EXPECT_FALSE(pb.append(pb.data(), nullptr));
  EXPECT_TRUE(pb.append(static_cast<const uint8_t*>(nullptr),
                        static_cast<const uint8_t*>(nullptr)));
  EXPECT_FALSE(pb.reserve(std::numeric_limits<size_t>::max()));
  EXPECT_FALSE(pb.reserve(std::numeric_limits<size_t>::max() - 4u));
  EXPECT_FALSE(PaddedBytes::WithInitialSpace(memory_manager,
                                             std::numeric_limits<size_t>::max())
                   .ok());
  // Existing contents must remain intact after failed operations.
  ASSERT_EQ(pb.size(), 2u);
  EXPECT_EQ(pb[0], 0x10u);
  EXPECT_EQ(pb[1], 0x20u);

  PaddedBytes null_mm_pb{nullptr};
  EXPECT_FALSE(null_mm_pb.push_back(1));
}

TEST(PaddedBytesTest, TestAlignedMemoryMoveResetsSource) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(AlignedMemory m1,
                         AlignedMemory::Create(memory_manager, 64, 16));
  EXPECT_TRUE(static_cast<bool>(m1));
  EXPECT_EQ(m1.size(), 64u);
  EXPECT_EQ(m1.bytes().size(), 64u);

  AlignedMemory m2(std::move(m1));
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_FALSE(static_cast<bool>(m1));
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(m1.address<void>(), nullptr);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(m1.size(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_TRUE(m1.bytes().empty());
  EXPECT_TRUE(static_cast<bool>(m2));
  EXPECT_EQ(m2.size(), 64u);

  AlignedMemory m3;
  m3 = std::move(m2);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_FALSE(static_cast<bool>(m2));
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(m2.address<void>(), nullptr);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(m2.size(), 0u);
  EXPECT_TRUE(static_cast<bool>(m3));
  EXPECT_EQ(m3.size(), 64u);
}

TEST(PaddedBytesTest, TestAlignedArrayMoveAssignDestroysExisting) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  TrackedElement::live_count = 0;
  {
    JXL_TEST_ASSIGN_OR_DIE(
        AlignedArray<TrackedElement> a1,
        AlignedArray<TrackedElement>::Create(memory_manager, 4));
    JXL_TEST_ASSIGN_OR_DIE(
        AlignedArray<TrackedElement> a2,
        AlignedArray<TrackedElement>::Create(memory_manager, 2));
    EXPECT_EQ(TrackedElement::live_count, 6);
    EXPECT_EQ(a1.size(), 4u);
    EXPECT_EQ(a1.span().size(), 4u);

    a1 = std::move(a2);
    // Previously leaked all 4 elements of `a1`.
    EXPECT_EQ(TrackedElement::live_count, 2);
    EXPECT_EQ(a1.size(), 2u);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    EXPECT_EQ(a2.size(), 0u);

    JXL_TEST_ASSIGN_OR_DIE(
        AlignedArray<TrackedElement> empty_arr,
        AlignedArray<TrackedElement>::Create(memory_manager, 0));
    EXPECT_EQ(empty_arr.size(), 0u);
    EXPECT_TRUE(empty_arr.span().empty());
  }
  EXPECT_EQ(TrackedElement::live_count, 0);
}

TEST(PaddedBytesTest, TestMemoryManagerAndBytesPerRowValidation) {
  JxlMemoryManager valid_mm{};
  EXPECT_TRUE(MemoryManagerInit(&valid_mm, nullptr));
  EXPECT_NE(valid_mm.alloc, nullptr);
  EXPECT_NE(valid_mm.free, nullptr);

  // Partial custom manager must fail atomically without overwriting `valid_mm`.
  JxlMemoryManager partial_mm{};
  partial_mm.alloc = DummyAlloc;
  partial_mm.free = nullptr;
  EXPECT_FALSE(MemoryManagerInit(&valid_mm, &partial_mm));
  EXPECT_NE(valid_mm.alloc, DummyAlloc);
  EXPECT_NE(valid_mm.free, nullptr);

  JxlMemoryManager partial_mm_free{};
  partial_mm_free.alloc = nullptr;
  partial_mm_free.free = DummyFree;
  EXPECT_FALSE(MemoryManagerInit(&valid_mm, &partial_mm_free));
  EXPECT_NE(valid_mm.free, DummyFree);
  EXPECT_NE(valid_mm.alloc, nullptr);

  // Null safety on alloc/free helpers.
  EXPECT_EQ(MemoryManagerAlloc(nullptr, 16), nullptr);
  JxlMemoryManager empty_mm{};
  EXPECT_EQ(MemoryManagerAlloc(&empty_mm, 16), nullptr);
  MemoryManagerFree(nullptr, nullptr);
  MemoryManagerFree(&empty_mm, nullptr);

  // BytesPerRow supports sizeof_t larger than vector width without underflow.
  JXL_TEST_ASSIGN_OR_DIE(size_t large_elem_bpr, BytesPerRow(16, 128));
  EXPECT_GE(large_elem_bpr, 16u * 128u);
  JXL_TEST_ASSIGN_OR_DIE(size_t zero_width_bpr, BytesPerRow(0, 4));
  EXPECT_EQ(zero_width_bpr, 0u);

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  EXPECT_FALSE(MemoryManagerInit(nullptr, nullptr));
  EXPECT_FALSE(BytesPerRow(16, 0).ok());
  EXPECT_FALSE(BytesPerRow(std::numeric_limits<size_t>::max(), 4).ok());
  EXPECT_FALSE(AlignedMemory::Create(nullptr, 64).ok());
  EXPECT_FALSE(AlignedMemory::Create(&empty_mm, 64).ok());
  EXPECT_FALSE(
      AlignedMemory::Create(&valid_mm, 64, memory_manager_internal::kAlias + 1)
          .ok());
  EXPECT_FALSE(
      AlignedMemory::Create(&valid_mm, std::numeric_limits<size_t>::max())
          .ok());
  EXPECT_FALSE(AlignedArray<uint32_t>::Create(nullptr, 4).ok());
  EXPECT_FALSE(AlignedArray<uint32_t>::Create(
                   &valid_mm, std::numeric_limits<size_t>::max())
                   .ok());
}

}  // namespace
}  // namespace jxl
