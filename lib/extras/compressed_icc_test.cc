// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/compressed_icc.h>
#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

TEST(CompressedIccTest, Roundtrip) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  uint8_t* compressed_icc;
  size_t compressed_icc_size;
  const IccBytes icc = jxl::test::GetIccTestProfile();
  ASSERT_TRUE(JxlICCProfileEncode(memory_manager, icc.data(), icc.size(),
                                  &compressed_icc, &compressed_icc_size));

  EXPECT_LT(compressed_icc_size, icc.size());

  uint8_t* decompressed_icc;
  size_t decompressed_icc_size;
  ASSERT_TRUE(JxlICCProfileDecode(memory_manager, compressed_icc,
                                  compressed_icc_size, &decompressed_icc,
                                  &decompressed_icc_size));

  ASSERT_EQ(decompressed_icc_size, icc.size());

  EXPECT_EQ(0, memcmp(decompressed_icc, icc.data(), decompressed_icc_size));

  memory_manager->free(memory_manager->opaque, compressed_icc);
  memory_manager->free(memory_manager->opaque, decompressed_icc);
}

TEST(CompressedIccTest, RejectsNullAndMalformedInputs) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const uint8_t data[] = {0xFF, 0xFF};
  uint8_t* out = nullptr;
  size_t out_size = 0;

  EXPECT_FALSE(
      JxlICCProfileEncode(memory_manager, nullptr, 4, &out, &out_size));
  EXPECT_FALSE(JxlICCProfileEncode(memory_manager, data, 0, &out, &out_size));
  EXPECT_FALSE(
      JxlICCProfileEncode(memory_manager, data, sizeof(data), nullptr,
                          &out_size));
  EXPECT_FALSE(
      JxlICCProfileEncode(memory_manager, data, sizeof(data), &out, nullptr));

  EXPECT_FALSE(
      JxlICCProfileDecode(memory_manager, nullptr, 4, &out, &out_size));
  EXPECT_FALSE(JxlICCProfileDecode(memory_manager, data, 0, &out, &out_size));
  EXPECT_FALSE(
      JxlICCProfileDecode(memory_manager, data, sizeof(data), nullptr,
                          &out_size));
  EXPECT_FALSE(
      JxlICCProfileDecode(memory_manager, data, sizeof(data), &out, nullptr));

  // Malformed compressed stream must fail cleanly without leaving BitReader
  // unclosed.
  EXPECT_FALSE(JxlICCProfileDecode(memory_manager, data, sizeof(data), &out,
                                   &out_size));
}

}  // namespace
}  // namespace jxl
