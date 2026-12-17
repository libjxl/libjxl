// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/fields.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_fields.h"
#include "lib/jxl/field_encodings.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/headers.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

// Ensures `value` round-trips and in exactly `expected_bits_written`.
void TestU32Coder(const uint32_t value, const size_t expected_bits_written) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const U32Enc enc(Val(0), Bits(4), Val(0x7FFFFFFF), Bits(32));

  BitWriter writer{memory_manager};
  ASSERT_TRUE(writer.WithMaxBits(
      RoundUpBitsToByteMultiple(U32Coder::MaxEncodedBits(enc)),
      LayerType::Header, nullptr, [&] {
        size_t precheck_pos;
        EXPECT_TRUE(U32Coder::CanEncode(enc, value, &precheck_pos));
        EXPECT_EQ(expected_bits_written, precheck_pos);

        EXPECT_TRUE(U32Coder::Write(enc, value, &writer));
        EXPECT_EQ(expected_bits_written, writer.BitsWritten());
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  const uint32_t decoded_value = U32Coder::Read(enc, &reader);
  EXPECT_EQ(value, decoded_value);
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, U32CoderTest) {
  TestU32Coder(0, 2);
  TestU32Coder(1, 6);
  TestU32Coder(15, 6);
  TestU32Coder(0x7FFFFFFF, 2);
  TestU32Coder(128, 34);
  TestU32Coder(0x7FFFFFFEu, 34);
  TestU32Coder(0x80000000u, 34);
  TestU32Coder(0xFFFFFFFFu, 34);
}

void TestU64Coder(const uint64_t value, const size_t expected_bits_written) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  ASSERT_TRUE(writer.WithMaxBits(
      RoundUpBitsToByteMultiple(U64Coder::MaxEncodedBits()), LayerType::Header,
      nullptr, [&] {
        size_t precheck_pos;
        EXPECT_TRUE(U64Coder::CanEncode(value, &precheck_pos));
        EXPECT_EQ(expected_bits_written, precheck_pos);

        EXPECT_TRUE(U64Coder::Write(value, &writer));
        EXPECT_EQ(expected_bits_written, writer.BitsWritten());

        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  const uint64_t decoded_value = U64Coder::Read(&reader);
  EXPECT_EQ(value, decoded_value);
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, U64CoderTest) {
  // Values that should take 2 bits (selector 00): 0
  TestU64Coder(0, 2);

  // Values that should take 6 bits (2 for selector, 4 for value): 1..16
  TestU64Coder(1, 6);
  TestU64Coder(2, 6);
  TestU64Coder(8, 6);
  TestU64Coder(15, 6);
  TestU64Coder(16, 6);

  // Values that should take 10 bits (2 for selector, 8 for value): 17..272
  TestU64Coder(17, 10);
  TestU64Coder(18, 10);
  TestU64Coder(100, 10);
  TestU64Coder(271, 10);
  TestU64Coder(272, 10);

  // Values that should take 15 bits (2 for selector, 12 for value, 1 for varint
  // end): (0)..273..4095
  TestU64Coder(273, 15);
  TestU64Coder(274, 15);
  TestU64Coder(1000, 15);
  TestU64Coder(4094, 15);
  TestU64Coder(4095, 15);

  // Take 24 bits (of which 20 actual value): (0)..4096..1048575
  TestU64Coder(4096, 24);
  TestU64Coder(4097, 24);
  TestU64Coder(10000, 24);
  TestU64Coder(1048574, 24);
  TestU64Coder(1048575, 24);

  // Take 33 bits (of which 28 actual value): (0)..1048576..268435455
  TestU64Coder(1048576, 33);
  TestU64Coder(1048577, 33);
  TestU64Coder(10000000, 33);
  TestU64Coder(268435454, 33);
  TestU64Coder(268435455, 33);

  // Take 42 bits (of which 36 actual value): (0)..268435456..68719476735
  TestU64Coder(268435456ull, 42);
  TestU64Coder(268435457ull, 42);
  TestU64Coder(1000000000ull, 42);
  TestU64Coder(68719476734ull, 42);
  TestU64Coder(68719476735ull, 42);

  // Take 51 bits (of which 44 actual value): (0)..68719476736..17592186044415
  TestU64Coder(68719476736ull, 51);
  TestU64Coder(68719476737ull, 51);
  TestU64Coder(1000000000000ull, 51);
  TestU64Coder(17592186044414ull, 51);
  TestU64Coder(17592186044415ull, 51);

  // Take 60 bits (of which 52 actual value):
  // (0)..17592186044416..4503599627370495
  TestU64Coder(17592186044416ull, 60);
  TestU64Coder(17592186044417ull, 60);
  TestU64Coder(100000000000000ull, 60);
  TestU64Coder(4503599627370494ull, 60);
  TestU64Coder(4503599627370495ull, 60);

  // Take 69 bits (of which 60 actual value):
  // (0)..4503599627370496..1152921504606846975
  TestU64Coder(4503599627370496ull, 69);
  TestU64Coder(4503599627370497ull, 69);
  TestU64Coder(10000000000000000ull, 69);
  TestU64Coder(1152921504606846974ull, 69);
  TestU64Coder(1152921504606846975ull, 69);

  // Take 73 bits (of which 64 actual value):
  // (0)..1152921504606846976..18446744073709551615
  TestU64Coder(1152921504606846976ull, 73);
  TestU64Coder(1152921504606846977ull, 73);
  TestU64Coder(10000000000000000000ull, 73);
  TestU64Coder(18446744073709551614ull, 73);
  TestU64Coder(18446744073709551615ull, 73);
}

Status TestF16Coder(const float value) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  size_t max_encoded_bits;
  // It is not a fatal error if it can't be encoded.
  if (!F16Coder::CanEncode(value, &max_encoded_bits)) return false;
  EXPECT_EQ(F16Coder::MaxEncodedBits(), max_encoded_bits);

  BitWriter writer{memory_manager};
  EXPECT_TRUE(writer.WithMaxBits(RoundUpBitsToByteMultiple(max_encoded_bits),
                                 LayerType::Header, nullptr, [&] {
                                   EXPECT_TRUE(F16Coder::Write(value, &writer));
                                   EXPECT_EQ(F16Coder::MaxEncodedBits(),
                                             writer.BitsWritten());
                                   writer.ZeroPadToByte();
                                   return true;
                                 }));

  BitReader reader(writer.GetSpan());
  float decoded_value;
  EXPECT_TRUE(F16Coder::Read(&reader, &decoded_value));
  // All values we test can be represented exactly.
  EXPECT_EQ(value, decoded_value);
  EXPECT_TRUE(reader.Close());
  return true;
}

TEST(FieldsTest, F16CoderTest) {
  for (float sign : {-1.0f, 1.0f}) {
    // (anything less than 1E-3 are subnormals)
    for (float mag : {0.0f, 0.5f, 1.0f, 2.0f, 2.5f, 16.015625f, 1.0f / 4096,
                      1.0f / 16384, 65504.0f}) {
      EXPECT_TRUE(TestF16Coder(sign * mag));
    }
  }

  // Out of range
  EXPECT_FALSE(TestF16Coder(65504.01f));
  EXPECT_FALSE(TestF16Coder(-65505.0f));
}

// Ensures Read(Write()) returns the same fields.
TEST(FieldsTest, TestRoundtripSize) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  for (int i = 0; i < 8; i++) {
    SizeHeader size;
    ASSERT_TRUE(size.Set(123 + 77 * i, 7 + i));

    size_t extension_bits = 999;
    size_t total_bits = 999;  // Initialize as garbage.
    ASSERT_TRUE(Bundle::CanEncode(size, &extension_bits, &total_bits));
    EXPECT_EQ(0u, extension_bits);

    BitWriter writer{memory_manager};
    ASSERT_TRUE(WriteSizeHeader(size, &writer, LayerType::Header, nullptr));
    EXPECT_EQ(total_bits, writer.BitsWritten());
    writer.ZeroPadToByte();

    SizeHeader size2;
    BitReader reader(writer.GetSpan());
    ASSERT_TRUE(ReadSizeHeader(&reader, &size2));
    EXPECT_EQ(total_bits, reader.TotalBitsConsumed());
    EXPECT_TRUE(reader.Close());

    EXPECT_EQ(size.xsize(), size2.xsize());
    EXPECT_EQ(size.ysize(), size2.ysize());
  }
}

// Ensure all values can be reached by the encoding.
TEST(FieldsTest, TestCropRect) {
  auto metadata = std::make_unique<CodecMetadata>();
  for (int32_t i = -999; i < 19000; ++i) {
    FrameHeader f(metadata.get());
    f.custom_size_or_origin = true;
    f.frame_origin.x0 = i;
    f.frame_origin.y0 = i;
    f.frame_size.xsize = 1000 + i;
    f.frame_size.ysize = 1000 + i;
    size_t extension_bits = 0;
    size_t total_bits = 0;
    ASSERT_TRUE(Bundle::CanEncode(f, &extension_bits, &total_bits));
    EXPECT_EQ(0u, extension_bits);
    EXPECT_GE(total_bits, 9u);
  }
}
TEST(FieldsTest, TestPreview) {
  // (div8 cannot represent 4360, but !div8 can go a little higher)
  for (uint32_t i = 1; i < 4360; ++i) {
    PreviewHeader p;
    ASSERT_TRUE(p.Set(i, i));
    size_t extension_bits = 0;
    size_t total_bits = 0;
    ASSERT_TRUE(Bundle::CanEncode(p, &extension_bits, &total_bits));
    EXPECT_EQ(0u, extension_bits);
    EXPECT_GE(total_bits, 6u);
  }
}

// Ensures Read(Write()) returns the same fields.
TEST(FieldsTest, TestRoundtripFrame) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto metadata = jxl::make_unique<CodecMetadata>();
  FrameHeader h(metadata.get());
  h.extensions = 0x800;

  size_t extension_bits = 999;
  size_t total_bits = 999;  // Initialize as garbage.
  ASSERT_TRUE(Bundle::CanEncode(h, &extension_bits, &total_bits));
  EXPECT_EQ(0u, extension_bits);
  BitWriter writer{memory_manager};
  ASSERT_TRUE(WriteFrameHeader(h, &writer, nullptr));
  EXPECT_EQ(total_bits, writer.BitsWritten());
  writer.ZeroPadToByte();

  FrameHeader h2(metadata.get());
  BitReader reader(writer.GetSpan());
  ASSERT_TRUE(ReadFrameHeader(&reader, &h2));
  EXPECT_EQ(total_bits, reader.TotalBitsConsumed());
  EXPECT_TRUE(reader.Close());

  EXPECT_EQ(h.extensions, h2.extensions);
  EXPECT_EQ(h.flags, h2.flags);
}

// Ensure out-of-bounds values cause an error.
TEST(FieldsTest, TestOutOfRange) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  SizeHeader h;
  ASSERT_TRUE(h.Set(0xFFFFFFFFull, 0xFFFFFFFFull));
  size_t extension_bits = 999;
  size_t total_bits = 999;  // Initialize as garbage.
  ASSERT_FALSE(Bundle::CanEncode(h, &extension_bits, &total_bits));
}

struct OldBundle : public Fields {
  OldBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(OldBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(
        visitor->U32(Val(1), Bits(2), Bits(3), Bits(4), 1, &old_small));
    JXL_QUIET_RETURN_IF_ERROR(visitor->F16(1.125f, &old_f));
    JXL_QUIET_RETURN_IF_ERROR(
        visitor->U32(Bits(7), Bits(12), Bits(16), Bits(32), 0, &old_large));

    JXL_QUIET_RETURN_IF_ERROR(visitor->BeginExtensions(&extensions));
    return visitor->EndExtensions();
  }

  uint32_t old_small;
  float old_f;
  uint32_t old_large;
  uint64_t extensions;
};

struct NewBundle : public Fields {
  NewBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(NewBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(
        visitor->U32(Val(1), Bits(2), Bits(3), Bits(4), 1, &old_small));
    JXL_QUIET_RETURN_IF_ERROR(visitor->F16(1.125f, &old_f));
    JXL_QUIET_RETURN_IF_ERROR(
        visitor->U32(Bits(7), Bits(12), Bits(16), Bits(32), 0, &old_large));

    JXL_QUIET_RETURN_IF_ERROR(visitor->BeginExtensions(&extensions));
    if (visitor->Conditional((extensions & 1) != 0)) {
      JXL_QUIET_RETURN_IF_ERROR(
          visitor->U32(Val(2), Bits(2), Bits(3), Bits(4), 2, &new_small));
      JXL_QUIET_RETURN_IF_ERROR(visitor->F16(-2.0f, &new_f));
    }
    if (visitor->Conditional((extensions & 2) != 0)) {
      JXL_QUIET_RETURN_IF_ERROR(
          visitor->U32(Bits(9), Bits(12), Bits(16), Bits(32), 0, &new_large));
    }
    return visitor->EndExtensions();
  }

  uint32_t old_small;
  float old_f;
  uint32_t old_large;
  uint64_t extensions;

  // If extensions & 1
  uint32_t new_small = 2;
  float new_f = -2.0f;
  // If extensions & 2
  uint32_t new_large = 0;
};

TEST(FieldsTest, TestNewDecoderOldData) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  OldBundle old_bundle;
  old_bundle.old_large = 123;
  old_bundle.old_f = 3.75f;
  old_bundle.extensions = 0;

  // Write to bit stream
  const size_t kMaxOutBytes = 999;
  BitWriter writer{memory_manager};
  // Make sure values are initialized by code under test.
  size_t extension_bits = 12345;
  size_t total_bits = 12345;
  ASSERT_TRUE(Bundle::CanEncode(old_bundle, &extension_bits, &total_bits));
  ASSERT_LE(total_bits, kMaxOutBytes * kBitsPerByte);
  EXPECT_EQ(0u, extension_bits);
  AuxOut aux_out;
  ASSERT_TRUE(Bundle::Write(old_bundle, &writer, LayerType::Header, &aux_out));

  ASSERT_TRUE(writer.WithMaxBits(kMaxOutBytes * kBitsPerByte - total_bits,
                                 LayerType::Header, nullptr, [&] {
                                   writer.Write(20, 0xA55A);  // sentinel
                                   writer.ZeroPadToByte();
                                   return true;
                                 }));

  Bytes bytes = writer.GetSpan();
  ASSERT_LE(bytes.size(), kMaxOutBytes);
  BitReader reader(bytes);
  NewBundle new_bundle;
  ASSERT_TRUE(Bundle::Read(&reader, &new_bundle));
  EXPECT_EQ(reader.TotalBitsConsumed(),
            aux_out.layer(LayerType::Header).total_bits);
  EXPECT_EQ(reader.ReadBits(20), 0xA55Au);
  EXPECT_TRUE(reader.Close());

  // Old fields are the same in both
  EXPECT_EQ(old_bundle.extensions, new_bundle.extensions);
  EXPECT_EQ(old_bundle.old_small, new_bundle.old_small);
  EXPECT_EQ(old_bundle.old_f, new_bundle.old_f);
  EXPECT_EQ(old_bundle.old_large, new_bundle.old_large);
  // New fields match their defaults
  EXPECT_EQ(2u, new_bundle.new_small);
  EXPECT_EQ(-2.0f, new_bundle.new_f);
  EXPECT_EQ(0u, new_bundle.new_large);
}

TEST(FieldsTest, TestOldDecoderNewData) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  NewBundle new_bundle;
  new_bundle.old_large = 123;
  new_bundle.extensions = 3;
  new_bundle.new_f = 999.0f;
  new_bundle.new_large = 456;

  // Write to bit stream
  constexpr size_t kMaxOutBytes = 999;
  BitWriter writer{memory_manager};
  // Make sure values are initialized by code under test.
  size_t extension_bits = 12345;
  size_t total_bits = 12345;
  ASSERT_TRUE(Bundle::CanEncode(new_bundle, &extension_bits, &total_bits));
  EXPECT_NE(0u, extension_bits);
  AuxOut aux_out;
  ASSERT_TRUE(Bundle::Write(new_bundle, &writer, LayerType::Header, &aux_out));
  ASSERT_LE(aux_out.layer(LayerType::Header).total_bits,
            kMaxOutBytes * kBitsPerByte);

  ASSERT_TRUE(writer.WithMaxBits(
      kMaxOutBytes * kBitsPerByte - aux_out.layer(LayerType::Header).total_bits,
      LayerType::Header, nullptr, [&] {
        // Ensure Read skips the additional fields
        writer.Write(20, 0xA55A);  // sentinel
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  OldBundle old_bundle;
  ASSERT_TRUE(Bundle::Read(&reader, &old_bundle));
  EXPECT_EQ(reader.TotalBitsConsumed(),
            aux_out.layer(LayerType::Header).total_bits);
  EXPECT_EQ(reader.ReadBits(20), 0xA55Au);
  EXPECT_TRUE(reader.Close());

  // Old fields are the same in both
  EXPECT_EQ(new_bundle.extensions, old_bundle.extensions);
  EXPECT_EQ(new_bundle.old_small, old_bundle.old_small);
  EXPECT_EQ(new_bundle.old_f, old_bundle.old_f);
  EXPECT_EQ(new_bundle.old_large, old_bundle.old_large);
  // (Can't check new fields because old decoder doesn't know about them)
}

struct NestedInnerBundle : public Fields {
  NestedInnerBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(NestedInnerBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(visitor->Bits(4, 0, &val));
    JXL_QUIET_RETURN_IF_ERROR(visitor->BeginExtensions(&extensions));
    return visitor->EndExtensions();
  }

  uint32_t val;
  uint64_t extensions;
};

struct NestedOuterBundle : public Fields {
  NestedOuterBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(NestedOuterBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(visitor->VisitNested(&inner));
    JXL_QUIET_RETURN_IF_ERROR(visitor->BeginExtensions(&extensions));
    return visitor->EndExtensions();
  }

  NestedInnerBundle inner;
  uint64_t extensions;
};

struct ExtensionContainingNestedBundle : public Fields {
  ExtensionContainingNestedBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(ExtensionContainingNestedBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(visitor->Bits(4, 0, &outer_val));
    JXL_QUIET_RETURN_IF_ERROR(visitor->BeginExtensions(&extensions));
    if (visitor->Conditional((extensions & 1) != 0)) {
      JXL_QUIET_RETURN_IF_ERROR(visitor->VisitNested(&inner));
    }
    return visitor->EndExtensions();
  }

  uint32_t outer_val;
  uint64_t extensions;
  NestedInnerBundle inner;
};

struct OverflowCheckBitsBundle : public Fields {
  OverflowCheckBitsBundle() { Bundle::Init(this); }
  JXL_FIELDS_NAME(OverflowCheckBitsBundle)

  Status VisitFields(Visitor* JXL_RESTRICT visitor) override {
    JXL_QUIET_RETURN_IF_ERROR(visitor->Bits(4, 0, &tag));
    if (visitor->IsReading()) {
      JXL_RETURN_IF_ERROR(
          CheckHasEnoughBits(visitor, std::numeric_limits<size_t>::max()));
    }
    return true;
  }

  uint32_t tag;
};

TEST(FieldsTest, NestedBundleInnerExtensionOuterNone) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      writer.WithMaxBits(128, LayerType::Header, nullptr, [&]() -> Status {
        writer.Write(4, 5);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(1, &writer));  // inner.extensions = 1
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(8, &writer));  // inner ext[0] = 8 bits
        writer.Write(8, 0xAA);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(0, &writer));  // outer.extensions = 0
        writer.Write(8, 0x5A);             // sentinel
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  NestedOuterBundle decoded;
  ASSERT_TRUE(Bundle::Read(&reader, &decoded));
  EXPECT_EQ(5u, decoded.inner.val);
  EXPECT_EQ(1u, decoded.inner.extensions);
  EXPECT_EQ(0u, decoded.extensions);
  EXPECT_EQ(0x5Au, reader.ReadFixedBits<8>());
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, NestedBundleBothHaveExtensions) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      writer.WithMaxBits(128, LayerType::Header, nullptr, [&]() -> Status {
        writer.Write(4, 7);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(1, &writer));  // inner.extensions = 1
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(8, &writer));  // inner ext[0] = 8 bits
        writer.Write(8, 0xAA);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(1, &writer));  // outer.extensions = 1
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(4, &writer));  // outer ext[0] = 4 bits
        writer.Write(4, 0xF);
        writer.Write(8, 0x5A);  // sentinel
        writer.Write(8, 0x00);
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  NestedOuterBundle decoded;
  ASSERT_TRUE(Bundle::Read(&reader, &decoded));
  EXPECT_EQ(7u, decoded.inner.val);
  EXPECT_EQ(1u, decoded.inner.extensions);
  EXPECT_EQ(1u, decoded.extensions);
  EXPECT_EQ(0x5Au, reader.ReadFixedBits<8>());
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, TrulyNestedBundleInsideExtension) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  // Inner bundle takes: 4 (val) + 6 (ext=1) + 6 (size=8) + 8 (payload) = 24
  // bits. Add 6 unknown trailing outer extension bits -> 30 total outer bits.
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      writer.WithMaxBits(256, LayerType::Header, nullptr, [&]() -> Status {
        writer.Write(4, 9);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(1, &writer));  // outer.extensions = 1
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(30, &writer));  // outer ext[0] = 30b
        // Inner bundle inside outer extension:
        writer.Write(4, 3);
        JXL_RETURN_IF_ERROR(
            U64Coder::Write(1, &writer));  // inner.extensions = 1
        JXL_RETURN_IF_ERROR(U64Coder::Write(8, &writer));  // inner ext[0] = 8b
        writer.Write(8, 0xCC);
        // Remaining 6 unknown bits of outer extension:
        writer.Write(6, 0x2A);
        // Trailing sentinel:
        writer.Write(8, 0xA5);
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  ExtensionContainingNestedBundle decoded;
  ASSERT_TRUE(Bundle::Read(&reader, &decoded));
  EXPECT_EQ(9u, decoded.outer_val);
  EXPECT_EQ(1u, decoded.extensions);
  EXPECT_EQ(3u, decoded.inner.val);
  EXPECT_EQ(1u, decoded.inner.extensions);
  EXPECT_EQ(0xA5u, reader.ReadFixedBits<8>());
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, FrameHeaderWithLoopFilterExtension) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto metadata = jxl::make_unique<CodecMetadata>();
  FrameHeader base(metadata.get());
  base.loop_filter.gab = false;
  base.loop_filter.epf_iters = 0;

  size_t ext_bits = 0;
  size_t total_bits = 0;
  ASSERT_TRUE(Bundle::CanEncode(base, &ext_bits, &total_bits));
  ASSERT_GE(total_bits, 4u);

  BitWriter base_writer{memory_manager};
  ASSERT_TRUE(WriteFrameHeader(base, &base_writer, nullptr));
  base_writer.ZeroPadToByte();

  // Copy all fields before the trailing 4 bits (2-bit U64(0) for
  // loop_filter.extensions and 2-bit U64(0) for FrameHeader.extensions), then
  // splice in an 8-bit LoopFilter extension and FrameHeader.extensions = 0.
  BitReader base_reader(base_writer.GetSpan());
  BitWriter patched_writer{memory_manager};
  ASSERT_TRUE(patched_writer.WithMaxBits(
      total_bits + 64, LayerType::Header, nullptr, [&]() -> Status {
        for (size_t i = 0; i < total_bits - 4; ++i) {
          patched_writer.Write(1, base_reader.ReadFixedBits<1>());
        }
        EXPECT_EQ(0u, base_reader.ReadFixedBits<4>());
        JXL_RETURN_IF_ERROR(U64Coder::Write(1, &patched_writer));
        JXL_RETURN_IF_ERROR(U64Coder::Write(8, &patched_writer));
        patched_writer.Write(8, 0xAB);
        JXL_RETURN_IF_ERROR(U64Coder::Write(0, &patched_writer));
        patched_writer.Write(8, 0x5A);  // trailing sentinel
        patched_writer.ZeroPadToByte();
        return true;
      }));
  EXPECT_TRUE(base_reader.Close());

  BitReader reader(patched_writer.GetSpan());
  FrameHeader decoded(metadata.get());
  ASSERT_TRUE(ReadFrameHeader(&reader, &decoded));
  EXPECT_FALSE(decoded.loop_filter.gab);
  EXPECT_EQ(0u, decoded.loop_filter.epf_iters);
  EXPECT_EQ(1u, decoded.loop_filter.extensions);
  EXPECT_EQ(0u, decoded.extensions);
  EXPECT_EQ(0x5Au, reader.ReadFixedBits<8>());
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, ExtensionSizeOverflowAndTooLargeRejected) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  {
    // Extension size exceeding 32-bit size_t and buffer length must fail with
    // kNotEnoughBytes without truncation.
    BitWriter writer{memory_manager};
    ASSERT_TRUE(
        writer.WithMaxBits(128, LayerType::Header, nullptr, [&]() -> Status {
          writer.Write(4, 1);
          JXL_RETURN_IF_ERROR(U64Coder::Write(1, &writer));
          JXL_RETURN_IF_ERROR(U64Coder::Write(uint64_t{1} << 40, &writer));
          writer.ZeroPadToByte();
          return true;
        }));
    BitReader reader(writer.GetSpan());
    NestedInnerBundle decoded;
    Status s = Bundle::Read(&reader, &decoded);
    EXPECT_EQ(StatusCode::kNotEnoughBytes, s.code());
    EXPECT_TRUE(reader.Close());

    BitReader can_read_br(writer.GetSpan());
    EXPECT_FALSE(Bundle::CanRead(&can_read_br, &decoded));
    EXPECT_TRUE(can_read_br.Close());
  }
  {
    // Two extension sizes summing past UINT64_MAX must fail cleanly.
    BitWriter writer{memory_manager};
    ASSERT_TRUE(
        writer.WithMaxBits(256, LayerType::Header, nullptr, [&]() -> Status {
          writer.Write(4, 1);
          JXL_RETURN_IF_ERROR(U64Coder::Write(3, &writer));  // 2 extensions
          JXL_RETURN_IF_ERROR(
              U64Coder::Write(std::numeric_limits<uint64_t>::max(), &writer));
          JXL_RETURN_IF_ERROR(U64Coder::Write(1, &writer));
          writer.ZeroPadToByte();
          return true;
        }));
    BitReader reader(writer.GetSpan());
    NestedInnerBundle decoded;
    EXPECT_FALSE(Bundle::Read(&reader, &decoded));
    EXPECT_TRUE(reader.Close());
  }
}

TEST(FieldsTest, CheckHasEnoughBitsOverflowRejected) {
  uint8_t buf[8] = {0x05};
  BitReader reader(Bytes(buf, sizeof(buf)));
  OverflowCheckBitsBundle bundle;
  Status s = Bundle::Read(&reader, &bundle);
  EXPECT_EQ(StatusCode::kNotEnoughBytes, s.code());
  EXPECT_TRUE(reader.Close());
}

TEST(FieldsTest, BitsCoderBoundsAndInvalidWidth) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  size_t encoded_bits = 0;
  EXPECT_TRUE(BitsCoder::CanEncode(0, 0, &encoded_bits));
  EXPECT_EQ(0u, encoded_bits);
  EXPECT_FALSE(BitsCoder::CanEncode(0, 1, &encoded_bits));
  EXPECT_TRUE(BitsCoder::CanEncode(32, std::numeric_limits<uint32_t>::max(),
                                   &encoded_bits));
  EXPECT_EQ(32u, encoded_bits);
  EXPECT_FALSE(BitsCoder::CanEncode(33, 0, &encoded_bits));
  EXPECT_FALSE(BitsCoder::CanEncode(64, 0, &encoded_bits));

  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      writer.WithMaxBits(64, LayerType::Header, nullptr, [&]() -> Status {
        EXPECT_FALSE(BitsCoder::Write(33, 0, &writer));
        EXPECT_FALSE(BitsCoder::Write(64, 0, &writer));
        return true;
      }));
}

TEST(FieldsTest, F16CoderRejectsNaNAndInfAndZeroesOutput) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  const uint16_t invalid_f16[] = {0x7C00, 0xFC00, 0x7E00, 0x7D01, 0xFFFF};
  for (uint16_t bits16 : invalid_f16) {
    uint8_t raw[2] = {static_cast<uint8_t>(bits16 & 0xFF),
                      static_cast<uint8_t>(bits16 >> 8)};
    BitReader reader(Bytes(raw, sizeof(raw)));
    float out = 123.5f;
    EXPECT_FALSE(F16Coder::Read(&reader, &out));
    EXPECT_EQ(0.0f, out);
    EXPECT_TRUE(reader.Close());
  }
}

TEST(FieldsTest, PreviewAndSizeHeaderBounds) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  PreviewHeader p;
  EXPECT_FALSE(p.Set(0, 16));
  EXPECT_FALSE(p.Set(16, 0));
  if (sizeof(size_t) > sizeof(uint32_t)) {
    const size_t over32 = static_cast<size_t>((uint64_t{1} << 32) + 16);
    const size_t exact_2p32 = static_cast<size_t>(uint64_t{1} << 32);
    EXPECT_FALSE(p.Set(over32, 16));
    EXPECT_FALSE(p.Set(16, over32));
    EXPECT_FALSE(p.Set(exact_2p32, 16));
  }
  // Values whose 2:1 product would wrap 32-bit uint32_t must not mis-select a
  // fixed aspect ratio.
  SizeHeader s;
  ASSERT_TRUE(s.Set(0x80000000u, 0xC0000000u));
  EXPECT_EQ(0x80000000u, s.xsize());
  EXPECT_EQ(0xC0000000u, s.ysize());
  ASSERT_TRUE(s.Set(10u, 0x80000005u));
  EXPECT_EQ(10u, s.xsize());
  EXPECT_EQ(0x80000005u, s.ysize());
  ASSERT_TRUE(p.Set(16u, 0x80000008u));
  EXPECT_EQ(16u, p.xsize());
  EXPECT_EQ(0x80000008u, p.ysize());
}

}  // namespace
}  // namespace jxl
