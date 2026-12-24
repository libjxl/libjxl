// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/base/exif.h"

#include <jxl/codestream_header.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/extras/exif.h"
#include "lib/jxl/base/byte_cursor.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

struct IfdEntry {
  uint16_t tag;
  uint16_t type;
  uint32_t count;
  uint16_t value;
};

void PutU16(std::vector<uint8_t>* out, bool be, uint16_t v) {
  if (be) {
    out->push_back(static_cast<uint8_t>(v >> 8));
    out->push_back(static_cast<uint8_t>(v));
  } else {
    out->push_back(static_cast<uint8_t>(v));
    out->push_back(static_cast<uint8_t>(v >> 8));
  }
}

void PutU32(std::vector<uint8_t>* out, bool be, uint32_t v) {
  if (be) {
    out->push_back(static_cast<uint8_t>(v >> 24));
    out->push_back(static_cast<uint8_t>(v >> 16));
    out->push_back(static_cast<uint8_t>(v >> 8));
    out->push_back(static_cast<uint8_t>(v));
  } else {
    out->push_back(static_cast<uint8_t>(v));
    out->push_back(static_cast<uint8_t>(v >> 8));
    out->push_back(static_cast<uint8_t>(v >> 16));
    out->push_back(static_cast<uint8_t>(v >> 24));
  }
}

// Builds an Exif blob with IFD0 at ifd_offset, the given entries, a zero next
// IFD offset, and padding trailing bytes.
std::vector<uint8_t> MakeExif(bool be, uint32_t ifd_offset,
                              const std::vector<IfdEntry>& entries,
                              size_t trailing = 4) {
  std::vector<uint8_t> out;
  if (be) {
    out = {'M', 'M', 0, 42};
  } else {
    out = {'I', 'I', 42, 0};
  }
  PutU32(&out, be, ifd_offset);
  out.resize(ifd_offset, 0);
  PutU16(&out, be, static_cast<uint16_t>(entries.size()));
  for (const IfdEntry& e : entries) {
    PutU16(&out, be, e.tag);
    PutU16(&out, be, e.type);
    PutU32(&out, be, e.count);
    PutU16(&out, be, e.value);
    PutU16(&out, be, 0);
  }
  PutU32(&out, be, 0);
  out.resize(out.size() + trailing, 0);
  return out;
}

JxlOrientation OrientationOf(const std::vector<uint8_t>& exif) {
  JxlOrientation orientation = JXL_ORIENT_IDENTITY;
  InterpretExif(exif, &orientation);
  return orientation;
}

TEST(ByteCursorTest, ReadsRespectBounds) {
  const std::vector<uint8_t> data = {1, 2, 3, 4, 5};
  ByteCursor c = MakeByteCursor(data);
  uint8_t u8 = 0;
  uint16_t u16 = 0;
  uint32_t u32 = 0;
  uint64_t u64 = 0;
  EXPECT_EQ(5u, c.remaining());
  ASSERT_TRUE(c.ReadU8(&u8));
  EXPECT_EQ(1u, u8);
  ASSERT_TRUE(c.ReadU16(true, &u16));
  EXPECT_EQ(0x0203u, u16);
  ASSERT_TRUE(c.ReadU16(false, &u16));
  EXPECT_EQ(0x0504u, u16);
  EXPECT_EQ(0u, c.remaining());
  EXPECT_FALSE(c.ReadU8(&u8));
  EXPECT_EQ(5u, c.pos());

  ASSERT_TRUE(c.Seek(0));
  EXPECT_FALSE(c.ReadU64(true, &u64));
  EXPECT_EQ(0u, c.pos());
  EXPECT_FALSE(c.ReadU64(false, &u64));
  ASSERT_TRUE(c.ReadLE32(&u32));
  EXPECT_EQ(0x04030201u, u32);
  EXPECT_FALSE(c.ReadLE32(&u32));
  ASSERT_TRUE(c.Seek(0));
  ASSERT_TRUE(c.ReadU32(true, &u32));
  EXPECT_EQ(0x01020304u, u32);
  EXPECT_FALSE(c.ReadU32(false, &u32));
  EXPECT_EQ(4u, c.pos());
}

TEST(ByteCursorTest, ReadU64BothEndiannesses) {
  const std::vector<uint8_t> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  ByteCursor c = MakeByteCursor(data);
  uint64_t v = 0;
  ASSERT_TRUE(c.ReadU64(true, &v));
  EXPECT_EQ(0x0102030405060708ull, v);
  ASSERT_TRUE(c.Seek(1));
  ASSERT_TRUE(c.ReadU64(false, &v));
  EXPECT_EQ(0x0908070605040302ull, v);
  EXPECT_EQ(9u, c.pos());
  EXPECT_TRUE(c.empty());
}

TEST(ByteCursorTest, ZeroLengthReadsAndSlices) {
  const std::vector<uint8_t> data = {1, 2};
  ByteCursor c = MakeByteCursor(data);
  Bytes out;
  ASSERT_TRUE(c.Seek(2));
  EXPECT_TRUE(c.ReadBytes(0, &out));
  EXPECT_EQ(0u, out.size());
  EXPECT_TRUE(c.Slice(2, 0, &out));
  EXPECT_EQ(0u, out.size());
  EXPECT_TRUE(c.Slice(0, 0, &out));
  ByteCursor empty;
  EXPECT_TRUE(empty.Slice(0, 0, &out));
  EXPECT_TRUE(empty.ReadBytes(0, &out));
  EXPECT_FALSE(empty.ReadBytes(1, &out));
}

TEST(ByteCursorTest, SkipSeekAndSliceFailClosed) {
  const std::vector<uint8_t> data = {9, 8, 7, 6};
  ByteCursor c = MakeByteCursor(data);
  EXPECT_FALSE(c.Skip(5));
  EXPECT_EQ(0u, c.pos());
  EXPECT_TRUE(c.Skip(4));
  EXPECT_FALSE(c.Skip(1));
  EXPECT_FALSE(c.Seek(5));
  EXPECT_EQ(4u, c.pos());
  EXPECT_TRUE(c.Seek(4));
  // Enormous counts must not wrap around the remaining-size check.
  EXPECT_FALSE(c.Skip(static_cast<size_t>(-1)));
  EXPECT_FALSE(c.CanRead(static_cast<size_t>(-1)));

  Bytes slice;
  EXPECT_TRUE(c.Slice(1, 2, &slice));
  EXPECT_EQ(2u, slice.size());
  EXPECT_EQ(8u, slice[0]);
  EXPECT_FALSE(c.Slice(3, 2, &slice));
  EXPECT_FALSE(c.Slice(5, 0, &slice));
  EXPECT_FALSE(c.Slice(static_cast<size_t>(-1), 1, &slice));
  EXPECT_FALSE(c.Slice(1, static_cast<size_t>(-1), &slice));

  ASSERT_TRUE(c.Seek(2));
  Bytes tail;
  EXPECT_FALSE(c.ReadBytes(3, &tail));
  ASSERT_TRUE(c.ReadBytes(2, &tail));
  EXPECT_EQ(2u, tail.size());
  EXPECT_EQ(7u, tail[0]);
}

TEST(ByteCursorTest, MutableWriteIsBoundsChecked) {
  std::vector<uint8_t> data = {0, 0, 0};
  MutableByteCursor c = MakeMutableByteCursor(data);
  EXPECT_TRUE(c.WriteU16At(1, true, 0xABCD));
  EXPECT_EQ(0xABu, data[1]);
  EXPECT_EQ(0xCDu, data[2]);
  EXPECT_FALSE(c.WriteU16At(2, false, 0x1234));
  EXPECT_FALSE(c.WriteU16At(3, false, 0x1234));
  EXPECT_FALSE(c.WriteU16At(static_cast<size_t>(-1), false, 0x1234));
  EXPECT_EQ(0xCDu, data[2]);
  EXPECT_TRUE(c.WriteU16At(0, false, 0x1234));
  EXPECT_EQ(0x34u, data[0]);
  EXPECT_EQ(0x12u, data[1]);
}

TEST(ByteCursorTest, EmptyCursor) {
  ByteCursor c;
  uint8_t v = 0;
  EXPECT_EQ(0u, c.size());
  EXPECT_TRUE(c.empty());
  EXPECT_FALSE(c.ReadU8(&v));
  EXPECT_TRUE(c.Seek(0));
  EXPECT_FALSE(c.Seek(1));
}

class ExifOrientationTest : public ::testing::TestWithParam<bool> {};

TEST_P(ExifOrientationTest, ReadsOrientation) {
  const bool be = GetParam();
  for (uint16_t o = 1; o <= 8; ++o) {
    const std::vector<uint8_t> exif =
        MakeExif(be, 8, {{0x0100, 3, 1, 5}, {kExifOrientationTag, 3, 1, o}});
    bool bigendian = !be;
    EXPECT_TRUE(IsExif(exif, &bigendian));
    EXPECT_EQ(be, bigendian);
    EXPECT_EQ(static_cast<JxlOrientation>(o), OrientationOf(exif));
    EXPECT_NE(0u, FindExifTagPosition(exif, kExifOrientationTag));
  }
}

TEST_P(ExifOrientationTest, IfdNotAtHeaderEnd) {
  const bool be = GetParam();
  const std::vector<uint8_t> exif =
      MakeExif(be, 20, {{kExifOrientationTag, 3, 1, 6}});
  EXPECT_EQ(JXL_ORIENT_ROTATE_90_CW, OrientationOf(exif));
}

TEST_P(ExifOrientationTest, RejectsInvalidOrientationValues) {
  const bool be = GetParam();
  for (const IfdEntry& e :
       std::vector<IfdEntry>{{kExifOrientationTag, 3, 1, 0},
                             {kExifOrientationTag, 3, 1, 9},
                             {kExifOrientationTag, 4, 1, 6},
                             {kExifOrientationTag, 3, 2, 6}}) {
    EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(MakeExif(be, 8, {e})));
  }
  // Missing orientation tag.
  EXPECT_EQ(JXL_ORIENT_IDENTITY,
            OrientationOf(MakeExif(be, 8, {{0x0100, 3, 1, 6}})));
}

TEST_P(ExifOrientationTest, EveryTruncationIsSafe) {
  const bool be = GetParam();
  const std::vector<uint8_t> full =
      MakeExif(be, 8, {{0x0100, 3, 1, 5}, {kExifOrientationTag, 3, 1, 6}}, 8);
  for (size_t n = 0; n < full.size(); ++n) {
    std::vector<uint8_t> truncated(full.begin(), full.begin() + n);
    const JxlOrientation o = OrientationOf(truncated);
    EXPECT_TRUE(o == JXL_ORIENT_IDENTITY || o == JXL_ORIENT_ROTATE_90_CW)
        << "n=" << n;
    std::vector<uint8_t> reset = truncated;
    ResetExifOrientation(reset);
    EXPECT_EQ(truncated.size(), reset.size());
  }
}

TEST_P(ExifOrientationTest, RejectsBadOffsets) {
  const bool be = GetParam();
  for (uint32_t offset : {0u, 4u, 7u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
    std::vector<uint8_t> exif =
        MakeExif(be, 8, {{kExifOrientationTag, 3, 1, 6}});
    std::vector<uint8_t> field;
    PutU32(&field, be, offset);
    for (size_t i = 0; i < 4; ++i) exif[4 + i] = field[i];
    EXPECT_EQ(0u, FindExifTagPosition(exif, kExifOrientationTag))
        << "offset=" << offset;
    EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(exif));
    const std::vector<uint8_t> before = exif;
    ResetExifOrientation(exif);
    EXPECT_EQ(before, exif);
  }
}

TEST_P(ExifOrientationTest, HugeTagCountStopsAtEnd) {
  const bool be = GetParam();
  std::vector<uint8_t> exif = MakeExif(be, 8, {{0x0100, 3, 1, 5}}, 0);
  // Claim 65535 entries while only one is present and no orientation tag.
  std::vector<uint8_t> count;
  PutU16(&count, be, 65535);
  exif[8] = count[0];
  exif[9] = count[1];
  EXPECT_EQ(0u, FindExifTagPosition(exif, kExifOrientationTag));
  EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(exif));
}

TEST_P(ExifOrientationTest, ResetOrientation) {
  const bool be = GetParam();
  std::vector<uint8_t> exif =
      MakeExif(be, 8, {{0x0100, 3, 1, 5}, {kExifOrientationTag, 3, 1, 8}});
  EXPECT_EQ(JXL_ORIENT_ROTATE_90_CCW, OrientationOf(exif));
  ResetExifOrientation(exif);
  EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(exif));
  // Other entries are untouched.
  const std::vector<uint8_t> expected =
      MakeExif(be, 8, {{0x0100, 3, 1, 5}, {kExifOrientationTag, 3, 1, 1}});
  EXPECT_EQ(expected, exif);
}

TEST_P(ExifOrientationTest, ResetLeavesNonShortOrientationAlone) {
  const bool be = GetParam();
  std::vector<uint8_t> exif = MakeExif(be, 8, {{kExifOrientationTag, 4, 1, 8}});
  const std::vector<uint8_t> before = exif;
  ResetExifOrientation(exif);
  EXPECT_EQ(before, exif);
}

TEST_P(ExifOrientationTest, SlackByteBoundaryIsExact) {
  const bool be = GetParam();
  // One orientation entry at IFD offset 8: entry starts at byte 10.
  const std::vector<uint8_t> full =
      MakeExif(be, 8, {{kExifOrientationTag, 3, 1, 6}}, 0);
  ASSERT_EQ(26u, full.size());
  // 22 bytes: exactly 12 bytes remain at the entry, rejected by the legacy
  // one-byte slack rule.
  std::vector<uint8_t> exact(full.begin(), full.begin() + 22);
  EXPECT_EQ(0u, FindExifTagPosition(exact, kExifOrientationTag));
  JxlOrientation o = JXL_ORIENT_ROTATE_180;
  InterpretExif(exact, &o);
  EXPECT_EQ(JXL_ORIENT_ROTATE_180, o);
  std::vector<uint8_t> reset = exact;
  ResetExifOrientation(reset);
  EXPECT_EQ(exact, reset);
  // 23 bytes: 13 bytes remain, accepted.
  std::vector<uint8_t> slack(full.begin(), full.begin() + 23);
  EXPECT_NE(0u, FindExifTagPosition(slack, kExifOrientationTag));
  EXPECT_EQ(JXL_ORIENT_ROTATE_90_CW, OrientationOf(slack));
  ResetExifOrientation(slack);
  EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(slack));
  // 21 bytes: fails the legacy minimum-size check (offset + 14).
  std::vector<uint8_t> small(full.begin(), full.begin() + 21);
  EXPECT_EQ(0u, FindExifTagPosition(small, kExifOrientationTag));
}

TEST_P(ExifOrientationTest, TruncationsMatchExpectedPrefixBehavior) {
  const bool be = GetParam();
  const std::vector<uint8_t> full =
      MakeExif(be, 8, {{kExifOrientationTag, 3, 1, 6}}, 4);
  // Entry starts at 10; needs 13 remaining bytes to be read, so sizes below
  // 23 must not see the orientation, and sizes from 23 on must.
  for (size_t n = 0; n <= full.size(); ++n) {
    std::vector<uint8_t> t(full.begin(), full.begin() + n);
    const bool visible = n >= 23;
    EXPECT_EQ(visible ? JXL_ORIENT_ROTATE_90_CW : JXL_ORIENT_IDENTITY,
              OrientationOf(t))
        << "n=" << n;
    std::vector<uint8_t> reset = t;
    ResetExifOrientation(reset);
    if (visible) {
      EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(reset)) << "n=" << n;
    } else {
      EXPECT_EQ(t, reset) << "n=" << n;
    }
  }
}

TEST_P(ExifOrientationTest, InvalidExifKeepsCallerOrientation) {
  const bool be = GetParam();
  std::vector<JxlOrientation> starts = {JXL_ORIENT_ROTATE_180,
                                        JXL_ORIENT_ROTATE_90_CCW};
  for (JxlOrientation start : starts) {
    JxlOrientation o = start;
    InterpretExif(MakeExif(be, 8, {{0x0100, 3, 1, 6}}), &o);
    EXPECT_EQ(start, o);
    InterpretExif(std::vector<uint8_t>(40, 0x55), &o);
    EXPECT_EQ(start, o);
    InterpretExif({}, &o);
    EXPECT_EQ(start, o);
    const std::vector<uint8_t> full =
        MakeExif(be, 8, {{kExifOrientationTag, 3, 1, 6}}, 0);
    InterpretExif(std::vector<uint8_t>(full.begin(), full.begin() + 22), &o);
    EXPECT_EQ(start, o);
  }
}

TEST_P(ExifOrientationTest, DuplicateOrientationTagsUseFirst) {
  const bool be = GetParam();
  // First entry invalid (type LONG), second valid: first one wins, no-op.
  EXPECT_EQ(JXL_ORIENT_IDENTITY,
            OrientationOf(MakeExif(be, 8,
                                   {{kExifOrientationTag, 4, 1, 6},
                                    {kExifOrientationTag, 3, 1, 8}})));
  // Two valid entries: first one wins.
  EXPECT_EQ(JXL_ORIENT_ROTATE_90_CW,
            OrientationOf(MakeExif(be, 8,
                                   {{kExifOrientationTag, 3, 1, 6},
                                    {kExifOrientationTag, 3, 1, 8}})));
  std::vector<uint8_t> exif = MakeExif(
      be, 8, {{kExifOrientationTag, 3, 1, 6}, {kExifOrientationTag, 3, 1, 8}});
  ResetExifOrientation(exif);
  EXPECT_EQ(MakeExif(be, 8,
                     {{kExifOrientationTag, 3, 1, 1},
                      {kExifOrientationTag, 3, 1, 8}}),
            exif);
}

TEST_P(ExifOrientationTest, ResetNormalizesOutOfRangeShortValues) {
  const bool be = GetParam();
  for (uint16_t v : {uint16_t{0}, uint16_t{9}, uint16_t{65535}}) {
    std::vector<uint8_t> exif =
        MakeExif(be, 8, {{kExifOrientationTag, 3, 1, v}});
    ResetExifOrientation(exif);
    EXPECT_EQ(MakeExif(be, 8, {{kExifOrientationTag, 3, 1, 1}}), exif)
        << "v=" << v;
  }
}

JXL_GTEST_INSTANTIATE_TEST_SUITE_P(Endianness, ExifOrientationTest,
                                   ::testing::Bool());

TEST(ExifTest, RejectsNonExif) {
  bool be = false;
  EXPECT_FALSE(IsExif({}, &be));
  EXPECT_FALSE(IsExif(std::vector<uint8_t>({'M', 'M', 0, 42}), &be));
  // Minimum blob size is 12 bytes, even with a valid signature and IFD.
  const std::vector<uint8_t> tiny = {'I', 'I', 42, 0, 8, 0, 0, 0, 0, 0, 0};
  ASSERT_EQ(11u, tiny.size());
  EXPECT_FALSE(IsExif(tiny, &be));
  std::vector<uint8_t> twelve = tiny;
  twelve.push_back(0);
  EXPECT_TRUE(IsExif(twelve, &be));
  std::vector<uint8_t> junk(32, 0x55);
  EXPECT_FALSE(IsExif(junk, &be));
  EXPECT_EQ(0u, FindExifTagPosition(junk, kExifOrientationTag));
  EXPECT_EQ(JXL_ORIENT_IDENTITY, OrientationOf(junk));
  ResetExifOrientation(junk);
  EXPECT_EQ(std::vector<uint8_t>(32, 0x55), junk);
}

}  // namespace
}  // namespace jxl
