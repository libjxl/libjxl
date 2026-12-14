// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>
#include <jxl/encode.h>
#include <jxl/memory_manager.h>
#include <jxl/types.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "lib/extras/codec.h"
#include "lib/extras/codec_in_out.h"
#include "lib/extras/dec/color_hints.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/dec/jxl.h"
#include "lib/extras/enc/jxl.h"
#include "lib/extras/metrics.h"
#include "lib/extras/packed_image.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/random.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/butteraugli/butteraugli.h"
#include "lib/jxl/cms/color_encoding_cms.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/common.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/enc_fields.h"
#include "lib/jxl/enc_params.h"
#include "lib/jxl/enc_toc.h"
#include "lib/jxl/fields.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/headers.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/image_test_utils.h"
#include "lib/jxl/modular/encoding/enc_encoding.h"
#include "lib/jxl/modular/encoding/encoding.h"
#include "lib/jxl/modular/modular_image.h"
#include "lib/jxl/modular/options.h"
#include "lib/jxl/modular/transform/enc_palette.h"
#include "lib/jxl/modular/transform/enc_transform.h"
#include "lib/jxl/modular/transform/palette.h"
#include "lib/jxl/modular/transform/squeeze_params.h"
#include "lib/jxl/modular/transform/transform.h"
#include "lib/jxl/padded_bytes.h"
#include "lib/jxl/test_image.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

using ::jxl::test::ButteraugliDistance;
using ::jxl::test::ReadTestData;
using ::jxl::test::Roundtrip;
using ::jxl::test::TestImage;

void TestLosslessGroups(size_t group_size_shift) {
  const std::vector<uint8_t> orig = ReadTestData("jxl/flower/flower.png");
  TestImage t;
  ASSERT_TRUE(t.DecodeFromBytes(orig));
  t.ClearMetadata();
  ASSERT_TRUE(t.SetDimensions(t.ppf().xsize() / 4, t.ppf().ysize() / 4));

  extras::JXLCompressParams cparams;
  cparams.distance = 0.0f;
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, group_size_shift);
  extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {{3, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0}};

  extras::PackedPixelFile ppf_out;
  size_t compressed_size =
      Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
  EXPECT_LE(compressed_size, 280000u);
  float disntance2 = test::ComputeDistance2(t.ppf(), ppf_out);
  EXPECT_EQ(0.0f, disntance2);
}

TEST(ModularTest, RoundtripLosslessGroups128) { TestLosslessGroups(0); }

JXL_TSAN_SLOW_TEST(ModularTest, RoundtripLosslessGroups512) {
  TestLosslessGroups(2);
}

JXL_TSAN_SLOW_TEST(ModularTest, RoundtripLosslessGroups1024) {
  TestLosslessGroups(3);
}

void TestLarge(size_t dim, size_t co_dim, size_t group_size_shift) {
  for (bool wide : {true, false}) {
    size_t w = dim;
    size_t h = co_dim;
    if (!wide) std::swap(w, h);
    TestImage t;
    ASSERT_TRUE(t.SetDimensions(w, h));
    JXL_TEST_ASSIGN_OR_DIE(auto frame, t.AddFrame());
    frame.ZeroFill();
    extras::JXLCompressParams cparams;
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, group_size_shift);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, 1);
    cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR, 1);
    extras::JXLDecompressParams dparams;
    extras::PackedPixelFile ppf_out;
    size_t compressed_size =
        Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
    EXPECT_LE(compressed_size, 16384u);
  }
}

TEST(ModularTest, LargeGss0) {
  TestLarge(514 * 1024, 1, 0);
}

TEST(ModularTest, LargeGss1) {
  TestLarge(514 * 1024, 1, 1);
}

TEST(ModularTest, LargeGss2) {
  TestLarge(514 * 1024, 1, 2);
}

TEST(ModularTest, LargeGss3) {
  TestLarge(514 * 1024, 1, 3);
}

TEST(ModularTest, LargeMixedGss0) {
  TestLarge(65 * 1024, 17, 0);
}

TEST(ModularTest, LargeDcGss0) {
  TestLarge(129 * 1024, 64, 0);
}

/* DISABLED: uses 10+GiB memory */
/*
TEST(ModularTest, LargeDcGss1) {
  TestLarge(514 * 1024, 64, 1);
}

TEST(ModularTest, LargeDcGss2) {
  TestLarge(2051 * 1024, 64, 2);
}
*/

// An image of one row with one pixel per color.
Image ColorRow(const std::vector<std::vector<pixel_type>>& colors, size_t nb,
               int bitdepth) {
  JXL_TEST_ASSIGN_OR_DIE(
      Image image, Image::Create(jxl::test::MemoryManager(), colors.size(), 1,
                                 bitdepth, nb));
  for (size_t c = 0; c < nb; ++c) {
    pixel_type* row = image.channel[c].Row(0);
    for (size_t x = 0; x < colors.size(); ++x) row[x] = colors[x][c];
  }
  return image;
}

// Applies the lossless palette transform to copies of image twice: with
// nb_colors = 64, and with nb_colors = 65347, which lets the search insert
// 2^16 + 1 colors and so turns the packed-key table off (the original,
// map-only code). Checks that both give the same palette and indices, and
// appends the first result to *result.
void ExpectSamePaletteWithoutTable(const Image& image, size_t nb,
                                   std::vector<Image>* result,
                                   uint32_t* nb_colors) {
  const uint32_t kTableOff = 65536 - palette_internal::kImplicitPaletteSize;
  palette_internal::PackedColorTable probe;
  ASSERT_FALSE(probe.Init(image, 0, nb, kTableOff));
  std::vector<Image> out;
  uint32_t colors[2];
  const uint32_t limits[2] = {64, kTableOff};
  for (size_t i = 0; i < 2; ++i) {
    JXL_TEST_ASSIGN_OR_DIE(Image copy, Image::Clone(image));
    out.push_back(std::move(copy));
    Transform palette(TransformId::kPalette);
    palette.begin_c = 0;
    palette.num_c = nb;
    palette.nb_colors = limits[i];
    palette.ordered_palette = true;
    palette.lossy_palette = false;
    ASSERT_TRUE(TransformForward(palette, out[i], weighted::Header(), nullptr));
    EXPECT_EQ(0u, palette.nb_deltas);
    colors[i] = palette.nb_colors;
  }
  ASSERT_EQ(colors[0], colors[1]);
  ASSERT_EQ(2u, out[0].channel.size());
  ASSERT_EQ(2u, out[1].channel.size());
  for (size_t ch = 0; ch < 2; ++ch) {
    const Channel& a = out[0].channel[ch];
    const Channel& b = out[1].channel[ch];
    ASSERT_EQ(a.w, b.w);
    ASSERT_EQ(a.h, b.h);
    for (size_t y = 0; y < a.h; ++y) {
      for (size_t x = 0; x < a.w; ++x) {
        ASSERT_EQ(a.Row(y)[x], b.Row(y)[x]) << "ch=" << ch << " x=" << x;
      }
    }
  }
  result->push_back(std::move(out[0]));
  *nb_colors = colors[0];
}

// The palette search memoizes color lookups in a packed-key table when the
// channel ranges fit in 63 bits, and falls back to the map otherwise. The
// colors of this 16-bit RGBA image span the full range in every channel, so
// its 4-channel palette needs 64 bits and takes the fallback path (the encoder
// only tries a 3-channel palette when the 4-channel one is not used). The
// packed path is covered by PaletteLookupPackedKeys below.
TEST(ModularTest, PaletteLookupFullRange16Bit) {
  TestImage t;
  t.SetAllBitDepths(16).SetDataType(JXL_TYPE_UINT16);
  ASSERT_TRUE(t.SetChannels(4));
  ASSERT_TRUE(t.SetDimensions(320, 200));
  JXL_TEST_ASSIGN_OR_DIE(auto frame, t.AddFrame());
  uint32_t state = 777;
  float colors[40][4];
  for (auto& color : colors) {
    for (float& v : color) {
      state = state * 1103515245u + 12345u;
      const uint32_t r = (state >> 8) & 0xFFFF;
      v = ((r & 3) == 0 ? 0 : (r & 3) == 1 ? 65535 : r) / 65535.0f;
    }
  }
  for (size_t y = 0; y < 200; ++y) {
    for (size_t x = 0; x < 320; ++x) {
      const float* color = colors[((y / 8) * 41 + (x / 8) * 7) % 40];
      for (size_t c = 0; c < 4; ++c) {
        ASSERT_TRUE(frame.SetValue(y, x, c, color[c]));
      }
    }
  }
  for (int effort : {3, 7}) {
    extras::JXLCompressParams cparams;
    cparams.distance = 0.0f;
    cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, effort);
    extras::JXLDecompressParams dparams;
    extras::PackedPixelFile ppf_out;
    const size_t with_palette =
        Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
    EXPECT_EQ(0.0f, test::ComputeDistance2(t.ppf(), ppf_out));
    cparams.AddOption(JXL_ENC_FRAME_SETTING_PALETTE_COLORS, 0);
    const size_t without_palette =
        Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
    EXPECT_EQ(0.0f, test::ComputeDistance2(t.ppf(), ppf_out));
    EXPECT_LT(with_palette, without_palette);
  }
}

// Applies the lossless palette transform directly to images whose channel
// ranges put the packed-key lookup at its limits, checks that the result is
// the same as without the table, then inverts it and checks that every sample
// is restored. Channel ranges (max - min) need, per channel:
//   {8, 8, 8} bits                  24 bits in total: packed
//   {21, 21, 21} bits, negative     63 bits: packed (largest packed key)
//   {16, 16, 16, 15} bits, negative 63 bits with 4 channels: packed
//   {32, 0} bits, extreme values    32 bits, one constant channel: packed
//   {21, 21, 22} bits, negative     64 bits: falls back to the map
// Every image repeats each color many times, so both passes of the palette
// search look up colors that are already in the table.
TEST(ModularTest, PaletteLookupPackedKeys) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  struct Case {
    std::vector<int64_t> lo;  // per-channel minimum
    std::vector<int64_t> hi;  // per-channel maximum
    bool packed;              // whether the packed-key table is used
  };
  const int64_t m20 = int64_t{1} << 20;
  const int64_t m30 = int64_t{1} << 30;
  const std::vector<Case> cases = {
      {{0, 0, 0}, {255, 255, 255}, true},
      {{-m20, -m20, -m20}, {m20 - 1, m20 - 1, m20 - 1}, true},
      {{0, -32768, 0, -16384}, {65535, 32767, 65535, 16383}, true},
      {{-m30, 7}, {m30, 7}, true},
      {{-m20, -m20, -2 * m20}, {m20 - 1, m20 - 1, 2 * m20 - 1}, false},
  };
  const size_t xsize = 72;
  const size_t ysize = 40;
  const size_t kColors = 30;
  for (const Case& test_case : cases) {
    const size_t nb = test_case.lo.size();
    // Distinct colors; the first two hold every channel's minimum and maximum.
    std::vector<std::vector<pixel_type>> colors(kColors,
                                                std::vector<pixel_type>(nb));
    uint64_t state = 12345;
    for (size_t i = 0; i < kColors; ++i) {
      for (size_t c = 0; c < nb; ++c) {
        const int64_t lo = test_case.lo[c];
        const int64_t span = test_case.hi[c] - lo;
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const int64_t v =
            i == 0 ? lo
            : i == 1
                ? test_case.hi[c]
                : lo + static_cast<int64_t>((state >> 16) %
                                            static_cast<uint64_t>(span + 1));
        colors[i][c] = static_cast<pixel_type>(v);
      }
      colors[i][0] = static_cast<pixel_type>(
          i < 2 ? colors[i][0]
                : test_case.lo[0] + 2 + static_cast<int64_t>(i));  // distinct
    }
    JXL_TEST_ASSIGN_OR_DIE(Image image,
                           Image::Create(memory_manager, xsize, ysize, 24, nb));
    for (size_t y = 0; y < ysize; ++y) {
      for (size_t c = 0; c < nb; ++c) {
        pixel_type* row = image.channel[c].Row(y);
        for (size_t x = 0; x < xsize; ++x) {
          row[x] = colors[((y / 4) * 7 + (x / 3) * 3) % kColors][c];
        }
      }
    }
    palette_internal::PackedColorTable probe;
    EXPECT_EQ(test_case.packed, probe.Init(image, 0, nb, 64));
    std::vector<Image> same;
    uint32_t nb_colors = 0;
    ExpectSamePaletteWithoutTable(image, nb, &same, &nb_colors);
    ASSERT_EQ(1u, same.size());
    EXPECT_EQ(kColors, nb_colors);
    JXL_TEST_ASSIGN_OR_DIE(Image original, Image::Clone(image));
    Transform palette(TransformId::kPalette);
    palette.begin_c = 0;
    palette.num_c = nb;
    palette.nb_colors = 64;
    palette.ordered_palette = true;
    palette.lossy_palette = false;
    ASSERT_TRUE(TransformForward(palette, image, weighted::Header(), nullptr));
    // One palette meta-channel plus one index channel replace the nb channels.
    ASSERT_EQ(1u, image.nb_meta_channels);
    ASSERT_EQ(2u, image.channel.size());
    ASSERT_TRUE(palette.Inverse(image, weighted::Header(), nullptr));
    ASSERT_EQ(nb, image.channel.size());
    for (size_t c = 0; c < nb; ++c) {
      for (size_t y = 0; y < ysize; ++y) {
        const pixel_type* restored = image.channel[c].Row(y);
        const pixel_type* expected = original.channel[c].Row(y);
        for (size_t x = 0; x < xsize; ++x) {
          ASSERT_EQ(expected[x], restored[x]) << "c=" << c << " x=" << x;
        }
      }
    }
  }
}

// Direct checks of the packed-key table of the lossless palette search: when
// it is used, how large it is, that distinct colors get distinct keys below
// the empty-slot marker, and that lookups terminate and find every key again
// at the largest allowed load, also for nb_colors close to 2^32, where the
// capacity must not wrap around in a 32-bit size_t.
TEST(ModularTest, PaletteLookupTableLimits) {
  using palette_internal::kEmptyColorKey;
  using palette_internal::kImplicitPaletteSize;
  using palette_internal::PackedColorTable;
  struct Case {
    std::vector<int64_t> lo;  // per-channel minimum
    std::vector<int64_t> hi;  // per-channel maximum
    bool packed;
  };
  const int64_t m20 = int64_t{1} << 20;
  const int64_t m30 = int64_t{1} << 30;
  const int64_t m31 = int64_t{1} << 31;
  const int64_t kMin = std::numeric_limits<int32_t>::min();
  const int64_t kMax = std::numeric_limits<int32_t>::max();
  const std::vector<Case> cases = {
      // 8 + 8 + 8 = 24 bits
      {{0, 0, 0}, {255, 255, 255}, true},
      // 21 + 21 + 21 = 63 bits, negative values
      {{-m20, -m20, -m20}, {m20 - 1, m20 - 1, m20 - 1}, true},
      // 16 + 16 + 16 + 15 = 63 bits, 4 channels
      {{0, -32768, 0, -16384}, {65535, 32767, 65535, 16383}, true},
      // 32 + 0 bits: one constant channel
      {{-m30, 7}, {m30, 7}, true},
      // 32 + 31 + 0 = 63 bits: full int32 range; the constant channel is
      // shifted by 63
      {{kMin, 0, 5}, {kMax, m31 - 1, 5}, true},
      // 21 + 21 + 22 = 64 bits
      {{-m20, -m20, -2 * m20}, {m20 - 1, m20 - 1, 2 * m20 - 1}, false},
      // 32 + 32 = 64 bits
      {{kMin, kMin}, {kMax, kMax}, false},
      // 5 channels
      {{0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, false},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    const Case& test_case = cases[i];
    const size_t nb = test_case.lo.size();
    // Every combination of the extreme and middle values of each channel.
    std::vector<std::vector<pixel_type>> values(nb);
    for (size_t c = 0; c < nb; ++c) {
      const int64_t lo = test_case.lo[c];
      const int64_t hi = test_case.hi[c];
      for (int64_t v : {lo, lo + 1, lo + (hi - lo) / 2, hi - 1, hi}) {
        const pixel_type p = static_cast<pixel_type>(v);
        if (v < lo || v > hi ||
            std::find(values[c].begin(), values[c].end(), p) !=
                values[c].end()) {
          continue;
        }
        values[c].push_back(p);
      }
    }
    std::vector<std::vector<pixel_type>> colors;
    std::vector<size_t> digit(nb, 0);
    for (;;) {
      std::vector<pixel_type> color(nb);
      for (size_t c = 0; c < nb; ++c) color[c] = values[c][digit[c]];
      colors.push_back(color);
      size_t c = 0;
      while (c < nb && ++digit[c] == values[c].size()) digit[c++] = 0;
      if (c == nb) break;
    }
    const Image image = ColorRow(colors, nb, 24);
    PackedColorTable table;
    ASSERT_EQ(test_case.packed, table.Init(image, 0, nb, 1024)) << i;
    if (!test_case.packed) continue;
    std::vector<const pixel_type*> rows(nb);
    for (size_t c = 0; c < nb; ++c) rows[c] = image.channel[c].Row(0);
    std::set<uint64_t> keys;
    std::vector<size_t> slots;
    for (size_t x = 0; x < colors.size(); ++x) {
      const uint64_t key = table.Key(rows, x);
      EXPECT_EQ(0u, key >> 63) << i;
      EXPECT_TRUE(keys.insert(key).second) << "duplicate key, case " << i;
      bool found;
      slots.push_back(table.Find(key, &found));
      EXPECT_FALSE(found);
    }
    for (size_t x = 0; x < colors.size(); ++x) {
      bool found;
      EXPECT_EQ(slots[x], table.Find(table.Key(rows, x), &found));
      EXPECT_TRUE(found);
    }
  }
  // Size: a power of two with at least 2 * max_entries + 2 slots, where
  // max_entries = nb_colors + 1 + kImplicitPaletteSize <= 2^16.
  const Image rgb = ColorRow({{0, 0, 0}, {255, 255, 255}}, 3, 8);
  for (uint32_t nb_colors :
       {0u, 1u, 2u, 1024u, 65346u, 65347u, 70913u, 0xFFFFFF41u, 0xFFFFFF42u,
        0xFFFFFF9Bu, 0xFFFFFFFFu}) {
    const uint64_t max_entries = uint64_t{nb_colors} + 1 + kImplicitPaletteSize;
    for (int pattern = 0; pattern < 2; ++pattern) {
      PackedColorTable table;
      const bool used = table.Init(rgb, 0, 3, nb_colors);
      ASSERT_EQ(max_entries <= 65536, used) << nb_colors;
      if (!used) break;
      const uint64_t size = table.size();
      EXPECT_EQ(0u, size & (size - 1));
      EXPECT_GE(size, 2 * max_entries + 2);
      EXPECT_LT(size, 4 * max_entries + 4);
      // Fill to max_entries distinct keys, then find each one again.
      std::vector<size_t> slots;
      for (uint64_t k = 0; k < max_entries; ++k) {
        const uint64_t key =
            pattern == 0 ? k << 47 : (k * 0x9E3779B97F4A7C15ull) >> 1;
        ASSERT_LT(key, kEmptyColorKey);
        bool found;
        slots.push_back(table.Find(key, &found));
        ASSERT_FALSE(found);
      }
      for (uint64_t k = 0; k < max_entries; ++k) {
        const uint64_t key =
            pattern == 0 ? k << 47 : (k * 0x9E3779B97F4A7C15ull) >> 1;
        bool found;
        ASSERT_EQ(slots[k], table.Find(key, &found));
        ASSERT_TRUE(found);
      }
    }
  }
}

// Palette, indices and color counts of the lossless palette search, checked
// directly and against the map-only search. Color counts decide which
// implicit-palette colors become explicit (more than 10 occurrences) and which
// colors are sorted first (more than 4 occurrences, with 3 or more channels).
TEST(ModularTest, PaletteLookupMatchesMapOnlySearch) {
  for (size_t nb = 2; nb <= 4; ++nb) {
    for (uint64_t seed : {1u, 2u}) {
      std::set<std::vector<pixel_type>> implicit_set;
      std::vector<std::vector<pixel_type>> implicit(
          palette_internal::kImplicitPaletteSize, std::vector<pixel_type>(nb));
      for (int k = 0; k < palette_internal::kImplicitPaletteSize; ++k) {
        for (size_t c = 0; c < nb; ++c) {
          implicit[k][c] =
              palette_internal::GetPaletteValue(nullptr, k, c, 0, 0, 8);
        }
        implicit_set.insert(implicit[k]);
      }
      // Three distinct implicit colors occur 11, 10 and 1 times; explicit
      // colors occur 1 to 9 times. With fewer than 3 channels, several
      // implicit-palette indices can share a color.
      std::map<std::vector<pixel_type>, size_t> count;
      const size_t kImplicitCounts[] = {11, 10, 1};
      for (size_t k = 0, used = 0; used < 3; ++k) {
        if (count.count(implicit[k])) continue;
        count[implicit[k]] = kImplicitCounts[used++];
      }
      const size_t kCounts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 3, 6, 1};
      std::vector<std::vector<pixel_type>> explicit_colors;
      uint64_t state = seed;
      while (explicit_colors.size() < sizeof(kCounts) / sizeof(kCounts[0])) {
        std::vector<pixel_type> color(nb);
        for (size_t c = 0; c < nb; ++c) {
          state = state * 6364136223846793005ull + 1442695040888963407ull;
          color[c] = static_cast<pixel_type>((state >> 33) % 256);
        }
        if (implicit_set.count(color) || count.count(color)) continue;
        count[color] = kCounts[explicit_colors.size()];
        explicit_colors.push_back(color);
      }
      std::vector<std::vector<pixel_type>> pixels;
      for (const auto& entry : count) {
        for (size_t n = 0; n < entry.second; ++n) pixels.push_back(entry.first);
      }
      for (size_t i = pixels.size() - 1; i > 0; --i) {  // shuffle
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        std::swap(pixels[i], pixels[(state >> 33) % (i + 1)]);
      }
      const Image image = ColorRow(pixels, nb, 8);
      palette_internal::PackedColorTable probe;
      ASSERT_TRUE(probe.Init(image, 0, nb, 64));
      std::vector<Image> results;
      uint32_t nb_colors = 0;
      ExpectSamePaletteWithoutTable(image, nb, &results, &nb_colors);
      ASSERT_EQ(1u, results.size());
      const Image& result = results[0];
      // Explicit palette: the explicit colors, then every implicit-palette
      // index whose color occurs more than 10 times.
      std::multiset<std::vector<pixel_type>> want(explicit_colors.begin(),
                                                  explicit_colors.end());
      std::map<std::vector<pixel_type>, pixel_type> implicit_index;
      for (int k = 0; k < palette_internal::kImplicitPaletteSize; ++k) {
        if (count.count(implicit[k]) && count[implicit[k]] > 10) {
          want.insert(implicit[k]);
        } else {
          implicit_index[implicit[k]] = k;  // the last index wins
        }
      }
      ASSERT_EQ(want.size(), nb_colors);
      std::vector<std::vector<pixel_type>> entries(nb_colors,
                                                   std::vector<pixel_type>(nb));
      for (size_t i = 0; i < nb_colors; ++i) {
        for (size_t c = 0; c < nb; ++c) {
          entries[i][c] = result.channel[0].Row(c)[i];
        }
      }
      EXPECT_EQ(want, std::multiset<std::vector<pixel_type>>(entries.begin(),
                                                             entries.end()));
      if (nb >= 3) {  // colors seen more than 4 times come first
        bool rare_seen = false;
        for (const auto& entry : entries) {
          const bool common = count[entry] > 4;
          EXPECT_FALSE(common && rare_seen);
          rare_seen = rare_seen || !common;
        }
      }
      // Indices: explicit entries, or nb_colors + k for implicit index k.
      const pixel_type* index = result.channel[1].Row(0);
      for (size_t x = 0; x < pixels.size(); ++x) {
        if (count[pixels[x]] <= 10 && implicit_index.count(pixels[x])) {
          EXPECT_EQ(
              static_cast<pixel_type>(nb_colors) + implicit_index[pixels[x]],
              index[x]);
        } else {
          ASSERT_GE(index[x], 0);
          ASSERT_LT(index[x], static_cast<pixel_type>(nb_colors));
          EXPECT_EQ(pixels[x], entries[index[x]]);
        }
      }
    }
  }
}

TEST(ModularTest, RoundtripLosslessCustomWpPermuteRCT) {
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  TestImage t;
  ASSERT_TRUE(t.DecodeFromBytes(orig));
  t.ClearMetadata();
  ASSERT_TRUE(t.SetDimensions(100, 100));

  extras::JXLCompressParams cparams;
  cparams.distance = 0.0f;
  // 9 = permute to GBR, to test the special case of permutation-only
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_COLOR_SPACE, 9);
  cparams.AddOption(JXL_ENC_FRAME_SETTING_MODULAR_PREDICTOR,
                    static_cast<int64_t>(Predictor::Weighted));
  // slowest speed so different WP modes are tried
  cparams.AddOption(JXL_ENC_FRAME_SETTING_EFFORT, 9);
  extras::JXLDecompressParams dparams;
  dparams.accepted_formats = {{3, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0}};

  extras::PackedPixelFile ppf_out;
  size_t compressed_size =
      Roundtrip(t.ppf(), cparams, dparams, nullptr, &ppf_out);
  EXPECT_LE(compressed_size, 10169u);
  EXPECT_EQ(0.0f, test::ComputeDistance2(t.ppf(), ppf_out));
}

TEST(ModularTest, RoundtripLossyDeltaPalette) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.lossy_palette = true;
  cparams.palette_colors = 0;
  extras::JXLDecompressParams dparams;

  auto io = jxl::make_unique<CodecInOut>(memory_manager);

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(io->ShrinkTo(300, 100));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 6800u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.5);
}
TEST(ModularTest, RoundtripLossyDeltaPaletteWP) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.SetLossless();
  cparams.lossy_palette = true;
  cparams.palette_colors = 0;
  // TODO(jon): this is currently ignored, and Avg4 is always used instead
  cparams.options.predictor = jxl::Predictor::Weighted;
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(io->ShrinkTo(300, 100));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 6500u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.5);
}

TEST(ModularTest, RoundtripLossy) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.butteraugli_distance = 2.f;
  cparams.SetCms(*JxlGetDefaultCms());
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 23000u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      3.0);
}

TEST(ModularTest, RoundtripLossy16) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> orig =
      ReadTestData("external/raw.pixls/DJI-FC6310-16bit_709_v4_krita.png");
  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.butteraugli_distance = 2.f;
  extras::JXLDecompressParams dparams;

  auto io_out = jxl::make_unique<CodecInOut>(memory_manager);

  auto io = jxl::make_unique<CodecInOut>(memory_manager);
  ASSERT_TRUE(SetFromBytes(Bytes(orig), io.get()));
  ASSERT_TRUE(!io->metadata.m.have_preview);
  ASSERT_TRUE(io->frames.size() == 1);
  ASSERT_TRUE(
      io->frames[0].TransformTo(ColorEncoding::SRGB(), *JxlGetDefaultCms()));
  io->metadata.m.color_encoding = ColorEncoding::SRGB();

  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io_out.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 230u);
  EXPECT_SLIGHTLY_BELOW(
      ButteraugliDistance(io->frames, io_out->frames, ButteraugliParams(),
                          *JxlGetDefaultCms(),
                          /*distmap=*/nullptr),
      1.8);
}

TEST(ModularTest, RoundtripExtraProperties) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kSize = 250;
  JXL_TEST_ASSIGN_OR_DIE(Image image,
                         Image::Create(memory_manager, kSize, kSize,
                                       /*bitdepth=*/8, 3));
  ModularOptions options;
  options.max_properties = 4;
  options.predictor = Predictor::Zero;
  Rng rng(0);
  for (size_t y = 0; y < kSize; y++) {
    for (size_t x = 0; x < kSize; x++) {
      image.channel[0].plane.Row(y)[x] = image.channel[2].plane.Row(y)[x] =
          rng.UniformU(0, 9);
    }
  }
  ZeroFillImage(&image.channel[1].plane);
  BitWriter writer{memory_manager};
  ASSERT_TRUE(ModularGenericCompress(image, options, writer));
  writer.ZeroPadToByte();
  JXL_TEST_ASSIGN_OR_DIE(Image decoded,
                         Image::Create(memory_manager, kSize, kSize,
                                       /*bitdepth=*/8, image.channel.size()));
  for (size_t i = 0; i < image.channel.size(); i++) {
    const Channel& ch = image.channel[i];
    JXL_TEST_ASSIGN_OR_DIE(
        decoded.channel[i],
        Channel::Create(memory_manager, ch.w, ch.h, ch.hshift, ch.vshift));
  }
  Status status = true;
  {
    BitReader reader(writer.GetSpan());
    BitReaderScopedCloser closer(reader, status);
    ASSERT_TRUE(ModularGenericDecompress(&reader, decoded, /*header=*/nullptr,
                                         /*group_id=*/0, &options));
  }
  ASSERT_TRUE(status);
  ASSERT_EQ(image.channel.size(), decoded.channel.size());
  for (size_t c = 0; c < image.channel.size(); c++) {
    for (size_t y = 0; y < image.channel[c].plane.ysize(); y++) {
      for (size_t x = 0; x < image.channel[c].plane.xsize(); x++) {
        EXPECT_EQ(image.channel[c].plane.Row(y)[x],
                  decoded.channel[c].plane.Row(y)[x])
            << "c = " << c << ", x = " << x << ",  y = " << y;
      }
    }
  }
}

struct RoundtripLosslessConfig {
  int bitdepth;
  int responsive;
};
class ModularTestParam
    : public ::testing::TestWithParam<RoundtripLosslessConfig> {};

std::vector<RoundtripLosslessConfig> GenerateLosslessTests() {
  std::vector<RoundtripLosslessConfig> all;
  for (int responsive = 0; responsive <= 1; responsive++) {
    for (int bitdepth = 1; bitdepth < 32; bitdepth++) {
      if (responsive && bitdepth > 30) continue;
      all.push_back({bitdepth, responsive});
    }
  }
  return all;
}
std::string LosslessTestDescription(
    const testing::TestParamInfo<ModularTestParam::ParamType>& info) {
  std::stringstream name;
  name << info.param.bitdepth << "bit";
  if (info.param.responsive) name << "Squeeze";
  return name.str();
}

JXL_GTEST_INSTANTIATE_TEST_SUITE_P(RoundtripLossless, ModularTestParam,
                                   testing::ValuesIn(GenerateLosslessTests()),
                                   LosslessTestDescription);

TEST_P(ModularTestParam, RoundtripLossless) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  RoundtripLosslessConfig config = GetParam();
  int bitdepth = config.bitdepth;
  int responsive = config.responsive;

  Rng generator(123);
  const std::vector<uint8_t> orig =
      ReadTestData("external/wesaturate/500px/u76c0g_bliznaca_srgb8.png");
  extras::PackedPixelFile ppf1;
  ASSERT_TRUE(DecodeBytes(Bytes(orig), extras::ColorHints(), &ppf1));

  // vary the dimensions a bit, in case of bugs related to
  // even vs odd width or height.
  size_t xsize = 423 + bitdepth;
  size_t ysize = 467 + bitdepth;

  auto io = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  ASSERT_TRUE(io->SetSize(xsize, ysize));
  io->metadata.m.color_encoding = jxl::ColorEncoding::SRGB(false);
  io->metadata.m.SetUintSamples(bitdepth);

  double factor = ((1lu << bitdepth) - 1lu);
  double ifactor = 1.0 / factor;
  JXL_TEST_ASSIGN_OR_DIE(Image3F noise_added,
                         Image3F::Create(memory_manager, xsize, ysize));

  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      float* out = noise_added.PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        // make the least significant bits random
        float f = *ppf1.frames[0].color.const_pixels(y, x, c) +
                  generator.UniformF(0.0f, 1.f / 255.f);
        if (f > 1.f) f = 1.f;
        // quantize to the bitdepth we're testing
        unsigned int u = static_cast<unsigned int>(std::lround(f * factor));
        out[x] = u * ifactor;
      }
    }
  }
  ASSERT_TRUE(io->SetFromImage(std::move(noise_added),
                               jxl::ColorEncoding::SRGB(false)));

  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.butteraugli_distance = 0.f;
  cparams.options.predictor = {Predictor::Zero};
  cparams.speed_tier = SpeedTier::kThunder;
  cparams.responsive = responsive;
  extras::JXLDecompressParams dparams;
  auto io2 = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io2.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, bitdepth * xsize * ysize / 3.0 * 1.1);
  EXPECT_LE(0, ComputeDistance2(io->Main(), io2->Main(), *JxlGetDefaultCms()));
  size_t different = 0;
  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      const float* in = io->Main().color()->PlaneRow(c, y);
      const float* out = io2->Main().color()->PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        uint32_t uin = std::lround(in[x] * factor);
        uint32_t uout = std::lround(out[x] * factor);
        // check that the integer values are identical
        if (uin != uout) different++;
      }
    }
  }
  EXPECT_EQ(different, 0u);
}

TEST(ModularTest, RoundtripLosslessCustomFloat) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto io = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t xsize = 100;
  size_t ysize = 300;
  ASSERT_TRUE(io->SetSize(xsize, ysize));
  io->metadata.m.bit_depth.bits_per_sample = 18;
  io->metadata.m.bit_depth.exponent_bits_per_sample = 6;
  io->metadata.m.bit_depth.floating_point_sample = true;
  io->metadata.m.modular_16_bit_buffer_sufficient = false;
  ColorEncoding color_encoding;
  color_encoding.Tf().SetTransferFunction(TransferFunction::kLinear);
  color_encoding.SetColorSpace(ColorSpace::kRGB);
  JXL_TEST_ASSIGN_OR_DIE(Image3F testimage,
                         Image3F::Create(memory_manager, xsize, ysize));
  float factor = 1.f / (1 << 14);
  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < ysize; y++) {
      float* const JXL_RESTRICT row = testimage.PlaneRow(c, y);
      for (size_t x = 0; x < xsize; x++) {
        row[x] = factor * (x ^ y);
      }
    }
  }
  ASSERT_TRUE(io->SetFromImage(std::move(testimage), color_encoding));
  io->metadata.m.color_encoding = color_encoding;
  io->metadata.m.SetIntensityTarget(255);

  CompressParams cparams;
  cparams.modular_mode = true;
  cparams.color_transform = jxl::ColorTransform::kNone;
  cparams.butteraugli_distance = 0.f;
  cparams.options.predictor = {Predictor::Zero};
  cparams.speed_tier = SpeedTier::kThunder;
  cparams.decoding_speed_tier = 2;
  extras::JXLDecompressParams dparams;

  auto io2 = jxl::make_unique<jxl::CodecInOut>(memory_manager);
  size_t compressed_size;
  JXL_EXPECT_OK(
      Roundtrip(io.get(), cparams, dparams, io2.get(), _, &compressed_size));
  EXPECT_LE(compressed_size, 23000u);
  JXL_EXPECT_OK(SamePixels(*io->Main().color(), *io2->Main().color(), _));
}

void WriteHeaders(BitWriter* writer, size_t xsize, size_t ysize) {
  ASSERT_TRUE(writer->WithMaxBits(16, LayerType::Header, nullptr, [&] {
    writer->Write(8, 0xFF);
    writer->Write(8, kCodestreamMarker);
    return true;
  }));
  auto metadata = jxl::make_unique<CodecMetadata>();
  EXPECT_TRUE(metadata->size.Set(xsize, ysize));
  EXPECT_TRUE(
      WriteSizeHeader(metadata->size, writer, LayerType::Header, nullptr));
  metadata->m.color_encoding = ColorEncoding::LinearSRGB(/*is_gray=*/true);
  metadata->m.xyb_encoded = false;
  metadata->m.SetUintSamples(31);
  EXPECT_TRUE(
      WriteImageMetadata(metadata->m, writer, LayerType::Header, nullptr));
  metadata->transform_data.nonserialized_xyb_encoded = metadata->m.xyb_encoded;
  EXPECT_TRUE(Bundle::Write(metadata->transform_data, writer, LayerType::Header,
                            nullptr));
  writer->ZeroPadToByte();
  FrameHeader frame_header(metadata.get());
  frame_header.encoding = FrameEncoding::kModular;
  frame_header.loop_filter.gab = false;
  frame_header.loop_filter.epf_iters = 0;
  EXPECT_TRUE(WriteFrameHeader(frame_header, writer, nullptr));
}

// Tree with single node, zero predictor, offset is 1 and multiplier is 1,
// entropy code is prefix tree with alphabet size 256 and all bits lengths 8.
void WriteHistograms(BitWriter* writer) {
  writer->Write(1, 1);  // default DC quant
  writer->Write(1, 1);  // has_tree
  // tree histograms
  writer->Write(1, 0);         // LZ77 disabled
  writer->Write(3, 1);         // simple context map
  writer->Write(1, 1);         // prefix code
  writer->Write(7, 0x63);      // UnintConfig(3, 2, 1)
  writer->Write(12, 0xfef);    // alphabet_size = 256
  writer->Write(32, 0x10003);  // all bit lengths 8
  // tree tokens
  writer->Write(8, 0);   // tree leaf
  writer->Write(8, 0);   // zero predictor
  writer->Write(8, 64);  // offset = UnpackSigned(ReverseBits(64)) = 1
  writer->Write(16, 0);  // multiplier = 1
  // histograms
  writer->Write(1, 0);         // LZ77 disabled
  writer->Write(1, 1);         // prefix code
  writer->Write(7, 0x63);      // UnintConfig(3, 2, 1)
  writer->Write(12, 0xfef);    // alphabet_size = 256
  writer->Write(32, 0x10003);  // all bit lengths 8
}

TEST(ModularTest, PredictorIntegerOverflow) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const size_t xsize = 1;
  const size_t ysize = 1;
  BitWriter writer{memory_manager};
  WriteHeaders(&writer, xsize, ysize);
  std::vector<std::unique_ptr<BitWriter>> group_codes;
  group_codes.emplace_back(jxl::make_unique<BitWriter>(memory_manager));
  {
    std::unique_ptr<BitWriter>& bw = group_codes[0];
    ASSERT_TRUE(bw->WithMaxBits(1 << 20, LayerType::Header, nullptr, [&] {
      WriteHistograms(bw.get());
      GroupHeader header;
      header.use_global_tree = true;
      EXPECT_TRUE(Bundle::Write(header, bw.get(), LayerType::Header, nullptr));
      // After UnpackSigned this becomes (1 << 31) - 1, the largest pixel_type,
      // and after adding the offset we get -(1 << 31).
      bw->Write(8, 119);
      bw->Write(28, 0xfffffff);
      bw->ZeroPadToByte();
      return true;
    }));
  }
  std::vector<size_t> sizes_0;
  for (const auto& bw : group_codes) {
    sizes_0.push_back(bw->BitsWritten() / kBitsPerByte);
  }
  EXPECT_TRUE(WriteTocPermutation({}, &writer, nullptr));
  EXPECT_TRUE(WriteTocSizes(sizes_0, &writer, nullptr));
  ASSERT_TRUE(writer.AppendByteAligned(group_codes));

  PaddedBytes compressed = std::move(writer).TakeBytes();
  extras::PackedPixelFile ppf;
  extras::JXLDecompressParams params;
  params.accepted_formats.push_back({1, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0});
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), params,
                             nullptr, &ppf));
  ASSERT_EQ(1u, ppf.frames.size());
  const auto& img = ppf.frames[0].color;
  const auto* pixels = reinterpret_cast<const float*>(img.pixels());
  EXPECT_EQ(-1.0f, pixels[0]);
}

TEST(ModularTest, UnsqueezeIntegerOverflow) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  // Image width is 9 so we can test both the SIMD and non-vector code paths.
  const size_t xsize = 9;
  const size_t ysize = 2;
  BitWriter writer{memory_manager};
  WriteHeaders(&writer, xsize, ysize);
  std::vector<std::unique_ptr<BitWriter>> group_codes;
  group_codes.emplace_back(jxl::make_unique<BitWriter>(memory_manager));
  {
    std::unique_ptr<BitWriter>& bw = group_codes[0];
    ASSERT_TRUE(bw->WithMaxBits(1 << 20, LayerType::Header, nullptr, [&] {
      WriteHistograms(bw.get());
      GroupHeader header;
      header.use_global_tree = true;
      header.transforms.emplace_back();
      header.transforms[0].id = TransformId::kSqueeze;
      SqueezeParams params;
      params.horizontal = false;
      params.in_place = true;
      params.begin_c = 0;
      params.num_c = 1;
      header.transforms[0].squeezes.emplace_back(params);
      EXPECT_TRUE(Bundle::Write(header, bw.get(), LayerType::Header, nullptr));
      for (size_t i = 0; i < xsize * ysize; ++i) {
        // After UnpackSigned and adding offset, this becomes (1 << 31) - 1,
        // both in the image and in the residual channels, and unsqueeze makes
        // them ~(3 << 30) and (1 << 30) (in pixel_type_w) and the first wraps
        // around to about -(1 << 30).
        bw->Write(8, 119);
        bw->Write(28, 0xffffffe);
      }
      bw->ZeroPadToByte();
      return true;
    }));
  }
  std::vector<size_t> sizes_1;
  for (const auto& bw : group_codes) {
    sizes_1.push_back(bw->BitsWritten() / kBitsPerByte);
  }
  EXPECT_TRUE(WriteTocPermutation({}, &writer, nullptr));
  EXPECT_TRUE(WriteTocSizes(sizes_1, &writer, nullptr));
  ASSERT_TRUE(writer.AppendByteAligned(group_codes));

  PaddedBytes compressed = std::move(writer).TakeBytes();
  extras::PackedPixelFile ppf;
  extras::JXLDecompressParams params;
  params.accepted_formats.push_back({1, JXL_TYPE_FLOAT, JXL_NATIVE_ENDIAN, 0});
  EXPECT_TRUE(DecodeImageJXL(compressed.data(), compressed.size(), params,
                             nullptr, &ppf));
  ASSERT_EQ(1u, ppf.frames.size());
  const auto& img = ppf.frames[0].color;
  const float* pixels = reinterpret_cast<const float*>(img.pixels());
  for (size_t x = 0; x < xsize; ++x) {
    EXPECT_NEAR(-0.5f, pixels[x], 1e-10);
    EXPECT_NEAR(0.5f, pixels[xsize + x], 1e-10);
  }
}

TEST(ModularTest, RoundtripLosslessFloat32MixedSign) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  auto from_bits = [](uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
  };
  auto to_bits = [](float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
  };

  auto check_roundtrip = [&](size_t xsize, size_t ysize, bool is_gray,
                             const std::vector<float>& samples,
                             SpeedTier speed_tier,
                             int decoding_speed_tier = 0) {
    auto io = jxl::make_unique<CodecInOut>(memory_manager);
    ASSERT_TRUE(io->SetSize(xsize, ysize));
    ColorEncoding color_encoding = ColorEncoding::LinearSRGB(is_gray);
    io->metadata.m.bit_depth.bits_per_sample = 32;
    io->metadata.m.bit_depth.exponent_bits_per_sample = 8;
    io->metadata.m.bit_depth.floating_point_sample = true;
    io->metadata.m.color_encoding = color_encoding;
    io->metadata.m.xyb_encoded = false;
    io->metadata.m.SetIntensityTarget(255);

    const size_t num_channels = is_gray ? 1 : 3;
    JXL_TEST_ASSIGN_OR_DIE(Image3F img,
                           Image3F::Create(memory_manager, xsize, ysize));
    for (size_t y = 0; y < ysize; ++y) {
      for (size_t x = 0; x < xsize; ++x) {
        for (size_t c = 0; c < 3; ++c) {
          const size_t src_c = is_gray ? 0 : c;
          img.PlaneRow(c, y)[x] =
              samples[(y * xsize + x) * num_channels + src_c];
        }
      }
    }
    ASSERT_TRUE(io->SetFromImage(std::move(img), color_encoding));

    CompressParams cparams;
    cparams.SetLossless();
    cparams.speed_tier = speed_tier;
    cparams.decoding_speed_tier = decoding_speed_tier;
    extras::JXLDecompressParams dparams;
    auto io2 = jxl::make_unique<CodecInOut>(memory_manager);
    std::stringstream failures;
    ASSERT_TRUE(Roundtrip(io.get(), cparams, dparams, io2.get(), failures))
        << failures.str() << "xsize=" << xsize << " ysize=" << ysize
        << " gray=" << is_gray << " speed_tier=" << static_cast<int>(speed_tier)
        << " decoding_speed_tier=" << decoding_speed_tier;

    const Image3F* orig = io->Main().color();
    const Image3F* decoded = io2->Main().color();
    for (size_t c = 0; c < num_channels; ++c) {
      for (size_t y = 0; y < ysize; ++y) {
        const float* in_row = orig->PlaneRow(c, y);
        const float* out_row = decoded->PlaneRow(c, y);
        for (size_t x = 0; x < xsize; ++x) {
          ASSERT_EQ(to_bits(in_row[x]), to_bits(out_row[x]))
              << "c=" << c << " x=" << x << " y=" << y << " xsize=" << xsize
              << " ysize=" << ysize
              << " speed_tier=" << static_cast<int>(speed_tier)
              << " decoding_speed_tier=" << decoding_speed_tier;
        }
      }
    }
  };

  // Neighboring opposite-sign float32 values whose raw int32 bit patterns
  // differ by more than INT32_MAX (e.g. +1.0f - (-0.5f) = 2155872256).
  const std::vector<SpeedTier> tiers = {
      SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
      SpeedTier::kCheetah,   SpeedTier::kHare,    SpeedTier::kWombat,
      SpeedTier::kSquirrel,  SpeedTier::kKitten,  SpeedTier::kTortoise,
      SpeedTier::kGlacier,
  };
  for (SpeedTier tier : tiers) {
    check_roundtrip(2, 1, /*is_gray=*/true, {-0.5f, 1.0f}, tier);
    check_roundtrip(2, 2, /*is_gray=*/true, {-0.5f, 1.0f, -0.5f, 1.0f}, tier);
    check_roundtrip(2, 1, /*is_gray=*/true, {-0.0f, 0.0f}, tier);
  }

  // 32x32 image (> 512 pixels) ensures fixed gradient/WP trees have multiple
  // leaves and exercise the LUT-based `is_gradient_only` and `is_wp_only`
  // fast paths as well as extreme float32 bit patterns (including signed zero,
  // subnormals, and +/-FLT_MAX).
  const float pattern[] = {
      -0.5f,
      1.0f,
      -0.0f,
      0.0f,
      from_bits(0xc42020ffu),  // -640.51556f (-1004527361)
      from_bits(0x65202020u),  // huge positive (1696604192)
      from_bits(0x80000000u),  // -0.0f (INT32_MIN)
      from_bits(0x37800000u),  // ~1.5e-5f (931135488)
      -std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max(),
      -std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::denorm_min(),
  };
  constexpr size_t kPatternLen = sizeof(pattern) / sizeof(pattern[0]);
  std::vector<float> gray_32x32(32 * 32);
  for (size_t i = 0; i < gray_32x32.size(); ++i) {
    gray_32x32[i] = pattern[i % kPatternLen];
  }
  for (SpeedTier tier :
       {SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
        SpeedTier::kHare, SpeedTier::kSquirrel, SpeedTier::kTortoise}) {
    check_roundtrip(32, 32, /*is_gray=*/true, gray_32x32, tier);
  }
  // Exercise decoding_speed_tier paths (gradient-only fixed/no-MA tree).
  for (int dst : {1, 2, 3, 4}) {
    check_roundtrip(32, 32, /*is_gray=*/true, gray_32x32, SpeedTier::kSquirrel,
                    dst);
  }

  // RGB mixed-sign float32 (also exercises EstimateCost/EstimateWPCost).
  std::vector<float> rgb_8x8(8 * 8 * 3);
  for (size_t i = 0; i < rgb_8x8.size(); ++i) {
    rgb_8x8[i] = pattern[(i * 5 + 1) % kPatternLen];
  }
  for (SpeedTier tier :
       {SpeedTier::kLightning, SpeedTier::kThunder, SpeedTier::kFalcon,
        SpeedTier::kSquirrel, SpeedTier::kKitten, SpeedTier::kTortoise}) {
    check_roundtrip(8, 8, /*is_gray=*/false, rgb_8x8, tier);
  }
}

TEST(ModularTest, GradientFastPathProperty9Wrap) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  constexpr size_t kWidth = 4;
  constexpr size_t kHeight = 4;
  JXL_TEST_ASSIGN_OR_DIE(Image img,
                         Image::Create(memory_manager, kWidth, kHeight, 32, 1));
  // Fill positive 32-bit samples such that at (1, 1):
  //   topleft = 0, top = 0x40000000 (2.0f), left = 0x40000000 (2.0f)
  // so top + left - topleft = +0x80000000 in int64_t, which wraps to
  // INT32_MIN (-0x80000000) when stored in PropertyVal (int32_t).
  // Differences (r[x] - guess) stay within int32_t.
  for (size_t y = 0; y < kHeight; ++y) {
    pixel_type* row = img.channel[0].Row(y);
    for (size_t x = 0; x < kWidth; ++x) {
      row[x] = ((x + y) & 1) ? 0x40000000 : 0;
    }
  }
  // Gradient-only MA tree splitting solely on property 9 (kGradientProp =
  // left + top - topleft) at splitval 0, which qualifies for `is_gradient_only`
  // LUT fast path in both encoder and decoder.
  Tree tree;
  tree.push_back(PropertyDecisionNode::Split(
      /*p=*/9, /*split_val=*/0, /*lchild=*/1, /*rchild=*/2));
  tree.push_back(PropertyDecisionNode::Leaf(Predictor::Gradient, /*offset=*/0,
                                            /*multiplier=*/1));
  tree.back().lchild = 0;
  tree.push_back(PropertyDecisionNode::Leaf(Predictor::Gradient, /*offset=*/0,
                                            /*multiplier=*/1));
  tree.back().lchild = 1;

  // Verify encoder fast path emits the exact same contexts as the slow path.
  ModularOptions fast_opts;
  fast_opts.skip_encoder_fast_path = false;
  ModularOptions slow_opts;
  slow_opts.skip_encoder_fast_path = true;

  GroupHeader fast_header, slow_header;
  std::vector<Token> fast_tokens, slow_tokens;
  size_t fast_width = 0, slow_width = 0;
  ASSERT_TRUE(ModularCompress(img, fast_opts, /*group_id=*/0, tree, fast_header,
                              fast_tokens, &fast_width));
  ASSERT_TRUE(ModularCompress(img, slow_opts, /*group_id=*/0, tree, slow_header,
                              slow_tokens, &slow_width));
  ASSERT_EQ(fast_tokens.size(), slow_tokens.size());
  for (size_t i = 0; i < fast_tokens.size(); ++i) {
    EXPECT_EQ(fast_tokens[i].context, slow_tokens[i].context) << "i=" << i;
    EXPECT_EQ(fast_tokens[i].value, slow_tokens[i].value) << "i=" << i;
  }

  // Verify encoder slow-path bitstream decodes identically via the decoder's
  // is_gradient_only fast path.
  constexpr size_t kSize = 32;
  JXL_TEST_ASSIGN_OR_DIE(Image big,
                         Image::Create(memory_manager, kSize, kSize, 32, 1));
  for (size_t y = 0; y < kSize; ++y) {
    pixel_type* row = big.channel[0].Row(y);
    for (size_t x = 0; x < kSize; ++x) {
      if (y < kSize / 2) {
        row[x] = ((x + y) & 1) ? 0x40000000 : static_cast<pixel_type>(x * 3);
      } else {
        row[x] = static_cast<pixel_type>(0x30000000 + ((x * 17 + y * 31) & 15));
      }
    }
  }
  ModularOptions roundtrip_opts;
  roundtrip_opts.predictor = Predictor::Gradient;
  roundtrip_opts.tree_kind = ModularOptions::TreeKind::kGradientFixedDC;
  roundtrip_opts.skip_encoder_fast_path = true;
  BitWriter writer(memory_manager);
  ASSERT_TRUE(ModularGenericCompress(big, roundtrip_opts, writer));
  writer.ZeroPadToByte();
  PaddedBytes bytes = std::move(writer).TakeBytes();

  JXL_TEST_ASSIGN_OR_DIE(Image decoded,
                         Image::Create(memory_manager, kSize, kSize, 32, 1));
  BitReader reader(bytes);
  Status dec_status = ModularGenericDecompress(
      &reader, decoded, /*header=*/nullptr, /*group_id=*/0, &roundtrip_opts);
  ASSERT_TRUE(reader.Close());
  ASSERT_TRUE(dec_status);
  for (size_t y = 0; y < kSize; ++y) {
    const pixel_type* expected = big.channel[0].Row(y);
    const pixel_type* actual = decoded.channel[0].Row(y);
    for (size_t x = 0; x < kSize; ++x) {
      ASSERT_EQ(expected[x], actual[x]) << "x=" << x << " y=" << y;
    }
  }
}

}  // namespace
}  // namespace jxl
