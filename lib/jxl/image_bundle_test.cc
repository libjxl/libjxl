// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/image_bundle.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/enc_bit_writer.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

TEST(ImageBundleTest, ExtraChannelName) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  AuxOut aux_out;
  BitWriter writer{memory_manager};
  ASSERT_TRUE(
      writer.WithMaxBits(99, LayerType::Header, &aux_out, [&]() -> Status {
        ImageMetadata metadata;
        ExtraChannelInfo eci;
        eci.type = ExtraChannel::kBlack;
        eci.name = "testK";
        metadata.extra_channel_info.push_back(std::move(eci));
        JXL_RETURN_IF_ERROR(
            WriteImageMetadata(metadata, &writer, LayerType::Header, &aux_out));
        writer.ZeroPadToByte();
        return true;
      }));

  BitReader reader(writer.GetSpan());
  ImageMetadata metadata_out;
  ASSERT_TRUE(ReadImageMetadata(&reader, &metadata_out));
  EXPECT_TRUE(reader.Close());
  EXPECT_EQ("testK", metadata_out.Find(ExtraChannel::kBlack)->name);
}

TEST(ImageBundleTest, PlaneMoveSwapAndPrePaddingOverflow) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF src, ImageF::Create(memory_manager, 4, 3));
  Span<float>(src.Row(0), src.xsize())[0] = 7.5f;

  // Move constructor must leave source empty with zero dimensions.
  ImageF dst(std::move(src));
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(src.xsize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(src.ysize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(src.orig_xsize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(src.orig_ysize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(src.bytes_per_row(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_TRUE(src.byte_span().empty());
  EXPECT_EQ(dst.xsize(), 4u);
  EXPECT_EQ(dst.ysize(), 3u);
  EXPECT_FLOAT_EQ(Span<const float>(dst.ConstRow(0), dst.xsize())[0], 7.5f);

  // Move assignment must also reset source.
  ImageF dst2;
  dst2 = std::move(dst);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(dst.xsize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(dst.ysize(), 0u);
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(dst.bytes_per_row(), 0u);
  EXPECT_EQ(dst2.xsize(), 4u);

  // Swap preserves dimensions and contents.
  ImageF empty;
  dst2.Swap(empty);
  EXPECT_EQ(dst2.xsize(), 0u);
  EXPECT_EQ(empty.xsize(), 4u);
  EXPECT_EQ(empty.ysize(), 3u);
  EXPECT_FLOAT_EQ(Span<const float>(empty.ConstRow(0), empty.xsize())[0], 7.5f);

  // Zero-width plane rows safely return nullptr.
  JXL_TEST_ASSIGN_OR_DIE(Image3F zero_w, Image3F::Create(memory_manager, 0, 4));
  EXPECT_EQ(zero_w.PlaneRow(0, 0), nullptr);
  EXPECT_EQ(zero_w.ConstPlaneRow(2, 3), nullptr);

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  const size_t overflow_pre_padding =
      (std::numeric_limits<size_t>::max() / sizeof(float)) + 1u;
  EXPECT_FALSE(ImageF::Create(memory_manager, 4, 4, overflow_pre_padding).ok());
  EXPECT_FALSE(empty.ShrinkTo(5, 3));
  EXPECT_EQ(empty.xsize(), 4u);
  EXPECT_EQ(empty.ysize(), 3u);
}

TEST(ImageBundleTest, Image3AtomicShrinkTo) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(Image3F img, Image3F::Create(memory_manager, 8, 8));
  // Replace plane 2 with a smaller allocation so ShrinkTo(8, 8) fails
  // atomically after Shrinking to 4x4.
  JXL_TEST_ASSIGN_OR_DIE(ImageF small_plane,
                         ImageF::Create(memory_manager, 4, 4));
  img.Plane(2) = std::move(small_plane);
  ASSERT_TRUE(img.ShrinkTo(4, 4));
  EXPECT_EQ(img.Plane(0).xsize(), 4u);
  EXPECT_EQ(img.Plane(2).xsize(), 4u);

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  EXPECT_FALSE(img.ShrinkTo(6, 4));
  // Planes 0 and 1 must not have been partially mutated to 6x4.
  EXPECT_EQ(img.Plane(0).xsize(), 4u);
  EXPECT_EQ(img.Plane(1).xsize(), 4u);
  EXPECT_EQ(img.Plane(2).xsize(), 4u);
}

TEST(ImageBundleTest, PadImageToBlockMultipleHardening) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();

  // Normal 5x3 image padded in-place inside 8x8 backing allocation.
  JXL_TEST_ASSIGN_OR_DIE(Image3F img, Image3F::Create(memory_manager, 8, 8));
  ASSERT_TRUE(img.ShrinkTo(5, 3));
  for (size_t c = 0; c < 3; ++c) {
    for (size_t y = 0; y < 3; ++y) {
      Span<float> row(img.PlaneRow(c, y), 5);
      for (size_t x = 0; x < 5; ++x) {
        row[x] = static_cast<float>(c * 100 + y * 10 + x);
      }
    }
  }
  ASSERT_TRUE(PadImageToBlockMultipleInPlace(&img, 8));
  EXPECT_EQ(img.xsize(), 8u);
  EXPECT_EQ(img.ysize(), 8u);
  for (size_t c = 0; c < 3; ++c) {
    Span<const float> bottom_row(img.ConstPlaneRow(c, 7), 8);
    EXPECT_FLOAT_EQ(bottom_row[7], static_cast<float>(c * 100 + 2 * 10 + 4));
  }

  // Empty axes that are already block-aligned are safe no-ops (no underflow).
  JXL_TEST_ASSIGN_OR_DIE(Image3F img_8x0,
                         Image3F::Create(memory_manager, 8, 0));
  EXPECT_TRUE(PadImageToBlockMultipleInPlace(&img_8x0, 8));
  JXL_TEST_ASSIGN_OR_DIE(Image3F img_0x8,
                         Image3F::Create(memory_manager, 0, 8));
  EXPECT_TRUE(PadImageToBlockMultipleInPlace(&img_0x8, 8));

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  EXPECT_FALSE(PadImageToBlockMultipleInPlace(nullptr, 8));
  EXPECT_FALSE(PadImageToBlockMultipleInPlace(&img, 0));
  JXL_TEST_ASSIGN_OR_DIE(Image3F img_0x4,
                         Image3F::Create(memory_manager, 0, 8));
  ASSERT_TRUE(img_0x4.ShrinkTo(0, 4));
  EXPECT_FALSE(PadImageToBlockMultipleInPlace(&img_0x4, 8));
}

TEST(ImageBundleTest, DownsampleImageHardening) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF img, ImageF::Create(memory_manager, 4, 4));
  for (size_t y = 0; y < 4; ++y) {
    Span<float> row(img.Row(y), 4);
    for (size_t x = 0; x < 4; ++x) {
      row[x] = 2.0f;
    }
  }

  JXL_TEST_ASSIGN_OR_DIE(ImageF ds2, DownsampleImage(img, 2));
  EXPECT_EQ(ds2.xsize(), 2u);
  EXPECT_EQ(ds2.ysize(), 2u);
  EXPECT_FLOAT_EQ(Span<const float>(ds2.ConstRow(0), 2)[0], 2.0f);

  // Huge factor near SIZE_MAX must not overflow DivCeil to 0x0.
  JXL_TEST_ASSIGN_OR_DIE(
      ImageF ds_huge,
      DownsampleImage(img, std::numeric_limits<size_t>::max() - 1u));
  EXPECT_EQ(ds_huge.xsize(), 1u);
  EXPECT_EQ(ds_huge.ysize(), 1u);
  EXPECT_FLOAT_EQ(Span<const float>(ds_huge.ConstRow(0), 1)[0], 2.0f);

  JXL_TEST_ASSIGN_OR_DIE(
      ImageF ds_max, DownsampleImage(img, std::numeric_limits<size_t>::max()));
  EXPECT_EQ(ds_max.xsize(), 1u);
  EXPECT_EQ(ds_max.ysize(), 1u);
  EXPECT_FLOAT_EQ(Span<const float>(ds_max.ConstRow(0), 1)[0], 2.0f);

  JXL_TEST_ASSIGN_OR_DIE(Image3F img3, Image3F::Create(memory_manager, 4, 4));
  FillImage(3.0f, &img3);
  JXL_TEST_ASSIGN_OR_DIE(Image3F ds3, DownsampleImage(img3, 2));
  EXPECT_EQ(ds3.xsize(), 2u);
  EXPECT_EQ(ds3.ysize(), 2u);
  EXPECT_FLOAT_EQ(Span<const float>(ds3.ConstPlaneRow(1, 1), 2)[1], 3.0f);

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  EXPECT_FALSE(DownsampleImage(img, 0).ok());
  EXPECT_FALSE(DownsampleImage(img, 1).ok());
  EXPECT_FALSE(DownsampleImage(img3, 0).ok());
  EXPECT_FALSE(DownsampleImage(img3, 1).ok());
  ImageF empty;
  EXPECT_FALSE(DownsampleImage(empty, 2).ok());
  Image3F empty3;
  EXPECT_FALSE(DownsampleImage(empty3, 2).ok());
}

TEST(ImageBundleTest, NullMetadataAndMissingExtraChannels) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();

  // ImageBundle constructed without metadata must safely handle queries.
  ImageBundle no_meta(memory_manager);
  EXPECT_FALSE(no_meta.HasAlpha());
  EXPECT_FALSE(no_meta.HasBlack());
  EXPECT_FALSE(no_meta.AlphaIsPremultiplied());
  EXPECT_EQ(no_meta.alpha(), nullptr);
  EXPECT_EQ(no_meta.black(), nullptr);
  EXPECT_EQ(no_meta.oriented_xsize(), 0u);
  EXPECT_EQ(no_meta.oriented_ysize(), 0u);
  EXPECT_EQ(no_meta.DetectRealBitdepth(), 0u);

  // Metadata declaring alpha/black without populated extra_channels_ must
  // return nullptr instead of indexing out of bounds.
  ImageMetadata meta;
  meta.SetAlphaBits(8);
  ExtraChannelInfo black_eci;
  black_eci.type = ExtraChannel::kBlack;
  meta.extra_channel_info.push_back(std::move(black_eci));

  ImageBundle ib(memory_manager, &meta);
  EXPECT_TRUE(ib.HasAlpha());
  EXPECT_TRUE(ib.HasBlack());
  EXPECT_EQ(ib.alpha(), nullptr);
  EXPECT_EQ(static_cast<const ImageBundle&>(ib).alpha(), nullptr);
  EXPECT_EQ(ib.black(), nullptr);

  JXL_TEST_ASSIGN_OR_DIE(Image3F color, Image3F::Create(memory_manager, 4, 4));
  FillImage(0.5f, &color);
  ASSERT_TRUE(ib.SetFromImage(std::move(color), ColorEncoding::SRGB()));

  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping negative checks due to JXL_CRASH_ON_ERROR";
  }
  EXPECT_FALSE(no_meta.VerifyMetadata());
  EXPECT_FALSE(ib.VerifyMetadata());  // Missing alpha plane.

  // Mismatched extra channel sizes must fail atomically without mutating `ib`.
  JXL_TEST_ASSIGN_OR_DIE(ImageF bad_alpha,
                         ImageF::Create(memory_manager, 2, 2));
  EXPECT_FALSE(ib.SetAlpha(std::move(bad_alpha)));
  EXPECT_FALSE(ib.HasExtraChannels());

  std::vector<ImageF> bad_ecs;
  JXL_TEST_ASSIGN_OR_DIE(ImageF ec0, ImageF::Create(memory_manager, 2, 2));
  bad_ecs.push_back(std::move(ec0));
  EXPECT_FALSE(ib.SetExtraChannels(std::move(bad_ecs)));
  EXPECT_FALSE(ib.HasExtraChannels());

  ImageBundle null_mm(nullptr, &meta);
  EXPECT_FALSE(null_mm.Copy().ok());
}

}  // namespace
}  // namespace jxl
