// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/dec_external_image.h"

#include <jxl/memory_manager.h>
#include <jxl/types.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "lib/jxl/base/byte_order.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/dec_cache.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/test_memory_manager.h"
#include "lib/jxl/test_utils.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

constexpr uint8_t kCanary = 0xA5;

struct CallbackRecorder {
  bool init_called = false;
  bool run_called = false;
  bool destroy_called = false;
};

PixelCallback MakeRecorderCallback(CallbackRecorder* rec) {
  PixelCallback cb;
  cb.init = [](void* init_opaque, size_t /*num_threads*/,
               size_t /*num_pixels_per_thread*/) -> void* {
    auto* r = static_cast<CallbackRecorder*>(init_opaque);
    r->init_called = true;
    return r;
  };
  cb.run = [](void* run_opaque, size_t /*thread_id*/, size_t /*x*/,
              size_t /*y*/, size_t /*num_pixels*/, const void* /*pixels*/) {
    auto* r = static_cast<CallbackRecorder*>(run_opaque);
    r->run_called = true;
  };
  cb.destroy = [](void* run_opaque) {
    if (run_opaque != nullptr) {
      auto* r = static_cast<CallbackRecorder*>(run_opaque);
      r->destroy_called = true;
    }
  };
  cb.init_opaque = rec;
  return cb;
}

TEST(DecExternalImageTest, MismatchedChannelDimensionsRejected) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF ch0, ImageF::Create(memory_manager, 8, 6));
  JXL_TEST_ASSIGN_OR_DIE(ImageF matching, ImageF::Create(memory_manager, 8, 6));
  JXL_TEST_ASSIGN_OR_DIE(ImageF smaller_x, ImageF::Create(memory_manager, 4, 6));
  JXL_TEST_ASSIGN_OR_DIE(ImageF smaller_y, ImageF::Create(memory_manager, 8, 3));
  JXL_TEST_ASSIGN_OR_DIE(ImageF larger, ImageF::Create(memory_manager, 10, 6));
  FillImage(0.5f, &ch0);
  FillImage(0.5f, &matching);
  FillImage(0.5f, &smaller_x);
  FillImage(0.5f, &smaller_y);
  FillImage(0.5f, &larger);

  const std::vector<uint8_t> expected_untouched(8 * 6 * 2, kCanary);
  std::vector<uint8_t> out = expected_untouched;

  const ImageF* bad_x[2] = {&ch0, &smaller_x};
  EXPECT_FALSE(ConvertChannelsToExternal(
      bad_x, 2, /*bits_per_sample=*/8, /*float_out=*/false, JXL_LITTLE_ENDIAN,
      /*stride=*/16, /*pool=*/nullptr, out.data(), out.size(),
      /*out_callback=*/PixelCallback(), Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  const ImageF* bad_y[2] = {&ch0, &smaller_y};
  EXPECT_FALSE(ConvertChannelsToExternal(
      bad_y, 2, /*bits_per_sample=*/8, /*float_out=*/false, JXL_LITTLE_ENDIAN,
      /*stride=*/16, /*pool=*/nullptr, out.data(), out.size(),
      /*out_callback=*/PixelCallback(), Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  // Rotate90 turns 8x6 into 6x8: row_size = 6 * 2 = 12 bytes, total = 96 bytes.
  // First verify the matching-dimension positive control succeeds with the
  // exact same stride and output buffer size.
  const ImageF* good_rot[2] = {&ch0, &matching};
  std::vector<uint8_t> rot_ok(6 * 8 * 2, kCanary);
  ASSERT_TRUE(ConvertChannelsToExternal(
      good_rot, 2, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/12, /*pool=*/nullptr, rot_ok.data(),
      rot_ok.size(), /*out_callback=*/PixelCallback(), Orientation::kRotate90));

  const ImageF* bad_large[2] = {&ch0, &larger};
  EXPECT_FALSE(ConvertChannelsToExternal(
      bad_large, 2, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/12, /*pool=*/nullptr, out.data(),
      out.size(), /*out_callback=*/PixelCallback(), Orientation::kRotate90));
  EXPECT_EQ(out, expected_untouched);
}

TEST(DecExternalImageTest, EmptyInputAndNullChannelsRejected) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> expected_untouched(64, kCanary);
  std::vector<uint8_t> out = expected_untouched;

  // Null channel array pointer and null first channel.
  EXPECT_FALSE(ConvertChannelsToExternal(
      nullptr, 1, /*bits_per_sample=*/8, /*float_out=*/false, JXL_LITTLE_ENDIAN,
      /*stride=*/1, /*pool=*/nullptr, out.data(), out.size(),
      /*out_callback=*/PixelCallback(), Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  const ImageF* null_first[1] = {nullptr};
  EXPECT_FALSE(ConvertChannelsToExternal(
      null_first, 1, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/1, /*pool=*/nullptr, out.data(), out.size(),
      /*out_callback=*/PixelCallback(), Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  // Use a callback so out_size / SafeMul(ysize - 1, stride) is bypassed,
  // isolating the empty-input validation and proving no callback runs.
  JXL_TEST_ASSIGN_OR_DIE(ImageF zero_y, ImageF::Create(memory_manager, 4, 0));
  const ImageF* zero_y_ch[1] = {&zero_y};
  CallbackRecorder rec_y;
  EXPECT_FALSE(ConvertChannelsToExternal(
      zero_y_ch, 1, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/4, /*pool=*/nullptr, nullptr, 0,
      MakeRecorderCallback(&rec_y), Orientation::kIdentity));
  EXPECT_FALSE(rec_y.init_called);
  EXPECT_FALSE(rec_y.run_called);
  EXPECT_FALSE(rec_y.destroy_called);

  JXL_TEST_ASSIGN_OR_DIE(ImageF zero_x, ImageF::Create(memory_manager, 0, 4));
  const ImageF* zero_x_ch[1] = {&zero_x};
  CallbackRecorder rec_x;
  EXPECT_FALSE(ConvertChannelsToExternal(
      zero_x_ch, 1, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/4, /*pool=*/nullptr, nullptr, 0,
      MakeRecorderCallback(&rec_x), Orientation::kIdentity));
  EXPECT_FALSE(rec_x.init_called);
  EXPECT_FALSE(rec_x.run_called);
  EXPECT_FALSE(rec_x.destroy_called);

  JXL_TEST_ASSIGN_OR_DIE(ImageF zero_xy, ImageF::Create(memory_manager, 0, 0));
  const ImageF* zero_xy_ch[1] = {&zero_xy};
  CallbackRecorder rec_xy;
  EXPECT_FALSE(ConvertChannelsToExternal(
      zero_xy_ch, 1, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/4, /*pool=*/nullptr, nullptr, 0,
      MakeRecorderCallback(&rec_xy), Orientation::kIdentity));
  EXPECT_FALSE(rec_xy.init_called);
  EXPECT_FALSE(rec_xy.run_called);
  EXPECT_FALSE(rec_xy.destroy_called);
}

TEST(DecExternalImageTest, InvalidOrientationAndEndiannessRejected) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF ch0, ImageF::Create(memory_manager, 4, 4));
  FillImage(0.25f, &ch0);
  const ImageF* channels[1] = {&ch0};

  // Callback mode bypasses out_size checks, isolating UndoOrientation rejection
  // and verifying the callback is never initialized.
  for (unsigned bad_orient : {0u, 9u}) {
    CallbackRecorder rec;
    EXPECT_FALSE(ConvertChannelsToExternal(
        channels, 1, /*bits_per_sample=*/8, /*float_out=*/false,
        JXL_LITTLE_ENDIAN, /*stride=*/4, /*pool=*/nullptr, nullptr, 0,
        MakeRecorderCallback(&rec), static_cast<Orientation>(bad_orient)));
    EXPECT_FALSE(rec.init_called);
    EXPECT_FALSE(rec.run_called);
    EXPECT_FALSE(rec.destroy_called);
  }

  CallbackRecorder rec_endian;
  EXPECT_FALSE(ConvertChannelsToExternal(
      channels, 1, /*bits_per_sample=*/8, /*float_out=*/false,
      static_cast<JxlEndianness>(3), /*stride=*/4, /*pool=*/nullptr, nullptr,
      0, MakeRecorderCallback(&rec_endian), Orientation::kIdentity));
  EXPECT_FALSE(rec_endian.init_called);
  EXPECT_FALSE(rec_endian.run_called);
  EXPECT_FALSE(rec_endian.destroy_called);

  // Invalid channel counts and bits_per_sample must also fail cleanly.
  const std::vector<uint8_t> expected_untouched(64, kCanary);
  std::vector<uint8_t> out = expected_untouched;
  for (size_t bad_ch : {size_t{0}, size_t{5}}) {
    EXPECT_FALSE(ConvertChannelsToExternal(
        channels, bad_ch, /*bits_per_sample=*/8, /*float_out=*/false,
        JXL_LITTLE_ENDIAN, /*stride=*/16, /*pool=*/nullptr, out.data(),
        out.size(), PixelCallback(), Orientation::kIdentity));
    EXPECT_EQ(out, expected_untouched);
  }
  for (size_t bad_int_bps : {size_t{0}, size_t{17}}) {
    EXPECT_FALSE(ConvertChannelsToExternal(
        channels, 1, bad_int_bps, /*float_out=*/false, JXL_LITTLE_ENDIAN,
        /*stride=*/16, /*pool=*/nullptr, out.data(), out.size(),
        PixelCallback(), Orientation::kIdentity));
    EXPECT_EQ(out, expected_untouched);
  }
  for (size_t bad_float_bps : {size_t{8}, size_t{64}}) {
    EXPECT_FALSE(ConvertChannelsToExternal(
        channels, 1, bad_float_bps, /*float_out=*/true, JXL_LITTLE_ENDIAN,
        /*stride=*/16, /*pool=*/nullptr, out.data(), out.size(),
        PixelCallback(), Orientation::kIdentity));
    EXPECT_EQ(out, expected_untouched);
  }
}

TEST(DecExternalImageTest, Float16UnalignedBufferAndOddStride) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF ch0, ImageF::Create(memory_manager, 2, 2));
  JXL_TEST_ASSIGN_OR_DIE(ImageF ch1, ImageF::Create(memory_manager, 2, 2));
  // Exact IEEE 754 binary16 representations including non-zero low bytes:
  //   1.0009765625f -> 0x3C01
  //   1.5f          -> 0x3E00
  //   1.9990234375f -> 0x3FFF
  //  -2.0f          -> 0xC000
  ch0.Row(0)[0] = 1.0009765625f;
  ch0.Row(0)[1] = 1.9990234375f;
  ch0.Row(1)[0] = 1.5f;
  ch0.Row(1)[1] = -2.0f;
  ch1.Row(0)[0] = 1.5f;
  ch1.Row(0)[1] = -2.0f;
  ch1.Row(1)[0] = 1.9990234375f;
  ch1.Row(1)[1] = 1.0009765625f;

  const uint16_t expected_u16[2][4] = {
      {0x3C01, 0x3E00, 0x3FFF, 0xC000},
      {0x3E00, 0x3FFF, 0xC000, 0x3C01},
  };

  const ImageF* channels[2] = {&ch0, &ch1};
  const size_t row_size = 2 * 2 * sizeof(uint16_t);  // 8 bytes
  const size_t odd_stride = row_size + 1;            // 9 bytes (odd)
  const size_t out_size = odd_stride + row_size;

  for (JxlEndianness endianness :
       {JXL_LITTLE_ENDIAN, JXL_BIG_ENDIAN, JXL_NATIVE_ENDIAN}) {
    const bool little_endian =
        endianness == JXL_LITTLE_ENDIAN ||
        (endianness == JXL_NATIVE_ENDIAN && IsLittleEndian());

    // Allocate with 1 leading canary byte (forcing 1-byte misalignment) and
    // 1 trailing canary byte.
    std::vector<uint8_t> buf(1 + out_size + 1, kCanary);
    ASSERT_TRUE(ConvertChannelsToExternal(
        channels, 2, /*bits_per_sample=*/16, /*float_out=*/true, endianness,
        odd_stride, /*pool=*/nullptr, buf.data() + 1, out_size,
        /*out_callback=*/PixelCallback(), Orientation::kIdentity));

    // Leading, row-0 padding, and trailing canary bytes must be untouched.
    EXPECT_EQ(buf[0], kCanary);
    EXPECT_EQ(buf[1 + row_size], kCanary);
    EXPECT_EQ(buf.back(), kCanary);

    for (size_t y = 0; y < 2; ++y) {
      for (size_t i = 0; i < 4; ++i) {
        const size_t off = 1 + y * odd_stride + i * 2;
        const uint8_t lo = static_cast<uint8_t>(expected_u16[y][i] & 0xFF);
        const uint8_t hi = static_cast<uint8_t>(expected_u16[y][i] >> 8);
        EXPECT_EQ(buf[off + 0], little_endian ? lo : hi);
        EXPECT_EQ(buf[off + 1], little_endian ? hi : lo);
      }
    }
  }
}

TEST(DecExternalImageTest, ValidConversionWithNullAlphaAndOrientation) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  JXL_TEST_ASSIGN_OR_DIE(ImageF r, ImageF::Create(memory_manager, 2, 1));
  r.Row(0)[0] = 0.0f;
  r.Row(0)[1] = 1.0f;
  const ImageF* channels[2] = {&r, nullptr};  // nullptr alpha -> 1.0f

  // Rotate90 turns 2x1 into 1x2.
  std::vector<uint8_t> out(2 * 2, 0);
  ASSERT_TRUE(ConvertChannelsToExternal(
      channels, 2, /*bits_per_sample=*/8, /*float_out=*/false,
      JXL_LITTLE_ENDIAN, /*stride=*/2, /*pool=*/nullptr, out.data(), out.size(),
      /*out_callback=*/PixelCallback(), Orientation::kRotate90));
  EXPECT_EQ(out[0], 0u);
  EXPECT_EQ(out[1], 255u);
  EXPECT_EQ(out[2], 255u);
  EXPECT_EQ(out[3], 255u);
}

TEST(DecExternalImageTest, ConvertToExternalEmptyAndInvalidChannelCount) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> expected_untouched(64, kCanary);
  std::vector<uint8_t> out = expected_untouched;

  ImageMetadata im;
  ImageBundle empty_ib(memory_manager, &im);
  EXPECT_FALSE(ConvertToExternal(empty_ib, /*bits_per_sample=*/8,
                                 /*float_out=*/false, /*num_channels=*/3,
                                 JXL_LITTLE_ENDIAN, /*stride_out=*/3,
                                 /*thread_pool=*/nullptr, out.data(),
                                 out.size(), PixelCallback(),
                                 Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  ImageBundle ib(memory_manager, &im);
  JXL_TEST_ASSIGN_OR_DIE(Image3F color, Image3F::Create(memory_manager, 2, 2));
  ZeroFillImage(&color);
  ASSERT_TRUE(ib.SetFromImage(std::move(color), ColorEncoding::SRGB()));

  EXPECT_FALSE(ConvertToExternal(ib, /*bits_per_sample=*/8,
                                 /*float_out=*/false, /*num_channels=*/0,
                                 JXL_LITTLE_ENDIAN, /*stride_out=*/8,
                                 /*thread_pool=*/nullptr, out.data(),
                                 out.size(), PixelCallback(),
                                 Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);

  EXPECT_FALSE(ConvertToExternal(ib, /*bits_per_sample=*/8,
                                 /*float_out=*/false, /*num_channels=*/5,
                                 JXL_LITTLE_ENDIAN, /*stride_out=*/20,
                                 /*thread_pool=*/nullptr, out.data(),
                                 out.size(), PixelCallback(),
                                 Orientation::kIdentity));
  EXPECT_EQ(out, expected_untouched);
}

TEST(DecExternalImageTest, ConvertToExternalMissingAndMismatchedAlpha) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP() << "Skipping due to JXL_CRASH_ON_ERROR";
  }
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  const std::vector<uint8_t> expected_untouched(64, kCanary);
  std::vector<uint8_t> out = expected_untouched;

  // Metadata advertising alpha with missing extra-channel storage must fail
  // safely without out-of-bounds vector access.
  ImageMetadata im;
  im.SetAlphaBits(8, /*alpha_is_premultiplied=*/true);
  ImageBundle ib(memory_manager, &im);
  JXL_TEST_ASSIGN_OR_DIE(Image3F color, Image3F::Create(memory_manager, 2, 2));
  FillImage(0.25f, &color);
  ASSERT_TRUE(ib.SetFromImage(std::move(color), ColorEncoding::SRGB()));

  EXPECT_FALSE(ConvertToExternal(ib, /*bits_per_sample=*/8,
                                 /*float_out=*/false, /*num_channels=*/4,
                                 JXL_LITTLE_ENDIAN, /*stride_out=*/8,
                                 /*thread_pool=*/nullptr, out.data(),
                                 out.size(), PixelCallback(),
                                 Orientation::kIdentity,
                                 /*unpremul_alpha=*/true));
  EXPECT_EQ(out, expected_untouched);

  EXPECT_FALSE(ConvertToExternal(ib, /*bits_per_sample=*/8,
                                 /*float_out=*/false, /*num_channels=*/4,
                                 JXL_LITTLE_ENDIAN, /*stride_out=*/8,
                                 /*thread_pool=*/nullptr, out.data(),
                                 out.size(), PixelCallback(),
                                 Orientation::kIdentity,
                                 /*unpremul_alpha=*/false));
  EXPECT_EQ(out, expected_untouched);

  // Premultiplied alpha with mismatched width or height must fail cleanly.
  JXL_TEST_ASSIGN_OR_DIE(ImageF valid_alpha,
                         ImageF::Create(memory_manager, 2, 2));
  FillImage(0.5f, &valid_alpha);
  ASSERT_TRUE(ib.SetAlpha(std::move(valid_alpha)));

  for (std::pair<size_t, size_t> bad_dims :
       std::vector<std::pair<size_t, size_t>>{{1, 2}, {2, 1}}) {
    JXL_TEST_ASSIGN_OR_DIE(
        ImageF bad_alpha,
        ImageF::Create(memory_manager, bad_dims.first, bad_dims.second));
    FillImage(0.5f, &bad_alpha);
    ib.extra_channels()[0] = std::move(bad_alpha);

    EXPECT_FALSE(ConvertToExternal(ib, /*bits_per_sample=*/8,
                                   /*float_out=*/false, /*num_channels=*/4,
                                   JXL_LITTLE_ENDIAN, /*stride_out=*/8,
                                   /*thread_pool=*/nullptr, out.data(),
                                   out.size(), PixelCallback(),
                                   Orientation::kIdentity,
                                   /*unpremul_alpha=*/true));
    EXPECT_EQ(out, expected_untouched);
  }
}

TEST(DecExternalImageTest, ConvertToExternalPremultipliedAlpha) {
  JxlMemoryManager* memory_manager = jxl::test::MemoryManager();
  ImageMetadata im;
  im.SetAlphaBits(8, /*alpha_is_premultiplied=*/true);
  ImageBundle ib(memory_manager, &im);
  JXL_TEST_ASSIGN_OR_DIE(Image3F color, Image3F::Create(memory_manager, 1, 1));
  color.PlaneRow(0, 0)[0] = 0.25f;
  color.PlaneRow(1, 0)[0] = 0.5f;
  color.PlaneRow(2, 0)[0] = 0.0f;
  ASSERT_TRUE(ib.SetFromImage(std::move(color), ColorEncoding::SRGB()));
  JXL_TEST_ASSIGN_OR_DIE(ImageF alpha, ImageF::Create(memory_manager, 1, 1));
  alpha.Row(0)[0] = 0.5f;
  ASSERT_TRUE(ib.SetAlpha(std::move(alpha)));

  // RGBA with unpremul_alpha=true -> (0.5, 1.0, 0.0, 0.5) => (128, 255, 0, 128)
  std::vector<uint8_t> rgba(4, 0);
  ASSERT_TRUE(ConvertToExternal(ib, /*bits_per_sample=*/8, /*float_out=*/false,
                                /*num_channels=*/4, JXL_LITTLE_ENDIAN,
                                /*stride_out=*/4, /*thread_pool=*/nullptr,
                                rgba.data(), rgba.size(), PixelCallback(),
                                Orientation::kIdentity,
                                /*unpremul_alpha=*/true));
  EXPECT_EQ(rgba[0], 128u);
  EXPECT_EQ(rgba[1], 255u);
  EXPECT_EQ(rgba[2], 0u);
  EXPECT_EQ(rgba[3], 128u);
  // Original ImageBundle must remain premultiplied.
  EXPECT_FLOAT_EQ(ib.color()->PlaneRow(0, 0)[0], 0.25f);
  EXPECT_FLOAT_EQ(ib.color()->PlaneRow(1, 0)[0], 0.5f);

  // RGB (omitting alpha) with unpremul_alpha=true -> (128, 255, 0)
  std::vector<uint8_t> rgb(3, 0);
  ASSERT_TRUE(ConvertToExternal(ib, /*bits_per_sample=*/8, /*float_out=*/false,
                                /*num_channels=*/3, JXL_LITTLE_ENDIAN,
                                /*stride_out=*/3, /*thread_pool=*/nullptr,
                                rgb.data(), rgb.size(), PixelCallback(),
                                Orientation::kIdentity,
                                /*unpremul_alpha=*/true));
  EXPECT_EQ(rgb[0], 128u);
  EXPECT_EQ(rgb[1], 255u);
  EXPECT_EQ(rgb[2], 0u);

  // RGBA with unpremul_alpha=false -> stays premultiplied (64, 128, 0, 128)
  std::vector<uint8_t> premul(4, 0);
  ASSERT_TRUE(ConvertToExternal(ib, /*bits_per_sample=*/8, /*float_out=*/false,
                                /*num_channels=*/4, JXL_LITTLE_ENDIAN,
                                /*stride_out=*/4, /*thread_pool=*/nullptr,
                                premul.data(), premul.size(), PixelCallback(),
                                Orientation::kIdentity,
                                /*unpremul_alpha=*/false));
  EXPECT_EQ(premul[0], 64u);
  EXPECT_EQ(premul[1], 128u);
  EXPECT_EQ(premul[2], 0u);
  EXPECT_EQ(premul[3], 128u);
}

}  // namespace
}  // namespace jxl
