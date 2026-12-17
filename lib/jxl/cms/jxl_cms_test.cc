// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>
#include <jxl/cms_interface.h>
#include <jxl/color_encoding.h>
#include <jxl/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/cms/color_encoding_cms.h"
#include "lib/jxl/cms/jxl_cms_internal.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

uint32_t ReadBE32(Bytes bytes, size_t offset) {
  return (static_cast<uint32_t>(bytes[offset + 0]) << 24) |
         (static_cast<uint32_t>(bytes[offset + 1]) << 16) |
         (static_cast<uint32_t>(bytes[offset + 2]) << 8) |
         static_cast<uint32_t>(bytes[offset + 3]);
}

void WriteBE16(uint16_t val, size_t offset, std::vector<uint8_t>* bytes) {
  (*bytes)[offset + 0] = static_cast<uint8_t>((val >> 8) & 0xFFu);
  (*bytes)[offset + 1] = static_cast<uint8_t>(val & 0xFFu);
}

void WriteBE32(uint32_t val, size_t offset, std::vector<uint8_t>* bytes) {
  (*bytes)[offset + 0] = static_cast<uint8_t>((val >> 24) & 0xFFu);
  (*bytes)[offset + 1] = static_cast<uint8_t>((val >> 16) & 0xFFu);
  (*bytes)[offset + 2] = static_cast<uint8_t>((val >> 8) & 0xFFu);
  (*bytes)[offset + 3] = static_cast<uint8_t>(val & 0xFFu);
}

void WriteTag4(const char (&tag)[5], size_t offset,
               std::vector<uint8_t>* bytes) {
  const Span<const char> s(tag);
  for (size_t i = 0; i < 4; ++i) {
    (*bytes)[offset + i] = static_cast<uint8_t>(s[i]);
  }
}

void AppendBE32(uint32_t val, std::vector<uint8_t>* bytes) {
  const size_t pos = bytes->size();
  bytes->resize(pos + 4);
  WriteBE32(val, pos, bytes);
}

void AppendTag4(const char (&tag)[5], std::vector<uint8_t>* bytes) {
  const size_t pos = bytes->size();
  bytes->resize(pos + 4);
  WriteTag4(tag, pos, bytes);
}

void ClearProfileId(std::vector<uint8_t>* icc) {
  for (size_t i = 84; i < 100 && i < icc->size(); ++i) {
    (*icc)[i] = 0;
  }
}

size_t FindTagRecord(const std::vector<uint8_t>& icc, const char (&sig)[5]) {
  if (icc.size() < 132) return 0;
  const Bytes bytes(icc);
  const Span<const char> s(sig);
  const uint32_t tag_count = ReadBE32(bytes, 128);
  if (tag_count > (bytes.size() - 132) / 12) return 0;
  for (uint32_t i = 0; i < tag_count; ++i) {
    const size_t off = 132 + 12 * static_cast<size_t>(i);
    if (bytes[off + 0] == static_cast<uint8_t>(s[0]) &&
        bytes[off + 1] == static_cast<uint8_t>(s[1]) &&
        bytes[off + 2] == static_cast<uint8_t>(s[2]) &&
        bytes[off + 3] == static_cast<uint8_t>(s[3])) {
      return off;
    }
  }
  return 0;
}

std::vector<uint8_t> CreateRgbProfile(cms::Primaries primaries,
                                      cms::TransferFunction tf) {
  cms::ColorEncoding c;
  c.color_space = cms::ColorSpace::kRGB;
  c.white_point = cms::WhitePoint::kD65;
  c.primaries = primaries;
  c.tf.SetTransferFunction(tf);
  c.rendering_intent = cms::RenderingIntent::kRelative;
  std::vector<uint8_t> icc;
  EXPECT_TRUE(MaybeCreateProfile(c.ToExternal(), &icc));
  return icc;
}

// Constructs a minimal valid ICC v2.4 CMYK -> XYZ profile with an 8-bit 4->3
// mft1 A2B0 LUT where (0,0,0,0) ink maps to D50 white and full ink maps to 0.
std::vector<uint8_t> CreateCmykProfile() {
  std::vector<uint8_t> a2b;
  AppendTag4("mft1", &a2b);
  AppendBE32(0, &a2b);
  a2b.push_back(4);  // input channels
  a2b.push_back(3);  // output channels
  a2b.push_back(2);  // grid points per dimension
  a2b.push_back(0);  // reserved
  const std::array<uint32_t, 9> kIdentityMatrix = {
      0x10000u, 0, 0, 0, 0x10000u, 0, 0, 0, 0x10000u};
  for (uint32_t v : kIdentityMatrix) {
    AppendBE32(v, &a2b);
  }
  for (size_t ch = 0; ch < 4; ++ch) {
    for (size_t i = 0; i < 256; ++i) {
      a2b.push_back(static_cast<uint8_t>(i));
    }
  }
  for (int c = 0; c < 2; ++c) {
    for (int m = 0; m < 2; ++m) {
      for (int y = 0; y < 2; ++y) {
        for (int k = 0; k < 2; ++k) {
          const double scale = (c == 0 && m == 0 && y == 0 && k == 0) ? 1.0 : 0;
          a2b.push_back(
              static_cast<uint8_t>(std::lround(scale * 0.9642 / 2.0 * 255.0)));
          a2b.push_back(
              static_cast<uint8_t>(std::lround(scale * 1.0000 / 2.0 * 255.0)));
          a2b.push_back(
              static_cast<uint8_t>(std::lround(scale * 0.8249 / 2.0 * 255.0)));
        }
      }
    }
  }
  for (size_t ch = 0; ch < 3; ++ch) {
    for (size_t i = 0; i < 256; ++i) {
      a2b.push_back(static_cast<uint8_t>(i));
    }
  }
  while ((a2b.size() & 3u) != 0) a2b.push_back(0);

  std::vector<uint8_t> wtpt;
  AppendTag4("XYZ ", &wtpt);
  AppendBE32(0, &wtpt);
  AppendBE32(0x0000f6d6u, &wtpt);
  AppendBE32(0x00010000u, &wtpt);
  AppendBE32(0x0000d32du, &wtpt);

  std::vector<uint8_t> icc(128, 0);
  WriteBE32(0x02400000u, 8, &icc);
  WriteTag4("prtr", 12, &icc);
  WriteTag4("CMYK", 16, &icc);
  WriteTag4("XYZ ", 20, &icc);
  WriteTag4("acsp", 36, &icc);
  WriteBE32(0x0000f6d6u, 68, &icc);
  WriteBE32(0x00010000u, 72, &icc);
  WriteBE32(0x0000d32du, 76, &icc);

  AppendBE32(2, &icc);
  const uint32_t off_wtpt = 128u + 4u + 2u * 12u;
  const uint32_t off_a2b = off_wtpt + static_cast<uint32_t>(wtpt.size());
  AppendTag4("wtpt", &icc);
  AppendBE32(off_wtpt, &icc);
  AppendBE32(static_cast<uint32_t>(wtpt.size()), &icc);
  AppendTag4("A2B0", &icc);
  AppendBE32(off_a2b, &icc);
  AppendBE32(static_cast<uint32_t>(a2b.size()), &icc);
  icc.insert(icc.end(), wtpt.begin(), wtpt.end());
  icc.insert(icc.end(), a2b.begin(), a2b.end());
  WriteBE32(static_cast<uint32_t>(icc.size()), 0, &icc);
  return icc;
}

JxlColorProfile MakeProfile(const std::vector<uint8_t>& icc,
                            size_t num_channels) {
  JxlColorProfile profile = {};
  profile.icc.data = icc.data();
  profile.icc.size = icc.size();
  profile.num_channels = num_channels;
  return profile;
}

TEST(JxlCmsTest, UnalignedCallerBuffersForExtraTF) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const std::vector<uint8_t> lin_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kLinear);
  const std::vector<uint8_t> pq_icc =
      CreateRgbProfile(cms::Primaries::k2100, cms::TransferFunction::kPQ);
  const std::vector<uint8_t> hlg_icc =
      CreateRgbProfile(cms::Primaries::k2100, cms::TransferFunction::kHLG);

  struct Case {
    const std::vector<uint8_t>* src;
    const std::vector<uint8_t>* dst;
    float intensity_target;
  };
  const std::array<Case, 6> kCases = {{
      {&pq_icc, &srgb_icc, 255.0f},
      {&srgb_icc, &pq_icc, 255.0f},
      {&hlg_icc, &srgb_icc, 1000.0f},
      {&srgb_icc, &hlg_icc, 1000.0f},
      {&srgb_icc, &lin_icc, 255.0f},
      {&lin_icc, &srgb_icc, 255.0f},
  }};

  // 11 pixels = 33 floats, exercising both SIMD vector loops and scalar tail.
  constexpr size_t kPixels = 11;
  constexpr size_t kSamples = kPixels * 3;
  for (const Case& tc : kCases) {
    const JxlColorProfile in_p = MakeProfile(*tc.src, 3);
    const JxlColorProfile out_p = MakeProfile(*tc.dst, 3);
    void* handle = cms->init(cms->init_data, 1, kPixels, &in_p, &out_p,
                             tc.intensity_target);
    ASSERT_NE(handle, nullptr);

    // Offset by 1 float so caller buffers are deliberately not 16/32/64-byte
    // aligned.
    std::vector<float> unaligned_src(kSamples + 1, 0.0f);
    std::vector<float> unaligned_dst(kSamples + 1, -1.0f);
    for (size_t i = 0; i < kSamples; ++i) {
      unaligned_src[i + 1] = static_cast<float>(i + 1) / (kSamples + 2.0f);
    }
    const Span<const float> src_view(unaligned_src.data(),
                                     unaligned_src.size());
    const Span<float> dst_view(unaligned_dst.data(), unaligned_dst.size());
    ASSERT_EQ(JXL_TRUE,
              cms->run(handle, 0, &src_view[1], &dst_view[1], kPixels));

    // Compare against aligned internal scratch buffers.
    float* aligned_src_ptr = cms->get_src_buf(handle, 0);
    float* aligned_dst_ptr = cms->get_dst_buf(handle, 0);
    ASSERT_NE(aligned_src_ptr, nullptr);
    ASSERT_NE(aligned_dst_ptr, nullptr);
    const Span<float> aligned_src(aligned_src_ptr, kSamples);
    const Span<float> aligned_dst(aligned_dst_ptr, kSamples);
    for (size_t i = 0; i < kSamples; ++i) {
      aligned_src[i] = src_view[i + 1];
    }
    ASSERT_EQ(JXL_TRUE, cms->run(handle, 0, aligned_src.data(),
                                 aligned_dst.data(), kPixels));
    for (size_t i = 0; i < kSamples; ++i) {
      EXPECT_TRUE(std::isfinite(dst_view[i + 1]));
      EXPECT_NEAR(dst_view[i + 1], aligned_dst[i], 1e-6f);
    }
    cms->destroy(handle);
  }
}

TEST(JxlCmsTest, CmykCallerOwnedInputBufferAndParity) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> cmyk_icc = CreateCmykProfile();
  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);

  JxlColorEncoding enc = {};
  JXL_BOOL is_cmyk = JXL_FALSE;
  ASSERT_EQ(JXL_TRUE,
            cms->set_fields_from_icc(cms->set_fields_data, cmyk_icc.data(),
                                     cmyk_icc.size(), &enc, &is_cmyk));
  EXPECT_EQ(JXL_TRUE, is_cmyk);
  EXPECT_EQ(JXL_TRANSFER_FUNCTION_UNKNOWN, enc.transfer_function);

  const JxlColorProfile in_p = MakeProfile(cmyk_icc, 4);
  const JxlColorProfile out_p = MakeProfile(srgb_icc, 3);
  void* handle = cms->init(cms->init_data, 1, 2, &in_p, &out_p, 255.0f);
  ASSERT_NE(handle, nullptr);

  // Fill internal scratch buffer with 0.0f (max ink = black in JXL CMYK),
  // while passing a separate caller-owned input buffer with 1.0f (no ink =
  // white). Previously the LCMS2 path read mutable_xform_src instead of
  // xform_src, ignoring the caller buffer and producing black.
  float* scratch_ptr = cms->get_src_buf(handle, 0);
  ASSERT_NE(scratch_ptr, nullptr);
  const Span<float> scratch(scratch_ptr, 8);
  for (size_t i = 0; i < scratch.size(); ++i) {
    scratch[i] = 0.0f;
  }

  const std::vector<float> caller_src(8, 1.0f);
  std::vector<float> caller_dst(6, -1.0f);
  ASSERT_EQ(JXL_TRUE,
            cms->run(handle, 0, caller_src.data(), caller_dst.data(), 2));
  for (size_t i = 0; i < caller_dst.size(); ++i) {
    EXPECT_TRUE(std::isfinite(caller_dst[i]));
    EXPECT_GT(caller_dst[i], 0.5f);
  }
  cms->destroy(handle);
}

TEST(JxlCmsTest, CmykToLinearSrgbPreservesCmykProfile) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> cmyk_icc = CreateCmykProfile();
  const std::vector<uint8_t> linear_srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kLinear);

  JxlColorEncoding enc = {};
  JXL_BOOL is_cmyk = JXL_FALSE;
  ASSERT_EQ(JXL_TRUE,
            cms->set_fields_from_icc(cms->set_fields_data, cmyk_icc.data(),
                                     cmyk_icc.size(), &enc, &is_cmyk));
  EXPECT_EQ(JXL_TRUE, is_cmyk);
  EXPECT_EQ(JXL_TRANSFER_FUNCTION_UNKNOWN, enc.transfer_function);

  const JxlColorProfile in_p = MakeProfile(cmyk_icc, 4);
  const JxlColorProfile out_p = MakeProfile(linear_srgb_icc, 3);
  void* handle = cms->init(cms->init_data, 1, 2, &in_p, &out_p, 255.0f);
  ASSERT_NE(handle, nullptr);

  // Pixel 0: (1,1,1,1) = no ink -> D50 white (~0.498 linear RGB under 8-bit
  // mft1 quantization, since 0x7f/0xff * 2 * ~0.5).
  // Pixel 1: (0,1,1,1) = full cyan ink -> dark in our synthetic LUT (~0.0),
  // whereas an erroneous sRGB->LinearSRGB substitution would leave channels 1
  // and 2 at ~1.0.
  const std::array<float, 8> src = {1.0f, 1.0f, 1.0f, 1.0f,
                                    0.0f, 1.0f, 1.0f, 1.0f};
  std::array<float, 6> dst = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
  ASSERT_EQ(JXL_TRUE, cms->run(handle, 0, src.data(), dst.data(), 2));
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(std::isfinite(dst[i]));
    EXPECT_GT(dst[i], 0.4f);
  }
  for (size_t i = 3; i < 6; ++i) {
    EXPECT_TRUE(std::isfinite(dst[i]));
    EXPECT_LT(dst[i], 0.1f);
  }
  cms->destroy(handle);
}

TEST(JxlCmsTest, TransformSurvivesAfterCallerFreesIccBuffers) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  std::vector<uint8_t> cmyk_icc = CreateCmykProfile();
  std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const JxlColorProfile in_p = MakeProfile(cmyk_icc, 4);
  const JxlColorProfile out_p = MakeProfile(srgb_icc, 3);
  void* handle = cms->init(cms->init_data, 1, 2, &in_p, &out_p, 255.0f);
  ASSERT_NE(handle, nullptr);

  // Destroy caller-owned ICC buffers before running the transform.
  std::fill(cmyk_icc.begin(), cmyk_icc.end(), 0xAAu);
  std::fill(srgb_icc.begin(), srgb_icc.end(), 0x55u);
  std::vector<uint8_t>().swap(cmyk_icc);
  std::vector<uint8_t>().swap(srgb_icc);

  const std::vector<float> src(8, 1.0f);
  std::vector<float> dst(6, -1.0f);
  ASSERT_EQ(JXL_TRUE, cms->run(handle, 0, src.data(), dst.data(), 2));
  for (float v : dst) {
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GT(v, 0.5f);
  }
  cms->destroy(handle);
}

TEST(JxlCmsTest, RejectsCmykAsDestination) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const std::vector<uint8_t> cmyk_icc = CreateCmykProfile();
  const JxlColorProfile in_p = MakeProfile(srgb_icc, 3);
  const JxlColorProfile out_p = MakeProfile(cmyk_icc, 4);
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 2, &in_p, &out_p, 255.0f));
}

TEST(JxlCmsTest, RejectsBufferSizeOverflowInInit) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const std::vector<uint8_t> p3_icc =
      CreateRgbProfile(cms::Primaries::kP3, cms::TransferFunction::kSRGB);
  const JxlColorProfile in_p = MakeProfile(srgb_icc, 3);
  const JxlColorProfile out_p = MakeProfile(p3_icc, 3);

  const size_t kMaxSize = std::numeric_limits<size_t>::max();
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, (kMaxSize / 3) + 1, &in_p,
                               &out_p, 255.0f));
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, (kMaxSize / 4) + 1, &in_p,
                               &out_p, 255.0f));
  EXPECT_EQ(nullptr,
            cms->init(cms->init_data, 1, kMaxSize, &in_p, &out_p, 255.0f));
  EXPECT_EQ(nullptr, cms->init(cms->init_data, (kMaxSize / 32) + 1, 1, &in_p,
                               &out_p, 255.0f));
  EXPECT_EQ(nullptr,
            cms->init(cms->init_data, kMaxSize, 0, &in_p, &out_p, 255.0f));
  // Same-profile skip_lcms path also validates buffer length overflow.
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, (kMaxSize / 3) + 1, &in_p,
                               &in_p, 255.0f));
}

TEST(JxlCmsTest, RejectsNullAndInvalidInitArguments) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const JxlColorProfile valid = MakeProfile(srgb_icc, 3);
  JxlColorProfile null_data = {};
  null_data.icc.data = nullptr;
  null_data.icc.size = 128;
  null_data.num_channels = 3;

  EXPECT_EQ(nullptr, cms->init(nullptr, 1, 4, &valid, &valid, 255.0f));
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, nullptr, &valid, 255.0f));
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, &valid, nullptr, 255.0f));
  EXPECT_EQ(nullptr, cms->init(cms->init_data, 0, 4, &valid, &valid, 255.0f));
  EXPECT_EQ(nullptr,
            cms->init(cms->init_data, 1, 4, &null_data, &valid, 255.0f));
  EXPECT_EQ(nullptr,
            cms->init(cms->init_data, 1, 4, &valid, &null_data, 255.0f));

  JxlCmsInterface broken_cms = *cms;
  broken_cms.set_fields_from_icc = nullptr;
  EXPECT_EQ(nullptr, cms->init(&broken_cms, 1, 4, &valid, &valid, 255.0f));
}

TEST(JxlCmsTest, RejectsNullAndEmptyIccInSetFieldsFromIcc) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);
  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);

  JxlColorEncoding enc = {};
  JXL_BOOL cmyk = JXL_FALSE;
  EXPECT_EQ(JXL_FALSE,
            cms->set_fields_from_icc(cms->set_fields_data, srgb_icc.data(),
                                     srgb_icc.size(), nullptr, &cmyk));
  EXPECT_EQ(JXL_FALSE,
            cms->set_fields_from_icc(cms->set_fields_data, srgb_icc.data(),
                                     srgb_icc.size(), &enc, nullptr));
  if (!JXL_CRASH_ON_ERROR) {
    EXPECT_EQ(JXL_FALSE,
              cms->set_fields_from_icc(cms->set_fields_data, srgb_icc.data(), 0,
                                       &enc, &cmyk));
    EXPECT_EQ(JXL_FALSE, cms->set_fields_from_icc(cms->set_fields_data, nullptr,
                                                  128, &enc, &cmyk));
    const std::vector<uint8_t> tiny(64, 0);
    EXPECT_EQ(JXL_FALSE,
              cms->set_fields_from_icc(cms->set_fields_data, tiny.data(),
                                       tiny.size(), &enc, &cmyk));
  }
}

TEST(JxlCmsTest, ValidatesBoundsInRunAndGetBuf) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> hlg_icc =
      CreateRgbProfile(cms::Primaries::k2100, cms::TransferFunction::kHLG);
  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const JxlColorProfile in_p = MakeProfile(hlg_icc, 3);
  const JxlColorProfile out_p = MakeProfile(srgb_icc, 3);

  void* handle = cms->init(cms->init_data, 1, 4, &in_p, &out_p, 1000.0f);
  ASSERT_NE(handle, nullptr);

  EXPECT_EQ(nullptr, cms->get_src_buf(nullptr, 0));
  EXPECT_EQ(nullptr, cms->get_dst_buf(nullptr, 0));
  EXPECT_NE(nullptr, cms->get_src_buf(handle, 0));
  EXPECT_NE(nullptr, cms->get_dst_buf(handle, 0));
  EXPECT_EQ(nullptr, cms->get_src_buf(handle, 1));
  EXPECT_EQ(nullptr, cms->get_dst_buf(handle, 99));

  // Zero pixels is a clean no-op even with null pixel buffers.
  EXPECT_EQ(JXL_TRUE, cms->run(handle, 0, nullptr, nullptr, 0));

  if (!JXL_CRASH_ON_ERROR) {
    std::vector<float> src(64 * 3, 0.5f);
    std::vector<float> dst(64 * 3, 0.0f);
    EXPECT_EQ(JXL_FALSE, cms->run(nullptr, 0, src.data(), dst.data(), 4));
    EXPECT_EQ(JXL_FALSE, cms->run(handle, 1, src.data(), dst.data(), 4));
    EXPECT_EQ(JXL_FALSE, cms->run(handle, 0, src.data(), dst.data(), 64));
    EXPECT_EQ(JXL_FALSE, cms->run(handle, 0, nullptr, dst.data(), 4));
    EXPECT_EQ(JXL_FALSE, cms->run(handle, 0, src.data(), nullptr, 4));
  }
  cms->destroy(handle);
}

TEST(JxlCmsTest, RejectsInvalidIntensityTargetForHdr) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> srgb_icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const std::vector<uint8_t> pq_icc =
      CreateRgbProfile(cms::Primaries::k2100, cms::TransferFunction::kPQ);
  const std::vector<uint8_t> hlg_icc =
      CreateRgbProfile(cms::Primaries::k2100, cms::TransferFunction::kHLG);

  const JxlColorProfile srgb_p = MakeProfile(srgb_icc, 3);
  const JxlColorProfile pq_p = MakeProfile(pq_icc, 3);
  const JxlColorProfile hlg_p = MakeProfile(hlg_icc, 3);

  const std::array<float, 4> kBadTargets = {
      0.0f, -100.0f, std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity()};
  for (float bad : kBadTargets) {
    EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, &pq_p, &srgb_p, bad));
    EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, &srgb_p, &pq_p, bad));
    EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, &hlg_p, &srgb_p, bad));
    EXPECT_EQ(nullptr, cms->init(cms->init_data, 1, 4, &srgb_p, &hlg_p, bad));
  }
}

TEST(JxlCmsTest, RejectsHighBitAndInvalidRenderingIntent) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> base =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const std::array<std::array<uint8_t, 4>, 3> kBadIntents = {{
      {0x80u, 0x00u, 0x00u, 0x00u},
      {0x81u, 0x00u, 0x00u, 0x01u},
      {0xFFu, 0xFFu, 0xFFu, 0xFFu},
  }};
  for (const auto& bytes : kBadIntents) {
    std::vector<uint8_t> icc = base;
    for (size_t i = 0; i < 4; ++i) {
      icc[64 + i] = bytes[i];
    }
    ClearProfileId(&icc);
    JxlColorEncoding enc = {};
    JXL_BOOL cmyk = JXL_FALSE;
    EXPECT_EQ(JXL_FALSE,
              cms->set_fields_from_icc(cms->set_fields_data, icc.data(),
                                       icc.size(), &enc, &cmyk));
  }
}

TEST(JxlCmsTest, RejectsZeroWhitePointWithoutDivideByZero) {
  if (JXL_CRASH_ON_ERROR) {
    GTEST_SKIP()
        << "Skipping negative error-path test under JXL_CRASH_ON_ERROR";
  }
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  std::vector<uint8_t> icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  const size_t cicp = FindTagRecord(icc, "cicp");
  if (cicp != 0) WriteTag4("tst0", cicp, &icc);
  const size_t chad = FindTagRecord(icc, "chad");
  if (chad != 0) WriteTag4("tst1", chad, &icc);
  const size_t wtpt = FindTagRecord(icc, "wtpt");
  ASSERT_NE(wtpt, 0u);
  const size_t wtpt_off = ReadBE32(Bytes(icc), wtpt + 4);
  ASSERT_LE(wtpt_off + 20, icc.size());
  for (size_t i = 8; i < 20; ++i) {
    icc[wtpt_off + i] = 0;
  }
  ClearProfileId(&icc);

  JxlColorEncoding enc = {};
  JXL_BOOL cmyk = JXL_FALSE;
  EXPECT_EQ(JXL_FALSE,
            cms->set_fields_from_icc(cms->set_fields_data, icc.data(),
                                     icc.size(), &enc, &cmyk));
}

TEST(JxlCmsTest, ZeroAndMixedChannelTrcHandling) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  const std::vector<uint8_t> base =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);

  // Case 1: para type-0 TRC with g = 0.0f must not divide by zero.
  {
    std::vector<uint8_t> icc = base;
    const size_t cicp = FindTagRecord(icc, "cicp");
    if (cicp != 0) WriteTag4("tst0", cicp, &icc);
    const size_t para_off = (icc.size() + 3u) & ~size_t{3};
    icc.resize(para_off + 16u, 0);
    WriteTag4("para", para_off, &icc);
    const std::array<size_t, 3> trc_records = {
        FindTagRecord(icc, "rTRC"),
        FindTagRecord(icc, "gTRC"),
        FindTagRecord(icc, "bTRC"),
    };
    for (size_t tr : trc_records) {
      ASSERT_NE(tr, 0u);
      WriteBE32(static_cast<uint32_t>(para_off), tr + 4, &icc);
      WriteBE32(16u, tr + 8, &icc);
    }
    WriteBE32(static_cast<uint32_t>(icc.size()), 0, &icc);
    ClearProfileId(&icc);
    JxlColorEncoding enc = {};
    JXL_BOOL cmyk = JXL_FALSE;
    if (!JXL_CRASH_ON_ERROR) {
      const JXL_BOOL ok = cms->set_fields_from_icc(
          cms->set_fields_data, icc.data(), icc.size(), &enc, &cmyk);
      if (ok) {
        EXPECT_EQ(JXL_TRANSFER_FUNCTION_UNKNOWN, enc.transfer_function);
      }
    }
  }

  // Case 2: rTRC is a 256-entry sampled 'curv' table (gamma 2.2) while gTRC
  // and bTRC are parametric gamma 2.2 curves. Previously DetectTransferFunction
  // checked profile.trc[i].table_entries == 0 (true for i=1,2) and then read
  // profile.trc[0].parametric (the inactive union member containing table
  // pointers).
  {
    std::vector<uint8_t> icc = base;
    const size_t cicp = FindTagRecord(icc, "cicp");
    if (cicp != 0) WriteTag4("tst0", cicp, &icc);

    constexpr size_t kEntries = 256;
    const size_t curv_off = (icc.size() + 3u) & ~size_t{3};
    icc.resize(curv_off + 12u + 2u * kEntries, 0);
    WriteTag4("curv", curv_off, &icc);
    WriteBE32(static_cast<uint32_t>(kEntries), curv_off + 8, &icc);
    for (size_t i = 0; i < kEntries; ++i) {
      const double x = static_cast<double>(i) / (kEntries - 1);
      const double y = std::pow(x, 2.2);
      WriteBE16(static_cast<uint16_t>(std::lround(y * 65535.0)),
                curv_off + 12u + 2u * i, &icc);
    }

    const size_t para_off = (icc.size() + 3u) & ~size_t{3};
    icc.resize(para_off + 16u, 0);
    WriteTag4("para", para_off, &icc);
    WriteBE32(static_cast<uint32_t>(std::lround(2.2 * 65536.0)), para_off + 12,
              &icc);

    const size_t tr_r = FindTagRecord(icc, "rTRC");
    const size_t tr_g = FindTagRecord(icc, "gTRC");
    const size_t tr_b = FindTagRecord(icc, "bTRC");
    ASSERT_NE(tr_r, 0u);
    ASSERT_NE(tr_g, 0u);
    ASSERT_NE(tr_b, 0u);
    WriteBE32(static_cast<uint32_t>(curv_off), tr_r + 4, &icc);
    WriteBE32(static_cast<uint32_t>(12u + 2u * kEntries), tr_r + 8, &icc);
    WriteBE32(static_cast<uint32_t>(para_off), tr_g + 4, &icc);
    WriteBE32(16u, tr_g + 8, &icc);
    WriteBE32(static_cast<uint32_t>(para_off), tr_b + 4, &icc);
    WriteBE32(16u, tr_b + 8, &icc);
    WriteBE32(static_cast<uint32_t>(icc.size()), 0, &icc);
    ClearProfileId(&icc);

    JxlColorEncoding enc = {};
    JXL_BOOL cmyk = JXL_FALSE;
    ASSERT_EQ(JXL_TRUE,
              cms->set_fields_from_icc(cms->set_fields_data, icc.data(),
                                       icc.size(), &enc, &cmyk));
    EXPECT_EQ(JXL_COLOR_SPACE_RGB, enc.color_space);
  }

  // Case 3: Uniform parametric gamma 2.2 on all 3 channels is detected cleanly,
  // while distinct per-channel parametric curves (rTRC=2.2, gTRC/bTRC=1.8)
  // fall back to kUnknown rather than copying rTRC across all 3 channels.
  {
    std::vector<uint8_t> icc = base;
    const size_t cicp = FindTagRecord(icc, "cicp");
    if (cicp != 0) WriteTag4("tst0", cicp, &icc);

    const size_t para_22 = (icc.size() + 3u) & ~size_t{3};
    icc.resize(para_22 + 32u, 0);
    WriteTag4("para", para_22, &icc);
    WriteBE32(static_cast<uint32_t>(std::lround(2.2 * 65536.0)), para_22 + 12,
              &icc);
    const size_t para_18 = para_22 + 16u;
    WriteTag4("para", para_18, &icc);
    WriteBE32(static_cast<uint32_t>(std::lround(1.8 * 65536.0)), para_18 + 12,
              &icc);

    const size_t tr_r = FindTagRecord(icc, "rTRC");
    const size_t tr_g = FindTagRecord(icc, "gTRC");
    const size_t tr_b = FindTagRecord(icc, "bTRC");
    ASSERT_NE(tr_r, 0u);
    ASSERT_NE(tr_g, 0u);
    ASSERT_NE(tr_b, 0u);
    for (size_t tr : {tr_r, tr_g, tr_b}) {
      WriteBE32(static_cast<uint32_t>(para_22), tr + 4, &icc);
      WriteBE32(16u, tr + 8, &icc);
    }
    WriteBE32(static_cast<uint32_t>(icc.size()), 0, &icc);
    ClearProfileId(&icc);

    JxlColorEncoding enc = {};
    JXL_BOOL cmyk = JXL_FALSE;
    ASSERT_EQ(JXL_TRUE,
              cms->set_fields_from_icc(cms->set_fields_data, icc.data(),
                                       icc.size(), &enc, &cmyk));
    EXPECT_EQ(JXL_TRANSFER_FUNCTION_GAMMA, enc.transfer_function);
    EXPECT_NEAR(enc.gamma, 1.0 / 2.2, 1e-3);

    // Now switch gTRC and bTRC to gamma 1.8.
    WriteBE32(static_cast<uint32_t>(para_18), tr_g + 4, &icc);
    WriteBE32(static_cast<uint32_t>(para_18), tr_b + 4, &icc);
    ASSERT_EQ(JXL_TRUE,
              cms->set_fields_from_icc(cms->set_fields_data, icc.data(),
                                       icc.size(), &enc, &cmyk));
    EXPECT_EQ(JXL_TRANSFER_FUNCTION_UNKNOWN, enc.transfer_function);
  }
}

TEST(JxlCmsTest, IgnoresCicpOnNonRgbProfiles) {
  const JxlCmsInterface* cms = JxlGetDefaultCms();
  ASSERT_NE(cms, nullptr);

  // A GRAY profile carrying an RGB CICP tag must not be mislabeled as RGB.
  std::vector<uint8_t> icc =
      CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
  ASSERT_NE(FindTagRecord(icc, "cicp"), 0u);
  WriteTag4("GRAY", 16, &icc);
  ClearProfileId(&icc);

  JxlColorEncoding enc = {};
  JXL_BOOL cmyk = JXL_FALSE;
  if (!JXL_CRASH_ON_ERROR) {
    const JXL_BOOL ok = cms->set_fields_from_icc(
        cms->set_fields_data, icc.data(), icc.size(), &enc, &cmyk);
    if (ok) {
      EXPECT_EQ(JXL_COLOR_SPACE_GRAY, enc.color_space);
    }
  }
}

TEST(JxlCmsTest, ColorEncodingSpanRoundtripAndAtomicErrors) {
  cms::ColorEncoding enc;
  enc.color_space = cms::ColorSpace::kRGB;
  ASSERT_TRUE(enc.SetWhitePoint({0.32, 0.34}));
  ASSERT_TRUE(enc.SetPrimaries({{0.62, 0.34}, {0.29, 0.59}, {0.14, 0.07}}));
  enc.tf.SetTransferFunction(cms::TransferFunction::kSRGB);
  enc.rendering_intent = cms::RenderingIntent::kPerceptual;

  const JxlColorEncoding ext = enc.ToExternal();
  cms::ColorEncoding roundtrip;
  ASSERT_TRUE(roundtrip.FromExternal(ext));
  EXPECT_TRUE(enc.SameColorEncoding(roundtrip));
  EXPECT_EQ(enc.rendering_intent, roundtrip.rendering_intent);

  if (!JXL_CRASH_ON_ERROR) {
    // Customxy::SetValue must not partially mutate on out-of-range input.
    cms::Customxy xy;
    ASSERT_TRUE(xy.SetValue({0.3127, 0.3290}));
    const int32_t orig_x = xy.x;
    const int32_t orig_y = xy.y;
    EXPECT_FALSE(xy.SetValue({3.0, 0.5}));
    EXPECT_EQ(xy.x, orig_x);
    EXPECT_EQ(xy.y, orig_y);
    EXPECT_FALSE(xy.SetValue({0.5, 3.0}));
    EXPECT_EQ(xy.x, orig_x);
    EXPECT_EQ(xy.y, orig_y);

    // ColorEncoding::SetPrimaries must not partially mutate if green/blue fail.
    cms::ColorEncoding orig = enc;
    EXPECT_FALSE(enc.SetPrimaries({{0.61, 0.33}, {3.0, 0.5}, {0.15, 0.06}}));
    EXPECT_TRUE(enc.SameColorEncoding(orig));

    // SetFieldsFromICC must reject a null callback without dereferencing it.
    cms::ColorEncoding target;
    JxlCmsInterface empty_cms = {};
    std::vector<uint8_t> srgb_icc =
        CreateRgbProfile(cms::Primaries::kSRGB, cms::TransferFunction::kSRGB);
    EXPECT_FALSE(target.SetFieldsFromICC(std::move(srgb_icc), empty_cms));
  }
}

}  // namespace
}  // namespace jxl
