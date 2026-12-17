// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/cms.h>

#ifndef JPEGXL_ENABLE_SKCMS
#define JPEGXL_ENABLE_SKCMS 0
#endif

#include <jxl/cms_interface.h>
#include <jxl/color_encoding.h>
#include <jxl/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jxl/cms/jxl_cms.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/matrix_ops.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/cms/color_encoding_cms.h"
#include "lib/jxl/cms/jxl_cms_internal.h"
#include "lib/jxl/cms/transfer_functions-inl.h"
#include "lib/jxl/color_encoding_internal.h"
#if JPEGXL_ENABLE_SKCMS
#include "skcms.h"
#else  // JPEGXL_ENABLE_SKCMS
#include "lcms2.h"
#include "lcms2_plugin.h"
#endif  // JPEGXL_ENABLE_SKCMS

#define JXL_CMS_VERBOSE 0

// Define these only once. We can't use HWY_ONCE here because it is defined as
// 1 only on the last pass.
#ifndef LIB_JXL_JXL_CMS_CC
#define LIB_JXL_JXL_CMS_CC

namespace jxl {
namespace {

using ::jxl::cms::ColorEncoding;

struct JxlCms {
#if JPEGXL_ENABLE_SKCMS
  IccBytes icc_src, icc_dst;
  skcms_ICCProfile profile_src = {}, profile_dst = {};
#else
  void* lcms_transform = nullptr;
#endif

  // These fields are used when the HLG OOTF or inverse OOTF must be applied.
  bool apply_hlg_ootf = false;
  size_t hlg_ootf_num_channels = 0;
  // Y component of the primaries.
  std::array<float, 3> hlg_ootf_luminances = {};

  size_t channels_src = 0;
  size_t channels_dst = 0;
  size_t max_xsize = 0;

  std::vector<float> src_storage;
  std::vector<Span<float>> buf_src;
  std::vector<float> dst_storage;
  std::vector<Span<float>> buf_dst;

  float intensity_target = 0.0f;
  bool skip_lcms = false;
  ExtraTF preprocess = ExtraTF::kNone;
  ExtraTF postprocess = ExtraTF::kNone;

  ~JxlCms() {
#if !JPEGXL_ENABLE_SKCMS
    if (lcms_transform != nullptr) {
      cmsDeleteTransform(lcms_transform);
    }
#endif
  }
};

Status ApplyHlgOotf(JxlCms* t, Span<float> buf, bool forward);

#if !JPEGXL_ENABLE_SKCMS
bool ExceedsCmsUInt32(size_t value) {
  return static_cast<uint64_t>(value) >
         static_cast<uint64_t>(std::numeric_limits<cmsUInt32Number>::max());
}
#endif  // !JPEGXL_ENABLE_SKCMS
}  // namespace
}  // namespace jxl

#endif  // LIB_JXL_JXL_CMS_CC

HWY_BEFORE_NAMESPACE();
namespace jxl {
namespace HWY_NAMESPACE {

#if JXL_CMS_VERBOSE >= 2
const size_t kX = 0;  // pixel index, multiplied by 3 for RGB
#endif

// xform_src = UndoGammaCompression(buf_src).
Status BeforeTransform(JxlCms* t, Span<const float> buf_src,
                       Span<float> xform_src) {
  JXL_ENSURE(buf_src.size() <= xform_src.size());
  const size_t buf_size = buf_src.size();
  HWY_FULL(float) df;
  size_t tail = buf_size % Lanes(df);
  size_t vec_buf_end = buf_size - tail;
  switch (t->preprocess) {
    case ExtraTF::kNone:
      JXL_ENSURE(false);  // unreachable
      break;

    case ExtraTF::kPQ: {
      TF_PQ tf_pq(t->intensity_target);
      for (size_t i = 0; i < vec_buf_end; i += Lanes(df)) {
        const auto val = LoadU(df, &buf_src[i]);
        const auto result = tf_pq.DisplayFromEncoded(df, val);
        Store(result, df, &xform_src[i]);
      }
      if (tail != 0) {
        const auto val = LoadN(df, &buf_src[vec_buf_end], tail);
        const auto result = tf_pq.DisplayFromEncoded(df, val);
        StoreN(result, df, &xform_src[vec_buf_end], tail);
      }
#if JXL_CMS_VERBOSE >= 2
      printf("pre in %.4f %.4f %.4f undoPQ %.4f %.4f %.4f\n", buf_src[3 * kX],
             buf_src[3 * kX + 1], buf_src[3 * kX + 2], xform_src[3 * kX],
             xform_src[3 * kX + 1], xform_src[3 * kX + 2]);
#endif
      break;
    }

    case ExtraTF::kHLG:
      for (size_t i = 0; i < buf_size; ++i) {
        xform_src[i] = static_cast<float>(
            TF_HLG_Base::DisplayFromEncoded(static_cast<double>(buf_src[i])));
      }
      if (t->apply_hlg_ootf) {
        JXL_ASSIGN_OR_RETURN(Span<float> ootf_buf,
                             xform_src.subspan(0, buf_size));
        JXL_RETURN_IF_ERROR(ApplyHlgOotf(t, ootf_buf, /*forward=*/true));
      }
#if JXL_CMS_VERBOSE >= 2
      printf("pre in %.4f %.4f %.4f undoHLG %.4f %.4f %.4f\n", buf_src[3 * kX],
             buf_src[3 * kX + 1], buf_src[3 * kX + 2], xform_src[3 * kX],
             xform_src[3 * kX + 1], xform_src[3 * kX + 2]);
#endif
      break;

    case ExtraTF::kSRGB:
      for (size_t i = 0; i < vec_buf_end; i += Lanes(df)) {
        const auto val = LoadU(df, &buf_src[i]);
        const auto result = TF_SRGB().DisplayFromEncoded(val);
        Store(result, df, &xform_src[i]);
      }
      if (tail != 0) {
        const auto val = LoadN(df, &buf_src[vec_buf_end], tail);
        const auto result = TF_SRGB().DisplayFromEncoded(val);
        StoreN(result, df, &xform_src[vec_buf_end], tail);
      }
#if JXL_CMS_VERBOSE >= 2
      printf("pre in %.4f %.4f %.4f undoSRGB %.4f %.4f %.4f\n", buf_src[3 * kX],
             buf_src[3 * kX + 1], buf_src[3 * kX + 2], xform_src[3 * kX],
             xform_src[3 * kX + 1], xform_src[3 * kX + 2]);
#endif
      break;
  }
  return true;
}

// Applies gamma compression in-place.
Status AfterTransform(JxlCms* t, Span<float> buf_dst) {
  const size_t buf_size = buf_dst.size();
  HWY_FULL(float) df;
  size_t tail = buf_size % Lanes(df);
  size_t vec_buf_end = buf_size - tail;
  switch (t->postprocess) {
    case ExtraTF::kNone:
      JXL_DEBUG_ABORT("Unreachable");
      break;
    case ExtraTF::kPQ: {
      TF_PQ tf_pq(t->intensity_target);
      for (size_t i = 0; i < vec_buf_end; i += Lanes(df)) {
        const auto val = LoadU(df, &buf_dst[i]);
        const auto result = tf_pq.EncodedFromDisplay(df, val);
        StoreU(result, df, &buf_dst[i]);
      }
      if (tail != 0) {
        const auto val = LoadN(df, &buf_dst[vec_buf_end], tail);
        const auto result = tf_pq.EncodedFromDisplay(df, val);
        StoreN(result, df, &buf_dst[vec_buf_end], tail);
      }
#if JXL_CMS_VERBOSE >= 2
      printf("after PQ enc %.4f %.4f %.4f\n", buf_dst[3 * kX],
             buf_dst[3 * kX + 1], buf_dst[3 * kX + 2]);
#endif
      break;
    }
    case ExtraTF::kHLG:
      if (t->apply_hlg_ootf) {
        JXL_RETURN_IF_ERROR(ApplyHlgOotf(t, buf_dst, /*forward=*/false));
      }
      for (size_t i = 0; i < buf_size; ++i) {
        buf_dst[i] = static_cast<float>(
            TF_HLG_Base::EncodedFromDisplay(static_cast<double>(buf_dst[i])));
      }
#if JXL_CMS_VERBOSE >= 2
      printf("after HLG enc %.4f %.4f %.4f\n", buf_dst[3 * kX],
             buf_dst[3 * kX + 1], buf_dst[3 * kX + 2]);
#endif
      break;
    case ExtraTF::kSRGB:
      for (size_t i = 0; i < vec_buf_end; i += Lanes(df)) {
        const auto val = LoadU(df, &buf_dst[i]);
        const auto result = TF_SRGB().EncodedFromDisplay(df, val);
        StoreU(result, df, &buf_dst[i]);
      }
      if (tail != 0) {
        const auto val = LoadN(df, &buf_dst[vec_buf_end], tail);
        const auto result = TF_SRGB().EncodedFromDisplay(df, val);
        StoreN(result, df, &buf_dst[vec_buf_end], tail);
      }
#if JXL_CMS_VERBOSE >= 2
      printf("after SRGB enc %.4f %.4f %.4f\n", buf_dst[3 * kX],
             buf_dst[3 * kX + 1], buf_dst[3 * kX + 2]);
#endif
      break;
  }
  return true;
}

Status DoColorSpaceTransform(void* cms_data, const size_t thread,
                             const float* buf_src, float* buf_dst,
                             size_t xsize) {
  // No lock needed.
  if (cms_data == nullptr) {
    return JXL_FAILURE("DoColorSpaceTransform: null cms_data");
  }
  JxlCms* t = reinterpret_cast<JxlCms*>(cms_data);
  if (thread >= t->buf_src.size() || thread >= t->buf_dst.size()) {
    return JXL_FAILURE("DoColorSpaceTransform: thread index out of range");
  }
  if (xsize > t->max_xsize) {
    return JXL_FAILURE("DoColorSpaceTransform: xsize exceeds initialized max");
  }
  if (xsize == 0) {
    return true;
  }
  if (buf_src == nullptr || buf_dst == nullptr) {
    return JXL_FAILURE("DoColorSpaceTransform: null pixel buffer");
  }
  size_t src_samples = 0;
  size_t dst_samples = 0;
  if (!SafeMul(xsize, t->channels_src, src_samples) ||
      !SafeMul(xsize, t->channels_dst, dst_samples)) {
    return JXL_FAILURE("DoColorSpaceTransform: buffer size overflow");
  }

  const Span<const float> src_span(buf_src, src_samples);
  const Span<float> dst_span(buf_dst, dst_samples);
  const Span<float> scratch_src = t->buf_src[thread];

  Span<const float> xform_src = src_span;  // Read-only.
  if (t->preprocess != ExtraTF::kNone) {
    JXL_ASSIGN_OR_RETURN(Span<float> mutable_xform_src,
                         scratch_src.subspan(0, src_samples));
    JXL_RETURN_IF_ERROR(BeforeTransform(t, src_span, mutable_xform_src));
    xform_src =
        Span<const float>(mutable_xform_src.data(), mutable_xform_src.size());
  }

#if JPEGXL_ENABLE_SKCMS
  if (t->channels_src == 1 && !t->skip_lcms) {
    // Expand from 1 to 3 channels, starting from the end in case
    // xform_src == t->buf_src[thread].
    size_t expanded_samples = 0;
    if (!SafeMul(xsize, size_t{3}, expanded_samples)) {
      return JXL_FAILURE("DoColorSpaceTransform: buffer size overflow");
    }
    JXL_ASSIGN_OR_RETURN(Span<float> mutable_xform_src,
                         scratch_src.subspan(0, expanded_samples));
    for (size_t i = 0; i < xsize; ++i) {
      const size_t x = xsize - i - 1;
      const float sample = xform_src[x];
      mutable_xform_src[x * 3] = sample;
      mutable_xform_src[x * 3 + 1] = sample;
      mutable_xform_src[x * 3 + 2] = sample;
    }
    xform_src =
        Span<const float>(mutable_xform_src.data(), mutable_xform_src.size());
  }
#else
  if (t->channels_src == 4 && !t->skip_lcms) {
    // LCMS does CMYK in a weird way: 0 = white, 100 = max ink
    JXL_ASSIGN_OR_RETURN(Span<float> mutable_xform_src,
                         scratch_src.subspan(0, src_samples));
    for (size_t x = 0; x < src_samples; ++x) {
      mutable_xform_src[x] = 100.f - 100.f * xform_src[x];
    }
    xform_src =
        Span<const float>(mutable_xform_src.data(), mutable_xform_src.size());
  }
#endif

#if JXL_CMS_VERBOSE >= 2
  // Save inputs for printing before in-place transforms overwrite them.
  const float in0 = xform_src[3 * kX + 0];
  const float in1 = xform_src[3 * kX + 1];
  const float in2 = xform_src[3 * kX + 2];
#endif

  if (t->skip_lcms) {
    JXL_ENSURE(src_samples == dst_samples);
    if (dst_span.data() != xform_src.data()) {
      memcpy(dst_span.data(), xform_src.data(), src_samples * sizeof(float));
    }  // else: in-place, no need to copy
  } else {
#if JPEGXL_ENABLE_SKCMS
    if (t->channels_dst == 1) {
      size_t expanded_dst = 0;
      if (!SafeMul(xsize, size_t{3}, expanded_dst)) {
        return JXL_FAILURE("DoColorSpaceTransform: buffer size overflow");
      }
      JXL_ASSIGN_OR_RETURN(Span<float> xform_dst,
                           t->buf_dst[thread].subspan(0, expanded_dst));
      JXL_ENSURE(
          skcms_Transform(xform_src.data(),
                          (t->channels_src == 4 ? skcms_PixelFormat_RGBA_ffff
                                                : skcms_PixelFormat_RGB_fff),
                          skcms_AlphaFormat_Opaque, &t->profile_src,
                          xform_dst.data(), skcms_PixelFormat_RGB_fff,
                          skcms_AlphaFormat_Opaque, &t->profile_dst, xsize));
      // Contract back from 3 to 1 channel, this time forward.
      for (size_t x = 0; x < xsize; ++x) {
        dst_span[x] = xform_dst[x * 3];
      }
    } else {
      JXL_ENSURE(
          skcms_Transform(xform_src.data(),
                          (t->channels_src == 4 ? skcms_PixelFormat_RGBA_ffff
                                                : skcms_PixelFormat_RGB_fff),
                          skcms_AlphaFormat_Opaque, &t->profile_src,
                          dst_span.data(), skcms_PixelFormat_RGB_fff,
                          skcms_AlphaFormat_Opaque, &t->profile_dst, xsize));
    }
#else   // JPEGXL_ENABLE_SKCMS
    if (ExceedsCmsUInt32(xsize)) {
      return JXL_FAILURE("DoColorSpaceTransform: xsize exceeds LCMS limit");
    }
    cmsDoTransform(t->lcms_transform, xform_src.data(), dst_span.data(),
                   static_cast<cmsUInt32Number>(xsize));
#endif  // JPEGXL_ENABLE_SKCMS
  }
#if JXL_CMS_VERBOSE >= 2
  printf("xform skip%d: %.4f %.4f %.4f (%p) -> (%p) %.4f %.4f %.4f\n",
         t->skip_lcms, in0, in1, in2, xform_src.data(), dst_span.data(),
         dst_span[3 * kX], dst_span[3 * kX + 1], dst_span[3 * kX + 2]);
#endif

  if (t->postprocess != ExtraTF::kNone) {
    JXL_RETURN_IF_ERROR(AfterTransform(t, dst_span));
  }
  return true;
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jxl
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jxl {
namespace {

HWY_EXPORT(DoColorSpaceTransform);
int DoColorSpaceTransform(void* t, size_t thread, const float* buf_src,
                          float* buf_dst, size_t xsize) {
  return HWY_DYNAMIC_DISPATCH(DoColorSpaceTransform)(t, thread, buf_src,
                                                     buf_dst, xsize);
}

// Define to 1 on OS X as a workaround for older LCMS lacking MD5.
#define JXL_CMS_OLD_VERSION 0

#if JPEGXL_ENABLE_SKCMS

JXL_MUST_USE_RESULT CIExy CIExyFromXYZ(const Color& XYZ) {
  const double sum = static_cast<double>(XYZ[0]) + static_cast<double>(XYZ[1]) +
                     static_cast<double>(XYZ[2]);
  if (!std::isfinite(sum) || sum == 0.0) {
    return {0.0, 0.0};
  }
  const double factor = 1.0 / sum;
  CIExy xy;
  xy.x = XYZ[0] * factor;
  xy.y = XYZ[1] * factor;
  return xy;
}

uint32_t LoadBE32Checked(Bytes bytes, size_t offset) {
  return (static_cast<uint32_t>(bytes[offset + 0]) << 24) |
         (static_cast<uint32_t>(bytes[offset + 1]) << 16) |
         (static_cast<uint32_t>(bytes[offset + 2]) << 8) |
         static_cast<uint32_t>(bytes[offset + 3]);
}

uint32_t LoadLE32Checked(Bytes bytes, size_t offset) {
  return static_cast<uint32_t>(bytes[offset + 0]) |
         (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
         (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
         (static_cast<uint32_t>(bytes[offset + 3]) << 24);
}

#else  // JPEGXL_ENABLE_SKCMS
// (LCMS interface requires xyY but we omit the Y for white points/primaries.)

JXL_MUST_USE_RESULT CIExy CIExyFromxyY(const cmsCIExyY& xyY) {
  CIExy xy;
  xy.x = xyY.x;
  xy.y = xyY.y;
  return xy;
}

JXL_MUST_USE_RESULT CIExy CIExyFromXYZ(const cmsCIEXYZ& XYZ) {
  const double sum = XYZ.X + XYZ.Y + XYZ.Z;
  if (!std::isfinite(sum) || sum == 0.0) {
    return {0.0, 0.0};
  }
  cmsCIExyY xyY;
  cmsXYZ2xyY(/*Dest=*/&xyY, /*Source=*/&XYZ);
  return CIExyFromxyY(xyY);
}

JXL_MUST_USE_RESULT cmsCIEXYZ D50_XYZ() {
  // Quantized D50 as stored in ICC profiles.
  return {0.96420288, 1.0, 0.82490540};
}

// RAII

struct ContextDeleter {
  void operator()(void* p) { cmsDeleteContext(static_cast<cmsContext>(p)); }
};
using Context = std::unique_ptr<void, ContextDeleter>;

struct ProfileDeleter {
  void operator()(void* p) { cmsCloseProfile(p); }
};
using Profile = std::unique_ptr<void, ProfileDeleter>;

struct TransformDeleter {
  void operator()(void* p) { cmsDeleteTransform(p); }
};
using Transform = std::unique_ptr<void, TransformDeleter>;

struct CurveDeleter {
  void operator()(cmsToneCurve* p) { cmsFreeToneCurve(p); }
};
using Curve = std::unique_ptr<cmsToneCurve, CurveDeleter>;

Status CreateProfileXYZ(const cmsContext context,
                        Profile* JXL_RESTRICT profile) {
  profile->reset(cmsCreateXYZProfileTHR(context));
  if (profile->get() == nullptr) return JXL_FAILURE("Failed to create XYZ");
  return true;
}

#endif  // !JPEGXL_ENABLE_SKCMS

#if JPEGXL_ENABLE_SKCMS
// IMPORTANT: icc must outlive profile.
Status DecodeProfile(Bytes icc, skcms_ICCProfile* const profile) {
  if (icc.empty() || icc.data() == nullptr) {
    return JXL_FAILURE("Empty ICC profile");
  }
  if (!skcms_Parse(icc.data(), icc.size(), profile)) {
    return JXL_FAILURE("Failed to parse ICC profile with %" PRIuS " bytes",
                       icc.size());
  }
  return true;
}
#else   // JPEGXL_ENABLE_SKCMS
Status DecodeProfile(const cmsContext context, Span<const uint8_t> icc,
                     Profile* profile) {
  if (icc.empty() || icc.data() == nullptr || ExceedsCmsUInt32(icc.size())) {
    return JXL_FAILURE("Invalid ICC profile size");
  }
  profile->reset(cmsOpenProfileFromMemTHR(
      context, icc.data(), static_cast<cmsUInt32Number>(icc.size())));
  if (profile->get() == nullptr) {
    return JXL_FAILURE("Failed to decode profile");
  }

  // WARNING: due to the LCMS MD5 issue mentioned above, many existing
  // profiles have incorrect MD5, so do not even bother checking them nor
  // generating warning clutter.

  return true;
}
#endif  // JPEGXL_ENABLE_SKCMS

#if JPEGXL_ENABLE_SKCMS

ColorSpace ColorSpaceFromProfile(const skcms_ICCProfile& profile) {
  switch (profile.data_color_space) {
    case skcms_Signature_RGB:
    case skcms_Signature_CMYK:
      // spec says CMYK is encoded as RGB (the kBlack extra channel signals that
      // it is actually CMYK)
      return ColorSpace::kRGB;
    case skcms_Signature_Gray:
      return ColorSpace::kGray;
    default:
      return ColorSpace::kUnknown;
  }
}

Span<const float> MatrixRow(const skcms_Matrix3x3& matrix, size_t row) {
  const Span<const float[3]> rows(matrix.vals);
  return Span<const float>(rows[row]);
}

// vector_out := matmul(matrix, vector_in)
void MatrixProduct(const skcms_Matrix3x3& matrix, const Color& vector_in,
                   Color& vector_out) {
  for (size_t i = 0; i < 3; ++i) {
    const Span<const float> row = MatrixRow(matrix, i);
    vector_out[i] = 0;
    for (size_t j = 0; j < 3; ++j) {
      vector_out[i] += row[j] * vector_in[j];
    }
  }
}

bool IsAcceptableCHAD(const skcms_Matrix3x3& chad) {
  Matrix3x3d chad_double;
  for (size_t i = 0; i < 3; ++i) {
    const Span<const float> row = MatrixRow(chad, i);
    for (size_t j = 0; j < 3; ++j) {
      chad_double[i][j] = row[j];
    }
  }
  return Inv3x3Matrix(chad_double);
}

bool HasICCVersion4DisplayClass(const skcms_ICCProfile& profile) {
  if (profile.buffer == nullptr || profile.size < 128) return false;
  const Bytes buffer(profile.buffer, profile.size);
  return buffer[8] == 4 && buffer[12] == 'm' && buffer[13] == 'n' &&
         buffer[14] == 't' && buffer[15] == 'r' && buffer[36] == 'a' &&
         buffer[37] == 'c' && buffer[38] == 's' && buffer[39] == 'p';
}

bool HasTag(const skcms_ICCProfile& profile, const char (&signature)[5]) {
  constexpr size_t kTagCountOffset = 128;
  constexpr size_t kTagTableOffset = 132;
  constexpr size_t kTagRecordSize = 12;
  if (profile.buffer == nullptr || profile.size < kTagCountOffset + 4) {
    return false;
  }
  const Bytes buffer(profile.buffer, profile.size);
  const Span<const char> sig(signature);
  const uint32_t tag_count = LoadBE32Checked(buffer, kTagCountOffset);
  if (tag_count > (buffer.size() - kTagTableOffset) / kTagRecordSize) {
    return false;
  }
  for (uint32_t i = 0; i < tag_count; ++i) {
    const size_t offset = kTagTableOffset + kTagRecordSize * i;
    if (buffer[offset + 0] == static_cast<uint8_t>(sig[0]) &&
        buffer[offset + 1] == static_cast<uint8_t>(sig[1]) &&
        buffer[offset + 2] == static_cast<uint8_t>(sig[2]) &&
        buffer[offset + 3] == static_cast<uint8_t>(sig[3])) {
      return true;
    }
  }
  return false;
}

bool HasLUTTags(const skcms_ICCProfile& profile) {
  return HasTag(profile, "A2B0") || HasTag(profile, "A2B1") ||
         HasTag(profile, "A2B2") || HasTag(profile, "B2A0") ||
         HasTag(profile, "B2A1") || HasTag(profile, "B2A2") ||
         HasTag(profile, "D2B0") || HasTag(profile, "D2B1") ||
         HasTag(profile, "D2B2") || HasTag(profile, "D2B3") ||
         HasTag(profile, "B2D0") || HasTag(profile, "B2D1") ||
         HasTag(profile, "B2D2") || HasTag(profile, "B2D3");
}

bool HasParametricTRCs(const skcms_ICCProfile& profile) {
  const Span<const skcms_Curve> trc(profile.trc);
  return trc[0].table_entries == 0 && trc[1].table_entries == 0 &&
         trc[2].table_entries == 0;
}

bool IsApproximatelyD50(const Color& XYZ) {
  static constexpr Color kD50XYZ{0.96420288f, 1.0f, 0.82490540f};
  constexpr float kTolerance = 1e-3f;
  return std::abs(XYZ[0] - kD50XYZ[0]) < kTolerance &&
         std::abs(XYZ[1] - kD50XYZ[1]) < kTolerance &&
         std::abs(XYZ[2] - kD50XYZ[2]) < kTolerance;
}

bool GetNonconformingMatrixProfileWhitePoint(const skcms_ICCProfile& profile,
                                             const Color& media_white_point_XYZ,
                                             Color& adapted_white_point_XYZ) {
  // Some v4 display profiles contain a CHAD but retain the pre-v4 media
  // white point. For a matrix/TRC profile, the colorant column sum is the
  // adapted neutral and is a more reliable source for undoing that CHAD.
  if (!HasICCVersion4DisplayClass(profile) ||
      profile.data_color_space != skcms_Signature_RGB ||
      profile.pcs != skcms_Signature_XYZ || !profile.has_trc ||
      !profile.has_toXYZD50 || !HasTag(profile, "chad") ||
      HasLUTTags(profile) || IsApproximatelyD50(media_white_point_XYZ)) {
    return false;
  }
  Color matrix_white_point_XYZ;
  for (size_t i = 0; i < 3; ++i) {
    const Span<const float> row = MatrixRow(profile.toXYZD50, i);
    matrix_white_point_XYZ[i] = row[0] + row[1] + row[2];
  }
  if (!IsApproximatelyD50(matrix_white_point_XYZ)) return false;
  adapted_white_point_XYZ = matrix_white_point_XYZ;
  return true;
}

bool RecoverMatrixProfileWhitePoint(const skcms_ICCProfile& profile,
                                    const Color& media_white_point_XYZ,
                                    Color& adapted_white_point_XYZ) {
  skcms_Matrix3x3 CHAD;
  return HasParametricTRCs(profile) &&
         GetNonconformingMatrixProfileWhitePoint(profile, media_white_point_XYZ,
                                                 adapted_white_point_XYZ) &&
         skcms_GetCHAD(&profile, &CHAD) && IsAcceptableCHAD(CHAD);
}

// Returns white point that was specified when creating the profile.
JXL_MUST_USE_RESULT Status UnadaptedWhitePoint(const skcms_ICCProfile& profile,
                                               CIExy* out) {
  Color media_white_point_XYZ;
  if (!skcms_GetWTPT(&profile, media_white_point_XYZ.data())) {
    return JXL_FAILURE("ICC profile does not contain WhitePoint tag");
  }
  skcms_Matrix3x3 CHAD;
  if (!skcms_GetCHAD(&profile, &CHAD)) {
    // If there is no chromatic adaptation matrix, it means that the white point
    // is already unadapted.
    *out = CIExyFromXYZ(media_white_point_XYZ);
    return true;
  }
  Color adapted_white_point_XYZ;
  if (RecoverMatrixProfileWhitePoint(profile, media_white_point_XYZ,
                                     adapted_white_point_XYZ)) {
    media_white_point_XYZ = adapted_white_point_XYZ;
  }
  // The media white point is expressed in the PCS after the chromatic
  // adaptation in the profile. Undo that adaptation to recover the source
  // white point. The compatibility path above replaces the inconsistent media
  // white point with the adapted neutral before applying the same operation.
  skcms_Matrix3x3 inverse_CHAD;
  if (!skcms_Matrix3x3_invert(&CHAD, &inverse_CHAD)) {
    return JXL_FAILURE("Non-invertible ChromaticAdaptation matrix");
  }
  Color unadapted_white_point_XYZ;
  MatrixProduct(inverse_CHAD, media_white_point_XYZ, unadapted_white_point_XYZ);
  *out = CIExyFromXYZ(unadapted_white_point_XYZ);
  return true;
}

Status IdentifyPrimaries(const skcms_ICCProfile& profile,
                         const CIExy& wp_unadapted, ColorEncoding* c) {
  if (!c->HasPrimaries()) return true;

  skcms_Matrix3x3 CHAD;
  skcms_Matrix3x3 inverse_CHAD;
  if (skcms_GetCHAD(&profile, &CHAD)) {
    JXL_RETURN_IF_ERROR(skcms_Matrix3x3_invert(&CHAD, &inverse_CHAD));
  } else {
    static constexpr skcms_Matrix3x3 kLMSFromXYZ = {
        {{0.8951, 0.2664, -0.1614},
         {-0.7502, 1.7135, 0.0367},
         {0.0389, -0.0685, 1.0296}}};
    static constexpr skcms_Matrix3x3 kXYZFromLMS = {
        {{0.9869929, -0.1470543, 0.1599627},
         {0.4323053, 0.5183603, 0.0492912},
         {-0.0085287, 0.0400428, 0.9684867}}};
    static constexpr Color kWpD50XYZ{0.96420288, 1.0, 0.82490540};
    Color wp_unadapted_XYZ;
    JXL_RETURN_IF_ERROR(
        CIEXYZFromWhiteCIExy(wp_unadapted.x, wp_unadapted.y, wp_unadapted_XYZ));
    Color wp_D50_LMS;
    Color wp_unadapted_LMS;
    MatrixProduct(kLMSFromXYZ, kWpD50XYZ, wp_D50_LMS);
    MatrixProduct(kLMSFromXYZ, wp_unadapted_XYZ, wp_unadapted_LMS);
    inverse_CHAD = {{{wp_unadapted_LMS[0] / wp_D50_LMS[0], 0, 0},
                     {0, wp_unadapted_LMS[1] / wp_D50_LMS[1], 0},
                     {0, 0, wp_unadapted_LMS[2] / wp_D50_LMS[2]}}};
    inverse_CHAD = skcms_Matrix3x3_concat(&kXYZFromLMS, &inverse_CHAD);
    inverse_CHAD = skcms_Matrix3x3_concat(&inverse_CHAD, &kLMSFromXYZ);
  }

  Color XYZ = {};
  PrimariesCIExy primaries;
  const std::array<CIExy*, 3> chromaticities = {&primaries.r, &primaries.g,
                                                &primaries.b};
  for (size_t i = 0; i < 3; ++i) {
    std::array<float, 3> RGB = {};
    RGB[i] = 1;
    if (!skcms_Transform(RGB.data(), skcms_PixelFormat_RGB_fff,
                         skcms_AlphaFormat_Opaque, &profile, XYZ.data(),
                         skcms_PixelFormat_RGB_fff, skcms_AlphaFormat_Opaque,
                         skcms_XYZD50_profile(), 1)) {
      return JXL_FAILURE("Failed to transform primaries from ICC profile");
    }
    Color unadapted_XYZ;
    MatrixProduct(inverse_CHAD, XYZ, unadapted_XYZ);
    *chromaticities[i] = CIExyFromXYZ(unadapted_XYZ);
  }
  return c->SetPrimaries(primaries);
}

bool IsApproximatelyEqual(const skcms_ICCProfile& profile,
                          const ColorEncoding& JXL_RESTRICT c) {
  IccBytes bytes;
  if (!MaybeCreateProfile(c.ToExternal(), &bytes)) {
    return false;
  }

  skcms_ICCProfile profile_test;
  if (!DecodeProfile(Bytes(bytes), &profile_test)) {
    return false;
  }

  if (!skcms_ApproximatelyEqualProfiles(&profile_test, &profile)) {
    return false;
  }

  return true;
}

Status DetectTransferFunction(const skcms_ICCProfile& profile,
                              ColorEncoding* JXL_RESTRICT c) {
  JXL_ENSURE(c->color_space != ColorSpace::kXYB);

  Color media_white_point_XYZ;
  Color adapted_white_point_XYZ;
  if (!HasParametricTRCs(profile) &&
      skcms_GetWTPT(&profile, media_white_point_XYZ.data()) &&
      GetNonconformingMatrixProfileWhitePoint(profile, media_white_point_XYZ,
                                              adapted_white_point_XYZ)) {
    c->tf.SetTransferFunction(TransferFunction::kUnknown);
    return true;
  }

  std::array<float, 3> gamma = {};
  if (profile.has_trc) {
    const auto IsGamma = [](const skcms_TransferFunction& tf) {
      return tf.a == 1 && tf.b == 0 &&
             /* if b and d are zero, it is fine for c not to be */ tf.d == 0 &&
             tf.e == 0 && tf.f == 0;
    };
    const Span<const skcms_Curve> trc(profile.trc);
    for (size_t i = 0; i < 3; ++i) {
      if (trc[i].table_entries == 0 && IsGamma(trc[i].parametric)) {
        if (trc[i].parametric.g > 0.f && std::isfinite(trc[i].parametric.g)) {
          gamma[i] = 1.f / trc[i].parametric.g;
        }
      } else {
        skcms_TransferFunction approximate_tf;
        float max_error;
        if (skcms_ApproximateCurve(&trc[i], &approximate_tf, &max_error)) {
          if (IsGamma(approximate_tf) && approximate_tf.g > 0.f &&
              std::isfinite(approximate_tf.g)) {
            gamma[i] = 1.f / approximate_tf.g;
          }
        }
      }
    }
  }
  if (gamma[0] != 0 && std::abs(gamma[0] - gamma[1]) < 1e-4f &&
      std::abs(gamma[1] - gamma[2]) < 1e-4f) {
    if (c->tf.SetGamma(gamma[0])) {
      if (IsApproximatelyEqual(profile, *c)) return true;
    }
  }

  for (TransferFunction tf : Values<TransferFunction>()) {
    // Can only create profile from known transfer function.
    if (tf == TransferFunction::kUnknown) continue;
    c->tf.SetTransferFunction(tf);
    if (IsApproximatelyEqual(profile, *c)) return true;
  }

  c->tf.SetTransferFunction(TransferFunction::kUnknown);
  return true;
}

#else  // JPEGXL_ENABLE_SKCMS

uint32_t Type32(const ColorEncoding& c, bool cmyk) {
  if (cmyk) return TYPE_CMYK_FLT;
  if (c.color_space == ColorSpace::kGray) return TYPE_GRAY_FLT;
  return TYPE_RGB_FLT;
}

uint32_t Type64(const ColorEncoding& c) {
  if (c.color_space == ColorSpace::kGray) return TYPE_GRAY_DBL;
  return TYPE_RGB_DBL;
}

ColorSpace ColorSpaceFromProfile(const Profile& profile) {
  switch (cmsGetColorSpace(profile.get())) {
    case cmsSigRgbData:
    case cmsSigCmykData:
      return ColorSpace::kRGB;
    case cmsSigGrayData:
      return ColorSpace::kGray;
    default:
      return ColorSpace::kUnknown;
  }
}

// "profile1" is pre-decoded to save time in DetectTransferFunction.
constexpr double kIccEquivalenceTolerance = 2E-4;
constexpr double kLegacyMatrixProfileEquivalenceTolerance = 3E-4;

Status ProfileEquivalentToICC(const cmsContext context, const Profile& profile1,
                              const IccBytes& icc, const ColorEncoding& c,
                              const double tolerance) {
  const uint32_t type_src = Type64(c);

  Profile profile2;
  JXL_RETURN_IF_ERROR(DecodeProfile(context, Bytes(icc), &profile2));

  Profile profile_xyz;
  JXL_RETURN_IF_ERROR(CreateProfileXYZ(context, &profile_xyz));

  const uint32_t intent = INTENT_RELATIVE_COLORIMETRIC;
  const uint32_t flags = cmsFLAGS_NOOPTIMIZE | cmsFLAGS_BLACKPOINTCOMPENSATION |
                         cmsFLAGS_HIGHRESPRECALC;
  Transform xform1(cmsCreateTransformTHR(context, profile1.get(), type_src,
                                         profile_xyz.get(), TYPE_XYZ_DBL,
                                         intent, flags));
  Transform xform2(cmsCreateTransformTHR(context, profile2.get(), type_src,
                                         profile_xyz.get(), TYPE_XYZ_DBL,
                                         intent, flags));
  if (xform1 == nullptr || xform2 == nullptr) {
    return JXL_FAILURE("Failed to create transform");
  }

  std::array<double, 3> in = {};
  std::array<double, 3> out1 = {};
  std::array<double, 3> out2 = {};

  // Uniformly spaced samples from very dark to almost fully bright.
  const double init = 1E-3;
  const double step = 0.2;

  if (c.color_space == ColorSpace::kGray) {
    // Finer sampling and replicate each component.
    for (in[0] = init; in[0] < 1.0; in[0] += step / 8) {
      cmsDoTransform(xform1.get(), in.data(), out1.data(), 1);
      cmsDoTransform(xform2.get(), in.data(), out2.data(), 1);
      if (!cms::ApproxEq(out1[0], out2[0], tolerance)) {
        return false;
      }
    }
  } else {
    for (in[0] = init; in[0] < 1.0; in[0] += step) {
      for (in[1] = init; in[1] < 1.0; in[1] += step) {
        for (in[2] = init; in[2] < 1.0; in[2] += step) {
          cmsDoTransform(xform1.get(), in.data(), out1.data(), 1);
          cmsDoTransform(xform2.get(), in.data(), out2.data(), 1);
          for (size_t i = 0; i < 3; ++i) {
            if (!cms::ApproxEq(out1[i], out2[i], tolerance)) {
              return false;
            }
          }
        }
      }
    }
  }

  return true;
}

bool HasLUTTags(const Profile& profile) {
  for (const auto tag :
       {cmsSigAToB0Tag, cmsSigAToB1Tag, cmsSigAToB2Tag, cmsSigBToA0Tag,
        cmsSigBToA1Tag, cmsSigBToA2Tag, cmsSigDToB0Tag, cmsSigDToB1Tag,
        cmsSigDToB2Tag, cmsSigDToB3Tag, cmsSigBToD0Tag, cmsSigBToD1Tag,
        cmsSigBToD2Tag, cmsSigBToD3Tag}) {
    if (cmsIsTag(profile.get(), tag)) return true;
  }
  return false;
}

bool HasParametricTRCs(const Profile& profile) {
  for (const auto tag :
       {cmsSigRedTRCTag, cmsSigGreenTRCTag, cmsSigBlueTRCTag}) {
    const auto* trc =
        static_cast<const cmsToneCurve*>(cmsReadTag(profile.get(), tag));
    if (trc == nullptr || cmsGetToneCurveParametricType(trc) <= 0) return false;
  }
  return true;
}

bool IsApproximatelyD50(const cmsCIEXYZ& XYZ) {
  const cmsCIEXYZ d50 = D50_XYZ();
  constexpr cmsFloat64Number kTolerance = 1e-3;
  return std::abs(XYZ.X - d50.X) < kTolerance &&
         std::abs(XYZ.Y - d50.Y) < kTolerance &&
         std::abs(XYZ.Z - d50.Z) < kTolerance;
}

bool GetInverseCHAD(const Profile& profile, Matrix3x3d* inverse_chad) {
  const cmsMAT3* chad = static_cast<const cmsMAT3*>(
      cmsReadTag(profile.get(), cmsSigChromaticAdaptationTag));
  if (chad == nullptr) return false;
  const Span<const cmsVEC3> rows(chad->v);
  for (size_t i = 0; i < 3; ++i) {
    const Span<const cmsFloat64Number> row(rows[i].n);
    for (size_t j = 0; j < 3; ++j) {
      (*inverse_chad)[i][j] = row[j];
    }
  }
  return Inv3x3Matrix(*inverse_chad);
}

bool GetNonconformingMatrixProfileWhitePoint(const Profile& profile,
                                             const cmsCIEXYZ& media_white_point,
                                             cmsCIEXYZ* matrix_white_point) {
  const double version = cmsGetProfileVersion(profile.get());
  if (version < 4.0 || version >= 5.0 ||
      cmsGetDeviceClass(profile.get()) != cmsSigDisplayClass ||
      cmsGetColorSpace(profile.get()) != cmsSigRgbData ||
      cmsGetPCS(profile.get()) != cmsSigXYZData ||
      cmsReadTag(profile.get(), cmsSigRedColorantTag) == nullptr ||
      cmsReadTag(profile.get(), cmsSigGreenColorantTag) == nullptr ||
      cmsReadTag(profile.get(), cmsSigBlueColorantTag) == nullptr ||
      cmsReadTag(profile.get(), cmsSigRedTRCTag) == nullptr ||
      cmsReadTag(profile.get(), cmsSigGreenTRCTag) == nullptr ||
      cmsReadTag(profile.get(), cmsSigBlueTRCTag) == nullptr ||
      HasLUTTags(profile) || IsApproximatelyD50(media_white_point)) {
    return false;
  }

  const cmsCIEXYZ* adapted_r = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigRedColorantTag));
  const cmsCIEXYZ* adapted_g = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigGreenColorantTag));
  const cmsCIEXYZ* adapted_b = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigBlueColorantTag));
  *matrix_white_point = {adapted_r->X + adapted_g->X + adapted_b->X,
                         adapted_r->Y + adapted_g->Y + adapted_b->Y,
                         adapted_r->Z + adapted_g->Z + adapted_b->Z};
  return IsApproximatelyD50(*matrix_white_point);
}

bool RecoverMatrixProfileWhitePoint(const Profile& profile,
                                    const cmsCIEXYZ& media_white_point,
                                    cmsCIEXYZ* unadapted_white_point) {
  cmsCIEXYZ matrix_white_point;
  if (!HasParametricTRCs(profile) ||
      !GetNonconformingMatrixProfileWhitePoint(profile, media_white_point,
                                               &matrix_white_point)) {
    return false;
  }

  Matrix3x3d inverse_chad = {};
  if (!GetInverseCHAD(profile, &inverse_chad)) return false;
  const Vector3d adapted = {matrix_white_point.X, matrix_white_point.Y,
                            matrix_white_point.Z};
  Vector3d unadapted = {};
  Mul3x3Vector(inverse_chad, adapted, unadapted);
  unadapted_white_point->X = unadapted[0];
  unadapted_white_point->Y = unadapted[1];
  unadapted_white_point->Z = unadapted[2];
  return true;
}

bool HasNonconformingMatrixProfileShape(const Profile& profile) {
  const cmsCIEXYZ* white_point = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigMediaWhitePointTag));
  const cmsMAT3* chad = static_cast<const cmsMAT3*>(
      cmsReadTag(profile.get(), cmsSigChromaticAdaptationTag));
  cmsCIEXYZ matrix_white_point;
  return white_point != nullptr && chad != nullptr &&
         GetNonconformingMatrixProfileWhitePoint(profile, *white_point,
                                                 &matrix_white_point);
}

bool IsMatrixProfileWithNonconformingWhitePoint(const Profile& profile) {
  Matrix3x3d inverse_chad = {};
  return HasNonconformingMatrixProfileShape(profile) &&
         GetInverseCHAD(profile, &inverse_chad);
}

// Returns white point that was specified when creating the profile.
// NOTE: we can't just use cmsSigMediaWhitePointTag because its interpretation
// differs between ICC versions.
JXL_MUST_USE_RESULT cmsCIEXYZ UnadaptedWhitePoint(const cmsContext context,
                                                  const Profile& profile,
                                                  const ColorEncoding& c) {
  const cmsCIEXYZ* white_point = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigMediaWhitePointTag));
  const cmsMAT3* chad = static_cast<const cmsMAT3*>(
      cmsReadTag(profile.get(), cmsSigChromaticAdaptationTag));
  if (white_point != nullptr && chad == nullptr) {
    // No chromatic adaptation matrix: the white point is already unadapted.
    return *white_point;
  }
  if (white_point != nullptr && chad != nullptr) {
    cmsCIEXYZ unadapted_white_point;
    if (RecoverMatrixProfileWhitePoint(profile, *white_point,
                                       &unadapted_white_point)) {
      return unadapted_white_point;
    }
  }

  cmsCIEXYZ XYZ = {1.0, 1.0, 1.0};
  Profile profile_xyz;
  if (!CreateProfileXYZ(context, &profile_xyz)) return XYZ;
  // Array arguments are one per profile.
  cmsHPROFILE profiles[2] = {profile.get(), profile_xyz.get()};
  // Leave white point unchanged - that is what we're trying to extract.
  cmsUInt32Number intents[2] = {INTENT_ABSOLUTE_COLORIMETRIC,
                                INTENT_ABSOLUTE_COLORIMETRIC};
  cmsBool black_compensation[2] = {0, 0};
  cmsFloat64Number adaption[2] = {0.0, 0.0};
  // Only transforming a single pixel, so skip expensive optimizations.
  cmsUInt32Number flags = cmsFLAGS_NOOPTIMIZE | cmsFLAGS_HIGHRESPRECALC;
  Transform xform(cmsCreateExtendedTransform(
      context, 2, profiles, black_compensation, intents, adaption, nullptr, 0,
      Type64(c), TYPE_XYZ_DBL, flags));
  if (!xform) return XYZ;  // TODO(lode): return error

  // xy are relative, so magnitude does not matter if we ignore output Y.
  const cmsFloat64Number in[3] = {1.0, 1.0, 1.0};
  cmsDoTransform(xform.get(), in, &XYZ.X, 1);
  return XYZ;
}

Status IdentifyPrimaries(const cmsContext context, const Profile& profile,
                         const cmsCIEXYZ& wp_unadapted, ColorEncoding* c) {
  if (!c->HasPrimaries()) return true;
  if (ColorSpaceFromProfile(profile) == ColorSpace::kUnknown) return true;

  // These were adapted to the profile illuminant before storing in the profile.
  const cmsCIEXYZ* adapted_r = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigRedColorantTag));
  const cmsCIEXYZ* adapted_g = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigGreenColorantTag));
  const cmsCIEXYZ* adapted_b = static_cast<const cmsCIEXYZ*>(
      cmsReadTag(profile.get(), cmsSigBlueColorantTag));

  std::array<cmsCIEXYZ, 3> converted_rgb = {};
  if (adapted_r == nullptr || adapted_g == nullptr || adapted_b == nullptr) {
    // No colorant tag, determine the XYZ coordinates of the primaries by
    // converting from the colorspace.
    Profile profile_xyz;
    if (!CreateProfileXYZ(context, &profile_xyz)) {
      return JXL_FAILURE("Failed to retrieve colorants");
    }
    // Array arguments are one per profile.
    std::array<cmsHPROFILE, 2> profiles = {profile.get(), profile_xyz.get()};
    std::array<cmsUInt32Number, 2> intents = {INTENT_RELATIVE_COLORIMETRIC,
                                              INTENT_RELATIVE_COLORIMETRIC};
    std::array<cmsBool, 2> black_compensation = {0, 0};
    std::array<cmsFloat64Number, 2> adaption = {0.0, 0.0};
    // Only transforming three pixels, so skip expensive optimizations.
    cmsUInt32Number flags = cmsFLAGS_NOOPTIMIZE | cmsFLAGS_HIGHRESPRECALC;
    Transform xform(cmsCreateExtendedTransform(
        context, 2, profiles.data(), black_compensation.data(), intents.data(),
        adaption.data(), nullptr, 0, Type64(*c), TYPE_XYZ_DBL, flags));
    if (!xform) return JXL_FAILURE("Failed to retrieve colorants");

    const std::array<cmsFloat64Number, 9> in = {1.0, 0.0, 0.0, 0.0, 1.0,
                                                0.0, 0.0, 0.0, 1.0};
    cmsDoTransform(xform.get(), in.data(), &converted_rgb[0].X, 3);
    adapted_r = &converted_rgb[0];
    adapted_g = &converted_rgb[1];
    adapted_b = &converted_rgb[2];
  }

  cmsCIEXYZ r, g, b;
  Matrix3x3d inverse_chad = {};
  if (HasParametricTRCs(profile) &&
      IsMatrixProfileWithNonconformingWhitePoint(profile) &&
      GetInverseCHAD(profile, &inverse_chad)) {
    const std::array<const cmsCIEXYZ*, 3> adapted = {adapted_r, adapted_g,
                                                     adapted_b};
    const std::array<cmsCIEXYZ*, 3> unadapted = {&r, &g, &b};
    for (size_t i = 0; i < 3; ++i) {
      const Vector3d in = {adapted[i]->X, adapted[i]->Y, adapted[i]->Z};
      Vector3d out = {};
      Mul3x3Vector(inverse_chad, in, out);
      *unadapted[i] = {out[0], out[1], out[2]};
    }
  } else {
    // TODO(janwas): no longer assume Bradford and D50 for other profiles.
    const cmsCIEXYZ d50 = D50_XYZ();
    cmsAdaptToIlluminant(&r, &d50, &wp_unadapted, adapted_r);
    cmsAdaptToIlluminant(&g, &d50, &wp_unadapted, adapted_g);
    cmsAdaptToIlluminant(&b, &d50, &wp_unadapted, adapted_b);
  }

  const PrimariesCIExy rgb = {CIExyFromXYZ(r), CIExyFromXYZ(g),
                              CIExyFromXYZ(b)};
  return c->SetPrimaries(rgb);
}

Status DetectTransferFunction(const cmsContext context, const Profile& profile,
                              ColorEncoding* JXL_RESTRICT c) {
  JXL_ENSURE(c->color_space != ColorSpace::kXYB);

  const bool nonconforming_matrix_profile =
      HasNonconformingMatrixProfileShape(profile);
  const bool compatibility_profile =
      IsMatrixProfileWithNonconformingWhitePoint(profile);
  if (nonconforming_matrix_profile &&
      (!compatibility_profile || !HasParametricTRCs(profile))) {
    c->tf.SetTransferFunction(TransferFunction::kUnknown);
    return true;
  }
  // Matrix/TRC coefficients and the canonical D50 white point are quantized
  // independently in ICC. Allow that small difference for this compatibility
  // case while retaining the functional equivalence check.
  const double equivalence_tolerance =
      compatibility_profile ? kLegacyMatrixProfileEquivalenceTolerance
                            : kIccEquivalenceTolerance;

  float gamma = 0;
  if (const auto* gray_trc = reinterpret_cast<const cmsToneCurve*>(
          cmsReadTag(profile.get(), cmsSigGrayTRCTag))) {
    const double estimated_gamma =
        cmsEstimateGamma(gray_trc, /*precision=*/1e-4);
    if (estimated_gamma > 0 && std::isfinite(estimated_gamma)) {
      gamma = 1. / estimated_gamma;
    }
  } else {
    std::array<float, 3> rgb_gamma = {};
    size_t i = 0;
    for (const auto tag :
         {cmsSigRedTRCTag, cmsSigGreenTRCTag, cmsSigBlueTRCTag}) {
      if (const auto* trc = reinterpret_cast<const cmsToneCurve*>(
              cmsReadTag(profile.get(), tag))) {
        const double estimated_gamma =
            cmsEstimateGamma(trc, /*precision=*/1e-4);
        if (estimated_gamma > 0 && std::isfinite(estimated_gamma)) {
          rgb_gamma[i] = 1. / estimated_gamma;
        }
      }
      ++i;
    }
    if (rgb_gamma[0] != 0 && std::abs(rgb_gamma[0] - rgb_gamma[1]) < 1e-4f &&
        std::abs(rgb_gamma[1] - rgb_gamma[2]) < 1e-4f) {
      gamma = rgb_gamma[0];
    }
  }

  if (gamma != 0 && c->tf.SetGamma(gamma)) {
    IccBytes icc_test;
    if (MaybeCreateProfile(c->ToExternal(), &icc_test) &&
        ProfileEquivalentToICC(context, profile, icc_test, *c,
                               equivalence_tolerance)) {
      return true;
    }
  }

  for (TransferFunction tf : Values<TransferFunction>()) {
    // Can only create profile from known transfer function.
    if (tf == TransferFunction::kUnknown) continue;

    c->tf.SetTransferFunction(tf);

    IccBytes icc_test;
    if (MaybeCreateProfile(c->ToExternal(), &icc_test) &&
        ProfileEquivalentToICC(context, profile, icc_test, *c,
                               equivalence_tolerance)) {
      return true;
    }
  }

  c->tf.SetTransferFunction(TransferFunction::kUnknown);
  return true;
}

void ErrorHandler(cmsContext context, cmsUInt32Number code, const char* text) {
  JXL_WARNING("LCMS error %u: %s", code, text);
}

// Returns a context for the current thread, creating it if necessary.
cmsContext GetContext() {
  static thread_local Context context_;
  if (context_ == nullptr) {
    context_.reset(cmsCreateContext(nullptr, nullptr));
    JXL_DASSERT(context_ != nullptr);
    if (context_ != nullptr) {
      cmsSetLogErrorHandlerTHR(static_cast<cmsContext>(context_.get()),
                               &ErrorHandler);
    }
  }
  return static_cast<cmsContext>(context_.get());
}

#endif  // JPEGXL_ENABLE_SKCMS

Status GetPrimariesLuminances(const ColorEncoding& encoding,
                              std::array<float, 3>& luminances) {
  // Explanation:
  // We know that the three primaries must sum to white:
  //
  // [Xr, Xg, Xb;     [1;     [Xw;
  //  Yr, Yg, Yb;  ×   1;  =   Yw;
  //  Zr, Zg, Zb]      1]      Zw]
  //
  // By noting that X = x·(X+Y+Z), Y = y·(X+Y+Z) and Z = z·(X+Y+Z) (note the
  // lower case indicating chromaticity), and factoring the totals (X+Y+Z) out
  // of the left matrix and into the all-ones vector, we get:
  //
  // [xr, xg, xb;     [Xr + Yr + Zr;     [Xw;
  //  yr, yg, yb;  ×   Xg + Yg + Zg;  =   Yw;
  //  zr, zg, zb]      Xb + Yb + Zb]      Zw]
  //
  // Which makes it apparent that we can compute those totals as:
  //
  //                  [Xr + Yr + Zr;     inv([xr, xg, xb;      [Xw;
  //                   Xg + Yg + Zg;  =       yr, yg, yb;   ×   Yw;
  //                   Xb + Yb + Zb]          zr, zg, zb])      Zw]
  //
  // From there, by multiplying each total by its corresponding y, we get Y for
  // that primary.

  Color white_XYZ;
  CIExy wp = encoding.GetWhitePoint();
  JXL_RETURN_IF_ERROR(CIEXYZFromWhiteCIExy(wp.x, wp.y, white_XYZ));

  PrimariesCIExy primaries;
  JXL_RETURN_IF_ERROR(encoding.GetPrimaries(primaries));
  Matrix3x3d chromaticities{
      {{primaries.r.x, primaries.g.x, primaries.b.x},
       {primaries.r.y, primaries.g.y, primaries.b.y},
       {1 - primaries.r.x - primaries.r.y, 1 - primaries.g.x - primaries.g.y,
        1 - primaries.b.x - primaries.b.y}}};
  JXL_RETURN_IF_ERROR(Inv3x3Matrix(chromaticities));
  const std::array<double, 3> ys = {primaries.r.y, primaries.g.y,
                                    primaries.b.y};
  for (size_t i = 0; i < 3; ++i) {
    luminances[i] = ys[i] * (chromaticities[i][0] * white_XYZ[0] +
                             chromaticities[i][1] * white_XYZ[1] +
                             chromaticities[i][2] * white_XYZ[2]);
  }
  return true;
}

Status ApplyHlgOotf(JxlCms* t, Span<float> buf, bool forward) {
  if (!std::isfinite(t->intensity_target) || t->intensity_target <= 0.0f) {
    return JXL_FAILURE("Invalid intensity target for HLG OOTF");
  }
  if (295 <= t->intensity_target && t->intensity_target <= 305) {
    // The gamma is approximately 1 so this can essentially be skipped.
    return true;
  }
  float gamma = 1.2f * std::pow(1.111f, std::log2(t->intensity_target * 1e-3f));
  if (!forward) gamma = 1.f / gamma;

  switch (t->hlg_ootf_num_channels) {
    case 1:
      for (size_t x = 0; x < buf.size(); ++x) {
        buf[x] = std::pow(buf[x], gamma);
      }
      break;

    case 3:
      if (buf.size() % 3 != 0) {
        return JXL_FAILURE("HLG OOTF buffer size must be a multiple of 3");
      }
      for (size_t x = 0; x < buf.size(); x += 3) {
        const float luminance = buf[x] * t->hlg_ootf_luminances[0] +
                                buf[x + 1] * t->hlg_ootf_luminances[1] +
                                buf[x + 2] * t->hlg_ootf_luminances[2];
        const float ratio = std::pow(luminance, gamma - 1);
        if (std::isfinite(ratio)) {
          buf[x] *= ratio;
          buf[x + 1] *= ratio;
          buf[x + 2] *= ratio;
          if (forward && gamma < 1) {
            // If gamma < 1, the ratio above will be > 1 which can push bright
            // saturated highlights out of gamut. There are several possible
            // ways to bring them back in-gamut; this one preserves hue and
            // saturation at the slight expense of luminance. If !forward, the
            // previously-applied forward OOTF with gamma > 1 already pushed
            // those highlights down and we are simply putting them back where
            // they were so this is not necessary.
            const float maximum =
                std::max(buf[x], std::max(buf[x + 1], buf[x + 2]));
            if (maximum > 1) {
              const float normalizer = 1.f / maximum;
              buf[x] *= normalizer;
              buf[x + 1] *= normalizer;
              buf[x + 2] *= normalizer;
            }
          }
        }
      }
      break;

    default:
      return JXL_FAILURE("HLG OOTF not implemented for %" PRIuS " channels",
                         t->hlg_ootf_num_channels);
  }
  return true;
}

bool IsKnownTransferFunction(jxl::cms::TransferFunction tf) {
  using TF = jxl::cms::TransferFunction;
  // All but kUnknown
  return tf == TF::k709 || tf == TF::kLinear || tf == TF::kSRGB ||
         tf == TF::kPQ || tf == TF::kDCI || tf == TF::kHLG;
}

constexpr uint8_t kColorPrimariesP3_D65 = 12;

bool IsKnownColorPrimaries(uint8_t color_primaries) {
  using P = jxl::cms::Primaries;
  // All but kCustom
  if (color_primaries == kColorPrimariesP3_D65) return true;
  const auto p = static_cast<Primaries>(color_primaries);
  return p == P::kSRGB || p == P::k2100 || p == P::kP3;
}

bool ApplyCICP(const uint8_t color_primaries,
               const uint8_t transfer_characteristics,
               const uint8_t matrix_coefficients, const uint8_t full_range,
               ColorEncoding* JXL_RESTRICT c) {
  if (matrix_coefficients != 0) return false;
  if (full_range != 1) return false;

  const auto primaries = static_cast<Primaries>(color_primaries);
  const auto tf = static_cast<TransferFunction>(transfer_characteristics);
  if (!IsKnownTransferFunction(tf)) return false;
  if (!IsKnownColorPrimaries(color_primaries)) return false;
  c->color_space = ColorSpace::kRGB;
  c->tf.SetTransferFunction(tf);
  if (primaries == Primaries::kP3) {
    c->white_point = WhitePoint::kDCI;
    c->primaries = Primaries::kP3;
  } else if (color_primaries == kColorPrimariesP3_D65) {
    c->white_point = WhitePoint::kD65;
    c->primaries = Primaries::kP3;
  } else {
    c->white_point = WhitePoint::kD65;
    c->primaries = primaries;
  }
  return true;
}

JXL_BOOL JxlCmsSetFieldsFromICC(void* user_data, const uint8_t* icc_data,
                                size_t icc_size, JxlColorEncoding* c,
                                JXL_BOOL* cmyk) {
  if (c == nullptr) return JXL_FALSE;
  if (cmyk == nullptr) return JXL_FALSE;

  *cmyk = JXL_FALSE;

  // In case parsing fails, mark the ColorEncoding as invalid.
  c->color_space = JXL_COLOR_SPACE_UNKNOWN;
  c->transfer_function = JXL_TRANSFER_FUNCTION_UNKNOWN;

  if (icc_size == 0) return JXL_FAILURE("Empty ICC profile");
  if (icc_data == nullptr) return JXL_FAILURE("Null ICC profile");

  const Bytes icc(icc_data, icc_size);
  ColorEncoding c_enc;

#if JPEGXL_ENABLE_SKCMS
  if (icc.size() < 128) {
    return JXL_FAILURE("ICC file too small");
  }

  skcms_ICCProfile profile;
  JXL_RETURN_IF_ERROR(skcms_Parse(icc.data(), icc.size(), &profile));

  // skcms does not return the rendering intent, so get it from the file. It
  // should be encoded as big-endian 32-bit integer in bytes 64..67.
  uint32_t big_endian_rendering_intent = LoadBE32Checked(icc, 64);
  // Some files encode rendering intent as little endian, which is not spec
  // compliant. However we accept those with a warning.
  uint32_t little_endian_rendering_intent = LoadLE32Checked(icc, 64);
  uint32_t candidate_rendering_intent =
      std::min(big_endian_rendering_intent, little_endian_rendering_intent);
  if (candidate_rendering_intent != big_endian_rendering_intent) {
    JXL_WARNING(
        "Invalid rendering intent bytes: [0x%02X 0x%02X 0x%02X 0x%02X], "
        "assuming %u was meant",
        icc[64], icc[65], icc[66], icc[67], candidate_rendering_intent);
  }
  if (candidate_rendering_intent > 3) {
    return JXL_FAILURE("Invalid rendering intent %u\n",
                       candidate_rendering_intent);
  }
  // ICC and RenderingIntent have the same values (0..3).
  c_enc.rendering_intent =
      static_cast<RenderingIntent>(candidate_rendering_intent);

  if (profile.data_color_space == skcms_Signature_RGB && profile.has_CICP &&
      ApplyCICP(profile.CICP.color_primaries,
                profile.CICP.transfer_characteristics,
                profile.CICP.matrix_coefficients,
                profile.CICP.video_full_range_flag, &c_enc)) {
    *c = c_enc.ToExternal();
    return JXL_TRUE;
  }

  c_enc.color_space = ColorSpaceFromProfile(profile);
  if (profile.data_color_space == skcms_Signature_CMYK) {
    c_enc.tf.SetTransferFunction(TransferFunction::kUnknown);
    *cmyk = JXL_TRUE;
    *c = c_enc.ToExternal();
    return JXL_TRUE;
  }

  CIExy wp_unadapted;
  JXL_RETURN_IF_ERROR(UnadaptedWhitePoint(profile, &wp_unadapted));
  JXL_RETURN_IF_ERROR(c_enc.SetWhitePoint(wp_unadapted));

  // Relies on color_space.
  JXL_RETURN_IF_ERROR(IdentifyPrimaries(profile, wp_unadapted, &c_enc));

  // Relies on color_space/white point/primaries being set already.
  JXL_RETURN_IF_ERROR(DetectTransferFunction(profile, &c_enc));
#else  // JPEGXL_ENABLE_SKCMS

  const cmsContext context = GetContext();
  if (context == nullptr) {
    return JXL_FAILURE("Failed to create LCMS context");
  }

  Profile profile;
  JXL_RETURN_IF_ERROR(DecodeProfile(context, icc, &profile));

  const cmsUInt32Number rendering_intent32 =
      cmsGetHeaderRenderingIntent(profile.get());
  if (rendering_intent32 > 3) {
    return JXL_FAILURE("Invalid rendering intent %u\n", rendering_intent32);
  }
  // ICC and RenderingIntent have the same values (0..3).
  c_enc.rendering_intent = static_cast<RenderingIntent>(rendering_intent32);

  static constexpr size_t kCICPSize = 12;
  static constexpr auto kCICPSignature =
      static_cast<cmsTagSignature>(0x63696370);
  std::array<uint8_t, kCICPSize> cicp_buffer = {};
  if (cmsGetColorSpace(profile.get()) == cmsSigRgbData &&
      cmsReadRawTag(profile.get(), kCICPSignature, cicp_buffer.data(),
                    kCICPSize) == kCICPSize &&
      ApplyCICP(cicp_buffer[8], cicp_buffer[9], cicp_buffer[10],
                cicp_buffer[11], &c_enc)) {
    *c = c_enc.ToExternal();
    return JXL_TRUE;
  }

  c_enc.color_space = ColorSpaceFromProfile(profile);
  if (cmsGetColorSpace(profile.get()) == cmsSigCmykData) {
    c_enc.tf.SetTransferFunction(TransferFunction::kUnknown);
    *cmyk = JXL_TRUE;
    *c = c_enc.ToExternal();
    return JXL_TRUE;
  }

  const cmsCIEXYZ wp_unadapted = UnadaptedWhitePoint(context, profile, c_enc);
  JXL_RETURN_IF_ERROR(c_enc.SetWhitePoint(CIExyFromXYZ(wp_unadapted)));

  // Relies on color_space.
  JXL_RETURN_IF_ERROR(
      IdentifyPrimaries(context, profile, wp_unadapted, &c_enc));

  // Relies on color_space/white point/primaries being set already.
  JXL_RETURN_IF_ERROR(DetectTransferFunction(context, profile, &c_enc));

#endif  // JPEGXL_ENABLE_SKCMS

  *c = c_enc.ToExternal();
  return JXL_TRUE;
}

}  // namespace

namespace {

void JxlCmsDestroy(void* cms_data) {
  if (cms_data == nullptr) return;
  JxlCms* t = reinterpret_cast<JxlCms*>(cms_data);
  delete t;
}

Status AllocateBuffer(size_t length, size_t num_threads,
                      std::vector<float>* storage,
                      std::vector<Span<float>>* view) {
  constexpr size_t kAlign = 128 / sizeof(float);
  size_t stride = 0;
  if (!SafeRoundUpTo(length, kAlign, stride)) {
    return JXL_FAILURE("CMS buffer stride overflow");
  }
  size_t total_samples = 0;
  if (!SafeMul(stride, num_threads, total_samples) ||
      !SafeAdd(total_samples, kAlign, total_samples)) {
    return JXL_FAILURE("CMS buffer size overflow");
  }
  size_t total_bytes = 0;
  if (!SafeMul(total_samples, sizeof(float), total_bytes) ||
      total_samples > storage->max_size()) {
    return JXL_FAILURE("CMS buffer allocation too large");
  }
  size_t view_bytes = 0;
  if (num_threads > view->max_size() ||
      !SafeMul(num_threads, sizeof(Span<float>), view_bytes)) {
    return JXL_FAILURE("CMS buffer thread count too large");
  }
  storage->resize(total_samples);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(storage->data());
  const uintptr_t aligned_addr = RoundUpTo(addr, kAlign * sizeof(float));
  const size_t offset =
      static_cast<size_t>(aligned_addr - addr) / sizeof(float);
  const Span<float> full_span(storage->data(), storage->size());
  view->clear();
  view->reserve(num_threads);
  for (size_t i = 0; i < num_threads; ++i) {
    JXL_ASSIGN_OR_RETURN(Span<float> slice,
                         full_span.subspan(offset + i * stride, stride));
    view->emplace_back(slice);
  }
  return true;
}

void* JxlCmsInit(void* init_data, size_t num_threads, size_t xsize,
                 const JxlColorProfile* input, const JxlColorProfile* output,
                 float intensity_target) {
  if (init_data == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: init_data is nullptr");
    return nullptr;
  }
  const auto* cms = static_cast<const JxlCmsInterface*>(init_data);
  if (cms->set_fields_from_icc == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: set_fields_from_icc is nullptr");
    return nullptr;
  }
  if (input == nullptr || output == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: null input or output profile");
    return nullptr;
  }
  if (num_threads == 0) {
    JXL_NOTIFY_ERROR("JxlCmsInit: num_threads must be positive");
    return nullptr;
  }
  if (input->icc.size == 0 || input->icc.data == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: empty input ICC");
    return nullptr;
  }
  if (output->icc.size == 0 || output->icc.data == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: empty OUTPUT ICC");
    return nullptr;
  }

  auto t = jxl::make_unique<JxlCms>();
  IccBytes icc_src = Bytes(input->icc.data, input->icc.size).Copy();
  ColorEncoding c_src;
  if (!c_src.SetFieldsFromICC(std::move(icc_src), *cms)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: failed to parse input ICC");
    return nullptr;
  }
  IccBytes icc_dst = Bytes(output->icc.data, output->icc.size).Copy();
  ColorEncoding c_dst;
  if (!c_dst.SetFieldsFromICC(std::move(icc_dst), *cms)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: failed to parse output ICC");
    return nullptr;
  }
  if (c_dst.cmyk) {
    JXL_NOTIFY_ERROR("JxlCmsInit: conversion to CMYK is not supported");
    return nullptr;
  }
#if JXL_CMS_VERBOSE
  printf("%s -> %s\n", Description(c_src).c_str(), Description(c_dst).c_str());
#endif

#if JPEGXL_ENABLE_SKCMS
  t->icc_src = std::move(c_src.icc);
  t->icc_dst = std::move(c_dst.icc);
  if (!DecodeProfile(Bytes(t->icc_src), &t->profile_src)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: skcms failed to parse input ICC");
    return nullptr;
  }
  if (!DecodeProfile(Bytes(t->icc_dst), &t->profile_dst)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: skcms failed to parse output ICC");
    return nullptr;
  }
#else   // JPEGXL_ENABLE_SKCMS
  const cmsContext context = GetContext();
  if (context == nullptr) {
    JXL_NOTIFY_ERROR("JxlCmsInit: failed to create LCMS context");
    return nullptr;
  }
  Profile profile_src, profile_dst;
  if (!DecodeProfile(context, Bytes(c_src.icc), &profile_src)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: lcms failed to parse input ICC");
    return nullptr;
  }
  if (!DecodeProfile(context, Bytes(c_dst.icc), &profile_dst)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: lcms failed to parse output ICC");
    return nullptr;
  }
#endif  // JPEGXL_ENABLE_SKCMS

  t->skip_lcms = false;
  if (c_src.SameColorEncoding(c_dst)) {
    t->skip_lcms = true;
#if JXL_CMS_VERBOSE
    printf("Skip CMS\n");
#endif
  }

  t->apply_hlg_ootf = c_src.tf.IsHLG() != c_dst.tf.IsHLG();
  if (t->apply_hlg_ootf) {
    const ColorEncoding* c_hlg = c_src.tf.IsHLG() ? &c_src : &c_dst;
    if (c_hlg->cmyk) {
      JXL_NOTIFY_ERROR("JxlCmsInit: HLG OOTF is not supported for CMYK");
      return nullptr;
    }
    t->hlg_ootf_num_channels = c_hlg->Channels();
    if (t->hlg_ootf_num_channels == 3 &&
        !GetPrimariesLuminances(*c_hlg, t->hlg_ootf_luminances)) {
      JXL_NOTIFY_ERROR(
          "JxlCmsInit: failed to compute the luminances of primaries");
      return nullptr;
    }
  }

  // Special-case SRGB <=> linear if the primaries / white point are the same,
  // or any conversion where PQ or HLG is involved:
  bool src_linear = c_src.tf.IsLinear();
  const bool dst_linear = c_dst.tf.IsLinear();

  if (!c_src.cmyk &&
      (c_src.tf.IsPQ() || c_src.tf.IsHLG() ||
       (c_src.tf.IsSRGB() && dst_linear && c_src.SameColorSpace(c_dst)))) {
    // Construct new profile as if the data were already/still linear.
    ColorEncoding c_linear_src = c_src;
    c_linear_src.tf.SetTransferFunction(TransferFunction::kLinear);
    IccBytes linear_icc_src;
#if JPEGXL_ENABLE_SKCMS
    skcms_ICCProfile new_src;
#else   // JPEGXL_ENABLE_SKCMS
    Profile new_src;
#endif  // JPEGXL_ENABLE_SKCMS
    // Only enable ExtraTF if profile creation succeeded.
    if (MaybeCreateProfile(c_linear_src.ToExternal(), &linear_icc_src) &&
#if JPEGXL_ENABLE_SKCMS
        DecodeProfile(Bytes(linear_icc_src), &new_src)) {
#else   // JPEGXL_ENABLE_SKCMS
        DecodeProfile(context, Bytes(linear_icc_src), &new_src)) {
#endif  // JPEGXL_ENABLE_SKCMS
#if JXL_CMS_VERBOSE
      printf("Special HLG/PQ/sRGB -> linear\n");
#endif
#if JPEGXL_ENABLE_SKCMS
      t->icc_src = std::move(linear_icc_src);
      t->profile_src = new_src;
#else   // JPEGXL_ENABLE_SKCMS
      profile_src.swap(new_src);
#endif  // JPEGXL_ENABLE_SKCMS
      t->preprocess = c_src.tf.IsSRGB()
                          ? ExtraTF::kSRGB
                          : (c_src.tf.IsPQ() ? ExtraTF::kPQ : ExtraTF::kHLG);
      c_src = c_linear_src;
      src_linear = true;
    } else {
      if (t->apply_hlg_ootf) {
        JXL_NOTIFY_ERROR(
            "Failed to create extra linear source profile, and HLG OOTF "
            "required");
        return nullptr;
      }
      JXL_WARNING("Failed to create extra linear destination profile");
    }
  }

  if (c_dst.tf.IsPQ() || c_dst.tf.IsHLG() ||
      (c_dst.tf.IsSRGB() && src_linear && c_src.SameColorSpace(c_dst))) {
    ColorEncoding c_linear_dst = c_dst;
    c_linear_dst.tf.SetTransferFunction(TransferFunction::kLinear);
    IccBytes linear_icc_dst;
#if JPEGXL_ENABLE_SKCMS
    skcms_ICCProfile new_dst;
#else   // JPEGXL_ENABLE_SKCMS
    Profile new_dst;
#endif  // JPEGXL_ENABLE_SKCMS
    // Only enable ExtraTF if profile creation succeeded.
    if (MaybeCreateProfile(c_linear_dst.ToExternal(), &linear_icc_dst) &&
#if JPEGXL_ENABLE_SKCMS
        DecodeProfile(Bytes(linear_icc_dst), &new_dst)) {
#else   // JPEGXL_ENABLE_SKCMS
        DecodeProfile(context, Bytes(linear_icc_dst), &new_dst)) {
#endif  // JPEGXL_ENABLE_SKCMS
#if JXL_CMS_VERBOSE
      printf("Special linear -> HLG/PQ/sRGB\n");
#endif
#if JPEGXL_ENABLE_SKCMS
      t->icc_dst = std::move(linear_icc_dst);
      t->profile_dst = new_dst;
#else   // JPEGXL_ENABLE_SKCMS
      profile_dst.swap(new_dst);
#endif  // JPEGXL_ENABLE_SKCMS
      t->postprocess = c_dst.tf.IsSRGB()
                           ? ExtraTF::kSRGB
                           : (c_dst.tf.IsPQ() ? ExtraTF::kPQ : ExtraTF::kHLG);
      c_dst = c_linear_dst;
    } else {
      if (t->apply_hlg_ootf) {
        JXL_NOTIFY_ERROR(
            "Failed to create extra linear destination profile, and inverse "
            "HLG OOTF required");
        return nullptr;
      }
      JXL_WARNING("Failed to create extra linear destination profile");
    }
  }

  if ((t->apply_hlg_ootf || t->preprocess == ExtraTF::kPQ ||
       t->postprocess == ExtraTF::kPQ) &&
      (!std::isfinite(intensity_target) || intensity_target <= 0.0f)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: invalid intensity_target %f for PQ/HLG",
                     static_cast<double>(intensity_target));
    return nullptr;
  }

  if (c_src.SameColorEncoding(c_dst)) {
#if JXL_CMS_VERBOSE
    printf("Same intermediary linear profiles, skipping CMS\n");
#endif
    t->skip_lcms = true;
  }

#if JPEGXL_ENABLE_SKCMS
  if (!skcms_MakeUsableAsDestination(&t->profile_dst)) {
    JXL_NOTIFY_ERROR(
        "Failed to make %s usable as a color transform destination",
        ColorEncodingDescription(c_dst.ToExternal()).c_str());
    return nullptr;
  }
#endif  // JPEGXL_ENABLE_SKCMS

  // Not including alpha channel (copied separately).
  const size_t channels_src = (c_src.cmyk ? 4 : c_src.Channels());
  const size_t channels_dst = c_dst.Channels();
#if JXL_CMS_VERBOSE
  printf("Channels: %" PRIuS "; Threads: %" PRIuS "\n", channels_src,
         num_threads);
#endif

#if !JPEGXL_ENABLE_SKCMS
  // Type includes color space (XYZ vs RGB), so can be different.
  const uint32_t type_src = Type32(c_src, channels_src == 4);
  const uint32_t type_dst = Type32(c_dst, false);
  const uint32_t intent = static_cast<uint32_t>(c_dst.rendering_intent);
  // Use cmsFLAGS_NOCACHE to disable the 1-pixel cache and make calling
  // cmsDoTransform() thread-safe.
  const uint32_t flags = cmsFLAGS_NOCACHE | cmsFLAGS_BLACKPOINTCOMPENSATION |
                         cmsFLAGS_HIGHRESPRECALC;
  t->lcms_transform =
      cmsCreateTransformTHR(context, profile_src.get(), type_src,
                            profile_dst.get(), type_dst, intent, flags);
  if (t->lcms_transform == nullptr) {
    JXL_NOTIFY_ERROR("Failed to create transform");
    return nullptr;
  }
#endif  // !JPEGXL_ENABLE_SKCMS

  // Ideally LCMS would convert directly from External to Image3. However,
  // cmsDoTransformLineStride only accepts 32-bit BytesPerPlaneIn, whereas our
  // planes can be more than 4 GiB apart. Hence, transform inputs/outputs must
  // be interleaved. Calling cmsDoTransform for each pixel is expensive
  // (indirect call). We therefore transform rows, which requires per-thread
  // buffers. To avoid separate allocations, we use the rows of an image.
  // Because LCMS apparently also cannot handle <= 16 bit inputs and 32-bit
  // outputs (or vice versa), we use floating point input/output.
  t->channels_src = channels_src;
  t->channels_dst = channels_dst;
  t->max_xsize = xsize;
#if !JPEGXL_ENABLE_SKCMS
  size_t actual_channels_src = channels_src;
  size_t actual_channels_dst = channels_dst;
  if (!t->skip_lcms && ExceedsCmsUInt32(xsize)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: xsize exceeds LCMS limit");
    return nullptr;
  }
#else
  // SkiaCMS doesn't support grayscale float buffers, so we create space for RGB
  // float buffers anyway.
  size_t actual_channels_src = (channels_src == 4 ? 4 : 3);
  size_t actual_channels_dst = 3;
  if (!t->skip_lcms &&
      xsize > static_cast<size_t>(std::numeric_limits<int>::max()) /
                  (actual_channels_src * sizeof(float))) {
    JXL_NOTIFY_ERROR("JxlCmsInit: xsize exceeds skcms limit");
    return nullptr;
  }
#endif
  size_t src_buf_len = 0;
  size_t dst_buf_len = 0;
  if (!SafeMul(xsize, actual_channels_src, src_buf_len) ||
      !SafeMul(xsize, actual_channels_dst, dst_buf_len)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: buffer length overflow");
    return nullptr;
  }
  if (!AllocateBuffer(src_buf_len, num_threads, &t->src_storage, &t->buf_src) ||
      !AllocateBuffer(dst_buf_len, num_threads, &t->dst_storage, &t->buf_dst)) {
    JXL_NOTIFY_ERROR("JxlCmsInit: failed to allocate row buffers");
    return nullptr;
  }
  t->intensity_target = intensity_target;
  return t.release();
}

float* JxlCmsGetSrcBuf(void* cms_data, size_t thread) {
  if (cms_data == nullptr) return nullptr;
  JxlCms* t = reinterpret_cast<JxlCms*>(cms_data);
  if (thread >= t->buf_src.size()) return nullptr;
  return t->buf_src[thread].data();
}

float* JxlCmsGetDstBuf(void* cms_data, size_t thread) {
  if (cms_data == nullptr) return nullptr;
  JxlCms* t = reinterpret_cast<JxlCms*>(cms_data);
  if (thread >= t->buf_dst.size()) return nullptr;
  return t->buf_dst[thread].data();
}

}  // namespace

extern "C" {

JXL_CMS_EXPORT const JxlCmsInterface* JxlGetDefaultCms() {
  static constexpr JxlCmsInterface kInterface = {
      /*set_fields_data=*/nullptr,
      /*set_fields_from_icc=*/&JxlCmsSetFieldsFromICC,
      /*init_data=*/const_cast<void*>(static_cast<const void*>(&kInterface)),
      /*init=*/&JxlCmsInit,
      /*get_src_buf=*/&JxlCmsGetSrcBuf,
      /*get_dst_buf=*/&JxlCmsGetDstBuf,
      /*run=*/&DoColorSpaceTransform,
      /*destroy=*/&JxlCmsDestroy};
  return &kInterface;
}

}  // extern "C"

}  // namespace jxl
#endif  // HWY_ONCE
