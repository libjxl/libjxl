// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/image_bundle.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "lib/jxl/base/status.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_metadata.h"

namespace jxl {

Status ImageBundle::ShrinkTo(size_t xsize, size_t ysize) {
  if (HasColor()) {
    for (size_t c = 0; c < Image3F::kNumPlanes; ++c) {
      if (xsize > color_.Plane(c).orig_xsize() ||
          ysize > color_.Plane(c).orig_ysize()) {
        return JXL_FAILURE("ShrinkTo dimensions exceed color allocation");
      }
    }
  }
  for (const ImageF& ec : extra_channels_) {
    if (xsize > ec.orig_xsize() || ysize > ec.orig_ysize()) {
      return JXL_FAILURE("ShrinkTo dimensions exceed extra channel allocation");
    }
  }
  if (HasColor()) {
    JXL_RETURN_IF_ERROR(color_.ShrinkTo(xsize, ysize));
  }
  for (ImageF& ec : extra_channels_) {
    JXL_RETURN_IF_ERROR(ec.ShrinkTo(xsize, ysize));
  }
  return true;
}

// Called by all other SetFrom*.
Status ImageBundle::SetFromImage(Image3F&& color,
                                 const ColorEncoding& c_current) {
  if (metadata_ == nullptr) {
    return JXL_FAILURE("ImageBundle missing metadata");
  }
  if (color.xsize() == 0 || color.ysize() == 0) {
    return JXL_FAILURE("ImageBundle::SetFromImage requires non-empty image");
  }
  if (metadata_->color_encoding.IsGray() != c_current.IsGray()) {
    return JXL_FAILURE("ImageBundle::SetFromImage gray/color mismatch");
  }
  if (HasExtraChannels()) {
    const size_t expected_x = IsJPEG() ? xsize() : color.xsize();
    const size_t expected_y = IsJPEG() ? ysize() : color.ysize();
    if (expected_x == 0 || expected_y == 0) {
      return JXL_FAILURE("ImageBundle::SetFromImage invalid dimensions");
    }
    for (const ImageF& ec : extra_channels_) {
      if (ec.xsize() != expected_x || ec.ysize() != expected_y) {
        return JXL_FAILURE("ImageBundle::SetFromImage size mismatch");
      }
    }
  }
  color_ = std::move(color);
  c_current_ = c_current;
  JXL_RETURN_IF_ERROR(VerifySizes());
  return true;
}

Status ImageBundle::VerifyMetadata() const {
  if (metadata_ == nullptr) {
    return JXL_FAILURE("ImageBundle missing metadata");
  }
  if (c_current_.ICC().empty()) {
    return JXL_FAILURE("ImageBundle missing ICC profile");
  }
  if (metadata_->color_encoding.IsGray() != IsGray()) {
    return JXL_FAILURE("ImageBundle gray/color metadata mismatch");
  }

  if (metadata_->HasAlpha()) {
    const ImageF* a = alpha();
    if (a == nullptr || a->xsize() == 0 || a->ysize() == 0) {
      return JXL_FAILURE("MD alpha_bits %u IB alpha missing or empty",
                         metadata_->GetAlphaBits());
    }
  }
  const uint32_t alpha_bits = metadata_->GetAlphaBits();
  if (alpha_bits > 32) {
    return JXL_FAILURE("Invalid alpha_bits %u", alpha_bits);
  }

  // metadata_->num_extra_channels may temporarily differ from
  // extra_channels_.size(), e.g. after SetAlpha. They are synced by the next
  // call to VisitFields.
  return true;
}

Status ImageBundle::VerifySizes() const {
  const size_t xs = xsize();
  const size_t ys = ysize();

  if (HasExtraChannels()) {
    if (xs == 0 || ys == 0) {
      return JXL_FAILURE(
          "ImageBundle has empty dimensions with extra channels");
    }
    for (const ImageF& ec : extra_channels_) {
      if (ec.xsize() != xs || ec.ysize() != ys) {
        return JXL_FAILURE("ImageBundle extra channel size mismatch");
      }
    }
  }
  return true;
}

size_t ImageBundle::DetectRealBitdepth() const {
  if (metadata_ == nullptr) return 0;
  return metadata_->bit_depth.bits_per_sample;

  // TODO(lode): let this function return lower bit depth if possible, e.g.
  // return 8 bits in case the original image came from a 16-bit PNG that
  // was in fact representable as 8-bit PNG. Ensure that the implementation
  // returns 16 if e.g. two consecutive 16-bit values appeared in the original
  // image (such as 32768 and 32769), take into account that e.g. the values
  // 3-bit can represent is not a superset of the values 2-bit can represent,
  // and there may be slight imprecisions in the floating point image.
}

const ImageF* ImageBundle::black() const {
  if (!HasBlack()) return nullptr;
  const size_t ec = static_cast<size_t>(metadata_->Find(ExtraChannel::kBlack) -
                                        metadata_->extra_channel_info.data());
  if (ec >= extra_channels_.size()) return nullptr;
  return &extra_channels_[ec];
}
const ImageF* ImageBundle::alpha() const {
  if (!HasAlpha()) return nullptr;
  const size_t ec = static_cast<size_t>(metadata_->Find(ExtraChannel::kAlpha) -
                                        metadata_->extra_channel_info.data());
  if (ec >= extra_channels_.size()) return nullptr;
  return &extra_channels_[ec];
}
ImageF* ImageBundle::alpha() {
  if (!HasAlpha()) return nullptr;
  const size_t ec = static_cast<size_t>(metadata_->Find(ExtraChannel::kAlpha) -
                                        metadata_->extra_channel_info.data());
  if (ec >= extra_channels_.size()) return nullptr;
  return &extra_channels_[ec];
}

Status ImageBundle::SetAlpha(ImageF&& alpha) {
  if (metadata_ == nullptr) {
    return JXL_FAILURE("ImageBundle missing metadata");
  }
  const ExtraChannelInfo* eci = metadata_->Find(ExtraChannel::kAlpha);
  // Must call SetAlphaBits first, otherwise we don't know which channel index
  if (eci == nullptr) {
    return JXL_FAILURE("ImageBundle::SetAlpha without alpha channel metadata");
  }
  if (alpha.xsize() == 0 || alpha.ysize() == 0) {
    return JXL_FAILURE("ImageBundle::SetAlpha requires non-empty alpha");
  }
  size_t eci_idx =
      static_cast<size_t>(eci - metadata_->extra_channel_info.data());
  if (eci_idx != extra_channels_.size()) {
    return JXL_FAILURE("Incorrect SetAlpha call");
  }
  const size_t expected_x =
      IsJPEG() ? xsize() : (HasColor() ? color_.xsize() : alpha.xsize());
  const size_t expected_y =
      IsJPEG() ? ysize() : (HasColor() ? color_.ysize() : alpha.ysize());
  if (alpha.xsize() != expected_x || alpha.ysize() != expected_y) {
    return JXL_FAILURE("ImageBundle::SetAlpha size mismatch");
  }
  for (const ImageF& ec : extra_channels_) {
    if (ec.xsize() != expected_x || ec.ysize() != expected_y) {
      return JXL_FAILURE("ImageBundle::SetAlpha extra channel size mismatch");
    }
  }
  extra_channels_.emplace_back(std::move(alpha));
  // num_extra_channels is automatically set in visitor
  JXL_RETURN_IF_ERROR(VerifySizes());
  return true;
}

Status ImageBundle::SetExtraChannels(std::vector<ImageF>&& extra_channels) {
  for (const ImageF& plane : extra_channels) {
    if (plane.xsize() == 0 || plane.ysize() == 0) {
      return JXL_FAILURE(
          "ImageBundle::SetExtraChannels requires non-empty planes");
    }
  }
  if (!extra_channels.empty()) {
    const size_t expected_x =
        IsJPEG() ? xsize()
                 : (HasColor() ? color_.xsize() : extra_channels[0].xsize());
    const size_t expected_y =
        IsJPEG() ? ysize()
                 : (HasColor() ? color_.ysize() : extra_channels[0].ysize());
    if (expected_x == 0 || expected_y == 0) {
      return JXL_FAILURE("ImageBundle::SetExtraChannels invalid dimensions");
    }
    for (const ImageF& plane : extra_channels) {
      if (plane.xsize() != expected_x || plane.ysize() != expected_y) {
        return JXL_FAILURE("ImageBundle::SetExtraChannels size mismatch");
      }
    }
  }
  extra_channels_ = std::move(extra_channels);
  JXL_RETURN_IF_ERROR(VerifySizes());
  return true;
}
}  // namespace jxl
