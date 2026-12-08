// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_JPEG_DEC_JPEG_SYNTHESIZE_H_
#define LIB_JXL_JPEG_DEC_JPEG_SYNTHESIZE_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "lib/jxl/base/status.h"
#include "lib/jxl/common.h"  // JPEGXL_ENABLE_TRANSCODE_JPEG
#include "lib/jxl/frame_header.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/jpeg/jpeg_data.h"

namespace jxl {
namespace jpeg {

#if JPEGXL_ENABLE_TRANSCODE_JPEG

// Returns whether the frame header and image metadata satisfy the header-level
// preconditions for extracting exact JPEG DCT coefficients without a `jbrd`
// box. Full compatibility still depends on later codestream sections (quantizer
// params, CfL compatibility, AC strategies, raw quantization tables, and
// coefficient ranges).
bool CanSynthesizeJPEGFromHeader(const FrameHeader& frame_header,
                                 const ImageMetadata& metadata);

// Allocates a synthetic JPEGData shell (marked `is_synthetic = true`) with
// component count and component IDs initialized from the frame header and
// image metadata.
std::unique_ptr<JPEGData> CreateSyntheticJPEGData(
    const FrameHeader& frame_header, const ImageMetadata& metadata);

// Validates the decoded RAW quantization tables and DC quantizer consistency,
// and populates deduplicated quantization tables in `jpeg_data`.
Status PopulateSyntheticQuantTables(const int* qtable, const float* dc_quant,
                                    ColorTransform color_transform,
                                    JPEGData* jpeg_data);

// Finalizes a synthetic JPEGData after DCT coefficients have been decoded:
// normalizes sampling factors, validates coefficient ranges, attaches fixed
// Huffman tables (ITU-T T.81 Annex K for baseline/extended sequential, plus a
// uniform 256-symbol AC table in progressive SOF2 when needed for out-of-gamut
// coefficient magnitudes) and scan descriptors, and appends color-space / ICC /
// Exif / XMP APP markers and `marker_order`.
Status FinalizeSyntheticJPEGData(const ImageMetadata& metadata,
                                 ColorTransform color_transform,
                                 const std::vector<uint8_t>& exif_box,
                                 const std::vector<uint8_t>& xmp_box,
                                 JPEGData* jpeg_data);

#else

static JXL_INLINE bool CanSynthesizeJPEGFromHeader(
    const FrameHeader& /* frame_header */,
    const ImageMetadata& /* metadata */) {
  return false;
}

static JXL_INLINE std::unique_ptr<JPEGData> CreateSyntheticJPEGData(
    const FrameHeader& /* frame_header */,
    const ImageMetadata& /* metadata */) {
  return nullptr;
}

static JXL_INLINE Status PopulateSyntheticQuantTables(
    const int* /* qtable */, const float* /* dc_quant */,
    ColorTransform /* color_transform */, JPEGData* /* jpeg_data */) {
  return JXL_UNREACHABLE("JPEG transcoding support not enabled");
}

static JXL_INLINE Status FinalizeSyntheticJPEGData(
    const ImageMetadata& /* metadata */, ColorTransform /* color_transform */,
    const std::vector<uint8_t>& /* exif_box */,
    const std::vector<uint8_t>& /* xmp_box */, JPEGData* /* jpeg_data */) {
  return JXL_UNREACHABLE("JPEG transcoding support not enabled");
}

#endif  // JPEGXL_ENABLE_TRANSCODE_JPEG

}  // namespace jpeg
}  // namespace jxl

#endif  // LIB_JXL_JPEG_DEC_JPEG_SYNTHESIZE_H_
