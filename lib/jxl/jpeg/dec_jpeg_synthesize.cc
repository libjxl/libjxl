// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/jpeg/dec_jpeg_synthesize.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/byte_order.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/cms/jxl_cms_internal.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/common.h"  // JPEGXL_ENABLE_TRANSCODE_JPEG
#include "lib/jxl/frame_dimensions.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/jpeg/jpeg_data.h"

namespace jxl {
namespace jpeg {

#if JPEGXL_ENABLE_TRANSCODE_JPEG

namespace {

constexpr size_t kMaxAppSegmentPayload = 65533;
constexpr int32_t kMaxDCCoeffAbs = 2047;
constexpr int kMaxBaselineDCNbits = 11;
constexpr int kMaxBaselineACNbits = 10;
constexpr int kMaxProgressiveDCNbits = 12;
constexpr int kMaxProgressiveACNbits = 12;

int ValueNBits(int32_t abs_val) {
  return abs_val == 0
             ? 0
             : (FloorLog2Nonzero<uint32_t>(static_cast<uint32_t>(abs_val)) + 1);
}

// Standard 8-bit JPEG Huffman tables from ITU-T T.81 Annex K (Tables K.3–K.6).
constexpr uint8_t kAnnexKLumaDCBits[kJpegHuffmanMaxBitLength] = {
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
constexpr uint8_t kAnnexKChromaDCBits[kJpegHuffmanMaxBitLength] = {
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
constexpr uint8_t kAnnexKDCVals[kJpegDCAlphabetSize] = {0, 1, 2, 3, 4,  5,
                                                        6, 7, 8, 9, 10, 11};

constexpr uint8_t kAnnexKLumaACBits[kJpegHuffmanMaxBitLength] = {
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
constexpr uint8_t kAnnexKLumaACVals[] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
    0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
    0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
    0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9,
    0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

constexpr uint8_t kAnnexKChromaACBits[kJpegHuffmanMaxBitLength] = {
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77};
constexpr uint8_t kAnnexKChromaACVals[] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41,
    0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
    0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74,
    0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
    0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
    0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

// Populates `out` from standard canonical JPEG DHT lengths and values, adding
// the sentinel pseudo-symbol `kJpegHuffmanAlphabetSize` (256) at `max_len` as
// required by `dec_jpeg_data_writer`.
void AppendFixedHuffmanCode(const uint8_t bits[kJpegHuffmanMaxBitLength],
                            const uint8_t* vals, size_t num_vals, int slot_id,
                            bool is_last, JPEGData* jpeg_data) {
  jpeg_data->huffman_code.emplace_back();
  JPEGHuffmanCode& out = jpeg_data->huffman_code.back();
  out.counts.fill(0);
  out.values.fill(0);
  out.slot_id = slot_id;
  out.is_last = is_last;
  size_t max_len = 0;
  for (size_t l = 1; l <= kJpegHuffmanMaxBitLength; ++l) {
    out.counts[l] = bits[l - 1];
    if (bits[l - 1] != 0) max_len = l;
  }
  ++out.counts[max_len];
  for (size_t i = 0; i < num_vals; ++i) {
    out.values[i] = vals[i];
  }
  out.values[num_vals] = kJpegHuffmanAlphabetSize;
}

// Appends a complete canonical Huffman table covering all 256 AC symbols
// (0x00..0xFF) plus sentinel 256: EOB (0x00) gets a 1-bit code and 0x01..0xFF
// plus sentinel get 9-bit codes (1/2 + 256/512 = 1). Shared across all
// progressive AC scans (first scans and refinements) in a single DHT marker.
void AppendAllSymbolsACCode(int slot_id, bool is_last, JPEGData* jpeg_data) {
  jpeg_data->huffman_code.emplace_back();
  JPEGHuffmanCode& out = jpeg_data->huffman_code.back();
  out.counts.fill(0);
  out.values.fill(0);
  out.slot_id = slot_id;
  out.is_last = is_last;
  out.counts[1] = 1;
  out.counts[9] = 256;
  for (uint32_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    out.values[i] = i;
  }
  out.values[kJpegHuffmanAlphabetSize] = kJpegHuffmanAlphabetSize;
}

void AppendAppMarker(uint8_t marker, const uint8_t* payload,
                     size_t payload_size, JPEGData* jpeg_data) {
  const size_t segment_len = payload_size + 2;
  std::vector<uint8_t> segment;
  segment.reserve(segment_len + 1);
  segment.push_back(marker);
  segment.push_back(static_cast<uint8_t>(segment_len >> 8));
  segment.push_back(static_cast<uint8_t>(segment_len & 0xFF));
  segment.insert(segment.end(), payload, payload + payload_size);
  jpeg_data->app_data.push_back(std::move(segment));
  jpeg_data->app_marker_type.push_back(AppMarkerType::kUnknown);
  jpeg_data->marker_order.push_back(marker);
}

void AppendJFIFMarker(JPEGData* jpeg_data) {
  static constexpr uint8_t kJfifPayload[14] = {
      'J',  'F',  'I', 'F', 0x00,  // identifier
      0x01, 0x01,                  // version 1.01
      0x00,                        // units: aspect ratio
      0x00, 0x01,                  // Xdensity = 1
      0x00, 0x01,                  // Ydensity = 1
      0x00, 0x00,                  // Xthumbnail, Ythumbnail = 0
  };
  AppendAppMarker(0xE0, kJfifPayload, sizeof(kJfifPayload), jpeg_data);
}

void AppendAdobeRGBMarker(JPEGData* jpeg_data) {
  static constexpr uint8_t kAdobeRgbPayload[12] = {
      'A',  'd',  'o', 'b', 'e',  // identifier
      0x00, 0x64,                 // version 100
      0x00, 0x00,                 // flags0
      0x00, 0x00,                 // flags1
      0x00,                       // color transform = 0 (RGB)
  };
  AppendAppMarker(0xEE, kAdobeRgbPayload, sizeof(kAdobeRgbPayload), jpeg_data);
}

bool TryAppendExifBox(const std::vector<uint8_t>& exif_box,
                      JPEGData* jpeg_data) {
  if (exif_box.size() <= 4) return false;
  const size_t tiff_offset = LoadBE32(exif_box.data());
  if (tiff_offset >= exif_box.size() - 4) return false;
  const size_t tiff_size = exif_box.size() - 4 - tiff_offset;
  if (tiff_size > kMaxAppSegmentPayload - sizeof(kExifTag)) {
    JXL_WARNING("Exif box too large for JPEG APP1 marker (%" PRIuS " bytes)",
                tiff_size);
    return false;
  }
  std::vector<uint8_t> payload(sizeof(kExifTag) + tiff_size);
  memcpy(payload.data(), kExifTag, sizeof(kExifTag));
  memcpy(payload.data() + sizeof(kExifTag), exif_box.data() + 4 + tiff_offset,
         tiff_size);
  AppendAppMarker(kApp1, payload.data(), payload.size(), jpeg_data);
  return true;
}

void AppendMinimalExifOrientation(Orientation orientation,
                                  JPEGData* jpeg_data) {
  const uint8_t orient_val = static_cast<uint8_t>(orientation);
  uint8_t payload[sizeof(kExifTag) + 26] = {};
  memcpy(payload, kExifTag, sizeof(kExifTag));
  uint8_t* tiff = payload + sizeof(kExifTag);
  // Little-endian TIFF header, IFD0 at offset 8, 1 tag (0x0112 Orientation).
  static constexpr uint8_t kTiffTemplate[26] = {
      'I',  'I',  0x2A, 0x00,  // little-endian TIFF magic
      0x08, 0x00, 0x00, 0x00,  // IFD0 offset = 8
      0x01, 0x00,              // number of directory entries = 1
      0x12, 0x01,              // tag 0x0112 (Orientation)
      0x03, 0x00,              // type 3 (SHORT)
      0x01, 0x00, 0x00, 0x00,  // count = 1
      0x01, 0x00, 0x00, 0x00,  // value (filled below)
      0x00, 0x00, 0x00, 0x00,  // next IFD offset = 0
  };
  memcpy(tiff, kTiffTemplate, sizeof(kTiffTemplate));
  tiff[18] = orient_val;
  AppendAppMarker(kApp1, payload, sizeof(payload), jpeg_data);
}

void TryAppendXmpBox(const std::vector<uint8_t>& xmp_box, JPEGData* jpeg_data) {
  if (xmp_box.empty()) return;
  if (xmp_box.size() > kMaxAppSegmentPayload - sizeof(kXMPTag)) {
    JXL_WARNING("XMP box too large for JPEG APP1 marker (%" PRIuS " bytes)",
                xmp_box.size());
    return;
  }
  std::vector<uint8_t> payload(sizeof(kXMPTag) + xmp_box.size());
  memcpy(payload.data(), kXMPTag, sizeof(kXMPTag));
  memcpy(payload.data() + sizeof(kXMPTag), xmp_box.data(), xmp_box.size());
  AppendAppMarker(kApp1, payload.data(), payload.size(), jpeg_data);
}

void AppendIccProfile(const std::vector<uint8_t>& icc, JPEGData* jpeg_data) {
  if (icc.empty()) return;
  constexpr size_t kMaxIccChunk =
      kMaxAppSegmentPayload - sizeof(kIccProfileTag) - 2;
  const size_t num_chunks = DivCeil(icc.size(), kMaxIccChunk);
  if (num_chunks > 255) {
    JXL_WARNING("ICC profile too large for JPEG APP2 markers (%" PRIuS
                " bytes)",
                icc.size());
    return;
  }
  size_t offset = 0;
  for (size_t i = 0; i < num_chunks; ++i) {
    const size_t chunk_len = std::min(kMaxIccChunk, icc.size() - offset);
    std::vector<uint8_t> payload(sizeof(kIccProfileTag) + 2 + chunk_len);
    memcpy(payload.data(), kIccProfileTag, sizeof(kIccProfileTag));
    payload[sizeof(kIccProfileTag)] = static_cast<uint8_t>(i + 1);
    payload[sizeof(kIccProfileTag) + 1] = static_cast<uint8_t>(num_chunks);
    memcpy(payload.data() + sizeof(kIccProfileTag) + 2, icc.data() + offset,
           chunk_len);
    AppendAppMarker(kApp2, payload.data(), payload.size(), jpeg_data);
    offset += chunk_len;
  }
}

}  // namespace

bool CanSynthesizeJPEGFromHeader(const FrameHeader& frame_header,
                                 const ImageMetadata& metadata) {
  if (metadata.xyb_encoded) return false;
  if (metadata.have_animation) return false;
  if (metadata.num_extra_channels != 0) return false;
  if (metadata.bit_depth.floating_point_sample ||
      metadata.bit_depth.bits_per_sample != 8) {
    return false;
  }
  if (frame_header.frame_type != FrameType::kRegularFrame) return false;
  if (!frame_header.is_last) return false;
  if (frame_header.encoding != FrameEncoding::kVarDCT) return false;
  if (frame_header.color_transform != ColorTransform::kYCbCr &&
      frame_header.color_transform != ColorTransform::kNone) {
    return false;
  }
  if (frame_header.custom_size_or_origin) return false;
  if (frame_header.blending_info.mode != BlendMode::kReplace) return false;
  if (frame_header.upsampling != 1) return false;
  if (frame_header.loop_filter.gab || frame_header.loop_filter.epf_iters != 0) {
    return false;
  }
  constexpr uint64_t kForbiddenFlags =
      FrameHeader::kNoise | FrameHeader::kPatches | FrameHeader::kSplines |
      FrameHeader::kUseDcFrame;
  if ((frame_header.flags & kForbiddenFlags) != 0) return false;
  const FrameDimensions frame_dim = frame_header.ToFrameDimensions();
  if (frame_dim.xsize == 0 || frame_dim.ysize == 0 ||
      frame_dim.xsize > static_cast<size_t>(kMaxDimPixels) ||
      frame_dim.ysize > static_cast<size_t>(kMaxDimPixels)) {
    return false;
  }
  if (metadata.color_encoding.IsGray()) {
    if (frame_header.chroma_subsampling.HShift(1) != 0 ||
        frame_header.chroma_subsampling.VShift(1) != 0) {
      return false;
    }
  }
  return true;
}

std::unique_ptr<JPEGData> CreateSyntheticJPEGData(
    const FrameHeader& frame_header, const ImageMetadata& metadata) {
  auto jpeg_data = make_unique<JPEGData>();
  jpeg_data->is_synthetic = true;
  const bool is_gray = metadata.color_encoding.IsGray();
  const size_t num_components = is_gray ? 1 : 3;
  jpeg_data->components.resize(num_components);
  if (is_gray) {
    jpeg_data->components[0].id = 1;
  } else if (frame_header.color_transform == ColorTransform::kNone) {
    jpeg_data->components[0].id = 'R';
    jpeg_data->components[1].id = 'G';
    jpeg_data->components[2].id = 'B';
  } else {
    jpeg_data->components[0].id = 1;
    jpeg_data->components[1].id = 2;
    jpeg_data->components[2].id = 3;
  }
  return jpeg_data;
}

Status PopulateSyntheticQuantTables(const int* qtable, const float* dc_quant,
                                    ColorTransform color_transform,
                                    JPEGData* jpeg_data) {
  const size_t num_components = jpeg_data->components.size();
  JXL_ENSURE(num_components == 1 || num_components == 3);
  const bool is_gray = (num_components == 1);
  const auto jpeg_c_map = JpegOrder(color_transform, is_gray);

  jpeg_data->quant.clear();
  for (size_t jpeg_c = 0; jpeg_c < num_components; ++jpeg_c) {
    const size_t jxl_c = is_gray ? 1 : static_cast<size_t>(jpeg_c_map[jpeg_c]);
    std::array<int32_t, kDCTBlockSize> values;
    int32_t max_val = 0;
    for (size_t x = 0; x < 8; ++x) {
      for (size_t y = 0; y < 8; ++y) {
        const int32_t v = qtable[jxl_c * kDCTBlockSize + y * 8 + x];
        if (v <= 0 || v >= 65536) {
          return JXL_FAILURE("Invalid JPEG quantization table entry: %d", v);
        }
        values[x * 8 + y] = v;
        max_val = std::max(max_val, v);
      }
    }

    // Verify that the F16 DC quantizer from DCGlobal matches the DC entry of
    // the RAW quantization table.
    const float expected_qt0 = static_cast<float>(values[0]);
    const float decoded_qt0 = dc_quant[jxl_c] * (255.0f * 8.0f);
    if (std::abs(decoded_qt0 - expected_qt0) > 0.002f * expected_qt0 + 1e-3f) {
      return JXL_FAILURE("DC quantizer does not match JPEG quantization table");
    }

    size_t qpos = jpeg_data->quant.size();
    for (size_t i = 0; i < jpeg_data->quant.size(); ++i) {
      if (jpeg_data->quant[i].values == values) {
        qpos = i;
        break;
      }
    }
    if (qpos == jpeg_data->quant.size()) {
      JPEGQuantTable table;
      table.values = values;
      table.precision = (max_val > 255) ? 1 : 0;
      table.index = static_cast<uint32_t>(qpos);
      table.is_last = false;
      jpeg_data->quant.push_back(table);
    }
    jpeg_data->components[jpeg_c].quant_idx = static_cast<uint32_t>(qpos);
  }
  jpeg_data->quant.back().is_last = true;
  return true;
}

Status FinalizeSyntheticJPEGData(const ImageMetadata& metadata,
                                 ColorTransform color_transform,
                                 const std::vector<uint8_t>& exif_box,
                                 const std::vector<uint8_t>& xmp_box,
                                 JPEGData* jpeg_data) {
  const size_t num_components = jpeg_data->components.size();
  JXL_ENSURE(num_components == 1 || num_components == 3);
  JXL_ENSURE(!jpeg_data->quant.empty());

  // If an interleaved MCU would exceed JPEG's 10-block limit (possible when all
  // 3 components have 2x2 sampling factors), divide out the common factor.
  if (num_components > 1) {
    int mcu_blocks = 0;
    for (size_t c = 0; c < num_components; ++c) {
      mcu_blocks += jpeg_data->components[c].h_samp_factor *
                    jpeg_data->components[c].v_samp_factor;
    }
    if (mcu_blocks > 10) {
      int min_h = jpeg_data->components[0].h_samp_factor;
      int min_v = jpeg_data->components[0].v_samp_factor;
      for (size_t c = 1; c < num_components; ++c) {
        min_h = std::min(min_h, jpeg_data->components[c].h_samp_factor);
        min_v = std::min(min_v, jpeg_data->components[c].v_samp_factor);
      }
      JXL_ENSURE(min_h >= 1 && min_v >= 1);
      for (size_t c = 0; c < num_components; ++c) {
        JXL_ENSURE(jpeg_data->components[c].h_samp_factor % min_h == 0);
        JXL_ENSURE(jpeg_data->components[c].v_samp_factor % min_v == 0);
        jpeg_data->components[c].h_samp_factor /= min_h;
        jpeg_data->components[c].v_samp_factor /= min_v;
      }
    }
  }

  jpeg_data->app_data.clear();
  jpeg_data->app_marker_type.clear();
  jpeg_data->com_data.clear();
  jpeg_data->inter_marker_data.clear();
  jpeg_data->tail_data.clear();
  jpeg_data->huffman_code.clear();
  jpeg_data->scan_info.clear();
  jpeg_data->marker_order.clear();
  jpeg_data->restart_interval = 0;
  jpeg_data->has_zero_padding_bit = false;
  jpeg_data->padding_bits.clear();

  // 1. Color space, metadata, and ICC APP markers.
  if (num_components == 3 && color_transform == ColorTransform::kNone) {
    AppendAdobeRGBMarker(jpeg_data);
  } else {
    AppendJFIFMarker(jpeg_data);
  }

  const bool wrote_exif = TryAppendExifBox(exif_box, jpeg_data);
  if (!wrote_exif && metadata.GetOrientation() != Orientation::kIdentity) {
    AppendMinimalExifOrientation(metadata.GetOrientation(), jpeg_data);
  }
  TryAppendXmpBox(xmp_box, jpeg_data);

  if (metadata.color_encoding.WantICC()) {
    AppendIccProfile(metadata.color_encoding.ICC(), jpeg_data);
  } else if (!metadata.color_encoding.IsSRGB()) {
    IccBytes generated_icc;
    if (MaybeCreateProfile(metadata.color_encoding.ToExternal(),
                           &generated_icc)) {
      AppendIccProfile(generated_icc, jpeg_data);
    }
  }

  // 2. DQT marker.
  jpeg_data->marker_order.push_back(0xDB);

  bool has_16bit_quant = false;
  for (const JPEGQuantTable& q : jpeg_data->quant) {
    if (q.precision != 0) {
      has_16bit_quant = true;
      break;
    }
  }

  // 3. Build sequential interleaved scan descriptor and measure coefficient
  // magnitude bounds.
  const bool use_chroma_tables =
      (num_components > 1 && color_transform != ColorTransform::kNone);
  JPEGScanInfo seq_scan;
  seq_scan.Ss = 0;
  seq_scan.Se = 63;
  seq_scan.Ah = 0;
  seq_scan.Al = 0;
  seq_scan.num_components = static_cast<uint32_t>(num_components);
  for (size_t c = 0; c < num_components; ++c) {
    uint32_t tbl = (use_chroma_tables && c > 0) ? 1 : 0;
    seq_scan.components[c] = {static_cast<uint32_t>(c), tbl, tbl};
  }

  int mcus_per_row = 0;
  int mcu_rows = 0;
  jpeg_data->CalculateMcuSize(seq_scan, &mcus_per_row, &mcu_rows);

  coeff_t last_dc[3] = {};
  int32_t max_dc_abs = 0;
  int32_t max_dc_diff_abs = 0;
  int32_t max_ac_abs = 0;
  const bool is_interleaved = (num_components > 1);

  for (int mcu_y = 0; mcu_y < mcu_rows; ++mcu_y) {
    for (int mcu_x = 0; mcu_x < mcus_per_row; ++mcu_x) {
      for (size_t i = 0; i < num_components; ++i) {
        const JPEGComponent& comp = jpeg_data->components[i];
        const int n_blocks_y = is_interleaved ? comp.v_samp_factor : 1;
        const int n_blocks_x = is_interleaved ? comp.h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            const size_t by = static_cast<size_t>(mcu_y * n_blocks_y + iy);
            const size_t bx = static_cast<size_t>(mcu_x * n_blocks_x + ix);
            JXL_ENSURE(by < comp.height_in_blocks && bx < comp.width_in_blocks);
            const size_t block_idx = by * comp.width_in_blocks + bx;
            const coeff_t* coeffs = &comp.coeffs[block_idx << 6];
            const int32_t dc = static_cast<int32_t>(coeffs[0]);
            const int32_t dc_diff = dc - static_cast<int32_t>(last_dc[i]);
            last_dc[i] = coeffs[0];
            max_dc_abs = std::max(max_dc_abs, std::abs(dc));
            max_dc_diff_abs = std::max(max_dc_diff_abs, std::abs(dc_diff));
            for (size_t k = 1; k < kDCTBlockSize; ++k) {
              max_ac_abs = std::max(max_ac_abs,
                                    std::abs(static_cast<int32_t>(coeffs[k])));
            }
          }
        }
      }
    }
  }

  const int max_dc_nbits = ValueNBits(max_dc_diff_abs);
  const int max_ac_nbits = ValueNBits(max_ac_abs);
  if (max_dc_abs > kMaxDCCoeffAbs || max_dc_nbits > kMaxProgressiveDCNbits ||
      max_ac_nbits > kMaxProgressiveACNbits) {
    return JXL_FAILURE(
        "JPEG DCT coefficient magnitudes out of 8-bit JPEG range "
        "(dc_abs=%d, dc_nbits=%d, ac_nbits=%d)",
        max_dc_abs, max_dc_nbits, max_ac_nbits);
  }

  if (max_dc_nbits <= kMaxBaselineDCNbits &&
      max_ac_nbits <= kMaxBaselineACNbits) {
    // Standard Baseline (SOF0) or Extended Sequential (SOF1 for 16-bit DQT)
    // using ITU-T T.81 Annex K fixed tables.
    jpeg_data->marker_order.push_back(has_16bit_quant ? 0xC1 : 0xC0);
    AppendFixedHuffmanCode(kAnnexKLumaDCBits, kAnnexKDCVals,
                           sizeof(kAnnexKDCVals), 0x00, /*is_last=*/false,
                           jpeg_data);
    AppendFixedHuffmanCode(kAnnexKLumaACBits, kAnnexKLumaACVals,
                           sizeof(kAnnexKLumaACVals), 0x10,
                           /*is_last=*/!use_chroma_tables, jpeg_data);
    if (use_chroma_tables) {
      AppendFixedHuffmanCode(kAnnexKChromaDCBits, kAnnexKDCVals,
                             sizeof(kAnnexKDCVals), 0x01, /*is_last=*/false,
                             jpeg_data);
      AppendFixedHuffmanCode(kAnnexKChromaACBits, kAnnexKChromaACVals,
                             sizeof(kAnnexKChromaACVals), 0x11,
                             /*is_last=*/true, jpeg_data);
    }
    jpeg_data->marker_order.push_back(0xC4);
    jpeg_data->scan_info.push_back(seq_scan);
    jpeg_data->marker_order.push_back(0xDA);
  } else {
    // Progressive fallback (SOF2) so out-of-gamut DC diffs (dc_nbits == 12) or
    // AC magnitudes (ac_nbits in {11, 12}, covering |AC| up to 4095) remain
    // ITU-T T.81 compliant via successive approximation. One DHT marker with
    // Annex K DC tables and a complete 256-symbol AC table serves all scans.
    jpeg_data->marker_order.push_back(0xC2);
    AppendFixedHuffmanCode(kAnnexKLumaDCBits, kAnnexKDCVals,
                           sizeof(kAnnexKDCVals), 0x00, /*is_last=*/false,
                           jpeg_data);
    if (use_chroma_tables) {
      AppendFixedHuffmanCode(kAnnexKChromaDCBits, kAnnexKDCVals,
                             sizeof(kAnnexKDCVals), 0x01, /*is_last=*/false,
                             jpeg_data);
    }
    AppendAllSymbolsACCode(0x10, /*is_last=*/true, jpeg_data);
    jpeg_data->marker_order.push_back(0xC4);

    const uint32_t dc_al = (max_dc_nbits > kMaxBaselineDCNbits) ? 1 : 0;
    const uint32_t ac_al =
        (max_ac_nbits > kMaxBaselineACNbits)
            ? static_cast<uint32_t>(max_ac_nbits - kMaxBaselineACNbits)
            : 0;

    // Interleaved DC first scan (|dc| <= 2047 guarantees |(a>>1)-(b>>1)| <=
    // 2047 when dc_al == 1, so dc_nbits <= 11).
    JPEGScanInfo dc_scan = seq_scan;
    dc_scan.Se = 0;
    dc_scan.Al = dc_al;
    for (size_t c = 0; c < num_components; ++c) {
      dc_scan.components[c].ac_tbl_idx = 0;
    }
    jpeg_data->scan_info.push_back(dc_scan);
    jpeg_data->marker_order.push_back(0xDA);
    if (dc_al == 1) {
      JPEGScanInfo dc_ref_scan = dc_scan;
      dc_ref_scan.Ah = 1;
      dc_ref_scan.Al = 0;
      jpeg_data->scan_info.push_back(dc_ref_scan);
      jpeg_data->marker_order.push_back(0xDA);
    }

    // Non-interleaved AC scans per component (first scan + refinements).
    for (size_t c = 0; c < num_components; ++c) {
      JPEGScanInfo ac_scan;
      ac_scan.Ss = 1;
      ac_scan.Se = 63;
      ac_scan.Ah = 0;
      ac_scan.Al = ac_al;
      ac_scan.num_components = 1;
      ac_scan.components[0] = {static_cast<uint32_t>(c), 0, 0};
      jpeg_data->scan_info.push_back(ac_scan);
      jpeg_data->marker_order.push_back(0xDA);
      for (int al = static_cast<int>(ac_al) - 1; al >= 0; --al) {
        JPEGScanInfo ref_scan = ac_scan;
        ref_scan.Ah = static_cast<uint32_t>(al + 1);
        ref_scan.Al = static_cast<uint32_t>(al);
        jpeg_data->scan_info.push_back(ref_scan);
        jpeg_data->marker_order.push_back(0xDA);
      }
    }
  }

  // 4. EOI marker.
  jpeg_data->marker_order.push_back(0xD9);
  return true;
}

#endif  // JPEGXL_ENABLE_TRANSCODE_JPEG

}  // namespace jpeg
}  // namespace jxl
