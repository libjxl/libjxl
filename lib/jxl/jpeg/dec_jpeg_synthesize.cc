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
#include <limits>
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
constexpr int kMaxBaselineDCNbits = 11;
constexpr int kMaxBaselineACNbits = 10;
constexpr int kMaxProgressiveDCNbits = 12;
constexpr int kMaxProgressiveACNbits = 12;
constexpr uint32_t kMaxEobRun = 0x7FFF;

int ValueNBits(int32_t val) {
  uint32_t abs_val = static_cast<uint32_t>(val < 0 ? -val : val);
  return abs_val == 0 ? 0 : (FloorLog2Nonzero<uint32_t>(abs_val) + 1);
}

// Builds an optimal length-limited (<= 16 bits) canonical JPEG Huffman code
// table per ITU-T T.81 Annex K.2 (Figures K.1, K.2, K.3). Includes the
// sentinel pseudo-symbol `kJpegHuffmanAlphabetSize` (256) at the end of
// `values` and in `counts[max_length]` as expected by `dec_jpeg_data_writer`.
Status BuildOptimalHuffmanCode(const uint64_t* symbol_counts,
                               size_t alphabet_size, int slot_id, bool is_last,
                               JPEGHuffmanCode* out) {
  constexpr size_t kMaxSymbols = kJpegHuffmanAlphabetSize + 1;  // 257
  JXL_ENSURE(alphabet_size <= kJpegHuffmanAlphabetSize);

  uint64_t freq[kMaxSymbols] = {};
  int16_t codesize[kMaxSymbols] = {};
  int16_t others[kMaxSymbols];
  std::fill(std::begin(others), std::end(others), int16_t{-1});

  size_t num_used = 0;
  for (size_t i = 0; i < alphabet_size; ++i) {
    if (symbol_counts[i] > 0) {
      freq[i] = symbol_counts[i];
      ++num_used;
    }
  }
  if (num_used == 0) {
    freq[0] = 1;
    ++num_used;
  }
  // Reserve the all-1s codeword via pseudo-symbol 256.
  freq[kJpegHuffmanAlphabetSize] = 1;

  // Figure K.1: compute unlimited Huffman code lengths.
  for (;;) {
    int c1 = -1;
    uint64_t v1 = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < static_cast<int>(kMaxSymbols); ++i) {
      if (freq[i] != 0 && freq[i] <= v1) {
        v1 = freq[i];
        c1 = i;
      }
    }
    int c2 = -1;
    uint64_t v2 = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < static_cast<int>(kMaxSymbols); ++i) {
      if (freq[i] != 0 && i != c1 && freq[i] <= v2) {
        v2 = freq[i];
        c2 = i;
      }
    }
    if (c2 < 0) break;

    freq[c1] += freq[c2];
    freq[c2] = 0;

    ++codesize[c1];
    while (others[c1] >= 0) {
      c1 = others[c1];
      ++codesize[c1];
    }
    others[c1] = static_cast<int16_t>(c2);
    ++codesize[c2];
    while (others[c2] >= 0) {
      c2 = others[c2];
      ++codesize[c2];
    }
  }

  // Figure K.2: count number of symbols of each code length.
  uint16_t bits[kMaxSymbols + 1] = {};
  for (size_t i = 0; i < kMaxSymbols; ++i) {
    if (codesize[i] > 0) {
      JXL_ENSURE(codesize[i] <= static_cast<int>(kMaxSymbols));
      ++bits[codesize[i]];
    }
  }

  // Figure K.3: enforce maximum code length of 16 bits.
  for (int i = static_cast<int>(kMaxSymbols);
       i > static_cast<int>(kJpegHuffmanMaxBitLength); --i) {
    while (bits[i] > 0) {
      int j = i - 2;
      while (j > 0 && bits[j] == 0) --j;
      JXL_ENSURE(j > 0);
      bits[i] -= 2;
      bits[i - 1] += 1;
      bits[j + 1] += 2;
      bits[j] -= 1;
    }
  }

  out->counts.fill(0);
  out->values.fill(0);
  out->slot_id = slot_id;
  out->is_last = is_last;
  for (size_t l = 1; l <= kJpegHuffmanMaxBitLength; ++l) {
    out->counts[l] = bits[l];
  }

  // Assign real symbols in increasing order of unlimited code length (and
  // ascending symbol value on ties) so frequent symbols get shorter codes.
  std::vector<std::pair<int, uint32_t>> syms;
  syms.reserve(num_used);
  for (size_t i = 0; i < alphabet_size; ++i) {
    if (codesize[i] > 0) {
      syms.emplace_back(codesize[i], static_cast<uint32_t>(i));
    }
  }
  std::sort(syms.begin(), syms.end());
  for (size_t i = 0; i < syms.size(); ++i) {
    out->values[i] = syms[i].second;
  }
  out->values[syms.size()] = kJpegHuffmanAlphabetSize;
  return true;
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

void CountSequentialBlockSymbols(const coeff_t* coeffs, coeff_t* last_dc,
                                 uint64_t* dc_counts, uint64_t* ac_counts,
                                 int* max_dc_nbits, int* max_ac_nbits) {
  const int32_t dc_diff =
      static_cast<int32_t>(coeffs[0]) - static_cast<int32_t>(*last_dc);
  *last_dc = coeffs[0];
  const int dc_nbits = ValueNBits(dc_diff);
  *max_dc_nbits = std::max(*max_dc_nbits, dc_nbits);
  if (dc_nbits < kJpegDCAlphabetSize) {
    ++dc_counts[dc_nbits];
  }

  int r = 0;
  for (size_t k = 1; k < kDCTBlockSize; ++k) {
    const int32_t coeff = coeffs[kJPEGNaturalOrder[k]];
    if (coeff == 0) {
      ++r;
    } else {
      while (r > 15) {
        ++ac_counts[0xF0];
        r -= 16;
      }
      const int ac_nbits = ValueNBits(coeff);
      *max_ac_nbits = std::max(*max_ac_nbits, ac_nbits);
      if (ac_nbits <= 15) {
        ++ac_counts[(r << 4) + ac_nbits];
      }
      r = 0;
    }
  }
  if (r > 0) {
    ++ac_counts[0x00];
  }
}

void FlushEobRunCount(uint32_t* eob_run, uint64_t* ac_counts) {
  if (*eob_run > 0) {
    const int nbits = FloorLog2Nonzero<uint32_t>(*eob_run);
    ++ac_counts[nbits << 4];
    *eob_run = 0;
  }
}

void CountProgressiveACFirstScan(const JPEGData& jpg, const JPEGScanInfo& scan,
                                 uint64_t* ac_counts) {
  int mcus_per_row = 0;
  int mcu_rows = 0;
  jpg.CalculateMcuSize(scan, &mcus_per_row, &mcu_rows);
  const JPEGComponent& comp = jpg.components[scan.components[0].comp_idx];
  const int al = static_cast<int>(scan.Al);
  uint32_t eob_run = 0;

  for (int by = 0; by < mcu_rows; ++by) {
    for (int bx = 0; bx < mcus_per_row; ++bx) {
      const size_t block_idx = static_cast<size_t>(by) * comp.width_in_blocks +
                               static_cast<size_t>(bx);
      const coeff_t* coeffs = &comp.coeffs[block_idx << 6];
      int r = 0;
      for (int k = static_cast<int>(scan.Ss); k <= static_cast<int>(scan.Se);
           ++k) {
        const uint32_t abs_val =
            static_cast<uint32_t>(std::abs(coeffs[kJPEGNaturalOrder[k]])) >> al;
        if (abs_val == 0) {
          ++r;
          continue;
        }
        FlushEobRunCount(&eob_run, ac_counts);
        while (r > 15) {
          ++ac_counts[0xF0];
          r -= 16;
        }
        const int nbits = FloorLog2Nonzero<uint32_t>(abs_val) + 1;
        ++ac_counts[(r << 4) + nbits];
        r = 0;
      }
      if (r > 0) {
        ++eob_run;
        if (eob_run == kMaxEobRun) {
          FlushEobRunCount(&eob_run, ac_counts);
        }
      }
    }
  }
  FlushEobRunCount(&eob_run, ac_counts);
}

void CountProgressiveACRefineScan(const JPEGData& jpg, const JPEGScanInfo& scan,
                                  uint64_t* ac_counts) {
  int mcus_per_row = 0;
  int mcu_rows = 0;
  jpg.CalculateMcuSize(scan, &mcus_per_row, &mcu_rows);
  const JPEGComponent& comp = jpg.components[scan.components[0].comp_idx];
  const int al = static_cast<int>(scan.Al);
  const int ss = static_cast<int>(scan.Ss);
  const int se = static_cast<int>(scan.Se);
  uint32_t eob_run = 0;

  for (int by = 0; by < mcu_rows; ++by) {
    for (int bx = 0; bx < mcus_per_row; ++bx) {
      const size_t block_idx = static_cast<size_t>(by) * comp.width_in_blocks +
                               static_cast<size_t>(bx);
      const coeff_t* coeffs = &comp.coeffs[block_idx << 6];
      int abs_values[kDCTBlockSize];
      int eob = 0;
      for (int k = ss; k <= se; ++k) {
        const coeff_t abs_val = std::abs(coeffs[kJPEGNaturalOrder[k]]);
        abs_values[k] = abs_val >> al;
        if (abs_values[k] == 1) {
          eob = k;
        }
      }
      int r = 0;
      bool has_ref = false;
      for (int k = ss; k <= se; ++k) {
        if (abs_values[k] == 0) {
          ++r;
          continue;
        }
        while (r > 15 && k <= eob) {
          FlushEobRunCount(&eob_run, ac_counts);
          ++ac_counts[0xF0];
          r -= 16;
          has_ref = false;
        }
        if (abs_values[k] > 1) {
          has_ref = true;
          continue;
        }
        FlushEobRunCount(&eob_run, ac_counts);
        ++ac_counts[(r << 4) + 1];
        has_ref = false;
        r = 0;
      }
      if (r > 0 || has_ref) {
        ++eob_run;
        if (eob_run == kMaxEobRun) {
          FlushEobRunCount(&eob_run, ac_counts);
        }
      }
    }
  }
  FlushEobRunCount(&eob_run, ac_counts);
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

  // 3. Build sequential interleaved scan descriptor and gather symbol
  // statistics + coefficient magnitude bounds.
  JPEGScanInfo seq_scan;
  seq_scan.Ss = 0;
  seq_scan.Se = 63;
  seq_scan.Ah = 0;
  seq_scan.Al = 0;
  seq_scan.num_components = static_cast<uint32_t>(num_components);
  for (size_t c = 0; c < num_components; ++c) {
    // Baseline SOF0 allows at most 2 DC and 2 AC tables (indices 0 and 1).
    uint32_t tbl = (c == 0) ? 0 : 1;
    seq_scan.components[c] = {static_cast<uint32_t>(c), tbl, tbl};
  }

  int mcus_per_row = 0;
  int mcu_rows = 0;
  jpeg_data->CalculateMcuSize(seq_scan, &mcus_per_row, &mcu_rows);

  uint64_t dc_counts[2][kJpegDCAlphabetSize] = {};
  std::vector<uint64_t> ac_counts_storage(2 * kJpegHuffmanAlphabetSize, 0);
  uint64_t* ac_counts[2] = {
      ac_counts_storage.data(),
      ac_counts_storage.data() + kJpegHuffmanAlphabetSize};
  coeff_t last_dc[3] = {};
  int max_dc_nbits = 0;
  int max_ac_nbits = 0;
  const bool is_interleaved = (num_components > 1);

  for (int mcu_y = 0; mcu_y < mcu_rows; ++mcu_y) {
    for (int mcu_x = 0; mcu_x < mcus_per_row; ++mcu_x) {
      for (size_t i = 0; i < num_components; ++i) {
        const JPEGComponent& comp = jpeg_data->components[i];
        const size_t tbl = seq_scan.components[i].dc_tbl_idx;
        const int n_blocks_y = is_interleaved ? comp.v_samp_factor : 1;
        const int n_blocks_x = is_interleaved ? comp.h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            const size_t by = static_cast<size_t>(mcu_y * n_blocks_y + iy);
            const size_t bx = static_cast<size_t>(mcu_x * n_blocks_x + ix);
            JXL_ENSURE(by < comp.height_in_blocks && bx < comp.width_in_blocks);
            const size_t block_idx = by * comp.width_in_blocks + bx;
            const coeff_t* coeffs = &comp.coeffs[block_idx << 6];
            CountSequentialBlockSymbols(coeffs, &last_dc[i], dc_counts[tbl],
                                        ac_counts[tbl], &max_dc_nbits,
                                        &max_ac_nbits);
          }
        }
      }
    }
  }

  if (max_dc_nbits > kMaxProgressiveDCNbits ||
      max_ac_nbits > kMaxProgressiveACNbits) {
    return JXL_FAILURE(
        "JPEG DCT coefficient magnitudes out of 8-bit JPEG range "
        "(dc_nbits=%d, ac_nbits=%d)",
        max_dc_nbits, max_ac_nbits);
  }

  const size_t num_tables = (num_components == 1) ? 1 : 2;

  if (max_dc_nbits <= kMaxBaselineDCNbits &&
      max_ac_nbits <= kMaxBaselineACNbits) {
    // Standard Baseline (SOF0) or Extended Sequential (SOF1 for 16-bit DQT).
    jpeg_data->marker_order.push_back(has_16bit_quant ? 0xC1 : 0xC0);

    jpeg_data->huffman_code.resize(num_tables * 2);
    for (size_t t = 0; t < num_tables; ++t) {
      JXL_RETURN_IF_ERROR(BuildOptimalHuffmanCode(
          dc_counts[t], kJpegDCAlphabetSize, static_cast<int>(t),
          /*is_last=*/false, &jpeg_data->huffman_code[t * 2]));
      JXL_RETURN_IF_ERROR(BuildOptimalHuffmanCode(
          ac_counts[t], kJpegHuffmanAlphabetSize, static_cast<int>(0x10 | t),
          /*is_last=*/(t + 1 == num_tables),
          &jpeg_data->huffman_code[t * 2 + 1]));
    }
    jpeg_data->marker_order.push_back(0xC4);
    jpeg_data->scan_info.push_back(seq_scan);
    jpeg_data->marker_order.push_back(0xDA);
  } else {
    // Progressive fallback (SOF2) so out-of-gamut DC diffs (dc_nbits == 12) or
    // AC magnitudes (ac_nbits in {11, 12}) remain ITU-T T.81 compliant via
    // successive approximation.
    jpeg_data->marker_order.push_back(0xC2);

    const uint32_t dc_al = (max_dc_nbits > kMaxBaselineDCNbits) ? 1 : 0;
    const uint32_t ac_al =
        (max_ac_nbits > kMaxBaselineACNbits)
            ? static_cast<uint32_t>(max_ac_nbits - kMaxBaselineACNbits)
            : 0;

    // Interleaved DC first scan (Ah = 0, Al = dc_al).
    JPEGScanInfo dc_scan;
    dc_scan.Ss = 0;
    dc_scan.Se = 0;
    dc_scan.Ah = 0;
    dc_scan.Al = dc_al;
    dc_scan.num_components = static_cast<uint32_t>(num_components);
    for (size_t c = 0; c < num_components; ++c) {
      uint32_t tbl = (c == 0) ? 0 : 1;
      dc_scan.components[c] = {static_cast<uint32_t>(c), tbl, 0};
    }

    uint64_t prog_dc_counts[2][kJpegDCAlphabetSize] = {};
    coeff_t prog_last_dc[3] = {};
    for (int mcu_y = 0; mcu_y < mcu_rows; ++mcu_y) {
      for (int mcu_x = 0; mcu_x < mcus_per_row; ++mcu_x) {
        for (size_t i = 0; i < num_components; ++i) {
          const JPEGComponent& comp = jpeg_data->components[i];
          const size_t tbl = dc_scan.components[i].dc_tbl_idx;
          const int n_blocks_y = is_interleaved ? comp.v_samp_factor : 1;
          const int n_blocks_x = is_interleaved ? comp.h_samp_factor : 1;
          for (int iy = 0; iy < n_blocks_y; ++iy) {
            for (int ix = 0; ix < n_blocks_x; ++ix) {
              const size_t by = static_cast<size_t>(mcu_y * n_blocks_y + iy);
              const size_t bx = static_cast<size_t>(mcu_x * n_blocks_x + ix);
              const size_t block_idx = by * comp.width_in_blocks + bx;
              const coeff_t dc_val =
                  static_cast<coeff_t>(comp.coeffs[block_idx << 6] >> dc_al);
              const int32_t diff = static_cast<int32_t>(dc_val) -
                                   static_cast<int32_t>(prog_last_dc[i]);
              prog_last_dc[i] = dc_val;
              const int nbits = ValueNBits(diff);
              if (nbits >= kJpegDCAlphabetSize) {
                return JXL_FAILURE("Progressive DC diff out of range");
              }
              ++prog_dc_counts[tbl][nbits];
            }
          }
        }
      }
    }

    for (size_t t = 0; t < num_tables; ++t) {
      jpeg_data->huffman_code.emplace_back();
      JXL_RETURN_IF_ERROR(BuildOptimalHuffmanCode(
          prog_dc_counts[t], kJpegDCAlphabetSize, static_cast<int>(t),
          /*is_last=*/(t + 1 == num_tables), &jpeg_data->huffman_code.back()));
    }
    jpeg_data->marker_order.push_back(0xC4);
    jpeg_data->scan_info.push_back(dc_scan);
    jpeg_data->marker_order.push_back(0xDA);

    // Optional DC refinement scan (Ah = 1, Al = 0; emits raw bits, no DHT).
    if (dc_al == 1) {
      JPEGScanInfo dc_ref_scan = dc_scan;
      dc_ref_scan.Ah = 1;
      dc_ref_scan.Al = 0;
      jpeg_data->scan_info.push_back(dc_ref_scan);
      jpeg_data->marker_order.push_back(0xDA);
    }

    // Non-interleaved AC scans per component (first scan + refinements).
    std::vector<uint64_t> scan_ac_counts(kJpegHuffmanAlphabetSize);
    for (size_t c = 0; c < num_components; ++c) {
      JPEGScanInfo ac_scan;
      ac_scan.Ss = 1;
      ac_scan.Se = 63;
      ac_scan.Ah = 0;
      ac_scan.Al = ac_al;
      ac_scan.num_components = 1;
      ac_scan.components[0] = {static_cast<uint32_t>(c), 0, 0};

      std::fill(scan_ac_counts.begin(), scan_ac_counts.end(), 0);
      CountProgressiveACFirstScan(*jpeg_data, ac_scan, scan_ac_counts.data());
      jpeg_data->huffman_code.emplace_back();
      JXL_RETURN_IF_ERROR(BuildOptimalHuffmanCode(
          scan_ac_counts.data(), kJpegHuffmanAlphabetSize, 0x10,
          /*is_last=*/true, &jpeg_data->huffman_code.back()));
      jpeg_data->marker_order.push_back(0xC4);
      jpeg_data->scan_info.push_back(ac_scan);
      jpeg_data->marker_order.push_back(0xDA);

      for (int al = static_cast<int>(ac_al) - 1; al >= 0; --al) {
        JPEGScanInfo ref_scan = ac_scan;
        ref_scan.Ah = static_cast<uint32_t>(al + 1);
        ref_scan.Al = static_cast<uint32_t>(al);
        std::fill(scan_ac_counts.begin(), scan_ac_counts.end(), 0);
        CountProgressiveACRefineScan(*jpeg_data, ref_scan,
                                     scan_ac_counts.data());
        jpeg_data->huffman_code.emplace_back();
        JXL_RETURN_IF_ERROR(BuildOptimalHuffmanCode(
            scan_ac_counts.data(), kJpegHuffmanAlphabetSize, 0x10,
            /*is_last=*/true, &jpeg_data->huffman_code.back()));
        jpeg_data->marker_order.push_back(0xC4);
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
