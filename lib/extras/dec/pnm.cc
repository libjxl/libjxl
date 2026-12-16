// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// pnm.h drags in <hwy/highway.h> as a Win64 codegen workaround. That
// third-party header is outside this translation unit's audited
// surface, so shield its buffer-usage diagnostics at the point of
// inclusion.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunsafe-buffer-usage"
#endif
#include "lib/extras/dec/pnm.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <jxl/codestream_header.h>
#include <jxl/encode.h>
#include <jxl/types.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

#include "lib/extras/dec/color_hints.h"
#include "lib/extras/mmap.h"
#include "lib/extras/packed_image.h"
#include "lib/extras/size_constraints.h"
#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/c_callback_support.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"

namespace jxl {
namespace extras {
namespace {

class Parser {
 public:
  explicit Parser(const Span<const uint8_t> bytes) : bytes_(bytes) {}

  // Sets "data" to the pixel data (everything after the header) on
  // success.
  Status ParseHeader(HeaderPNM* header, Span<const uint8_t>* data) {
    if (bytes_.size() < 2) return false;
    if (bytes_[0] != 'P') return false;
    const uint8_t type = bytes_[1];
    pos_ += 2;

    switch (type) {
      case '1':
        return JXL_FAILURE("ascii pbm not supported");

      case '2':
        return JXL_FAILURE("ascii pgm not supported");

      case '3':
        return JXL_FAILURE("ascii ppm not supported");

      case '4':
        return JXL_FAILURE("pbm not supported");

      case '5':
        header->is_gray = true;
        return ParseHeaderPNM(header, data);

      case '6':
        header->is_gray = false;
        return ParseHeaderPNM(header, data);

      case '7':
        return ParseHeaderPAM(header, data);

      case 'F':
        header->is_gray = false;
        return ParseHeaderPFM(header, data);

      case 'f':
        header->is_gray = true;
        return ParseHeaderPFM(header, data);

      default:
        return false;
    }
  }

  // Exposed for testing
  Status ParseUnsigned(size_t* number) {
    if (pos_ == bytes_.size()) {
      return JXL_FAILURE("PNM: reached end before number");
    }
    if (!IsDigit(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected unsigned number");
    }

    *number = 0;
    while (pos_ < bytes_.size() && IsDigit(bytes_[pos_])) {
      const size_t digit = static_cast<size_t>(bytes_[pos_] - '0');
      if (!SafeMul(*number, static_cast<size_t>(10), *number) ||
          !SafeAdd(*number, digit, *number)) {
        return JXL_FAILURE("PNM: unsigned number too large");
      }
      ++pos_;
    }

    return true;
  }

  Status ParseSigned(double* number) {
    if (pos_ == bytes_.size()) {
      return JXL_FAILURE("PNM: reached end before signed");
    }

    if (bytes_[pos_] != '-' && bytes_[pos_] != '+' && !IsDigit(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected signed number");
    }

    // Skip sign
    const bool is_neg = bytes_[pos_] == '-';
    if (is_neg || bytes_[pos_] == '+') {
      ++pos_;
      if (pos_ == bytes_.size()) {
        return JXL_FAILURE("PNM: reached end before digits");
      }
    }

    // Leading digits
    *number = 0.0;
    while (pos_ < bytes_.size() && IsDigit(bytes_[pos_])) {
      *number *= 10;
      *number += bytes_[pos_] - '0';
      ++pos_;
    }

    // Decimal places?
    if (pos_ < bytes_.size() && bytes_[pos_] == '.') {
      ++pos_;
      double place = 0.1;
      while (pos_ < bytes_.size() && IsDigit(bytes_[pos_])) {
        *number += (bytes_[pos_] - '0') * place;
        place *= 0.1;
        ++pos_;
      }
    }

    if (is_neg) *number = -*number;
    return true;
  }

 private:
  static bool IsDigit(const uint8_t c) { return '0' <= c && c <= '9'; }
  static bool IsLineBreak(const uint8_t c) { return c == '\r' || c == '\n'; }
  static bool IsWhitespace(const uint8_t c) {
    return IsLineBreak(c) || c == '\t' || c == ' ';
  }

  Status SkipBlank() {
    if (pos_ == bytes_.size()) {
      return JXL_FAILURE("PNM: reached end before blank");
    }
    const uint8_t c = bytes_[pos_];
    if (c != ' ' && c != '\n') return JXL_FAILURE("PNM: expected blank");
    ++pos_;
    return true;
  }

  Status SkipSingleWhitespace() {
    if (pos_ == bytes_.size()) {
      return JXL_FAILURE("PNM: reached end before whitespace");
    }
    if (!IsWhitespace(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected whitespace");
    }
    ++pos_;
    return true;
  }

  Status SkipWhitespace() {
    if (pos_ == bytes_.size()) {
      return JXL_FAILURE("PNM: reached end before whitespace");
    }
    if (!IsWhitespace(bytes_[pos_]) && bytes_[pos_] != '#') {
      return JXL_FAILURE("PNM: expected whitespace/comment");
    }

    while (pos_ < bytes_.size() && IsWhitespace(bytes_[pos_])) {
      ++pos_;
    }

    // Comment(s)
    while (pos_ != bytes_.size() && bytes_[pos_] == '#') {
      while (pos_ != bytes_.size() && !IsLineBreak(bytes_[pos_])) {
        ++pos_;
      }
      // Newline(s)
      while (pos_ != bytes_.size() && IsLineBreak(bytes_[pos_])) pos_++;
    }

    while (pos_ < bytes_.size() && IsWhitespace(bytes_[pos_])) {
      ++pos_;
    }
    return true;
  }

  Status MatchString(const char* keyword, bool skipws = true) {
    // Index the keyword through string_view: walking a raw const
    // char* would itself be diagnosed by -Wunsafe-buffer-usage.
    const std::string_view kw(keyword);
    size_t ppos = pos_;
    for (size_t i = 0; i < kw.size(); ++i) {
      if (ppos >= bytes_.size()) {
        return JXL_FAILURE("PAM: unexpected end of input");
      }
      if (static_cast<uint8_t>(kw[i]) != bytes_[ppos]) return false;
      ++ppos;
    }
    pos_ = ppos;
    if (skipws) {
      JXL_RETURN_IF_ERROR(SkipWhitespace());
    } else {
      JXL_RETURN_IF_ERROR(SkipSingleWhitespace());
    }
    return true;
  }

  Status ParseHeaderPAM(HeaderPNM* header, Span<const uint8_t>* data) {
    size_t depth = 3;
    size_t max_val = 255;
    JXL_RETURN_IF_ERROR(SkipWhitespace());
    while (!MatchString("ENDHDR", /*skipws=*/false)) {
      if (MatchString("WIDTH")) {
        JXL_RETURN_IF_ERROR(ParseUnsigned(&header->xsize));
        JXL_RETURN_IF_ERROR(SkipWhitespace());
      } else if (MatchString("HEIGHT")) {
        JXL_RETURN_IF_ERROR(ParseUnsigned(&header->ysize));
        JXL_RETURN_IF_ERROR(SkipWhitespace());
      } else if (MatchString("DEPTH")) {
        JXL_RETURN_IF_ERROR(ParseUnsigned(&depth));
        JXL_RETURN_IF_ERROR(SkipWhitespace());
      } else if (MatchString("MAXVAL")) {
        JXL_RETURN_IF_ERROR(ParseUnsigned(&max_val));
        JXL_RETURN_IF_ERROR(SkipWhitespace());
      } else if (MatchString("TUPLTYPE")) {
        if (MatchString("RGB_ALPHA")) {
          header->has_alpha = true;
        } else if (MatchString("RGB")) {
        } else if (MatchString("GRAYSCALE_ALPHA")) {
          header->has_alpha = true;
          header->is_gray = true;
        } else if (MatchString("GRAYSCALE")) {
          header->is_gray = true;
        } else if (MatchString("BLACKANDWHITE_ALPHA")) {
          header->has_alpha = true;
          header->is_gray = true;
          max_val = 1;
        } else if (MatchString("BLACKANDWHITE")) {
          header->is_gray = true;
          max_val = 1;
        } else if (MatchString("Alpha")) {
          header->ec_types.push_back(JXL_CHANNEL_ALPHA);
        } else if (MatchString("Depth")) {
          header->ec_types.push_back(JXL_CHANNEL_DEPTH);
        } else if (MatchString("SpotColor")) {
          header->ec_types.push_back(JXL_CHANNEL_SPOT_COLOR);
        } else if (MatchString("SelectionMask")) {
          header->ec_types.push_back(JXL_CHANNEL_SELECTION_MASK);
        } else if (MatchString("Black")) {
          header->ec_types.push_back(JXL_CHANNEL_BLACK);
        } else if (MatchString("CFA")) {
          header->ec_types.push_back(JXL_CHANNEL_CFA);
        } else if (MatchString("Thermal")) {
          header->ec_types.push_back(JXL_CHANNEL_THERMAL);
        } else if (MatchString("Unknown")) {
          header->ec_types.push_back(JXL_CHANNEL_UNKNOWN);
        } else if (MatchString("Optional")) {
          header->ec_types.push_back(JXL_CHANNEL_OPTIONAL);
        } else {
          return JXL_FAILURE("PAM: unknown TUPLTYPE");
        }
      } else {
        constexpr size_t kMaxHeaderLength = 20;
        // Zero-initialized: byte `len` (<= kMaxHeaderLength) stays 0,
        // so the %s argument is always NUL-terminated.
        char unknown_header[kMaxHeaderLength + 1] = {};
        const size_t len =
            std::min<size_t>(kMaxHeaderLength, bytes_.size() - pos_);
        JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> kw_span,
                             bytes_.subspan(pos_, len));
        memcpy(unknown_header, kw_span.data(), len);
        return JXL_FAILURE("PAM: unknown header keyword: %s", unknown_header);
      }
    }
    size_t num_channels = header->is_gray ? 1 : 3;
    if (header->has_alpha) num_channels++;
    if (num_channels + header->ec_types.size() != depth) {
      return JXL_FAILURE("PAM: bad DEPTH");
    }
    if (max_val == 0 || max_val >= 65536) {
      return JXL_FAILURE("PAM: bad MAXVAL");
    }
    // e.g. When `max_val` is 1 , we want 1 bit:
    header->bits_per_sample = FloorLog2Nonzero(max_val) + 1;
    if ((1u << header->bits_per_sample) - 1 != max_val)
      return JXL_FAILURE("PNM: unsupported MaxVal (expected 2^n - 1)");
    // PAM does not pack bits as in PBM.

    header->floating_point = false;
    header->big_endian = true;
    JXL_ASSIGN_OR_RETURN(*data, bytes_.subspan(pos_));
    return true;
  }

  Status ParseHeaderPNM(HeaderPNM* header, Span<const uint8_t>* data) {
    JXL_RETURN_IF_ERROR(SkipWhitespace());
    JXL_RETURN_IF_ERROR(ParseUnsigned(&header->xsize));

    JXL_RETURN_IF_ERROR(SkipWhitespace());
    JXL_RETURN_IF_ERROR(ParseUnsigned(&header->ysize));

    JXL_RETURN_IF_ERROR(SkipWhitespace());
    size_t max_val;
    JXL_RETURN_IF_ERROR(ParseUnsigned(&max_val));
    if (max_val == 0 || max_val >= 65536) {
      return JXL_FAILURE("PNM: bad MaxVal");
    }
    header->bits_per_sample = FloorLog2Nonzero(max_val) + 1;
    if ((1u << header->bits_per_sample) - 1 != max_val)
      return JXL_FAILURE("PNM: unsupported MaxVal (expected 2^n - 1)");
    header->floating_point = false;
    header->big_endian = true;

    JXL_RETURN_IF_ERROR(SkipSingleWhitespace());

    JXL_ASSIGN_OR_RETURN(*data, bytes_.subspan(pos_));
    return true;
  }

  Status ParseHeaderPFM(HeaderPNM* header, Span<const uint8_t>* data) {
    JXL_RETURN_IF_ERROR(SkipSingleWhitespace());
    JXL_RETURN_IF_ERROR(ParseUnsigned(&header->xsize));

    JXL_RETURN_IF_ERROR(SkipBlank());
    JXL_RETURN_IF_ERROR(ParseUnsigned(&header->ysize));

    JXL_RETURN_IF_ERROR(SkipSingleWhitespace());
    // The scale has no meaning as multiplier, only its sign is used to
    // indicate endianness. All software expects nominal range 0..1.
    double scale;
    JXL_RETURN_IF_ERROR(ParseSigned(&scale));
    if (scale == 0.0) {
      return JXL_FAILURE("PFM: bad scale factor value.");
    } else if (std::abs(scale) != 1.0) {
      JXL_WARNING("PFM: Discarding non-unit scale factor");
    }
    header->big_endian = scale > 0.0;
    header->bits_per_sample = 32;
    header->floating_point = true;

    JXL_RETURN_IF_ERROR(SkipSingleWhitespace());

    JXL_ASSIGN_OR_RETURN(*data, bytes_.subspan(pos_));
    return true;
  }

  const Span<const uint8_t> bytes_;
  size_t pos_ = 0;
};

// Netpbm requires every sample to be in [0, MaxVal]. MaxVal is 2^bits - 1, so
// a sample is out of range iff it has a bit set at or above `bits_per_sample`.
// Samples are big-endian, so for 16-bit storage only the first byte of each
// sample can hold such bits. `data` holds the integer samples to check.
Status VerifySampleRange(const Span<const uint8_t> data,
                         size_t bits_per_sample) {
  // Every value of the storage type is a valid sample.
  if (bits_per_sample == 8 || bits_per_sample == 16) return true;
  const size_t size = data.size();
  // OR the input 8 bytes at a time: byte k of `acc` is then the OR of all
  // bytes at offsets equal to k modulo 8.
  uint64_t acc = 0;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t v;
    JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> chunk, data.subspan(i, 8));
    memcpy(&v, chunk.data(), 8);
    acc |= v;
  }
  uint8_t acc_storage[8];
  memcpy(acc_storage, &acc, 8);
  // Index through Span: direct indexing of the raw array would be
  // diagnosed, while Span's operator[] is part of the audited
  // interface in span.h.
  Span<uint8_t> acc_bytes(acc_storage);
  for (; i < size; ++i) acc_bytes[i % 8] |= data[i];
  const size_t step = bits_per_sample > 8 ? 2 : 1;
  const size_t shift =
      bits_per_sample > 8 ? bits_per_sample - 8 : bits_per_sample;
  uint8_t bits = 0;
  for (size_t k = 0; k < 8; k += step) bits |= acc_bytes[k];
  if (bits >> shift) return JXL_FAILURE("PNM: sample value exceeds MaxVal");
  return true;
}

}  // namespace

struct PNMChunkedInputFrame {
  JxlChunkedFrameInputSource operator()() {
    return JxlChunkedFrameInputSource{
        this,
        METHOD_TO_C_CALLBACK(
            &PNMChunkedInputFrame::GetColorChannelsPixelFormat),
        METHOD_TO_C_CALLBACK(&PNMChunkedInputFrame::GetColorChannelDataAt),
        METHOD_TO_C_CALLBACK(&PNMChunkedInputFrame::GetExtraChannelPixelFormat),
        METHOD_TO_C_CALLBACK(&PNMChunkedInputFrame::GetExtraChannelDataAt),
        METHOD_TO_C_CALLBACK(&PNMChunkedInputFrame::ReleaseCurrentData)};
  }

  void /* NOLINT */ GetColorChannelsPixelFormat(JxlPixelFormat* pixel_format) {
    *pixel_format = format;
  }

  const void* GetColorChannelDataAt(size_t xpos, size_t ypos, size_t xsize,
                                    size_t ysize, size_t* row_offset) {
    const size_t bytes_per_channel =
        DivCeil(dec->header_.bits_per_sample, jxl::kBitsPerByte);
    const size_t num_channels = dec->header_.is_gray ? 1 : 3;
    const size_t bytes_per_pixel = num_channels * bytes_per_channel;
    *row_offset = dec->header_.xsize * bytes_per_pixel;
    const size_t offset = ypos * *row_offset + xpos * bytes_per_pixel;
    // The returned pointer must stay raw (C callback API), but it is
    // produced from a runtime-checked subspan: Init has already
    // validated that data_start_ + the whole raster fits in the file.
    // StatusOr has no public value() in this tree (status.h offers
    // only the rvalue value_()), and this C callback cannot propagate
    // a Status, hence the explicit ok() check plus move-extraction.
    const Span<const uint8_t> file(dec->pnm_.data(), dec->pnm_.size());
    auto rest = file.subspan(dec->data_start_ + offset);
    if (!rest.ok()) return nullptr;
    return std::move(rest).value_().data();
  }

  void GetExtraChannelPixelFormat(size_t ec_index,
                                  JxlPixelFormat* pixel_format) {
    (void)this;
    *pixel_format = {};
    JXL_DEBUG_ABORT("Not implemented");
  }

  const void* GetExtraChannelDataAt(size_t ec_index, size_t xpos, size_t ypos,
                                    size_t xsize, size_t ysize,
                                    size_t* row_offset) {
    (void)this;
    *row_offset = 0;
    JXL_DEBUG_ABORT("Not implemented");
    return nullptr;
  }

  void ReleaseCurrentData(const void* buffer) {}

  JxlPixelFormat format;
  const ChunkedPNMDecoder* dec;
};

StatusOr<ChunkedPNMDecoder> ChunkedPNMDecoder::Init(
    const char* path, const SizeConstraints* constraints) {
  ChunkedPNMDecoder dec;
  JXL_ASSIGN_OR_RETURN(dec.pnm_, MemoryMappedFile::Init(path));
  size_t size = dec.pnm_.size();
  if (size < 2) return JXL_FAILURE("Invalid ppm");
  size_t hdr_buf = std::min<size_t>(size, 10 * 1024);
  Span<const uint8_t> span(dec.pnm_.data(), hdr_buf);
  Parser parser(span);
  HeaderPNM& header = dec.header_;
  Span<const uint8_t> data;
  if (!parser.ParseHeader(&header, &data)) {
    return StatusCode::kGenericError;
  }
  dec.data_start_ = span.size() - data.size();

  if (header.bits_per_sample == 0 || header.bits_per_sample > 16) {
    return JXL_FAILURE("Invalid bits_per_sample");
  }
  if (header.has_alpha || !header.ec_types.empty() || header.floating_point) {
    return JXL_FAILURE("Only PGM and PPM inputs are supported");
  }
  JXL_RETURN_IF_ERROR(
      VerifyDimensions(constraints, header.xsize, header.ysize));

  const size_t bytes_per_channel =
      DivCeil(dec.header_.bits_per_sample, jxl::kBitsPerByte);
  const size_t num_channels = dec.header_.is_gray ? 1 : 3;
  const size_t bytes_per_pixel = num_channels * bytes_per_channel;
  size_t row_size;
  if (!SafeMul(dec.header_.xsize, bytes_per_pixel, row_size)) {
    return JXL_FAILURE("PNM image dimensions are too large");
  }
  size_t required_size;
  if (!SafeMul(header.ysize, row_size, required_size) ||
      !SafeAdd(required_size, dec.data_start_, required_size)) {
    return JXL_FAILURE("PNM image dimensions are too large");
  }
  if (size < required_size) {
    return JXL_FAILURE("PNM file too small");
  }
  JXL_ASSIGN_OR_RETURN(
      const Span<const uint8_t> sample_span,
      Span<const uint8_t>(dec.pnm_.data(), size)
          .subspan(dec.data_start_, required_size - dec.data_start_));
  JXL_RETURN_IF_ERROR(VerifySampleRange(sample_span, header.bits_per_sample));
  return dec;
}

jxl::Status ChunkedPNMDecoder::InitializePPF(const ColorHints& color_hints,
                                             PackedPixelFile* ppf) {
  // PPM specifies that in the raster, the sample values are "nonlinear"
  // (BP.709, with gamma number of 2.2). Deviate from the specification and
  // assume `sRGB` in our implementation.
  JXL_RETURN_IF_ERROR(ApplyColorHints(color_hints, /*color_already_set=*/false,
                                      header_.is_gray, ppf));

  ppf->info.xsize = header_.xsize;
  ppf->info.ysize = header_.ysize;
  ppf->info.bits_per_sample = header_.bits_per_sample;
  ppf->info.exponent_bits_per_sample = 0;
  ppf->info.orientation = JXL_ORIENT_IDENTITY;
  ppf->info.alpha_bits = 0;
  ppf->info.alpha_exponent_bits = 0;
  ppf->info.num_color_channels = (header_.is_gray ? 1 : 3);
  ppf->info.num_extra_channels = 0;

  const JxlDataType data_type =
      header_.bits_per_sample > 8 ? JXL_TYPE_UINT16 : JXL_TYPE_UINT8;
  const JxlPixelFormat format{
      /*num_channels=*/ppf->info.num_color_channels,
      /*data_type=*/data_type,
      /*endianness=*/header_.big_endian ? JXL_BIG_ENDIAN : JXL_LITTLE_ENDIAN,
      /*align=*/0,
  };

  PNMChunkedInputFrame frame;
  frame.format = format;
  frame.dec = this;
  ppf->chunked_frames.emplace_back(header_.xsize, header_.ysize, frame);
  return true;
}

Status DecodeImagePNM(const Span<const uint8_t> bytes,
                      const ColorHints& color_hints, PackedPixelFile* ppf,
                      const SizeConstraints* constraints) {
  Parser parser(bytes);
  HeaderPNM header = {};
  Span<const uint8_t> data;
  if (!parser.ParseHeader(&header, &data)) return false;
  JXL_RETURN_IF_ERROR(
      VerifyDimensions(constraints, header.xsize, header.ysize));

  if (header.bits_per_sample == 0 || header.bits_per_sample > 32) {
    return JXL_FAILURE("PNM: bits_per_sample invalid");
  }

  // PPM specifies that in the raster, the sample values are "nonlinear"
  // (BP.709, with gamma number of 2.2). Deviate from the specification and
  // assume `sRGB` in our implementation.
  JXL_RETURN_IF_ERROR(ApplyColorHints(color_hints, /*color_already_set=*/false,
                                      header.is_gray, ppf));

  ppf->info.xsize = header.xsize;
  ppf->info.ysize = header.ysize;
  if (header.floating_point) {
    ppf->info.bits_per_sample = 32;
    ppf->info.exponent_bits_per_sample = 8;
  } else {
    ppf->info.bits_per_sample = header.bits_per_sample;
    ppf->info.exponent_bits_per_sample = 0;
  }

  ppf->info.orientation = JXL_ORIENT_IDENTITY;

  // No alpha in PNM and PFM
  ppf->info.alpha_bits = (header.has_alpha ? ppf->info.bits_per_sample : 0);
  ppf->info.alpha_exponent_bits = 0;
  ppf->info.num_color_channels = (header.is_gray ? 1 : 3);
  uint32_t num_alpha_channels = (header.has_alpha ? 1 : 0);
  uint32_t num_interleaved_channels =
      ppf->info.num_color_channels + num_alpha_channels;
  ppf->info.num_extra_channels = num_alpha_channels + header.ec_types.size();

  for (auto type : header.ec_types) {
    PackedExtraChannel pec = {};
    pec.ec_info.bits_per_sample = ppf->info.bits_per_sample;
    pec.ec_info.type = type;
    ppf->extra_channels_info.emplace_back(std::move(pec));
  }

  JxlDataType data_type;
  if (header.floating_point) {
    // There's no float16 pnm version.
    data_type = JXL_TYPE_FLOAT;
  } else {
    if (header.bits_per_sample > 8) {
      data_type = JXL_TYPE_UINT16;
    } else {
      data_type = JXL_TYPE_UINT8;
    }
  }

  // No align - pixels are tightly packed.
  constexpr size_t kAlign = 0;
  size_t twidth = PackedImage::BitsPerChannel(data_type) / 8;
  const JxlPixelFormat format{
      /*num_channels=*/num_interleaved_channels,
      /*data_type=*/data_type,
      /*endianness=*/header.big_endian ? JXL_BIG_ENDIAN : JXL_LITTLE_ENDIAN,
      kAlign,
  };
  // EC format is same as color, but 1-channel.
  JxlPixelFormat ec_format = format;
  ec_format.num_channels = 1;
  // Compute required pixel-data size with overflow checks. Without these,
  // a crafted header (large xsize/ysize) wraps the multiplication and lets
  // the size check below pass while the actual memcpy below reads OOB.
  size_t total_channels = num_interleaved_channels + header.ec_types.size();
  size_t required_pnm_size;
  if (!SafeMul(header.xsize, total_channels, required_pnm_size) ||
      !SafeMul(required_pnm_size, twidth, required_pnm_size) ||
      !SafeMul(required_pnm_size, header.ysize, required_pnm_size)) {
    return JXL_FAILURE("PNM image dimensions are too large");
  }
  if (data.size() < required_pnm_size) {
    return JXL_FAILURE("PNM file too small");
  }
  if (!header.floating_point) {
    // Exactly the required bytes: trailing garbage stays allowed.
    JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> samples,
                         data.subspan(0, required_pnm_size));
    JXL_RETURN_IF_ERROR(
        VerifySampleRange(samples, header.bits_per_sample));
  }

  ppf->frames.clear();
  {
    JXL_ASSIGN_OR_RETURN(
        PackedFrame frame,
        PackedFrame::Create(header.xsize, header.ysize, format));
    ppf->frames.emplace_back(std::move(frame));
  }
  auto* frame = &ppf->frames.back();
  std::vector<PackedImage*> ec_images;
  for (size_t i = 0; i < header.ec_types.size(); ++i) {
    JXL_ASSIGN_OR_RETURN(
        PackedImage ec,
        PackedImage::Create(header.xsize, header.ysize, ec_format));
    frame->extra_channels.emplace_back(std::move(ec));
    JXL_DASSERT(frame->extra_channels.back().stride == header.xsize * twidth);
  }
  // Collect the EC pointers only after all insertions: emplace_back
  // may reallocate extra_channels, which would leave pointers taken
  // during the loop dangling (pointing at moved-from images whose
  // pixel buffer is null). The original code avoided this by keeping
  // raw buffer pointers instead of object pointers.
  for (auto& ec : frame->extra_channels) ec_images.emplace_back(&ec);
  JXL_DASSERT(frame->color.stride ==
              header.xsize * num_interleaved_channels * twidth);
  if (ec_images.empty()) {
    const bool flipped_y = (header.bits_per_sample == 32);  // PFMs are flipped
    if (!flipped_y) {
      // When there are no EC and input is not flipped we can copy the
      // whole image at once. With no EC, required_pnm_size is exactly
      // ysize * stride, which was size-checked above.
      JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> pixels,
                           data.subspan(0, header.ysize * frame->color.stride));
      memcpy(frame->color.pixels(), pixels.data(), pixels.size());
    } else {
      // Otherwise copy row-by-row.
      for (size_t y = 0; y < header.ysize; ++y) {
        const size_t y_out = header.ysize - 1 - y;
        JXL_ASSIGN_OR_RETURN(
            const Span<const uint8_t> row,
            data.subspan(y * frame->color.stride, frame->color.stride));
        // pixels(y, x, c) is the audited address computation from
        // packed_image.h (PR #5146); x = c = 0 is the row start.
        memcpy(frame->color.pixels(y_out, 0, 0), row.data(), row.size());
      }
    }
  } else {
    // In case there are EC, we have to deinterleave data pixel-wise.
    JXL_RETURN_IF_ERROR(PackedImage::ValidateDataType(data_type));
    size_t color_stride = twidth * num_interleaved_channels;
    // Total consumption is exactly required_pnm_size, size-checked
    // above, so every subspan below is in range by construction.
    size_t in_pos = 0;
    for (size_t y = 0; y < header.ysize; ++y) {
      for (size_t x = 0; x < header.xsize; ++x) {
        JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> px,
                             data.subspan(in_pos, frame->color.pixel_stride()));
        memcpy(frame->color.pixels(y, x, 0), px.data(), px.size());
        in_pos += color_stride;
        for (auto* ec : ec_images) {
          JXL_ASSIGN_OR_RETURN(const Span<const uint8_t> ec_px,
                               data.subspan(in_pos, twidth));
          memcpy(ec->pixels(y, x, 0), ec_px.data(), ec_px.size());
          in_pos += twidth;
        }
      }
    }
  }
  if (ppf->info.exponent_bits_per_sample == 0) {
    ppf->input_bitdepth.type = JXL_BIT_DEPTH_FROM_CODESTREAM;
  }
  return true;
}

// Exposed for testing.
Status PnmParseSigned(Bytes str, double* v) {
  return Parser(str).ParseSigned(v);
}

Status PnmParseUnsigned(Bytes str, size_t* v) {
  return Parser(str).ParseUnsigned(v);
}

}  // namespace extras
}  // namespace jxl
