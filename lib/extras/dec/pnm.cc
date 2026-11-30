// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/extras/dec/pnm.h"

#include <jxl/codestream_header.h>
#include <jxl/encode.h>
#include <jxl/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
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
  explicit Parser(const Span<const uint8_t> bytes) : bytes_(bytes), pos_(0) {}

  // Sets "data_offset" to the first non-header byte/pixel offset on success.
  Status ParseHeader(HeaderPNM* header, size_t* data_offset) {
    if (Remaining() < 2) return false;
    if (bytes_[pos_] != 'P') return false;
    const uint8_t type = bytes_[pos_ + 1];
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
        return ParseHeaderPNM(header, data_offset);

      case '6':
        header->is_gray = false;
        return ParseHeaderPNM(header, data_offset);

      case '7':
        return ParseHeaderPAM(header, data_offset);

      case 'F':
        header->is_gray = false;
        return ParseHeaderPFM(header, data_offset);

      case 'f':
        header->is_gray = true;
        return ParseHeaderPFM(header, data_offset);

      default:
        return false;
    }
  }

  // Exposed for testing
  Status ParseUnsigned(size_t* number) {
    if (AtEnd()) return JXL_FAILURE("PNM: reached end before number");
    if (!IsDigit(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected unsigned number");
    }

    *number = 0;
    while (!AtEnd() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') {
      const size_t digit = bytes_[pos_] - '0';
      if (!SafeMul(*number, static_cast<size_t>(10), *number) ||
          !SafeAdd(*number, digit, *number)) {
        return JXL_FAILURE("PNM: unsigned number too large");
      }
      ++pos_;
    }

    return true;
  }

  Status ParseSigned(double* number) {
    if (AtEnd()) return JXL_FAILURE("PNM: reached end before signed");

    if (bytes_[pos_] != '-' && bytes_[pos_] != '+' && !IsDigit(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected signed number");
    }

    // Skip sign
    const bool is_neg = bytes_[pos_] == '-';
    if (is_neg || bytes_[pos_] == '+') {
      ++pos_;
      if (AtEnd()) return JXL_FAILURE("PNM: reached end before digits");
    }

    // Leading digits
    *number = 0.0;
    while (!AtEnd() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') {
      *number *= 10;
      *number += bytes_[pos_] - '0';
      ++pos_;
    }

    // Decimal places?
    if (!AtEnd() && bytes_[pos_] == '.') {
      ++pos_;
      double place = 0.1;
      while (!AtEnd() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') {
        *number += (bytes_[pos_] - '0') * place;
        place *= 0.1;
        ++pos_;
      }
    }

    if (is_neg) *number = -*number;
    return true;
  }

 private:
  bool AtEnd() const { return pos_ >= bytes_.size(); }
  size_t Remaining() const { return bytes_.size() - pos_; }

  static bool IsDigit(const uint8_t c) { return '0' <= c && c <= '9'; }
  static bool IsLineBreak(const uint8_t c) { return c == '\r' || c == '\n'; }
  static bool IsWhitespace(const uint8_t c) {
    return IsLineBreak(c) || c == '\t' || c == ' ';
  }

  Status SkipBlank() {
    if (AtEnd()) return JXL_FAILURE("PNM: reached end before blank");
    const uint8_t c = bytes_[pos_];
    if (c != ' ' && c != '\n') return JXL_FAILURE("PNM: expected blank");
    ++pos_;
    return true;
  }

  Status SkipSingleWhitespace() {
    if (AtEnd()) return JXL_FAILURE("PNM: reached end before whitespace");
    if (!IsWhitespace(bytes_[pos_])) {
      return JXL_FAILURE("PNM: expected whitespace");
    }
    ++pos_;
    return true;
  }

  Status SkipWhitespace() {
    if (AtEnd()) return JXL_FAILURE("PNM: reached end before whitespace");
    if (!IsWhitespace(bytes_[pos_]) && bytes_[pos_] != '#') {
      return JXL_FAILURE("PNM: expected whitespace/comment");
    }

    while (!AtEnd() && IsWhitespace(bytes_[pos_])) {
      ++pos_;
    }

    // Comment(s)
    while (!AtEnd() && bytes_[pos_] == '#') {
      while (!AtEnd() && !IsLineBreak(bytes_[pos_])) {
        ++pos_;
      }
      // Newline(s)
      while (!AtEnd() && IsLineBreak(bytes_[pos_])) ++pos_;
    }

    while (!AtEnd() && IsWhitespace(bytes_[pos_])) {
      ++pos_;
    }
    return true;
  }

  template <size_t N>
  Status MatchString(const char (&keyword)[N], bool skipws = true) {
    constexpr size_t kLen = N - 1;
    const Span<const char> kw(keyword, kLen);
    if (Remaining() < kLen) {
      for (size_t i = 0; i < Remaining(); ++i) {
        if (static_cast<uint8_t>(kw[i]) != bytes_[pos_ + i]) return false;
      }
      return JXL_FAILURE("PAM: unexpected end of input");
    }
    for (size_t i = 0; i < kLen; ++i) {
      if (static_cast<uint8_t>(kw[i]) != bytes_[pos_ + i]) return false;
    }
    pos_ += kLen;
    if (skipws) {
      JXL_RETURN_IF_ERROR(SkipWhitespace());
    } else {
      JXL_RETURN_IF_ERROR(SkipSingleWhitespace());
    }
    return true;
  }

  Status ParseHeaderPAM(HeaderPNM* header, size_t* data_offset) {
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
        const size_t len = std::min<size_t>(kMaxHeaderLength, Remaining());
        std::string unknown_header;
        unknown_header.reserve(len);
        for (size_t i = 0; i < len; ++i) {
          unknown_header.push_back(static_cast<char>(bytes_[pos_ + i]));
        }
        return JXL_FAILURE("PAM: unknown header keyword: %s",
                           unknown_header.c_str());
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
    *data_offset = pos_;
    return true;
  }

  Status ParseHeaderPNM(HeaderPNM* header, size_t* data_offset) {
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

    *data_offset = pos_;
    return true;
  }

  Status ParseHeaderPFM(HeaderPNM* header, size_t* data_offset) {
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

    *data_offset = pos_;
    return true;
  }

  const Span<const uint8_t> bytes_;
  size_t pos_;
};

// Netpbm requires every sample to be in [0, MaxVal]. MaxVal is 2^bits - 1, so
// a sample is out of range iff it has a bit set at or above `bits_per_sample`.
// Samples are big-endian, so for 16-bit storage only the first byte of each
// sample can hold such bits. `data` holds integer samples.
Status VerifySampleRange(Span<const uint8_t> data, size_t bits_per_sample) {
  // Every value of the storage type is a valid sample.
  if (bits_per_sample == 8 || bits_per_sample == 16) return true;
  // OR the input 8 bytes at a time: byte k of `acc_bytes` is the OR of all
  // bytes at offsets equal to k modulo 8.
  std::array<uint8_t, 8> acc_bytes = {};
  size_t i = 0;
  for (; data.size() >= 8 && i <= data.size() - 8; i += 8) {
    for (size_t k = 0; k < 8; ++k) {
      acc_bytes[k] |= data[i + k];
    }
  }
  for (; i < data.size(); ++i) acc_bytes[i % 8] |= data[i];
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
    if (xpos > dec->header_.xsize || xsize > dec->header_.xsize - xpos ||
        ypos > dec->header_.ysize || ysize > dec->header_.ysize - ypos) {
      return nullptr;
    }
    const size_t bytes_per_channel =
        DivCeil(dec->header_.bits_per_sample, jxl::kBitsPerByte);
    const size_t num_channels = dec->header_.is_gray ? 1 : 3;
    const size_t bytes_per_pixel = num_channels * bytes_per_channel;
    *row_offset = dec->header_.xsize * bytes_per_pixel;
    size_t row_off = 0;
    size_t col_off = 0;
    size_t total_off = 0;
    if (!SafeMul(ypos, *row_offset, row_off) ||
        !SafeMul(xpos, bytes_per_pixel, col_off) ||
        !SafeAdd(row_off, col_off, total_off) ||
        !SafeAdd(total_off, dec->data_start_, total_off)) {
      return nullptr;
    }
    const Span<const uint8_t> file_span(dec->pnm_.data(), dec->pnm_.size());
    auto sub = file_span.subspan(total_off);
    if (!sub.ok()) {
      return nullptr;
    }
    return std::move(sub).value_().data();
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
  const Span<const uint8_t> file_span(dec.pnm_.data(), size);
  size_t hdr_buf = std::min<size_t>(size, 10 * 1024);
  JXL_ASSIGN_OR_RETURN(Span<const uint8_t> hdr_span,
                       file_span.subspan(0, hdr_buf));
  Parser parser(hdr_span);
  HeaderPNM& header = dec.header_;
  if (!parser.ParseHeader(&header, &dec.data_start_)) {
    return StatusCode::kGenericError;
  }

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
  size_t pixel_bytes;
  size_t required_size;
  if (!SafeMul(header.ysize, row_size, pixel_bytes) ||
      !SafeAdd(pixel_bytes, dec.data_start_, required_size)) {
    return JXL_FAILURE("PNM image dimensions are too large");
  }
  if (size < required_size) {
    return JXL_FAILURE("PNM file too small");
  }
  JXL_ASSIGN_OR_RETURN(Span<const uint8_t> pixel_data,
                       file_span.subspan(dec.data_start_, pixel_bytes));
  JXL_RETURN_IF_ERROR(VerifySampleRange(pixel_data, header.bits_per_sample));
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
  size_t data_offset = 0;
  if (!parser.ParseHeader(&header, &data_offset)) return false;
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
  // the size check below pass while the copy below reads OOB.
  size_t total_channels = num_interleaved_channels + header.ec_types.size();
  size_t required_pnm_size;
  if (!SafeMul(header.xsize, total_channels, required_pnm_size) ||
      !SafeMul(required_pnm_size, twidth, required_pnm_size) ||
      !SafeMul(required_pnm_size, header.ysize, required_pnm_size)) {
    return JXL_FAILURE("PNM image dimensions are too large");
  }
  if (bytes.size() - data_offset < required_pnm_size) {
    return JXL_FAILURE("PNM file too small");
  }
  JXL_ASSIGN_OR_RETURN(Span<const uint8_t> pixel_data,
                       bytes.subspan(data_offset, required_pnm_size));
  if (!header.floating_point) {
    JXL_RETURN_IF_ERROR(VerifySampleRange(pixel_data, header.bits_per_sample));
  }

  ppf->frames.clear();
  {
    JXL_ASSIGN_OR_RETURN(
        PackedFrame frame,
        PackedFrame::Create(header.xsize, header.ysize, format));
    ppf->frames.emplace_back(std::move(frame));
  }
  auto* frame = &ppf->frames.back();
  Span<uint8_t> out_span(reinterpret_cast<uint8_t*>(frame->color.pixels()),
                         frame->color.pixels_size);
  std::vector<Span<uint8_t>> ec_out;
  for (size_t i = 0; i < header.ec_types.size(); ++i) {
    JXL_ASSIGN_OR_RETURN(
        PackedImage ec,
        PackedImage::Create(header.xsize, header.ysize, ec_format));
    frame->extra_channels.emplace_back(std::move(ec));
    ec_out.emplace_back(
        reinterpret_cast<uint8_t*>(frame->extra_channels.back().pixels()),
        frame->extra_channels.back().pixels_size);
    JXL_DASSERT(frame->extra_channels.back().stride == header.xsize * twidth);
  }
  JXL_DASSERT(frame->color.stride ==
              header.xsize * num_interleaved_channels * twidth);
  if (ec_out.empty()) {
    const bool flipped_y = (header.bits_per_sample == 32);  // PFMs are flipped
    if (!flipped_y) {
      // When there are no EC and input is not flipped we can copy the whole
      // image at once.
      const size_t total_bytes = frame->color.pixels_size;
      JXL_ASSIGN_OR_RETURN(Span<const uint8_t> src,
                           pixel_data.subspan(0, total_bytes));
      JXL_ASSIGN_OR_RETURN(Span<uint8_t> dst, out_span.subspan(0, total_bytes));
      std::copy(src.begin(), src.end(), dst.begin());
    } else {
      // Otherwise copy row-by-row.
      for (size_t y = 0; y < header.ysize; ++y) {
        size_t y_out = header.ysize - 1 - y;
        JXL_ASSIGN_OR_RETURN(
            Span<const uint8_t> row_in,
            pixel_data.subspan(y * frame->color.stride, frame->color.stride));
        JXL_ASSIGN_OR_RETURN(
            Span<uint8_t> row_out,
            out_span.subspan(y_out * frame->color.stride, frame->color.stride));
        std::copy(row_in.begin(), row_in.end(), row_out.begin());
      }
    }
  } else {
    // In case there are EC, we have to deinterleave data pixel-wise.
    JXL_RETURN_IF_ERROR(PackedImage::ValidateDataType(data_type));
    const size_t pixel_stride = frame->color.pixel_stride();
    size_t in_offset = 0;
    size_t out_offset = 0;
    size_t ec_offset = 0;
    for (size_t y = 0; y < header.ysize; ++y) {
      for (size_t x = 0; x < header.xsize; ++x) {
        JXL_ASSIGN_OR_RETURN(Span<const uint8_t> color_in,
                             pixel_data.subspan(in_offset, pixel_stride));
        JXL_ASSIGN_OR_RETURN(Span<uint8_t> color_out,
                             out_span.subspan(out_offset, pixel_stride));
        std::copy(color_in.begin(), color_in.end(), color_out.begin());
        out_offset += pixel_stride;
        in_offset += pixel_stride;
        for (Span<uint8_t>& ec_span : ec_out) {
          JXL_ASSIGN_OR_RETURN(Span<const uint8_t> ec_in,
                               pixel_data.subspan(in_offset, twidth));
          JXL_ASSIGN_OR_RETURN(Span<uint8_t> ec_dst,
                               ec_span.subspan(ec_offset, twidth));
          std::copy(ec_in.begin(), ec_in.end(), ec_dst.begin());
          in_offset += twidth;
        }
        ec_offset += twidth;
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
