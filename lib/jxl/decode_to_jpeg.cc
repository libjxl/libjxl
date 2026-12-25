// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/decode_to_jpeg.h"

#include <jxl/decode.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/common.h"  // JPEGXL_ENABLE_TRANSCODE_JPEG
#include "lib/jxl/jpeg/dec_jpeg_data.h"
#include "lib/jxl/jpeg/jpeg_data.h"

namespace jxl {

#if JPEGXL_ENABLE_TRANSCODE_JPEG

namespace {

void CopySpan(Bytes src, Span<uint8_t> dst) {
  JXL_DASSERT(src.size() == dst.size());
  if (!src.empty()) {
    memcpy(dst.data(), src.data(), src.size());
  }
}

Status AdvanceInput(Bytes input, size_t count, const uint8_t** next_in,
                    size_t* avail_in, Bytes* consumed) {
  if (count == 0) {
    *consumed = Bytes();
    return true;
  }
  JXL_ASSIGN_OR_RETURN(*consumed, input.subspan(0, count));
  JXL_ASSIGN_OR_RETURN(Bytes remaining, input.subspan(count));
  *next_in = remaining.data();
  *avail_in = remaining.size();
  return true;
}

Status SetMetadataMarker(Bytes tag, Bytes payload, uint8_t marker_byte,
                         jpeg::AppMarkerType marker_type,
                         jpeg::JPEGData* jpeg_data) {
  if (jpeg_data == nullptr ||
      jpeg_data->app_data.size() != jpeg_data->app_marker_type.size()) {
    return JXL_FAILURE("Invalid JPEGData for metadata marker");
  }
  const size_t header_size = 3 + tag.size();
  for (size_t i = 0; i < jpeg_data->app_data.size(); ++i) {
    if (jpeg_data->app_marker_type[i] == marker_type) {
      Span<uint8_t> app(jpeg_data->app_data[i].data(),
                        jpeg_data->app_data[i].size());
      if (app.size() < header_size ||
          app.size() - header_size != payload.size()) {
        return JXL_FAILURE("Metadata size does not match APP marker");
      }
      JXL_ASSIGN_OR_RETURN(Span<uint8_t> tag_dst, app.subspan(3, tag.size()));
      JXL_ASSIGN_OR_RETURN(Span<uint8_t> payload_dst,
                           app.subspan(header_size, payload.size()));
      app[0] = marker_byte;
      // The second and third byte are already filled in correctly.
      CopySpan(tag, tag_dst);
      CopySpan(payload, payload_dst);
      return true;
    }
  }
  return JXL_FAILURE("Metadata APP marker not found");
}

Status SetExifImpl(const uint8_t* data, size_t size,
                   jpeg::JPEGData* jpeg_data) {
  if (data == nullptr && size > 0) {
    return JXL_FAILURE("Null Exif data with non-zero size");
  }
  // The first 4 bytes are the TIFF header from the box contents, and are not
  // included in the JPEG.
  JXL_ASSIGN_OR_RETURN(Bytes payload, Bytes(data, size).subspan(4));
  return SetMetadataMarker(Bytes(jpeg::kExifTag), payload, jpeg::kApp1,
                           jpeg::AppMarkerType::kExif, jpeg_data);
}

Status SetXmpImpl(const uint8_t* data, size_t size, jpeg::JPEGData* jpeg_data) {
  if (data == nullptr && size > 0) {
    return JXL_FAILURE("Null XMP data with non-zero size");
  }
  return SetMetadataMarker(Bytes(jpeg::kXMPTag), Bytes(data, size), jpeg::kApp1,
                           jpeg::AppMarkerType::kXMP, jpeg_data);
}

}  // namespace

JxlDecoderStatus JxlToJpegDecoder::Process(const uint8_t** next_in,
                                           size_t* avail_in) {
  if (!inside_box_) {
    JXL_WARNING(
        "processing of JPEG reconstruction data outside JPEG reconstruction "
        "box");
    return JXL_DEC_ERROR;
  }
  if (next_in == nullptr || avail_in == nullptr ||
      (*next_in == nullptr && *avail_in > 0)) {
    return JXL_DEC_ERROR;
  }
  Bytes input(*next_in, *avail_in);
  Bytes to_decode;
  if (box_until_eof_) {
    // Until EOF means consume all data.
    if (!AdvanceInput(input, input.size(), next_in, avail_in, &to_decode)) {
      return JXL_DEC_ERROR;
    }
  } else {
    if (buffer_.size() > box_size_) {
      JXL_WARNING("JPEG reconstruction buffer exceeds expected box size");
      return JXL_DEC_ERROR;
    }
    // Defined size means consume min(available, needed).
    size_t avail_recon_in =
        std::min<size_t>(input.size(), box_size_ - buffer_.size());
    if (!AdvanceInput(input, avail_recon_in, next_in, avail_in, &to_decode)) {
      return JXL_DEC_ERROR;
    }
  }
  bool old_data_exists = !buffer_.empty();
  if (old_data_exists) {
    // Append incoming data to buffer if we already had data in the buffer.
    to_decode.AppendTo(buffer_);
    to_decode = Bytes(buffer_.data(), buffer_.size());
  }
  if (!box_until_eof_ && to_decode.size() > box_size_) {
    JXL_WARNING("JPEG reconstruction data to decode larger than expected");
    return JXL_DEC_ERROR;
  }
  if (box_until_eof_ || to_decode.size() == box_size_) {
    // If undefined size, or the right size, try to decode.
    jpeg_data_ = make_unique<jpeg::JPEGData>();
    const auto status = jpeg::DecodeJPEGData(to_decode, jpeg_data_.get());
    if (status.IsFatalError()) return JXL_DEC_ERROR;
    if (status) {
      // Successful decoding, emit event after updating state to track that we
      // are no longer parsing JPEG reconstruction data.
      inside_box_ = false;
      return JXL_DEC_JPEG_RECONSTRUCTION;
    }
    if (box_until_eof_) {
      // Unsuccessful decoding and undefined size, assume incomplete data. Copy
      // the data if we haven't already.
      if (!old_data_exists) {
        to_decode.AppendTo(buffer_);
      }
    } else {
      // Unsuccessful decoding of correct amount of data, assume error.
      return JXL_DEC_ERROR;
    }
  } else {
    // Not enough data, copy the data if we haven't already.
    if (!old_data_exists) {
      to_decode.AppendTo(buffer_);
    }
  }
  return JXL_DEC_NEED_MORE_INPUT;
}

size_t JxlToJpegDecoder::NumExifMarkers(const jpeg::JPEGData& jpeg_data) {
  const size_t n =
      std::min(jpeg_data.app_data.size(), jpeg_data.app_marker_type.size());
  size_t num = 0;
  for (size_t i = 0; i < n; ++i) {
    if (jpeg_data.app_marker_type[i] == jxl::jpeg::AppMarkerType::kExif) {
      num++;
    }
  }
  return num;
}

size_t JxlToJpegDecoder::NumXmpMarkers(const jpeg::JPEGData& jpeg_data) {
  const size_t n =
      std::min(jpeg_data.app_data.size(), jpeg_data.app_marker_type.size());
  size_t num = 0;
  for (size_t i = 0; i < n; ++i) {
    if (jpeg_data.app_marker_type[i] == jxl::jpeg::AppMarkerType::kXMP) {
      num++;
    }
  }
  return num;
}

JxlDecoderStatus JxlToJpegDecoder::ExifBoxContentSize(
    const jpeg::JPEGData& jpeg_data, size_t* size) {
  if (size == nullptr ||
      jpeg_data.app_data.size() != jpeg_data.app_marker_type.size()) {
    return JXL_DEC_ERROR;
  }
  for (size_t i = 0; i < jpeg_data.app_data.size(); ++i) {
    if (jpeg_data.app_marker_type[i] == jxl::jpeg::AppMarkerType::kExif) {
      if (jpeg_data.app_data[i].size() < 3 + sizeof(jpeg::kExifTag)) {
        // too small for app marker header
        return JXL_DEC_ERROR;
      }
      // The first 4 bytes are the TIFF header from the box contents, and are
      // not included in the JPEG
      *size = jpeg_data.app_data[i].size() + 4 - 3 - sizeof(jpeg::kExifTag);
      return JXL_DEC_SUCCESS;
    }
  }
  return JXL_DEC_ERROR;
}

JxlDecoderStatus JxlToJpegDecoder::XmlBoxContentSize(
    const jpeg::JPEGData& jpeg_data, size_t* size) {
  if (size == nullptr ||
      jpeg_data.app_data.size() != jpeg_data.app_marker_type.size()) {
    return JXL_DEC_ERROR;
  }
  for (size_t i = 0; i < jpeg_data.app_data.size(); ++i) {
    if (jpeg_data.app_marker_type[i] == jxl::jpeg::AppMarkerType::kXMP) {
      if (jpeg_data.app_data[i].size() < 3 + sizeof(jpeg::kXMPTag)) {
        // too small for app marker header
        return JXL_DEC_ERROR;
      }
      *size = jpeg_data.app_data[i].size() - 3 - sizeof(jpeg::kXMPTag);
      return JXL_DEC_SUCCESS;
    }
  }
  return JXL_DEC_ERROR;
}

JxlDecoderStatus JxlToJpegDecoder::SetExif(const uint8_t* data, size_t size,
                                           jpeg::JPEGData* jpeg_data) {
  return SetExifImpl(data, size, jpeg_data) ? JXL_DEC_SUCCESS : JXL_DEC_ERROR;
}

JxlDecoderStatus JxlToJpegDecoder::SetXmp(const uint8_t* data, size_t size,
                                          jpeg::JPEGData* jpeg_data) {
  return SetXmpImpl(data, size, jpeg_data) ? JXL_DEC_SUCCESS : JXL_DEC_ERROR;
}

#endif  // JPEGXL_ENABLE_TRANSCODE_JPEG

}  // namespace jxl
