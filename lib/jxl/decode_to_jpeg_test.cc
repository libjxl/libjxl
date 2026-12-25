// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/decode_to_jpeg.h"

#include <jxl/decode.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "lib/jxl/common.h"  // JPEGXL_ENABLE_TRANSCODE_JPEG
#include "lib/jxl/jpeg/jpeg_data.h"
#include "lib/jxl/testing.h"

namespace jxl {
namespace {

#if JPEGXL_ENABLE_TRANSCODE_JPEG

TEST(DecodeToJpegTest, SetExifRejectsTooShortInput) {
  const uint8_t dummy[4] = {0, 0, 0, 0};
  for (size_t size = 0; size < 4; ++size) {
    jpeg::JPEGData jpeg_data;
    jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
    // Matches the pre-fix size check that underflowed `size - 4`.
    jpeg_data.app_data.emplace_back(size + 3 + sizeof(jpeg::kExifTag) - 4, 0);
    EXPECT_EQ(JXL_DEC_ERROR,
              JxlToJpegDecoder::SetExif(dummy, size, &jpeg_data));
  }
  jpeg::JPEGData jpeg_data;
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kExifTag), 0);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetExif(nullptr, 0, &jpeg_data));
}

TEST(DecodeToJpegTest, SetExifAcceptsEmptyPayloadAfterHeader) {
  const uint8_t tiff_header[4] = {0, 0, 0, 0};
  jpeg::JPEGData jpeg_data;
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kExifTag), 0);
  jpeg_data.app_data[0][1] = 0x00;
  jpeg_data.app_data[0][2] = 0x08;

  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::SetExif(tiff_header, sizeof(tiff_header),
                                      &jpeg_data));
  EXPECT_EQ(jpeg::kApp1, jpeg_data.app_data[0][0]);
  EXPECT_EQ(0x00u, jpeg_data.app_data[0][1]);
  EXPECT_EQ(0x08u, jpeg_data.app_data[0][2]);
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3, jpeg::kExifTag,
                      sizeof(jpeg::kExifTag)));
}

TEST(DecodeToJpegTest, SetExifCopiesPayloadAndRejectsMismatch) {
  const std::vector<uint8_t> box = {0, 0, 0, 0, 'M', 'M', 0x00, 0x2A};
  jpeg::JPEGData jpeg_data;
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kExifTag) + 4, 0);

  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::SetExif(box.data(), box.size(), &jpeg_data));
  EXPECT_EQ(jpeg::kApp1, jpeg_data.app_data[0][0]);
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3, jpeg::kExifTag,
                      sizeof(jpeg::kExifTag)));
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3 + sizeof(jpeg::kExifTag),
                      box.data() + 4, 4));

  // Mismatched length.
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetExif(box.data(), box.size() - 1, &jpeg_data));
  // Null pointer with non-zero length.
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetExif(nullptr, box.size(), &jpeg_data));
  // Null jpeg_data.
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetExif(box.data(), box.size(), nullptr));
}

TEST(DecodeToJpegTest, SetXmpHandlesEmptyPayloadWithNullPointer) {
  jpeg::JPEGData jpeg_data;
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kXMP);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kXMPTag), 0);
  jpeg_data.app_data[0][1] = 0x00;
  jpeg_data.app_data[0][2] = 0x1F;

  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::SetXmp(nullptr, 0, &jpeg_data));
  EXPECT_EQ(jpeg::kApp1, jpeg_data.app_data[0][0]);
  EXPECT_EQ(0x00u, jpeg_data.app_data[0][1]);
  EXPECT_EQ(0x1Fu, jpeg_data.app_data[0][2]);
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3, jpeg::kXMPTag,
                      sizeof(jpeg::kXMPTag)));
}

TEST(DecodeToJpegTest, SetXmpCopiesPayloadAndRejectsInvalid) {
  const std::vector<uint8_t> payload = {'<', 'x', '/', '>'};
  jpeg::JPEGData jpeg_data;
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kXMP);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kXMPTag) + payload.size(),
                                  0);

  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::SetXmp(payload.data(), payload.size(),
                                     &jpeg_data));
  EXPECT_EQ(jpeg::kApp1, jpeg_data.app_data[0][0]);
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3, jpeg::kXMPTag,
                      sizeof(jpeg::kXMPTag)));
  EXPECT_EQ(0, memcmp(jpeg_data.app_data[0].data() + 3 + sizeof(jpeg::kXMPTag),
                      payload.data(), payload.size()));

  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetXmp(payload.data(), payload.size() - 1,
                                     &jpeg_data));
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetXmp(nullptr, payload.size(), &jpeg_data));
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetXmp(payload.data(), payload.size(), nullptr));

  // Mismatched app_data / app_marker_type vector lengths.
  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kUnknown);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::SetXmp(payload.data(), payload.size(),
                                     &jpeg_data));
}

TEST(DecodeToJpegTest, ExifAndXmlBoxContentSize) {
  jpeg::JPEGData jpeg_data;
  size_t size = 0;
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::ExifBoxContentSize(jpeg_data, &size));
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::XmlBoxContentSize(jpeg_data, &size));

  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kExifTag) + 5, 0);
  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::ExifBoxContentSize(jpeg_data, &size));
  EXPECT_EQ(9u, size);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::ExifBoxContentSize(jpeg_data, nullptr));
  EXPECT_EQ(1u, JxlToJpegDecoder::NumExifMarkers(jpeg_data));

  jpeg_data.app_marker_type.push_back(jpeg::AppMarkerType::kXMP);
  jpeg_data.app_data.emplace_back(3 + sizeof(jpeg::kXMPTag) + 7, 0);
  EXPECT_EQ(JXL_DEC_SUCCESS,
            JxlToJpegDecoder::XmlBoxContentSize(jpeg_data, &size));
  EXPECT_EQ(7u, size);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::XmlBoxContentSize(jpeg_data, nullptr));
  EXPECT_EQ(1u, JxlToJpegDecoder::NumXmpMarkers(jpeg_data));

  // Too-short markers are rejected.
  jpeg::JPEGData short_data;
  short_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  short_data.app_data.emplace_back(2, 0);
  short_data.app_marker_type.push_back(jpeg::AppMarkerType::kXMP);
  short_data.app_data.emplace_back(2, 0);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::ExifBoxContentSize(short_data, &size));
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::XmlBoxContentSize(short_data, &size));

  // Mismatched vector sizes are rejected safely.
  short_data.app_marker_type.push_back(jpeg::AppMarkerType::kExif);
  EXPECT_EQ(JXL_DEC_ERROR,
            JxlToJpegDecoder::ExifBoxContentSize(short_data, &size));
  EXPECT_EQ(1u, JxlToJpegDecoder::NumExifMarkers(short_data));
}

TEST(DecodeToJpegTest, StartBoxResetsBoxUntilEofAndSize) {
  const uint8_t data[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

  JxlToJpegDecoder dec;
  dec.StartBox(/*box_until_eof=*/true, 0);
  dec.StartBox(/*box_until_eof=*/false, 4);
  const uint8_t* next_in = data;
  size_t avail_in = sizeof(data);
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(&next_in, &avail_in));
  EXPECT_EQ(4u, static_cast<size_t>(next_in - data));
  EXPECT_EQ(6u, avail_in);

  // Switching back to unbounded consumes all available bytes.
  dec.StartBox(/*box_until_eof=*/true, 0);
  next_in = data;
  avail_in = sizeof(data);
  EXPECT_EQ(JXL_DEC_NEED_MORE_INPUT, dec.Process(&next_in, &avail_in));
  EXPECT_EQ(sizeof(data), static_cast<size_t>(next_in - data));
  EXPECT_EQ(0u, avail_in);
}

TEST(DecodeToJpegTest, ProcessValidatesArgsAndStreamsChunks) {
  JxlToJpegDecoder dec;
  const uint8_t data[6] = {0xFF, 0x00, 0x01, 0x02, 0x03, 0x04};
  const uint8_t* next_in = data;
  size_t avail_in = sizeof(data);

  // Outside a box.
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(&next_in, &avail_in));

  dec.StartBox(/*box_until_eof=*/false, 4);
  // Null argument checks.
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(nullptr, &avail_in));
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(&next_in, nullptr));
  const uint8_t* null_in = nullptr;
  size_t nonzero_avail = 4;
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(&null_in, &nonzero_avail));

  // Empty chunk with null pointer is safe.
  size_t zero_avail = 0;
  EXPECT_EQ(JXL_DEC_NEED_MORE_INPUT, dec.Process(&null_in, &zero_avail));

  // Stream 2 bytes, then the remaining 2 bytes of a 4-byte box.
  next_in = data;
  avail_in = 2;
  EXPECT_EQ(JXL_DEC_NEED_MORE_INPUT, dec.Process(&next_in, &avail_in));
  EXPECT_EQ(2u, static_cast<size_t>(next_in - data));
  EXPECT_EQ(0u, avail_in);

  next_in = data + 2;
  avail_in = 4;
  EXPECT_EQ(JXL_DEC_ERROR, dec.Process(&next_in, &avail_in));
  EXPECT_EQ(4u, static_cast<size_t>(next_in - data));
  EXPECT_EQ(2u, avail_in);
}

TEST(DecodeToJpegTest, SetOutputBufferRejectsNullWithNonZeroSizeAndDuplicate) {
  JxlToJpegDecoder dec;
  EXPECT_EQ(JXL_DEC_ERROR, dec.SetOutputBuffer(nullptr, 16));
  EXPECT_FALSE(dec.IsOutputSet());

  uint8_t buf[16] = {};
  EXPECT_EQ(JXL_DEC_SUCCESS, dec.SetOutputBuffer(buf, sizeof(buf)));
  EXPECT_TRUE(dec.IsOutputSet());
  EXPECT_EQ(JXL_DEC_ERROR, dec.SetOutputBuffer(buf, sizeof(buf)));
  EXPECT_EQ(sizeof(buf), dec.ReleaseOutputBuffer());
  EXPECT_FALSE(dec.IsOutputSet());
  EXPECT_EQ(JXL_DEC_SUCCESS, dec.SetOutputBuffer(buf, sizeof(buf)));
}

#endif  // JPEGXL_ENABLE_TRANSCODE_JPEG

}  // namespace
}  // namespace jxl
