// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#ifndef LIB_JXL_BASE_EXIF_H_
#define LIB_JXL_BASE_EXIF_H_

// Basic parsing of Exif (just enough for the render-impacting things
// like orientation)

#include <jxl/codestream_header.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/base/byte_cursor.h"
#include "lib/jxl/base/compiler_specific.h"

namespace jxl {

constexpr uint16_t kExifOrientationTag = 274;

// Size of the TIFF header: byte order mark (4 bytes) and IFD offset (4 bytes).
constexpr size_t kExifTiffHeaderSize = 8;

// TIFF byte-order signatures, read as little-endian 32-bit words.
constexpr uint32_t kExifBigEndianSignature = 0x2A004D4D;     // "MM\0*"
constexpr uint32_t kExifLittleEndianSignature = 0x002A4949;  // "II*\0"

// Size of one IFD entry in bytes.
constexpr size_t kExifIfdEntrySize = 12;

// Checks if a blob looks like Exif, and if so, sets bigendian
// according to the tiff endianness
JXL_INLINE bool IsExif(const std::vector<uint8_t>& exif, bool* bigendian) {
  if (exif.size() < 12) return false;  // not enough bytes for a valid exif blob
  ByteCursor cursor = MakeByteCursor(exif);
  uint32_t signature = 0;
  if (!cursor.ReadLE32(&signature)) return false;
  if (signature == kExifBigEndianSignature) {
    *bigendian = true;
    return true;
  } else if (signature == kExifLittleEndianSignature) {
    *bigendian = false;
    return true;
  }
  return false;  // not a valid tiff header
}

// Locates IFD0 and reads its entry count. On success the cursor is positioned
// at the first IFD entry. Returns false for malformed or truncated input.
JXL_INLINE bool SeekToExifIfd0(ByteCursor* cursor, bool bigendian,
                               uint16_t* nb_tags) {
  if (!cursor->Seek(4)) return false;
  uint32_t offset = 0;
  if (!cursor->ReadU32(bigendian, &offset)) return false;
  // The IFD cannot overlap the TIFF header.
  if (offset < kExifTiffHeaderSize) return false;
  // Legacy minimum-size check, kept verbatim: the blob must hold at least
  // offset + 14 bytes (the 2-byte entry count plus 12 more bytes).
  if (cursor->size() < 12 + static_cast<uint64_t>(offset) + 2) return false;
  if (!cursor->Seek(offset)) return false;
  return cursor->ReadU16(bigendian, nb_tags);
}

// Finds the position of an Exif tag, or 0 if it is not found. The returned
// position is the offset of the type field of the matching IFD entry.
JXL_INLINE size_t FindExifTagPosition(const std::vector<uint8_t>& exif,
                                      uint16_t tagname) {
  bool bigendian;
  if (!IsExif(exif, &bigendian)) return 0;
  ByteCursor cursor = MakeByteCursor(exif);
  uint16_t nb_tags = 0;
  if (!SeekToExifIfd0(&cursor, bigendian, &nb_tags)) return 0;
  while (nb_tags > 0) {
    // An entry is 12 bytes; historically one extra byte of slack is required.
    if (cursor.remaining() <= kExifIfdEntrySize) return 0;
    uint16_t tag = 0;
    if (!cursor.ReadU16(bigendian, &tag)) return 0;
    if (tag == tagname) return cursor.pos();
    if (!cursor.Skip(kExifIfdEntrySize - 2)) return 0;
    nb_tags--;
  }
  return 0;
}

// Reads the value of an Exif orientation entry whose type field starts at
// o_pos. Returns false if the entry is truncated or does not encode a valid
// orientation (type SHORT, count 1, value 1..8).
JXL_INLINE bool ReadExifOrientationValue(const std::vector<uint8_t>& exif,
                                         bool bigendian, size_t o_pos,
                                         uint16_t* value) {
  ByteCursor cursor = MakeByteCursor(exif);
  if (!cursor.Seek(o_pos)) return false;
  uint16_t type = 0;
  uint32_t count = 0;
  uint16_t v = 0;
  if (!cursor.ReadU16(bigendian, &type)) return false;
  if (!cursor.ReadU32(bigendian, &count)) return false;
  if (!cursor.ReadU16(bigendian, &v)) return false;
  if (type != 3 || count != 1 || v < 1 || v > 8) return false;
  *value = v;
  return true;
}

// TODO(jon): tag 1 can be used to represent Adobe RGB 1998 if it has value
// "R03"
// TODO(jon): set intrinsic dimensions according to
// https://discourse.wicg.io/t/proposal-exif-image-resolution-auto-and-from-image/4326/24
// Parses the Exif data just enough to extract any render-impacting info.
// If the Exif data is invalid or could not be parsed, then it is treated
// as a no-op.
JXL_INLINE void InterpretExif(const std::vector<uint8_t>& exif,
                              JxlOrientation* orientation) {
  bool bigendian;
  if (!IsExif(exif, &bigendian)) return;
  size_t o_pos = FindExifTagPosition(exif, kExifOrientationTag);
  if (o_pos) {
    uint16_t value = 0;
    if (ReadExifOrientationValue(exif, bigendian, o_pos, &value)) {
      *orientation = static_cast<JxlOrientation>(value);
    }
  }
}

}  // namespace jxl

#endif  // LIB_JXL_BASE_EXIF_H_
