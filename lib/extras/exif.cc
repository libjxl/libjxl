// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/extras/exif.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/base/byte_cursor.h"
#include "lib/jxl/base/exif.h"

namespace jxl {

void ResetExifOrientation(std::vector<uint8_t>& exif) {
  bool bigendian;
  if (!IsExif(exif, &bigendian)) return;
  // Shares the IFD scan with the reader so both apply identical bounds.
  const size_t pos = FindExifTagPosition(exif, kExifOrientationTag);
  if (pos == 0) return;
  MutableByteCursor cursor = MakeMutableByteCursor(exif);
  if (!cursor.Seek(pos)) return;
  uint16_t type = 0;
  uint32_t count = 0;
  if (!cursor.ReadU16(bigendian, &type)) return;
  if (!cursor.ReadU32(bigendian, &count)) return;
  if (type == 3 && count == 1) {
    // A truncated value field leaves Exif unchanged.
    if (!cursor.WriteU16At(cursor.pos(), bigendian, 1)) return;
  }
}

}  // namespace jxl
