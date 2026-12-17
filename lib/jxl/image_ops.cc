// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/image_ops.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstring>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/frame_dimensions.h"
#include "lib/jxl/image.h"

namespace jxl {

namespace {

size_t SafeDivCeil(size_t a, size_t b) {
  JXL_DASSERT(b > 0);
  if (a == 0) return 0;
  return 1 + (a - 1) / b;
}

}  // namespace

Status PadImageToBlockMultipleInPlace(Image3F* JXL_RESTRICT in,
                                      size_t block_dim) {
  if (in == nullptr) {
    return JXL_FAILURE("PadImageToBlockMultipleInPlace: null image");
  }
  if (block_dim == 0) {
    return JXL_FAILURE("PadImageToBlockMultipleInPlace: zero block_dim");
  }
  const size_t xsize_orig = in->xsize();
  const size_t ysize_orig = in->ysize();
  size_t xsize;
  size_t ysize;
  if (!SafeRoundUpTo(xsize_orig, block_dim, xsize) ||
      !SafeRoundUpTo(ysize_orig, block_dim, ysize)) {
    return JXL_FAILURE("PadImageToBlockMultipleInPlace: dimension overflow");
  }
  if (xsize_orig == 0 || ysize_orig == 0) {
    if (xsize == xsize_orig && ysize == ysize_orig) {
      return true;
    }
    return JXL_FAILURE("PadImageToBlockMultipleInPlace: cannot pad empty axis");
  }
  // Expands image size to the originally-allocated size.
  JXL_RETURN_IF_ERROR(in->ShrinkTo(xsize, ysize));
  for (size_t c = 0; c < 3; c++) {
    if (xsize > xsize_orig) {
      for (size_t y = 0; y < ysize_orig; y++) {
        Span<float> row(in->PlaneRow(c, y), xsize);
        const float edge = row[xsize_orig - 1];
        for (size_t x = xsize_orig; x < xsize; x++) {
          row[x] = edge;
        }
      }
    }
    if (ysize > ysize_orig) {
      const float* JXL_RESTRICT row_src = in->ConstPlaneRow(c, ysize_orig - 1);
      for (size_t y = ysize_orig; y < ysize; y++) {
        memcpy(in->PlaneRow(c, y), row_src, xsize * sizeof(float));
      }
    }
  }
  return true;
}

static Status DoDownsampleImage(const ImageF& input, size_t factor,
                                ImageF* output) {
  if (factor <= 1) {
    return JXL_FAILURE("DoDownsampleImage: invalid downsample factor");
  }
  if (output == nullptr || input.xsize() == 0 || input.ysize() == 0) {
    return JXL_FAILURE("DoDownsampleImage: invalid input or output");
  }
  const size_t out_xsize = SafeDivCeil(input.xsize(), factor);
  const size_t out_ysize = SafeDivCeil(input.ysize(), factor);
  JXL_RETURN_IF_ERROR(output->ShrinkTo(out_xsize, out_ysize));
  for (size_t y = 0; y < output->ysize(); y++) {
    Span<float> row_out(output->Row(y), output->xsize());
    const size_t base_y = factor * y;
    const size_t max_iy = input.ysize() - base_y;
    for (size_t x = 0; x < output->xsize(); x++) {
      const size_t base_x = factor * x;
      const size_t max_ix = input.xsize() - base_x;
      size_t cnt = 0;
      float sum = 0;
      for (size_t iy = 0; iy < factor && iy < max_iy; iy++) {
        Span<const float> row_in(input.ConstRow(base_y + iy), input.xsize());
        for (size_t ix = 0; ix < factor && ix < max_ix; ix++) {
          sum += row_in[base_x + ix];
          cnt++;
        }
      }
      row_out[x] = sum / cnt;
    }
  }
  return true;
}

StatusOr<ImageF> DownsampleImage(const ImageF& image, size_t factor) {
  if (factor <= 1) {
    return JXL_FAILURE("DownsampleImage: invalid downsample factor");
  }
  if (image.xsize() == 0 || image.ysize() == 0) {
    return JXL_FAILURE("DownsampleImage: empty image");
  }
  JxlMemoryManager* memory_manager = image.memory_manager();
  if (memory_manager == nullptr) {
    return JXL_FAILURE("DownsampleImage: null memory manager");
  }
  size_t alloc_xsize;
  size_t alloc_ysize;
  if (!SafeAdd(SafeDivCeil(image.xsize(), factor), kBlockDim, alloc_xsize) ||
      !SafeAdd(SafeDivCeil(image.ysize(), factor), kBlockDim, alloc_ysize)) {
    return JXL_FAILURE("DownsampleImage: dimension overflow");
  }
  ImageF downsampled;
  // Allocate extra space to avoid a reallocation when padding.
  JXL_ASSIGN_OR_RETURN(
      downsampled, ImageF::Create(memory_manager, alloc_xsize, alloc_ysize));
  JXL_RETURN_IF_ERROR(DoDownsampleImage(image, factor, &downsampled));
  return downsampled;
}

StatusOr<Image3F> DownsampleImage(const Image3F& opsin, size_t factor) {
  if (factor <= 1) {
    return JXL_FAILURE("DownsampleImage: invalid downsample factor");
  }
  if (opsin.xsize() == 0 || opsin.ysize() == 0) {
    return JXL_FAILURE("DownsampleImage: empty image");
  }
  JxlMemoryManager* memory_manager = opsin.memory_manager();
  if (memory_manager == nullptr) {
    return JXL_FAILURE("DownsampleImage: null memory manager");
  }
  const size_t out_xsize = SafeDivCeil(opsin.xsize(), factor);
  const size_t out_ysize = SafeDivCeil(opsin.ysize(), factor);
  size_t alloc_xsize;
  size_t alloc_ysize;
  if (!SafeAdd(out_xsize, kBlockDim, alloc_xsize) ||
      !SafeAdd(out_ysize, kBlockDim, alloc_ysize)) {
    return JXL_FAILURE("DownsampleImage: dimension overflow");
  }
  // Allocate extra space to avoid a reallocation when padding.
  Image3F downsampled;
  JXL_ASSIGN_OR_RETURN(
      downsampled, Image3F::Create(memory_manager, alloc_xsize, alloc_ysize));
  JXL_RETURN_IF_ERROR(downsampled.ShrinkTo(out_xsize, out_ysize));
  for (size_t c = 0; c < 3; c++) {
    JXL_RETURN_IF_ERROR(
        DoDownsampleImage(opsin.Plane(c), factor, &downsampled.Plane(c)));
  }
  return downsampled;
}

}  // namespace jxl
