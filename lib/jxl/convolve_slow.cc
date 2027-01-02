// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/rect.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/convolve.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_ops.h"

namespace jxl {

//------------------------------------------------------------------------------
// Slow

namespace {

template <class WrapX, class WrapY>
float SlowSymmetric3Pixel(const ImageF& in, const int64_t ix, const int64_t iy,
                          const int64_t xsize, const int64_t ysize,
                          const WeightsSymmetric3& weights) {
  float sum = 0.0f;

  // ix: image; kx: kernel
  for (int64_t ky = -1; ky <= 1; ky++) {
    const int64_t y = WrapY()(iy + ky, ysize);
    const Span<const float> row_in(in.ConstRow(static_cast<size_t>(y)),
                                   in.xsize());

    const float wc = ky == 0 ? weights.c[0] : weights.r[0];
    const float wlr = ky == 0 ? weights.r[0] : weights.d[0];

    const int64_t xm1 = WrapX()(ix - 1, xsize);
    const int64_t xp1 = WrapX()(ix + 1, xsize);
    sum += row_in[static_cast<size_t>(ix)] * wc +
           (row_in[static_cast<size_t>(xm1)] +
            row_in[static_cast<size_t>(xp1)]) *
               wlr;
  }
  return sum;
}

template <class WrapY>
void SlowSymmetric3Row(const ImageF& in, const int64_t iy, const int64_t xsize,
                       const int64_t ysize, const WeightsSymmetric3& weights,
                       Span<float> row_out) {
  if (xsize <= 0) {
    return;
  }
  row_out[0] =
      SlowSymmetric3Pixel<WrapMirror, WrapY>(in, 0, iy, xsize, ysize, weights);
  for (int64_t ix = 1; ix < xsize - 1; ix++) {
    row_out[static_cast<size_t>(ix)] =
        SlowSymmetric3Pixel<WrapUnchanged, WrapY>(in, ix, iy, xsize, ysize,
                                                  weights);
  }
  if (xsize > 1) {
    const int64_t ix = xsize - 1;
    row_out[static_cast<size_t>(ix)] =
        SlowSymmetric3Pixel<WrapMirror, WrapY>(in, ix, iy, xsize, ysize,
                                               weights);
  }
}

}  // namespace

Status SlowSymmetric3(const ImageF& in, const Rect& rect,
                      const WeightsSymmetric3& weights, ThreadPool* pool,
                      ImageF* JXL_RESTRICT out) {
  if (out == nullptr || !rect.IsInside(Rect(in)) ||
      rect.xsize() > out->xsize() || rect.ysize() > out->ysize()) {
    return JXL_FAILURE("Invalid SlowSymmetric3 dimensions");
  }
  if (rect.xsize() == 0 || rect.ysize() == 0) {
    return true;
  }
  const int64_t xsize = static_cast<int64_t>(rect.xsize());
  const int64_t ysize = static_cast<int64_t>(rect.ysize());
  const int64_t kRadius = 1;

  const auto process_row = [&](const uint32_t task,
                               size_t /*thread*/) -> Status {
    const int64_t iy = task;
    Span<float> out_row(out->Row(static_cast<size_t>(iy)), out->xsize());

    if (iy < kRadius || iy >= ysize - kRadius) {
      SlowSymmetric3Row<WrapMirror>(in, iy, xsize, ysize, weights, out_row);
    } else {
      SlowSymmetric3Row<WrapUnchanged>(in, iy, xsize, ysize, weights, out_row);
    }
    return true;
  };
  JXL_RETURN_IF_ERROR(RunOnPool(pool, 0, static_cast<uint32_t>(ysize),
                                ThreadPool::NoInit, process_row,
                                "SlowSymmetric3"));
  return true;
}

namespace {

// Separable kernels, any radius.
StatusOr<float> SlowSeparablePixel(const ImageF& in, const Rect& rect,
                                   const int64_t x, const int64_t y,
                                   const int64_t radius,
                                   Span<const float> horz_weights,
                                   Span<const float> vert_weights) {
  const size_t xsize = in.xsize();
  const size_t ysize = in.ysize();
  const WrapMirror wrap;

  float mul = 0.0f;
  for (int dy = -radius; dy <= radius; ++dy) {
    const size_t wy_idx = static_cast<size_t>(std::abs(dy)) * 4;
    JXL_ENSURE(wy_idx < vert_weights.size());
    const float wy = vert_weights[wy_idx];
    const size_t sy = wrap(rect.y0() + y + dy, ysize);
    JXL_ENSURE(sy < ysize);
    const Span<const float> row(in.ConstRow(sy), xsize);
    for (int dx = -radius; dx <= radius; ++dx) {
      const size_t wx_idx = static_cast<size_t>(std::abs(dx)) * 4;
      JXL_ENSURE(wx_idx < horz_weights.size());
      const float wx = horz_weights[wx_idx];
      const size_t sx = wrap(rect.x0() + x + dx, xsize);
      JXL_ENSURE(sx < xsize);
      mul += row[sx] * wx * wy;
    }
  }
  return mul;
}

template <int R, typename Weights>
Status SlowSeparable(const ImageF& in, const Rect& in_rect,
                     const Weights& weights, ThreadPool* pool, ImageF* out,
                     const Rect& out_rect) {
  if (out == nullptr || in_rect.xsize() != out_rect.xsize() ||
      in_rect.ysize() != out_rect.ysize() || !in_rect.IsInside(Rect(in)) ||
      !out_rect.IsInside(Rect(*out))) {
    return JXL_FAILURE("Invalid SlowSeparable dimensions");
  }
  if (in_rect.xsize() == 0 || in_rect.ysize() == 0) {
    return true;
  }
  const Span<const float> horz_weights(weights.horz);
  const Span<const float> vert_weights(weights.vert);

  const auto process_row = [&](const uint32_t task,
                               size_t /*thread*/) -> Status {
    const int64_t y = task;

    Span<float> row_out(out_rect.Row(out, y), out_rect.xsize());
    for (size_t x = 0; x < in_rect.xsize(); ++x) {
      JXL_ASSIGN_OR_RETURN(row_out[x],
                           SlowSeparablePixel(in, in_rect, x, y, /*radius=*/R,
                                              horz_weights, vert_weights));
    }
    return true;
  };
  const size_t ysize = in_rect.ysize();
  JXL_RETURN_IF_ERROR(RunOnPool(pool, 0, static_cast<uint32_t>(ysize),
                                ThreadPool::NoInit, process_row,
                                "SlowSeparable"));
  return true;
}

}  // namespace

Status SlowSeparable5(const ImageF& in, const Rect& in_rect,
                      const WeightsSeparable5& weights, ThreadPool* pool,
                      ImageF* out, const Rect& out_rect) {
  return SlowSeparable<2>(in, in_rect, weights, pool, out, out_rect);
}

}  // namespace jxl
