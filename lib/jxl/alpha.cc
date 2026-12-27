// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/alpha.h"

#include <algorithm>
#include <cstring>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"

namespace jxl {

static float Clamp(float x) { return jxl::Clamp1(x, 0.0f, 1.0f); }

void PerformAlphaBlending(const AlphaBlendingInputLayer& bg,
                          const AlphaBlendingInputLayer& fg,
                          const AlphaBlendingOutput& out, size_t num_pixels,
                          bool alpha_is_premultiplied, bool clamp) {
  const Span<const float> bg_r(bg.r, num_pixels);
  const Span<const float> bg_g(bg.g, num_pixels);
  const Span<const float> bg_b(bg.b, num_pixels);
  const Span<const float> bg_a(bg.a, num_pixels);
  const Span<const float> fg_r(fg.r, num_pixels);
  const Span<const float> fg_g(fg.g, num_pixels);
  const Span<const float> fg_b(fg.b, num_pixels);
  const Span<const float> fg_a(fg.a, num_pixels);
  Span<float> out_r(out.r, num_pixels);
  Span<float> out_g(out.g, num_pixels);
  Span<float> out_b(out.b, num_pixels);
  Span<float> out_a(out.a, num_pixels);
  if (alpha_is_premultiplied) {
    for (size_t x = 0; x < num_pixels; ++x) {
      float fga = clamp ? Clamp(fg_a[x]) : fg_a[x];
      out_r[x] = (fg_r[x] + bg_r[x] * (1.f - fga));
      out_g[x] = (fg_g[x] + bg_g[x] * (1.f - fga));
      out_b[x] = (fg_b[x] + bg_b[x] * (1.f - fga));
      out_a[x] = (1.f - (1.f - fga) * (1.f - bg_a[x]));
    }
  } else {
    for (size_t x = 0; x < num_pixels; ++x) {
      float fga = clamp ? Clamp(fg_a[x]) : fg_a[x];
      const float new_a = 1.f - (1.f - fga) * (1.f - bg_a[x]);
      const float rnew_a = (new_a > 0 ? 1.f / new_a : 0.f);
      out_r[x] = (fg_r[x] * fga + bg_r[x] * bg_a[x] * (1.f - fga)) * rnew_a;
      out_g[x] = (fg_g[x] * fga + bg_g[x] * bg_a[x] * (1.f - fga)) * rnew_a;
      out_b[x] = (fg_b[x] * fga + bg_b[x] * bg_a[x] * (1.f - fga)) * rnew_a;
      out_a[x] = new_a;
    }
  }
}
void PerformAlphaBlending(const float* bg, const float* bga, const float* fg,
                          const float* fga, float* out, size_t num_pixels,
                          bool alpha_is_premultiplied, bool clamp) {
  const Span<const float> bg_s(bg, num_pixels);
  const Span<const float> bga_s(bga, num_pixels);
  const Span<const float> fg_s(fg, num_pixels);
  const Span<const float> fga_s(fga, num_pixels);
  Span<float> out_s(out, num_pixels);
  if (bg == bga && fg == fga) {
    for (size_t x = 0; x < num_pixels; ++x) {
      float fa = clamp ? Clamp(fga_s[x]) : fga_s[x];
      out_s[x] = (1.f - (1.f - fa) * (1.f - bga_s[x]));
    }
  } else {
    if (alpha_is_premultiplied) {
      for (size_t x = 0; x < num_pixels; ++x) {
        float fa = clamp ? Clamp(fga_s[x]) : fga_s[x];
        out_s[x] = (fg_s[x] + bg_s[x] * (1.f - fa));
      }
    } else {
      for (size_t x = 0; x < num_pixels; ++x) {
        float fa = clamp ? Clamp(fga_s[x]) : fga_s[x];
        const float new_a = 1.f - (1.f - fa) * (1.f - bga_s[x]);
        const float rnew_a = (new_a > 0 ? 1.f / new_a : 0.f);
        out_s[x] = (fg_s[x] * fa + bg_s[x] * bga_s[x] * (1.f - fa)) * rnew_a;
      }
    }
  }
}

void PerformAlphaWeightedAdd(const float* bg, const float* fg, const float* fga,
                             float* out, size_t num_pixels, bool clamp) {
  const Span<const float> bg_s(bg, num_pixels);
  const Span<const float> fg_s(fg, num_pixels);
  const Span<const float> fga_s(fga, num_pixels);
  Span<float> out_s(out, num_pixels);
  if (fg == fga) {
    memcpy(out, bg, num_pixels * sizeof(*out));
  } else if (clamp) {
    for (size_t x = 0; x < num_pixels; ++x) {
      out_s[x] = bg_s[x] + fg_s[x] * Clamp(fga_s[x]);
    }
  } else {
    for (size_t x = 0; x < num_pixels; ++x) {
      out_s[x] = bg_s[x] + fg_s[x] * fga_s[x];
    }
  }
}

void PerformMulBlending(const float* bg, const float* fg, float* out,
                        size_t num_pixels, bool clamp) {
  const Span<const float> bg_s(bg, num_pixels);
  const Span<const float> fg_s(fg, num_pixels);
  Span<float> out_s(out, num_pixels);
  if (clamp) {
    for (size_t x = 0; x < num_pixels; ++x) {
      out_s[x] = bg_s[x] * Clamp(fg_s[x]);
    }
  } else {
    for (size_t x = 0; x < num_pixels; ++x) {
      out_s[x] = bg_s[x] * fg_s[x];
    }
  }
}

void PremultiplyAlpha(float* JXL_RESTRICT r, float* JXL_RESTRICT g,
                      float* JXL_RESTRICT b, const float* JXL_RESTRICT a,
                      size_t num_pixels) {
  Span<float> r_s(r, num_pixels);
  Span<float> g_s(g, num_pixels);
  Span<float> b_s(b, num_pixels);
  const Span<const float> a_s(a, num_pixels);
  for (size_t x = 0; x < num_pixels; ++x) {
    const float multiplier = std::max(kSmallAlpha, a_s[x]);
    r_s[x] *= multiplier;
    g_s[x] *= multiplier;
    b_s[x] *= multiplier;
  }
}

void UnpremultiplyAlpha(float* JXL_RESTRICT r, float* JXL_RESTRICT g,
                        float* JXL_RESTRICT b, const float* JXL_RESTRICT a,
                        size_t num_pixels) {
  Span<float> r_s(r, num_pixels);
  Span<float> g_s(g, num_pixels);
  Span<float> b_s(b, num_pixels);
  const Span<const float> a_s(a, num_pixels);
  for (size_t x = 0; x < num_pixels; ++x) {
    const float multiplier = 1.f / std::max(kSmallAlpha, a_s[x]);
    r_s[x] *= multiplier;
    g_s[x] *= multiplier;
    b_s[x] *= multiplier;
  }
}

}  // namespace jxl
