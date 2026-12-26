// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/blending.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstring>
#include <vector>

#include "lib/jxl/alpha.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/dec_patch_dictionary.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_metadata.h"

namespace jxl {

bool NeedsBlending(const FrameHeader& frame_header) {
  if (!(frame_header.frame_type == FrameType::kRegularFrame ||
        frame_header.frame_type == FrameType::kSkipProgressive)) {
    return false;
  }
  const auto& info = frame_header.blending_info;
  bool replace_all = (info.mode == BlendMode::kReplace);
  for (const auto& ec_i : frame_header.extra_channel_blending_info) {
    if (ec_i.mode != BlendMode::kReplace) {
      replace_all = false;
    }
  }
  // Replace the full frame: nothing to do.
  if (!frame_header.custom_size_or_origin && replace_all) {
    return false;
  }
  return true;
}

namespace {

// Bounds-carrying replacement for the raw `row + x0` row-offset arithmetic:
// every row handed to PerformBlending spans at least `x0 + xsize` pixels, so
// the blend segment is taken through Span operations only (Safe Buffers).
template <typename T>
Span<T> BlendSegment(T* row, size_t x0, size_t xsize) {
  Span<T> segment(row, x0 + xsize);
  JXL_ENSURE(segment.remove_prefix(x0));
  return segment;
}

}  // namespace

Status PerformBlending(
    JxlMemoryManager* memory_manager, const float* const* bg,
    const float* const* fg, float* const* out, size_t x0, size_t xsize,
    const PatchBlending& color_blending, const PatchBlending* ec_blending,
    const std::vector<ExtraChannelInfo>& extra_channel_info) {
  bool has_alpha = false;
  size_t num_ec = extra_channel_info.size();
  for (size_t i = 0; i < num_ec; i++) {
    if (extra_channel_info[i].type == jxl::ExtraChannel::kAlpha) {
      has_alpha = true;
      break;
    }
  }
  if (JXL_UNLIKELY(xsize == 0)) {
    // An empty segment is reachable (e.g. a patch whose right edge lands
    // exactly on the segment start).  Blending nothing also avoids creating
    // zero-width (unallocated) ImageF planes and null memcpy destinations.
    return true;
  }
  JXL_ASSIGN_OR_RETURN(ImageF tmp,
                       ImageF::Create(memory_manager, xsize, 3 + num_ec));
  // Bounds-carrying views over the caller's row-pointer arrays (length
  // 3 + num_ec for the color and extra channels). From here on, every buffer
  // access goes through Span.
  const Span<const float* const> bg_rows(bg, 3 + num_ec);
  const Span<const float* const> fg_rows(fg, 3 + num_ec);
  const Span<float* const> out_rows(out, 3 + num_ec);
  const Span<const PatchBlending> ec_blendings(ec_blending, num_ec);
  // Blend extra channels first so that we use the pre-blending alpha.
  for (size_t i = 0; i < num_ec; i++) {
    switch (ec_blendings[i].mode) {
      case PatchBlendMode::kAdd: {
        const Span<const float> bg_row =
            BlendSegment(bg_rows[3 + i], x0, xsize);
        const Span<const float> fg_row =
            BlendSegment(fg_rows[3 + i], x0, xsize);
        const Span<float> out_row(tmp.Row(3 + i), xsize);
        for (size_t x = 0; x < xsize; x++) {
          out_row[x] = bg_row[x] + fg_row[x];
        }
        continue;
      }

      case PatchBlendMode::kBlendAbove: {
        size_t alpha = ec_blendings[i].alpha_channel;
        bool is_premultiplied = extra_channel_info[alpha].alpha_associated;
        PerformAlphaBlending(BlendSegment(bg_rows[3 + i], x0, xsize).data(),
                             BlendSegment(bg_rows[3 + alpha], x0, xsize).data(),
                             BlendSegment(fg_rows[3 + i], x0, xsize).data(),
                             BlendSegment(fg_rows[3 + alpha], x0, xsize).data(),
                             tmp.Row(3 + i), xsize, is_premultiplied,
                             ec_blendings[i].clamp);
        continue;
      }

      case PatchBlendMode::kBlendBelow: {
        size_t alpha = ec_blendings[i].alpha_channel;
        bool is_premultiplied = extra_channel_info[alpha].alpha_associated;
        PerformAlphaBlending(BlendSegment(fg_rows[3 + i], x0, xsize).data(),
                             BlendSegment(fg_rows[3 + alpha], x0, xsize).data(),
                             BlendSegment(bg_rows[3 + i], x0, xsize).data(),
                             BlendSegment(bg_rows[3 + alpha], x0, xsize).data(),
                             tmp.Row(3 + i), xsize, is_premultiplied,
                             ec_blendings[i].clamp);
        continue;
      }

      case PatchBlendMode::kAlphaWeightedAddAbove: {
        size_t alpha = ec_blendings[i].alpha_channel;
        PerformAlphaWeightedAdd(
            BlendSegment(bg_rows[3 + i], x0, xsize).data(),
            BlendSegment(fg_rows[3 + i], x0, xsize).data(),
            BlendSegment(fg_rows[3 + alpha], x0, xsize).data(), tmp.Row(3 + i),
            xsize, ec_blendings[i].clamp);
        continue;
      }

      case PatchBlendMode::kAlphaWeightedAddBelow: {
        size_t alpha = ec_blendings[i].alpha_channel;
        PerformAlphaWeightedAdd(
            BlendSegment(fg_rows[3 + i], x0, xsize).data(),
            BlendSegment(bg_rows[3 + i], x0, xsize).data(),
            BlendSegment(bg_rows[3 + alpha], x0, xsize).data(), tmp.Row(3 + i),
            xsize, ec_blendings[i].clamp);
        continue;
      }

      case PatchBlendMode::kMul:
        PerformMulBlending(BlendSegment(bg_rows[3 + i], x0, xsize).data(),
                           BlendSegment(fg_rows[3 + i], x0, xsize).data(),
                           tmp.Row(3 + i), xsize, ec_blendings[i].clamp);
        continue;

      case PatchBlendMode::kReplace:
        memcpy(tmp.Row(3 + i), BlendSegment(fg_rows[3 + i], x0, xsize).data(),
               xsize * sizeof(float));
        continue;

      case PatchBlendMode::kNone:
        memcpy(tmp.Row(3 + i), BlendSegment(bg_rows[3 + i], x0, xsize).data(),
               xsize * sizeof(float));
        continue;
    }
  }
  size_t alpha = color_blending.alpha_channel;

  const auto add = [&]() {
    for (int p = 0; p < 3; p++) {
      const Span<const float> bg_row = BlendSegment(bg_rows[p], x0, xsize);
      const Span<const float> fg_row = BlendSegment(fg_rows[p], x0, xsize);
      const Span<float> out_row(tmp.Row(p), xsize);
      for (size_t x = 0; x < xsize; x++) {
        out_row[x] = bg_row[x] + fg_row[x];
      }
    }
  };

  const auto blend_weighted = [&](Span<const float* const> bottom,
                                  Span<const float* const> top) {
    bool is_premultiplied = extra_channel_info[alpha].alpha_associated;
    PerformAlphaBlending(
        {BlendSegment(bottom[0], x0, xsize).data(),
         BlendSegment(bottom[1], x0, xsize).data(),
         BlendSegment(bottom[2], x0, xsize).data(),
         BlendSegment(bottom[3 + alpha], x0, xsize).data()},
        {BlendSegment(top[0], x0, xsize).data(),
         BlendSegment(top[1], x0, xsize).data(),
         BlendSegment(top[2], x0, xsize).data(),
         BlendSegment(top[3 + alpha], x0, xsize).data()},
        {tmp.Row(0), tmp.Row(1), tmp.Row(2), tmp.Row(3 + alpha)}, xsize,
        is_premultiplied, color_blending.clamp);
  };

  const auto add_weighted = [&](Span<const float* const> bottom,
                                Span<const float* const> top) {
    for (size_t c = 0; c < 3; c++) {
      PerformAlphaWeightedAdd(BlendSegment(bottom[c], x0, xsize).data(),
                              BlendSegment(top[c], x0, xsize).data(),
                              BlendSegment(top[3 + alpha], x0, xsize).data(),
                              tmp.Row(c), xsize, color_blending.clamp);
    }
  };

  const auto copy = [&](Span<const float* const> src) {
    // Reaching here implies xsize > 0: empty segments return before the
    // zero-width (unallocated) ImageF would hand memcpy a null destination.
    for (size_t p = 0; p < 3; p++) {
      memcpy(tmp.Row(p), BlendSegment(src[p], x0, xsize).data(),
             xsize * sizeof(float));
    }
  };

  switch (color_blending.mode) {
    case PatchBlendMode::kAdd:
      add();
      break;

    case PatchBlendMode::kAlphaWeightedAddAbove:
      has_alpha ? add_weighted(bg_rows, fg_rows) : add();
      break;

    case PatchBlendMode::kAlphaWeightedAddBelow:
      has_alpha ? add_weighted(fg_rows, bg_rows) : add();
      break;

    case PatchBlendMode::kBlendAbove:
      has_alpha ? blend_weighted(bg_rows, fg_rows) : copy(fg_rows);
      break;

    case PatchBlendMode::kBlendBelow:
      has_alpha ? blend_weighted(fg_rows, bg_rows) : copy(fg_rows);
      break;

    case PatchBlendMode::kMul:
      for (int p = 0; p < 3; p++) {
        PerformMulBlending(BlendSegment(bg_rows[p], x0, xsize).data(),
                           BlendSegment(fg_rows[p], x0, xsize).data(),
                           tmp.Row(p), xsize, color_blending.clamp);
      }
      break;

    case PatchBlendMode::kReplace:
      copy(fg_rows);
      break;

    case PatchBlendMode::kNone:
      copy(bg_rows);
  }

  for (size_t i = 0; i < 3 + num_ec; i++) {
    memcpy(BlendSegment(out_rows[i], x0, xsize).data(), tmp.Row(i),
           xsize * sizeof(float));
  }
  return true;
}

}  // namespace jxl
