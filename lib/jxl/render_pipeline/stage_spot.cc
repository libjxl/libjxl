// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/render_pipeline/stage_spot.h"

#include <array>
#include <cstddef>
#include <memory>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/render_pipeline/render_pipeline_stage.h"

namespace jxl {
class SpotColorStage : public RenderPipelineStage {
 public:
  explicit SpotColorStage(size_t spot_c_offset, std::array<float, 4> spot_color)
      : RenderPipelineStage(RenderPipelineStage::Settings()),
        spot_c_(3 + spot_c_offset),
        spot_color_(spot_color) {}

  Status ProcessRow(const RowInfo& input_rows, const RowInfo& output_rows,
                    size_t xextra_left, size_t xextra_right, size_t xsize,
                    size_t xpos, size_t ypos, size_t thread_id) const final {
    JXL_ENSURE(xextra_left == 0 && xextra_right == 0);
    // TODO(veluca): add SIMD.
    const float scale = spot_color_[3];
    const Span<const float> s(GetInputRow(input_rows, spot_c_, 0), xsize);
    for (size_t c = 0; c < 3; c++) {
      Span<float> p(GetInputRow(input_rows, c, 0), xsize);
      const float color_c = spot_color_[c];
      for (size_t x = 0; x < xsize; x++) {
        float mix = scale * s[x];
        p[x] = mix * color_c + (1.0f - mix) * p[x];
      }
    }
    return true;
  }

  RenderPipelineChannelMode GetChannelMode(size_t c) const final {
    return c < 3          ? RenderPipelineChannelMode::kInPlace
           : c == spot_c_ ? RenderPipelineChannelMode::kInput
                          : RenderPipelineChannelMode::kIgnored;
  }

  const char* GetName() const override { return "Spot"; }

 private:
  size_t spot_c_;
  std::array<float, 4> spot_color_;
};

std::unique_ptr<RenderPipelineStage> GetSpotColorStage(
    size_t spot_c_offset, const float* spot_color) {
  if (spot_color == nullptr) {
    return nullptr;
  }
  const Span<const float> color_span(spot_color, 4);
  std::array<float, 4> color = {color_span[0], color_span[1], color_span[2],
                                color_span[3]};
  return jxl::make_unique<SpotColorStage>(spot_c_offset, color);
}

}  // namespace jxl
