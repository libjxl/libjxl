// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include <jxl/codestream_header.h>
#include <jxl/color_encoding.h>
#include <jxl/encode.h>
#include <jxl/encode_cxx.h>
#include <jxl/memory_manager.h>
#include <jxl/thread_parallel_runner.h>
#include <jxl/thread_parallel_runner_cxx.h>
#include <jxl/types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <hwy/targets.h>
#include <vector>

#include "lib/jxl/fuzztest.h"
#include "lib/jxl/test_image.h"
#include "tools/tracking_memory_manager.h"

namespace {

using ::jpegxl::tools::kGiB;
using ::jpegxl::tools::TrackingMemoryManager;

void CheckImpl(bool ok, const char* condition, const char* file, int line) {
  if (!ok) {
    fprintf(stderr, "Check(%s) failed at %s:%d\n", condition, file, line);
    __builtin_trap();
  }
}
#define Check(OK) CheckImpl((OK), #OK, __FILE__, __LINE__)

#define TRY(expr)                                \
  do {                                           \
    if (JXL_ENC_SUCCESS != (expr)) return false; \
  } while (0)

enum class FloatPattern : uint8_t {
  kUnit = 0,        // [0.0f, 1.0f]
  kMixedSign = 1,   // mixed positive/negative floats including +/-0.0f
  kWideFinite = 2,  // wide exponent range of finite signed float32 bit patterns
  kDyadic = 3,      // small exact dyadic floats for custom float bit depths
};

uint32_t NextRng32(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

std::vector<uint8_t> MakePixels(size_t xsize, size_t ysize, size_t num_channels,
                                JxlDataType data_type, uint16_t seed,
                                FloatPattern float_pattern, bool swap_endian) {
  const size_t num_samples = xsize * ysize * num_channels;
  if (data_type == JXL_TYPE_UINT16) {
    return jxl::test::GetSomeTestImage(xsize, ysize, num_channels, seed);
  }
  uint32_t rng = static_cast<uint32_t>(seed) * 0x9e3779b1u + 0x1234567u;
  if (data_type == JXL_TYPE_UINT8) {
    std::vector<uint8_t> pixels(num_samples);
    for (size_t i = 0; i < num_samples; ++i) {
      pixels[i] = static_cast<uint8_t>(NextRng32(rng) >> 24);
    }
    return pixels;
  }
  if (data_type == JXL_TYPE_FLOAT16) {
    std::vector<uint8_t> pixels(num_samples * 2);
    for (size_t i = 0; i < num_samples; ++i) {
      uint32_t r = NextRng32(rng);
      // Generate finite IEEE-754 half-precision floats (exponent 0..30).
      uint16_t sign = (float_pattern == FloatPattern::kUnit)
                          ? 0u
                          : static_cast<uint16_t>((r & 1u) << 15);
      uint16_t exp = static_cast<uint16_t>((r >> 1) % 31u);
      if (float_pattern == FloatPattern::kUnit) {
        exp = static_cast<uint16_t>(exp % 15u);
      }
      uint16_t mant = static_cast<uint16_t>((r >> 6) & 0x3ffu);
      uint16_t h = static_cast<uint16_t>(sign | (exp << 10) | mant);
      if (swap_endian) {
        h = static_cast<uint16_t>((h >> 8) | (h << 8));
      }
      memcpy(pixels.data() + i * 2, &h, 2);
    }
    return pixels;
  }
  // JXL_TYPE_FLOAT (32-bit IEEE-754 float)
  std::vector<uint8_t> pixels(num_samples * sizeof(float));
  static constexpr uint32_t kSpecialFinite[] = {
      0x00000000u,  // +0.0f
      0x80000000u,  // -0.0f (INT32_MIN)
      0x00000001u,  // +FLT_TRUE_MIN
      0x80000001u,  // -FLT_TRUE_MIN
      0x3f000000u,  // +0.5f
      0xbf000000u,  // -0.5f
      0x3f800000u,  // +1.0f
      0xbf800000u,  // -1.0f
      0x40000000u,  // +2.0f
      0xc0000000u,  // -2.0f
      0x7f7fffffu,  // +FLT_MAX
      0xff7fffffu,  // -FLT_MAX
  };
  constexpr size_t kNumSpecial =
      sizeof(kSpecialFinite) / sizeof(kSpecialFinite[0]);
  for (size_t i = 0; i < num_samples; ++i) {
    uint32_t r = NextRng32(rng);
    uint32_t bits = 0;
    switch (float_pattern) {
      case FloatPattern::kUnit: {
        float val = static_cast<float>(r & 0xffffffu) / 16777215.0f;
        memcpy(&bits, &val, sizeof(bits));
        break;
      }
      case FloatPattern::kMixedSign: {
        if ((r & 7u) == 0u) {
          bits = kSpecialFinite[(r >> 3) % (kNumSpecial - 2)];
        } else {
          // [-32.0f, 32.0f] so neighboring samples frequently switch signs.
          int32_t signed_val = static_cast<int32_t>(r & 0xffffu) - 32768;
          float val = static_cast<float>(signed_val) / 1024.0f;
          memcpy(&bits, &val, sizeof(bits));
        }
        break;
      }
      case FloatPattern::kWideFinite: {
        if ((r & 3u) == 0u) {
          bits = kSpecialFinite[(r >> 2) % kNumSpecial];
        } else {
          // Finite IEEE-754 float32 (exponent 0..254, avoiding Inf/NaN).
          uint32_t sign = (r & 0x80000000u);
          uint32_t exp = ((r >> 23) % 255u) << 23;
          uint32_t mant = NextRng32(rng) & 0x007fffffu;
          bits = sign | exp | mant;
        }
        break;
      }
      case FloatPattern::kDyadic: {
        float val = static_cast<float>(static_cast<int>(r & 15u) - 7) / 8.0f;
        memcpy(&bits, &val, sizeof(bits));
        break;
      }
    }
    if (swap_endian) {
      bits = ((bits & 0x000000ffu) << 24) | ((bits & 0x0000ff00u) << 8) |
             ((bits & 0x00ff0000u) >> 8) | ((bits & 0xff000000u) >> 24);
    }
    memcpy(pixels.data() + i * 4, &bits, 4);
  }
  return pixels;
}

struct FuzzSpec {
  size_t xsize;
  size_t ysize;
  struct OptionSpec {
    JxlEncoderFrameSettingId id;
    int32_t value;
  };
  std::vector<OptionSpec> options;
  bool is_jpeg = false;
  bool lossless = false;
  bool have_alpha = false;
  bool premultiply = false;
  bool orig_profile = true;
  uint16_t pixels_seed = 0;
  uint16_t alpha_seed = 0;
  size_t bit_depth = 8;
  size_t exponent_bits = 0;
  size_t alpha_bit_depth = 8;
  size_t alpha_exponent_bits = 0;
  JxlDataType data_type = JXL_TYPE_UINT16;
  JxlEndianness endianness = JXL_LITTLE_ENDIAN;
  FloatPattern float_pattern = FloatPattern::kUnit;
  int32_t codestream_level = -1;
  std::vector<uint8_t> icc;
  JxlColorEncoding color_encoding = {};
  size_t num_frames = 1;
  size_t output_buffer_size = 1;
};

bool IsLittleEndianHost() {
  uint16_t one = 1;
  uint8_t first = 0;
  memcpy(&first, &one, 1);
  return first == 1;
}

bool EncodeJpegXl(const FuzzSpec& spec, JxlMemoryManager* memory_manager) {
  // Multi-threaded parallel runner. Limit to max 2 threads since the fuzzer
  // itself is already multithreaded.
  size_t num_threads =
      std::min<size_t>(2, JxlThreadParallelRunnerDefaultNumWorkerThreads());
  auto runner = JxlThreadParallelRunnerMake(memory_manager, num_threads);
  JxlEncoderPtr enc_ptr = JxlEncoderMake(memory_manager);
  JxlEncoder* enc = enc_ptr.get();
  const uint32_t num_color_channels =
      spec.color_encoding.color_space == JXL_COLOR_SPACE_GRAY ? 1 : 3;
  const bool host_le = IsLittleEndianHost();
  const bool swap_endian = (spec.endianness == JXL_BIG_ENDIAN && host_le) ||
                           (spec.endianness == JXL_LITTLE_ENDIAN && !host_le);
  for (size_t num_rep = 0; num_rep < 2; ++num_rep) {
    JxlEncoderReset(enc);
    TRY(JxlEncoderSetParallelRunner(enc, JxlThreadParallelRunner,
                                    runner.get()));
    JxlEncoderFrameSettings* frame_settings =
        JxlEncoderFrameSettingsCreate(enc, nullptr);
    Check(frame_settings != nullptr);

    for (auto option : spec.options) {
      TRY(JxlEncoderFrameSettingsSetOption(frame_settings, option.id,
                                           option.value));
    }

    TRY(JxlEncoderSetCodestreamLevel(enc, spec.codestream_level));
    JxlBasicInfo basic_info;
    JxlEncoderInitBasicInfo(&basic_info);
    basic_info.xsize = spec.xsize;
    basic_info.ysize = spec.ysize;
    basic_info.num_color_channels = num_color_channels;
    basic_info.bits_per_sample = spec.bit_depth;
    basic_info.exponent_bits_per_sample = spec.exponent_bits;
    basic_info.uses_original_profile = TO_JXL_BOOL(spec.orig_profile);
    if (spec.have_alpha) {
      basic_info.alpha_bits = spec.alpha_bit_depth;
      basic_info.alpha_exponent_bits = spec.alpha_exponent_bits;
      basic_info.alpha_premultiplied = TO_JXL_BOOL(spec.premultiply);
      basic_info.num_extra_channels = 1;
    }
    TRY(JxlEncoderSetBasicInfo(enc, &basic_info));
    if (spec.lossless) {
      TRY(JxlEncoderSetFrameLossless(frame_settings, JXL_TRUE));
    }

    // TODO(szabadka) Add icc color profiles.
    TRY(JxlEncoderSetColorEncoding(enc, &spec.color_encoding));

    if (spec.have_alpha) {
      JxlExtraChannelInfo extra_channel_info;
      JxlEncoderInitExtraChannelInfo(JXL_CHANNEL_ALPHA, &extra_channel_info);
      extra_channel_info.bits_per_sample = spec.alpha_bit_depth;
      extra_channel_info.exponent_bits_per_sample = spec.alpha_exponent_bits;
      extra_channel_info.alpha_premultiplied = TO_JXL_BOOL(spec.premultiply);
      TRY(JxlEncoderSetExtraChannelInfo(enc, 0, &extra_channel_info));
    }

    // TODO(szabadka) Add jpeg frames.
    for (size_t i = 0; i < spec.num_frames; ++i) {
      JxlFrameHeader frame_header;
      JxlEncoderInitFrameHeader(&frame_header);
      // TODO(szabadka) Add more frame header options.
      TRY(JxlEncoderSetFrameHeader(frame_settings, &frame_header));
      JxlPixelFormat pixelformat = {num_color_channels, spec.data_type,
                                    spec.endianness, 0};
      std::vector<uint8_t> pixels =
          MakePixels(spec.xsize, spec.ysize, num_color_channels, spec.data_type,
                     spec.pixels_seed, spec.float_pattern, swap_endian);
      TRY(JxlEncoderAddImageFrame(frame_settings, &pixelformat, pixels.data(),
                                  pixels.size()));
      if (spec.have_alpha) {
        JxlPixelFormat alpha_format = {1, spec.data_type, spec.endianness, 0};
        std::vector<uint8_t> alpha_pixels =
            MakePixels(spec.xsize, spec.ysize, 1, spec.data_type,
                       spec.alpha_seed, spec.float_pattern, swap_endian);
        TRY(JxlEncoderSetExtraChannelBuffer(frame_settings, &alpha_format,
                                            alpha_pixels.data(),
                                            alpha_pixels.size(), 0));
      }
    }
    JxlEncoderCloseInput(enc);
    // Reading compressed output
    JxlEncoderStatus process_result = JXL_ENC_NEED_MORE_OUTPUT;
    while (process_result == JXL_ENC_NEED_MORE_OUTPUT) {
      std::vector<uint8_t> buf(spec.output_buffer_size + 32);
      uint8_t* next_out = buf.data();
      size_t avail_out = buf.size();
      process_result = JxlEncoderProcessOutput(enc, &next_out, &avail_out);
    }
    if (JXL_ENC_SUCCESS != process_result) {
      return false;
    }
  }
  return true;
}

template <typename T>
T Select(const std::vector<T>& vec,
         const std::function<uint32_t(size_t)>& get_index) {
  return vec[get_index(vec.size() - 1)];
}

int DoTestOneInput(const uint8_t* data, size_t size) {
  uint64_t flags = 0;
  size_t flag_bits = 0;

  const auto consume_data = [&]() {
    uint32_t buf = 0;
    const size_t n = std::min<size_t>(size, 4);
    if (n > 0) {
      memcpy(&buf, data, n);
      data += n;
      size -= n;
    }
    flags |= static_cast<uint64_t>(buf) << flag_bits;
    flag_bits += 32;
  };

  const auto get_flag = [&](size_t max_value) -> uint32_t {
    uint32_t bits = 0;
    size_t limit = 1;
    while (limit <= max_value) {
      limit <<= 1;
      ++bits;
    }
    if (bits == 0) return 0;
    if (flag_bits < bits) {
      consume_data();
    }
    uint32_t result = static_cast<uint32_t>(flags & (limit - 1));
    flags >>= bits;
    flag_bits -= bits;
    return result % (max_value + 1);
  };
  const auto get_bool_flag = [&]() -> bool {
    return get_flag(1) ? true : false;
  };

  std::vector<JxlColorSpace> colorspaces = {
      JXL_COLOR_SPACE_RGB, JXL_COLOR_SPACE_GRAY, JXL_COLOR_SPACE_XYB};
  std::vector<JxlWhitePoint> whitepoints = {
      JXL_WHITE_POINT_D65, JXL_WHITE_POINT_E, JXL_WHITE_POINT_DCI};
  std::vector<JxlPrimaries> primaries = {JXL_PRIMARIES_SRGB, JXL_PRIMARIES_2100,
                                         JXL_PRIMARIES_P3};
  std::vector<JxlTransferFunction> transfer_functions = {
      JXL_TRANSFER_FUNCTION_709,  JXL_TRANSFER_FUNCTION_LINEAR,
      JXL_TRANSFER_FUNCTION_SRGB, JXL_TRANSFER_FUNCTION_PQ,
      JXL_TRANSFER_FUNCTION_DCI,  JXL_TRANSFER_FUNCTION_HLG,
      JXL_TRANSFER_FUNCTION_GAMMA};
  std::vector<JxlRenderingIntent> rendering_intents = {
      JXL_RENDERING_INTENT_PERCEPTUAL,
      JXL_RENDERING_INTENT_RELATIVE,
      JXL_RENDERING_INTENT_SATURATION,
      JXL_RENDERING_INTENT_ABSOLUTE,
  };

  FuzzSpec spec;
  // Randomly set some options.
  // TODO(szabadka) Make value bounds option specific.
  size_t num_options = get_flag(32);
  for (size_t i = 0; i < num_options; ++i) {
    FuzzSpec::OptionSpec option;
    option.id = static_cast<JxlEncoderFrameSettingId>(get_flag(32));
    option.value = static_cast<int32_t>(get_flag(16)) - 1;
    spec.options.push_back(option);
  }

  // Cap total pixels to keep fuzzing fast and within memory bounds even for
  // 32-bit float images (up to 4 channels * 4 bytes/sample).
  constexpr size_t kMaxPixels = 1 << 14;
  spec.xsize = get_flag(4095) + 1;
  spec.ysize = get_flag(4095) + 1;
  if (spec.xsize * spec.ysize > kMaxPixels) {
    spec.ysize = std::max<size_t>(1, kMaxPixels / spec.xsize);
  }
  spec.lossless = get_bool_flag();
  if (!spec.lossless) {
    spec.orig_profile = get_bool_flag();
  }
  spec.have_alpha = get_bool_flag();
  spec.premultiply = get_bool_flag();
  spec.pixels_seed = get_flag((1 << 16) - 1);
  spec.alpha_seed = get_flag((1 << 16) - 1);
  const auto sample_mode = get_flag(5);
  switch (sample_mode) {
    case 0:  // uint8
      spec.data_type = JXL_TYPE_UINT8;
      spec.bit_depth = get_flag(7) + 1;
      spec.exponent_bits = 0;
      spec.alpha_bit_depth = get_flag(7) + 1;
      spec.alpha_exponent_bits = 0;
      break;
    case 1:  // uint 1..16
      spec.data_type = JXL_TYPE_UINT16;
      spec.bit_depth = get_flag(15) + 1;
      spec.exponent_bits = 0;
      spec.alpha_bit_depth = get_flag(15) + 1;
      spec.alpha_exponent_bits = 0;
      break;
    case 2:  // uint 17..24 (passed via float)
      spec.data_type = JXL_TYPE_FLOAT;
      spec.bit_depth = get_flag(7) + 17;
      spec.exponent_bits = 0;
      spec.alpha_bit_depth = get_flag(23) + 1;
      spec.alpha_exponent_bits = 0;
      spec.float_pattern = FloatPattern::kUnit;
      break;
    case 3:  // float16
      spec.data_type = JXL_TYPE_FLOAT16;
      spec.bit_depth = 16;
      spec.exponent_bits = 5;
      spec.alpha_bit_depth = 16;
      spec.alpha_exponent_bits = 5;
      spec.float_pattern =
          get_bool_flag() ? FloatPattern::kMixedSign : FloatPattern::kUnit;
      break;
    case 4:  // custom float
      spec.data_type = JXL_TYPE_FLOAT;
      spec.exponent_bits = get_flag(6) + 2;
      spec.bit_depth = spec.exponent_bits + 3 + get_flag(21);
      spec.alpha_exponent_bits = spec.exponent_bits;
      spec.alpha_bit_depth = spec.bit_depth;
      spec.float_pattern = FloatPattern::kDyadic;
      break;
    default:  // float32
      spec.data_type = JXL_TYPE_FLOAT;
      spec.bit_depth = 32;
      spec.exponent_bits = 8;
      spec.alpha_bit_depth = 32;
      spec.alpha_exponent_bits = 8;
      // Full-exponent finite float32 (up to +/-FLT_MAX) causes Inf/NaN
      // overflow in lossy VarDCT paths; reserve kWideFinite for lossless.
      spec.float_pattern =
          static_cast<FloatPattern>(get_flag(spec.lossless ? 2 : 1));
      break;
  }
  spec.endianness = get_bool_flag() ? JXL_LITTLE_ENDIAN : JXL_BIG_ENDIAN;
  spec.color_encoding.color_space = Select(colorspaces, get_flag);
  spec.color_encoding.white_point = Select(whitepoints, get_flag);
  spec.color_encoding.primaries = Select(primaries, get_flag);
  spec.color_encoding.transfer_function = Select(transfer_functions, get_flag);
  if (spec.color_encoding.transfer_function == JXL_TRANSFER_FUNCTION_GAMMA) {
    spec.color_encoding.gamma = (get_flag(99) + 1) / 100.0;
  }
  spec.color_encoding.rendering_intent =
      spec.color_encoding.color_space == JXL_COLOR_SPACE_XYB
          ? JXL_RENDERING_INTENT_PERCEPTUAL
          : Select(rendering_intents, get_flag);
  spec.output_buffer_size = get_flag(4095) + 1;

  TrackingMemoryManager memory_manager{/* cap */ 1 * kGiB,
                                       /* total_cap */ 5 * kGiB};
  const auto targets = hwy::SupportedAndGeneratedTargets();
  hwy::SetSupportedTargetsForTest(Select(targets, get_flag));
  EncodeJpegXl(spec, memory_manager.get());
  hwy::SetSupportedTargetsForTest(0);
  Check(memory_manager.Reset());

  return 0;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  return DoTestOneInput(data, size);
}

void TestOneInput(const std::vector<uint8_t>& data) {
  DoTestOneInput(data.data(), data.size());
}

FUZZ_TEST(CjxlFuzzTest, TestOneInput);
