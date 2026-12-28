// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Note: This encoder binary does extensive flag-validity checking (in
// order to produce meaningful error messages), and on top of that
// checks all libjxl C API call return values. The downside of this
// vs. libjxl providing meaningful error messages is that a change to
// the accepted range of a flag-specified parameter in libjxl will
// also require a change to the range-check here. The advantage is
// that this minimizes the size of libjxl.

#include <jxl/codestream_header.h>
#include <jxl/encode.h>
#include <jxl/thread_parallel_runner.h>
#include <jxl/thread_parallel_runner_cxx.h>
#include <jxl/types.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "lib/extras/dec/color_hints.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/dec/pnm.h"
#include "lib/extras/enc/jxl.h"
#include "lib/extras/packed_image.h"
#include "lib/extras/time.h"
#include "lib/jxl/base/c_callback_support.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/exif.h"
#include "lib/jxl/base/override.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "tools/args.h"
#include "tools/cmdline.h"
#include "tools/codec_config.h"
#include "tools/file_io.h"
#include "tools/speed_stats.h"

namespace jpegxl {
namespace tools {

namespace {
inline bool ParsePhotonNoiseParameter(const char* arg, float* out) {
  return ParseFloat(arg, out) && *out >= 0;
}
inline bool ParseIntensityTarget(const char* arg, float* out) {
  return ParseFloat(arg, out) && *out > 0;
}
}  // namespace

enum CjxlRetCode : int {
  OK = 0,
  ERR_PARSE,
  ERR_INVALID_ARG,
  ERR_LOAD_INPUT,
  ERR_INVALID_INPUT,
  ERR_ENCODING,
  ERR_CONTAINER,
  ERR_WRITE,
  DROPPED_JBRD,
};

struct CompressArgs {
  // CompressArgs() = default;
  void AddCommandLineOptions(CommandLineParser* cmdline) {
    std::string input_help("the input can be ");
    input_help.append(jxl::extras::ListOfDecodeCodecs());
    if (!jxl::extras::CanDecode(jxl::extras::Codec::kJPG)) {
      input_help.append(", JPEG (lossless recompression only)");
    }
    // Positional arguments.
    cmdline->AddPositionalOption("INPUT", /* required = */ true, input_help,
                                 &file_in);
    cmdline->AddPositionalOption("OUTPUT", /* required = */ true,
                                 "the compressed JXL output file", &file_out);

    // Flags.

    cmdline->AddHelpText("\nBasic options:", 0);

    // Target distance/size/bpp
    opt_distance_id = cmdline->AddOptionValue(
        'd', "distance", "DISTANCE",
        "Target visual distance in JND units, range: 0.0 .. 25.0.\n"
        "    0.0 = mathematically lossless, default for JPEG/GIF input.\n"
        "    1.0 = visually lossless, default for other input.\n"
        "    Recommended range: 0.5 .. 3.0. Higher values allow more "
        "distortion.\n"
        "Mutually exclusive with --quality.",
        &distance, &ParseFloat);

    // High-level options
    opt_quality_id = cmdline->AddOptionValue(
        'q', "quality", "QUALITY",
        "Internally mapped to --distance, range: 0 .. 100.\n"
        "    100 = mathematically lossless. 90 = visually lossless.\n"
        "    Quality values roughly match libjpeg quality.\n"
        "    Recommended range: 68 .. 96. Mutually exclusive with --distance.",
        &quality, &ParseFloat);

    cmdline->AddOptionValue(
        'e', "effort", "EFFORT",
        "Encoder effort, range: 1 .. 10, default = 7.\n"
        "    Higher values allow more computation, generally achieving smaller "
        "output at same quality.\n"
        "    For lossy encoding, higher effort should achieve more accurate "
        "quality.",
        &effort, &ParseUnsigned);

    cmdline->AddOptionFlag('V', "version",
                           "Print encoder library version number and exit.",
                           &version, &SetBooleanTrue);

    cmdline->AddOptionFlag('\0', "quiet", "Minimal printing.", &quiet,
                           &SetBooleanTrue);

    cmdline->AddOptionFlag('v', "verbose",
                           "Verbose printing; can be repeated and also applies "
                           "to help (!).",
                           &verbose, &SetBooleanTrue);

    cmdline->AddHelpText("\nAdvanced options:", 1);

    opt_alpha_distance_id = cmdline->AddOptionValue(
        'a', "alpha_distance", "DISTANCE",
        "Target visual distance for the alpha channel, range: 0.0 .. 25.0, "
        "default = 0.0.\n"
        "    0.0 = mathematically lossless. 1.0 = visually lossless.\n"
        "    Recommended range: 0.5 .. 3.0.",
        &alpha_distance, &ParseFloat, 1);

    cmdline->AddOptionValue(
        '\0', "strip_alpha", "-1|0|1|2",
        "Alpha stripping mode:\n"
        "    -1 = Encoder chooses (default: strip if empty for lossy, "
        "keep for lossless).\n"
        "     0 = Never strip (always keep alpha).\n"
        "     1 = Always strip alpha.\n"
        "     2 = Strip if empty (fully opaque).",
        &strip_alpha, &ParseInt64, 1);

    cmdline->AddOptionFlag('p', "progressive",
                           "More progressive/responsive decoding.",
                           &progressive, &SetBooleanTrue, 1);

    cmdline->AddOptionValue(
        '\0', "group_order", "0|1",
        "Order in which groups are stored in the codestream for progressive "
        "rendering, default = 0.\n"
        "    0 = scanline order. 1 = center-first order.",
        &group_order, &ParseOverride, 1);

    cmdline->AddOptionValue(
        '\0', "container", "0|1",
        "0 = do not use the container format unless it is needed.\n"
        "    1 = use the container format even if it is not needed.",
        &container, &ParseOverride, 1);

    cmdline->AddOptionValue('\0', "compress_boxes", "0|1",
                            "Disable/enable Brotli compression for metadata "
                            "boxes, default = 1. 0 = disable. 1 = enable.",
                            &compress_boxes, &ParseOverride, 1);

    cmdline->AddOptionValue(
        '\0', "brotli_effort", "EFFORT",
        "Brotli effort, range: 0 .. 11, default = 9.\n"
        "    Higher values allow more computation targeting higher density.",
        &brotli_effort, &ParseUnsigned, 1);

    cmdline->AddOptionValue('m', "modular", "0|1",
                            "0 = use VarDCT mode. 1 = use modular mode. "
                            "Default = encoder chooses.",
                            &modular, &ParseOverride, 1);

    // JPEG modes: parallel Brunsli, pixels to JPEG, or JPEG to Brunsli
    opt_lossless_jpeg_id = cmdline->AddOptionValue(
        'j', "lossless_jpeg", "0|1",
        "0 = decode JPEG input to pixels and reencode. "
        "1 = losslessly transcode JPEG data. Default = 1.",
        &lossless_jpeg, &ParseSigned, 1);

    cmdline->AddOptionValue('\0', "num_threads", "THREADS",
                            "Number of worker threads, default = -1.\n"
                            "    -1 = use machine default. 0 = do not use "
                            "multithreading.",
                            &num_threads, &ParseSigned, 1);

    cmdline->AddOptionValue('\0', "photon_noise_iso", "ISO_FILM_SPEED",
                            "Add noise to the image emulating photographic "
                            "film or sensor noise, default = 0.\n"
                            "    Higher values add more noise, e.g. 100 gives "
                            "a low amount of noise, 3200 gives a lot of noise.",
                            &photon_noise_iso, &ParsePhotonNoiseParameter, 1);

    cmdline->AddOptionValue(
        '\0', "intensity_target", "NITS",
        "Upper bound on the intensity level present in the image, in nits.\n"
        "    0 = choose a sensible value based on the color encoding. "
        "Default = 0.",
        &intensity_target, &ParseIntensityTarget, 1);

    cmdline->AddOptionValue(
        'x', "dec-hints", "key=value",
        "Use with 'raw' formats like PPM which do not store colorspace "
        "information\n"
        "    and metadata, or to strip or modify metadata from formats that "
        "do.\n"
        "    The key 'color_space' indicates an enumerated ColorEncoding, for "
        "example:\n"
        "      -x color_space=RGB_D65_SRG_Per_SRG is sRGB with perceptual "
        "rendering intent\n"
        "      -x color_space=RGB_D65_202_Rel_PeQ is Rec.2100 PQ with relative "
        "rendering intent\n"
        "    Shorthands: sRGB, DisplayP3, Adobe98, ProPhoto, Rec2100PQ, "
        "Rec2100HLG\n"
        "    The key 'icc_pathname' refers to a binary file containing an ICC "
        "profile.\n"
        "    The keys 'exif', 'xmp', and 'jumbf' refer to a binary file "
        "containing metadata;\n"
        "    existing metadata of the same type will be overwritten.\n"
        "    Specific metadata can be stripped using e.g. -x strip=exif.\n"
        "    Stripping metadata with lossless JPEG recompression won't "
        "allow reconstruction,\n"
        "    hence `--allow_jpeg_reconstruction=0` must be passed in this "
        "case.",
        &color_hints_proxy, &ParseAndAppendKeyValue<ColorHintsProxy>, 1);

    cmdline->AddHelpText("\nMore advanced options:", 2);

    cmdline->AddOptionValue('\0', "allow_jpeg_reconstruction", "0|1",
                            "Disable/enable storing JPEG reconstruction "
                            "metadata with lossless JPEG transcoding, \n"
                            "    default = 1. 0 = disable. 1 = enable.",
                            &allow_jpeg_reconstruction, &ParseSigned, 2);

    cmdline->AddOptionValue('\0', "codestream_level", "-1|5|10",
                            "The codestream level.", &codestream_level,
                            &ParseInt64, 2);

    cmdline->AddOptionValue(
        '\0', "buffering", "-1..3",
        "Controls how much input buffering libjxl uses, affecting memory usage "
        "and compression quality.\n    "
        "-1 = encoder chooses (default). "
        "0 = buffer entire image (most memory, best compression).\n    "
        "1 = stream input for large images. "
        "2 = stream input with a lower threshold.\n    "
        "3 = deprecated; use --output_mode to control output streaming.",
        &buffering, &ParseInt64, -1);

    cmdline->AddOptionValue('\0', "faster_decoding", "0..4",
                            "Higher values improve decode speed "
                            "at the expense of quality or density, "
                            "default = 0.",
                            &faster_decoding, &ParseUnsigned, 2);

    cmdline->AddOptionValue('\0', "premultiply", "-1|0|1",
                            "Force premultiplied (associated) alpha.",
                            &premultiply, &ParseSigned, 2);

    cmdline->AddOptionValue('\0', "keep_invisible", "0|1",
                            "0 = allow modifying invisible pixels for better "
                            "density, default for lossy output.\n"
                            "    1 = preserve colors of invisible pixels, "
                            "default for lossless output.",
                            &keep_invisible, &ParseOverride, 2);

    cmdline->AddOptionValue(
        '\0', "center_x", "-1..XSIZE",
        "Set the horizontal position of center for center-first group "
        "ordering, range: [-1 .. xsize).\n"
        "    -1 = middle of the image. Default = -1.",
        &center_x, &ParseInt64, 2);

    cmdline->AddOptionValue(
        '\0', "center_y", "-1..YSIZE",
        "Set the vertical position of center for center-first group ordering, "
        "range: [-1 .. xsize).\n"
        "    -1 = middle of the image. Default = -1.",
        &center_y, &ParseInt64, 2);

    // Flags.
    cmdline->AddOptionFlag('\0', "progressive_ac",
                           "Use the progressive mode for AC.", &progressive_ac,
                           &SetBooleanTrue, 2);

    cmdline->AddOptionFlag(
        '\0', "qprogressive_ac",
        "Use the progressive mode for AC with shift quantization.",
        &qprogressive_ac, &SetBooleanTrue, 2);

    cmdline->AddOptionValue(
        '\0', "progressive_dc", "-1..2",
        "Number of progressive-DC frames, default = -1. -1 = encoder chooses.\n"
        "    0 = disable. 1 = extra 64x64 low-resolution pass. 2 = extra "
        "512x512 and 64x64 passes.",
        &progressive_dc, &ParseInt64, 2);

    cmdline->AddOptionValue(
        '\0', "resampling", "-1|1|2|4|8",
        "Resampling for color channels, default = -1.\n"
        "    -1 = apply resampling only for very low quality.\n"
        "    1 = 1x1 downsampling. 2 = 2x2 downsampling. 4 = 4x4 downsampling. "
        "8 = 8x8 downsampling.",
        &resampling, &ParseInt64, 2);

    cmdline->AddOptionValue('\0', "ec_resampling", "-1|1|2|4|8",
                            "Resampling for extra channels. Same as "
                            "--resampling but for extra channels like alpha.",
                            &ec_resampling, &ParseInt64, 2);

    cmdline->AddOptionFlag('\0', "already_downsampled",
                           "Do not downsample before encoding, but still "
                           "signal that the decoder should upsample.",
                           &already_downsampled, &SetBooleanTrue, 2);

    cmdline->AddOptionValue(
        '\0', "upsampling_mode", "-1|0|1",
        "Decoder upsampling mode, mostly useful in combination with "
        "--already_downsampled.\n"
        "    -1 = non-separable upsampling. 0 = nearest neighbor (useful for "
        "pixel art). Default = -1.",
        &upsampling_mode, &ParseInt64, 2);

    cmdline->AddOptionValue(
        '\0', "epf", "-1..3",
        "Edge preserving filter strength, default = -1. -1 = encoder chooses.",
        &epf, &ParseInt64, 2);

    cmdline->AddOptionValue('\0', "gaborish", "0|1",
                            "0 = don't use the gaborish filter. 1 = use "
                            "gaborish. Default = encoder chooses.",
                            &gaborish, &ParseOverride, 2);

    cmdline->AddOptionValue(
        '\0', "override_bitdepth", "BITDEPTH",
        "Set the bit depth, default = 0. 0 = use the input image bit depth.",
        &override_bitdepth, &ParseUnsigned, 2);

    cmdline->AddHelpText("\nOptions for experimentation / benchmarking:", 3);

    cmdline->AddOptionValue(
        '\0', "noise", "0|1",
        "Disable/enable adaptive noise generation, default = encoder chooses. "
        "0 = disable. 1 = enable.\n"
        "    It is recommended to use --photon_noise_iso instead.",
        &noise, &ParseOverride, 3);

    cmdline->AddOptionValue(
        '\0', "jpeg_reconstruction_cfl", "0|1",
        "Disable/enable chroma-from-luma (CFL) for lossless "
        "JPEG reconstruction.\n"
        "    0 = disable. 1 = enable.",
        &jpeg_reconstruction_cfl, &ParseOverride, 3);

    cmdline->AddOptionValue(
        '\0', "jpeg_reconstruction_lfs", "-1|0|1",
        "Disable/enable LF Smoothing for lossless "
        "JPEG reconstruction.\n"
        "    -1 = default (let encoder decide), 0 = disable, 1 = enable.",
        &jpeg_reconstruction_lfs, &ParseInt64, -1);

    cmdline->AddOptionValue('\0', "num_reps", "REPS",
                            "How many times to compress, for benchmarking.",
                            &num_reps, &ParseUnsigned, 3);

    cmdline->AddOptionFlag('\0', "streaming_input",
                           "Enable streaming processing of the input file, "
                           "supported for PPM and PGM input.",
                           &streaming_input, &SetBooleanTrue, 3);

    cmdline->AddOptionFlag('\0', "streaming_output",
                           "Enable incremental writing of the output file.",
                           &streaming_output, &SetBooleanTrue, 3);

    cmdline->AddOptionValue(
        '\0', "output_mode", "-1..2",
        "Output mode: -1 = default (let encoder decide),"
        "0 = buffer output internally./n"
        "    1 = streaming with seeking, 2 = OOO jxlp"
        "(ftyp v1, no seeking required).",
        &output_mode, &ParseInt64, 3);

    cmdline->AddOptionFlag('\0', "disable_output",
                           "Do not write an output file.", &disable_output,
                           &SetBooleanTrue, 3);

    cmdline->AddOptionValue(
        '\0', "dots", "0|1",
        "Disable/enable dots generation. 0 = disable. 1 = enable. "
        "Default = encoder chooses.",
        &dots, &ParseOverride, 3);

    cmdline->AddOptionValue(
        '\0', "patches", "0|1",
        "Disable/enable patches generation. 0 = disable. 1 = enable. "
        "Default = encoder chooses.",
        &patches, &ParseOverride, 3);

    cmdline->AddOptionValue(
        '\0', "frame_indexing", "INDICES",
        // TODO(tfish): Add a more convenient vanilla alternative.
        "INDICES is of the form '^(0*|1[01]*)'. The i-th position indicates "
        "whether the i-th\n"
        "    frame will be indexed in the frame index box.",
        &frame_indexing, &ParseString, 3);

    cmdline->AddOptionFlag(
        '\0', "allow_expert_options",
        "Allow setting effort to 11 for somewhat denser lossless "
        "compression at an extreme compute cost.",
        &allow_expert_options, &SetBooleanTrue, 3);

    cmdline->AddOptionFlag('\0', "disable_perceptual_optimizations",
                           "Disable perceptual optimizations.",
                           &disable_perceptual_optimizations, &SetBooleanTrue,
                           4);

    cmdline->AddHelpText("\nModular mode options:", 4);

    // modular mode options
    cmdline->AddOptionValue(
        'I', "iterations", "PERCENT",
        "Percentage of pixels used to learn MA trees, default = -1.\n"
        "    -1 = encoder chooses. 0 = don't use MA trees.\n"
        "    Higher values use more memory and may result in better "
        "compression.",
        &modular_ma_tree_learning_percent, &ParseFloat, 4);

    cmdline->AddOptionValue('C', "modular_colorspace", "-1..41",
                            "Color transform, default = -1. -1 = try several "
                            "per group, depending on effort. 0 = RGB (none).\n"
                            "    1 .. 41 = fixed RCT. 6 = YCoCg.",
                            &modular_colorspace, &ParseInt64, 4);

    opt_modular_group_size_id = cmdline->AddOptionValue(
        'g', "modular_group_size", "-1..3",
        "Group size, default = -1.\n"
        "    -1 = encoder chooses. 0 = 128x128. 1 = 256x256. 2 = 512x512. "
        "3 = 1024x1024.",
        &modular_group_size, &ParseInt64, 4);

    cmdline->AddOptionValue(
        'P', "modular_predictor", "0..15",
        "Predictor(s) to use. 0 = zero. 1 = left. 2 = top. 3 = avg0. 4 = "
        "select. 5 = gradient.\n"
        "    6 = weighted. 7 = topright. 8 = topleft. 9 = leftleft. "
        "10 = avg1. 11 = avg2. 12 = avg3.\n"
        "    13 = toptop predictive average. 14 = mix 5 and 6. 15 = mix "
        "everything.\n"
        "    Default = 14 at effort < 10 and 15 at effort 10.",
        &modular_predictor, &ParseInt64, 4);

    cmdline->AddOptionValue(
        'E', "modular_nb_prev_channels", "-1..11",
        "Maximum number of previous-channel MA tree properties to use, default "
        "-1. -1 = encoder chooses.",
        &modular_nb_prev_channels, &ParseInt64, 4);

    cmdline->AddOptionValue(
        '\0', "modular_palette_colors", "COLORS",
        "Use palette if number of colors is smaller than or equal to this.",
        &modular_palette_colors, &ParseInt64, 4);

    cmdline->AddOptionFlag(
        '\0', "modular_lossy_palette",
        "Use delta palette in a lossy way; it is recommended to also set "
        "--modular_palette_colors=0 \n"
        "    with this option to use the default palette only.",
        &modular_lossy_palette, &SetBooleanTrue, 4);

    cmdline->AddOptionValue('X', "pre-compact", "PERCENT",
                            "Use global channel palette if the number of "
                            "sample values is smaller\n"
                            "    than this percentage of the nominal range. ",
                            &modular_channel_colors_global_percent, &ParseFloat,
                            4);

    cmdline->AddOptionValue(
        'Y', "post-compact", "PERCENT",
        "Use local (per-group) channel palette if the number of sample values "
        "is\n"
        "    smaller than this percentage of the nominal range.",
        &modular_channel_colors_group_percent, &ParseFloat, 4);

    opt_responsive_id = cmdline->AddOptionValue(
        'R', "responsive", "0|1",
        "0 = don't apply the Squeeze transform. Default for lossless output.\n"
        "    1 = apply the Squeeze transform. Default for lossy output.",
        &responsive, &ParseInt64, 4);
  }

  // Common flags.
  const char* file_in = nullptr;
  const char* file_out = nullptr;

  bool version = false;
  jxl::Override container = jxl::Override::kDefault;
  bool quiet = false;
  bool disable_output = false;

  jxl::Override print_profile = jxl::Override::kDefault;
  bool streaming_input = false;
  bool streaming_output = false;
  int64_t output_mode = -1;

  bool verbose = false;

  // Decoding source image flags
  ColorHintsProxy color_hints_proxy;

  // JXL flags
  size_t override_bitdepth = 0;
  size_t num_reps = 1;
  int32_t num_threads = -1;
  float intensity_target = 0;

  // Whether to perform lossless transcoding with kVarDCT or kJPEG encoding.
  // If true, attempts to load JPEG coefficients instead of pixels.
  // Reset to false if input image is not a JPEG.
  JXL_BOOL lossless_jpeg = JXL_TRUE;

  JXL_BOOL allow_jpeg_reconstruction = JXL_TRUE;

  float quality = -1001.f;  // Default to lossless if input is already lossy,
                            // or to VarDCT otherwise.
  bool progressive = false;
  bool progressive_ac = false;
  bool qprogressive_ac = false;
  bool modular_lossy_palette = false;
  int64_t progressive_dc = -1;
  int64_t upsampling_mode = -1;
  int64_t jpeg_reconstruction_lfs = -1;
  int32_t premultiply = -1;
  bool already_downsampled = false;
  jxl::Override jpeg_reconstruction_cfl = jxl::Override::kDefault;
  jxl::Override modular = jxl::Override::kDefault;
  jxl::Override keep_invisible = jxl::Override::kDefault;
  jxl::Override dots = jxl::Override::kDefault;
  jxl::Override patches = jxl::Override::kDefault;
  jxl::Override gaborish = jxl::Override::kDefault;
  jxl::Override group_order = jxl::Override::kDefault;
  jxl::Override compress_boxes = jxl::Override::kDefault;
  jxl::Override noise = jxl::Override::kDefault;

  bool allow_expert_options = false;
  bool disable_perceptual_optimizations = false;

  size_t faster_decoding = 0;
  int64_t resampling = -1;
  int64_t ec_resampling = -1;
  int64_t epf = -1;
  int64_t center_x = -1;
  int64_t center_y = -1;
  int64_t modular_group_size = -1;
  int64_t modular_predictor = -1;
  int64_t modular_colorspace = -1;
  float modular_channel_colors_global_percent = -1.f;
  float modular_channel_colors_group_percent = -1.f;
  int64_t modular_palette_colors = -1;
  int64_t modular_nb_prev_channels = -1;
  float modular_ma_tree_learning_percent = -1.f;
  float photon_noise_iso = 0;
  int64_t codestream_level = -1;
  int64_t buffering = -1;
  int64_t responsive = -1;
  float distance = 1.0;
  float alpha_distance = 1.0;
  size_t effort = 7;
  size_t brotli_effort = 9;
  std::string frame_indexing;

  // References (ids) of specific options to check if they were matched.
  CommandLineParser::OptionId opt_lossless_jpeg_id = -1;
  CommandLineParser::OptionId opt_responsive_id = -1;
  CommandLineParser::OptionId opt_distance_id = -1;
  CommandLineParser::OptionId opt_alpha_distance_id = -1;
  CommandLineParser::OptionId opt_quality_id = -1;
  CommandLineParser::OptionId opt_modular_group_size_id = -1;
  int64_t strip_alpha = -1;
};

const char* ModeFromArgs(const CompressArgs& args) {
  if (FROM_JXL_BOOL(args.lossless_jpeg)) return "JPEG";
  if (args.modular == jxl::Override::kOn || args.distance == 0)
    return "Modular";
  return "VarDCT";
}

std::string DistanceFromArgs(const CompressArgs& args) {
  char buf[100];
  if (FROM_JXL_BOOL(args.lossless_jpeg)) {
    snprintf(buf, sizeof(buf), "lossless transcode");
  } else if (args.distance == 0) {
    snprintf(buf, sizeof(buf), "lossless");
  } else {
    snprintf(buf, sizeof(buf), "d%.3f", args.distance);
  }
  return buf;
}

void PrintMode(jxl::extras::PackedPixelFile& ppf, const double decode_mps,
               size_t num_bytes, const CompressArgs& args,
               jpegxl::tools::CommandLineParser& cmdline) {
  const char* mode = ModeFromArgs(args);
  const std::string distance = DistanceFromArgs(args);
  if (FROM_JXL_BOOL(args.lossless_jpeg)) {
    cmdline.VerbosePrintf(1, "Read JPEG image with %" PRIuS " bytes.\n",
                          num_bytes);
  } else if (num_bytes > 0) {
    cmdline.VerbosePrintf(
        1, "Read %" PRIuS "x%" PRIuS " image, %" PRIuS " bytes, %.1f MP/s\n",
        static_cast<size_t>(ppf.info.xsize),
        static_cast<size_t>(ppf.info.ysize), num_bytes, decode_mps);
  }
  cmdline.VerbosePrintf(
      0, "Encoding [%s%s, %s, effort: %" PRIuS,
      (args.container == jxl::Override::kOn ? "Container | " : ""), mode,
      distance.c_str(), args.effort);
  if (args.container == jxl::Override::kOn) {
    if (FROM_JXL_BOOL(args.lossless_jpeg) &&
        FROM_JXL_BOOL(args.allow_jpeg_reconstruction))
      cmdline.VerbosePrintf(0, " | JPEG reconstruction data");
    if (!ppf.metadata.exif.empty()) {
      cmdline.VerbosePrintf(0, " | %" PRIuS "-byte Exif",
                            ppf.metadata.exif.size());
    }
    if (!ppf.metadata.xmp.empty()) {
      cmdline.VerbosePrintf(0, " | %" PRIuS "-byte XMP",
                            ppf.metadata.xmp.size());
    }
    if (!ppf.metadata.jumbf.empty()) {
      cmdline.VerbosePrintf(0, " | %" PRIuS "-byte JUMBF",
                            ppf.metadata.jumbf.size());
    }
  }
  cmdline.VerbosePrintf(0, "]\n");
}

bool IsJPG(const std::vector<uint8_t>& image_data) {
  return (image_data.size() >= 2 && image_data[0] == 0xFF &&
          image_data[1] == 0xD8);
}

template <typename T>
using flag_check_fn = std::function<bool(T)>;

template <typename T>
void ProcessFlag(
    const char* flag_name, T flag_value,
    JxlEncoderFrameSettingId encoder_option,
    jxl::extras::JXLCompressParams* params,
    const flag_check_fn<T>& flag_check = [](T x) { return true; },
    const std::string& error = "") {
  bool ok = flag_check(flag_value);
  if (!ok) {
    std::cerr << "Invalid flag value for --" << flag_name
              << (error.empty() ? "." : ": ") << error << "\n";
    exit(EXIT_FAILURE);
  }
  params->options.emplace_back(
      jxl::extras::JXLOption(encoder_option, flag_value, 0));
}

void ProcessBoolFlag(jxl::Override flag_value,
                     JxlEncoderFrameSettingId encoder_option,
                     jxl::extras::JXLCompressParams* params) {
  if (flag_value != jxl::Override::kDefault) {
    int64_t value = flag_value == jxl::Override::kOn ? 1 : 0;
    params->options.emplace_back(encoder_option, value, 0);
  }
}

void SetDistanceFromFlags(CommandLineParser* cmdline, CompressArgs* args,
                          jxl::extras::JXLCompressParams* params,
                          const jxl::extras::Codec& codec) {
  bool distance_set = cmdline->GetOption(args->opt_distance_id)->matched();
  bool alpha_distance_set =
      cmdline->GetOption(args->opt_alpha_distance_id)->matched();
  bool quality_set = cmdline->GetOption(args->opt_quality_id)->matched();
  if ((distance_set && (args->distance != 0.0)) && args->lossless_jpeg) {
    std::cerr << "Must not set non-zero distance in combination with "
                 "--lossless_jpeg=1, which is set by default.\n";
    exit(EXIT_FAILURE);
  }
  if ((quality_set && (args->quality != 100)) && args->lossless_jpeg) {
    std::cerr << "Must not set quality below 100 in combination with "
                 "--lossless_jpeg=1, which is set by default.\n";
    exit(EXIT_FAILURE);
  }
  if (quality_set) {
    if (distance_set) {
      std::cerr << "Must not set both --distance and --quality.\n";
      exit(EXIT_FAILURE);
    }
    args->distance = JxlEncoderDistanceFromQuality(args->quality);
    distance_set = true;
  }

  if (!distance_set) {
    bool lossy_input = (codec == jxl::extras::Codec::kJPG ||
                        codec == jxl::extras::Codec::kGIF);
    args->distance = lossy_input ? 0.0 : 1.0;
  } else if (args->distance > 0) {
    args->lossless_jpeg = JXL_FALSE;
  }
  params->distance = args->distance;
  params->alpha_distance = alpha_distance_set ? args->alpha_distance : 0;
}

void ProcessFlags(const jxl::extras::Codec codec,
                  const jxl::extras::PackedPixelFile& ppf,
                  const std::vector<uint8_t>* jpeg_bytes,
                  CommandLineParser* cmdline, CompressArgs* args,
                  jxl::extras::JXLCompressParams* params) {
  // Tuning flags.
  ProcessBoolFlag(args->modular, JXL_ENC_FRAME_SETTING_MODULAR, params);
  ProcessBoolFlag(args->keep_invisible, JXL_ENC_FRAME_SETTING_KEEP_INVISIBLE,
                  params);
  ProcessBoolFlag(args->dots, JXL_ENC_FRAME_SETTING_DOTS, params);
  ProcessBoolFlag(args->patches, JXL_ENC_FRAME_SETTING_PATCHES, params);
  ProcessBoolFlag(args->gaborish, JXL_ENC_FRAME_SETTING_GABORISH, params);
  ProcessBoolFlag(args->group_order, JXL_ENC_FRAME_SETTING_GROUP_ORDER, params);
  ProcessBoolFlag(args->noise, JXL_ENC_FRAME_SETTING_NOISE, params);

  params->allow_expert_options = args->allow_expert_options;
  if (args->strip_alpha < -1 || args->strip_alpha > 2) {
    std::cerr << "Invalid --strip_alpha. Must be -1, 0, 1, or 2.\n";
    exit(EXIT_FAILURE);
  }
  params->strip_alpha = static_cast<int32_t>(args->strip_alpha);
  if (args->disable_perceptual_optimizations) {
    params->AddOption(JXL_ENC_FRAME_SETTING_DISABLE_PERCEPTUAL_HEURISTICS, 1);
  }

  if (!args->frame_indexing.empty()) {
    bool must_be_all_zeros = args->frame_indexing[0] != '1';
    for (char c : args->frame_indexing) {
      if (c == '1') {
        if (must_be_all_zeros) {
          std::cerr << "Invalid --frame_indexing. If the first character is "
                       "'0', all must be '0'.\n";
          exit(EXIT_FAILURE);
        }
      } else if (c != '0') {
        std::cerr << "Invalid --frame_indexing. Must match the pattern "
                     "'^(0*|1[01]*)$'.\n";
        exit(EXIT_FAILURE);
      }
    }
  }

  if (args->allow_expert_options) {
    ProcessFlag<int64_t>(
        "effort", args->effort, JXL_ENC_FRAME_SETTING_EFFORT, params,
        [](int64_t x) { return (1 <= x && x <= 11); },
        "Valid range is {1, 2, ..., 11}.");
  } else {
    ProcessFlag<int64_t>(
        "effort", args->effort, JXL_ENC_FRAME_SETTING_EFFORT, params,
        [](int64_t x) { return (1 <= x && x <= 10); },
        "Valid range is {1, 2, ..., 10}.");
  }
  ProcessFlag<int64_t>(
      "brotli_effort", args->brotli_effort, JXL_ENC_FRAME_SETTING_BROTLI_EFFORT,
      params, [](int64_t x) { return (-1 <= x && x <= 11); },
      "Valid range is {-1, 0, 1, ..., 11}.");
  ProcessFlag<int64_t>(
      "buffering", args->buffering, JXL_ENC_FRAME_SETTING_BUFFERING, params,
      [](int64_t x) { return (-1 <= x && x <= 3); },
      "Valid values are -1, 0, 1, 2, 3.");
  ProcessFlag<int64_t>(
      "epf", args->epf, JXL_ENC_FRAME_SETTING_EPF, params,
      [](int64_t x) { return (-1 <= x && x <= 3); },
      "Valid range is {-1, 0, 1, 2, 3}.");
  ProcessFlag<int64_t>(
      "faster_decoding", args->faster_decoding,
      JXL_ENC_FRAME_SETTING_DECODING_SPEED, params,
      [](int64_t x) { return (0 <= x && x <= 4); },
      "Valid range is {0, 1, 2, 3, 4}.");
  ProcessFlag<int64_t>(
      "resampling", args->resampling, JXL_ENC_FRAME_SETTING_RESAMPLING, params,
      [](int64_t x) {
        return (x == -1 || x == 1 || x == 2 || x == 4 || x == 8);
      },
      "Valid values are {-1, 1, 2, 4, 8}.");
  ProcessFlag<int64_t>(
      "ec_resampling", args->ec_resampling,
      JXL_ENC_FRAME_SETTING_EXTRA_CHANNEL_RESAMPLING, params,
      [](int64_t x) {
        return (x == -1 || x == 1 || x == 2 || x == 4 || x == 8);
      },
      "Valid values are {-1, 1, 2, 4, 8}.");
  ProcessFlag("photon_noise_iso", args->photon_noise_iso,
              JXL_ENC_FRAME_SETTING_PHOTON_NOISE, params);
  ProcessFlag("already_downsampled",
              static_cast<int64_t>(args->already_downsampled),
              JXL_ENC_FRAME_SETTING_ALREADY_DOWNSAMPLED, params);
  if (args->already_downsampled) params->already_downsampled = args->resampling;

  SetDistanceFromFlags(cmdline, args, params, codec);

  bool responsive_set = cmdline->GetOption(args->opt_responsive_id)->matched();

  // Set progressive options before processing flags
  if (args->progressive) {
    // progressive_ac and qprogressive_ac should be made into
    // a single parameter like progressive_dc to allow overriding.
    args->progressive_ac = true;
    if (args->progressive_dc == -1) {
      args->progressive_dc = 1;
    }
    if (args->group_order == jxl::Override::kDefault) {
      args->group_order = jxl::Override::kOn;
    }
    if (args->patches == jxl::Override::kDefault) {
      args->patches = jxl::Override::kOff;
    }
    if (args->responsive == -1) {
      args->responsive = 1;
      responsive_set = true;
    }
  }

  if (args->group_order != jxl::Override::kOn &&
      (args->center_x != -1 || args->center_y != -1)) {
    std::cerr << "Invalid flag combination. Setting --center_x or --center_y "
              << "requires setting --group_order=1.\n";
    exit(EXIT_FAILURE);
  }
  ProcessFlag<int64_t>(
      "center_x", args->center_x, JXL_ENC_FRAME_SETTING_GROUP_ORDER_CENTER_X,
      params, [](int64_t x) { return (x >= -1); },
      "Valid values are: -1 or [0 .. xsize).");
  ProcessFlag<int64_t>(
      "center_y", args->center_y, JXL_ENC_FRAME_SETTING_GROUP_ORDER_CENTER_Y,
      params, [](int64_t y) { return y >= -1; },
      "Valid values are: -1 or [0 .. ysize).");

  // Progressive/responsive mode settings.
  ProcessFlag<int64_t>(
      "progressive_dc", args->progressive_dc,
      JXL_ENC_FRAME_SETTING_PROGRESSIVE_DC, params,
      [](int64_t x) { return (-1 <= x && x <= 2); },
      "Valid range is {-1, 0, 1, 2}.");
  ProcessFlag("progressive_ac", static_cast<int64_t>(args->progressive_ac),
              JXL_ENC_FRAME_SETTING_PROGRESSIVE_AC, params);

  if (responsive_set) {
    ProcessFlag("responsive", args->responsive,
                JXL_ENC_FRAME_SETTING_RESPONSIVE, params);
  }
  if (args->qprogressive_ac) {
    ProcessFlag("qprogressive_ac", static_cast<int64_t>(1),
                JXL_ENC_FRAME_SETTING_QPROGRESSIVE_AC, params);
  }

  // Modular mode related.
  ProcessFlag<int64_t>(
      "modular_group_size", args->modular_group_size,
      JXL_ENC_FRAME_SETTING_MODULAR_GROUP_SIZE, params,
      [](int64_t x) { return (-1 <= x && x <= 3); },
      "Valid range is {-1, 0, 1, 2, 3}.");
  ProcessFlag<int64_t>(
      "modular_predictor", args->modular_predictor,
      JXL_ENC_FRAME_SETTING_MODULAR_PREDICTOR, params,
      [](int64_t x) { return (-1 <= x && x <= 15); },
      "Valid range is {-1, 0, 1, ..., 15}.");
  ProcessFlag<int64_t>(
      "modular_colorspace", args->modular_colorspace,
      JXL_ENC_FRAME_SETTING_MODULAR_COLOR_SPACE, params,
      [](int64_t x) { return (-1 <= x && x <= 41); },
      "Valid range is {-1, 0, 1, ..., 41}.");
  ProcessFlag<float>(
      "modular_ma_tree_learning_percent",
      args->modular_ma_tree_learning_percent,
      JXL_ENC_FRAME_SETTING_MODULAR_MA_TREE_LEARNING_PERCENT, params,
      [](float x) { return (-1 <= x && x <= 100); },
      "Valid range is [-1, 100].");
  ProcessFlag<int64_t>(
      "modular_nb_prev_channels", args->modular_nb_prev_channels,
      JXL_ENC_FRAME_SETTING_MODULAR_NB_PREV_CHANNELS, params,
      [](int64_t x) { return (-1 <= x && x <= 11); },
      "Valid range is {-1, 0, 1, ..., 11}.");
  if (args->modular_lossy_palette) {
    if (args->progressive || args->qprogressive_ac) {
      fprintf(stderr,
              "WARNING: --modular_lossy_palette is ignored in "
              "progressive mode.\n");
      args->modular_lossy_palette = false;
    }
  }
  ProcessFlag("modular_lossy_palette",
              static_cast<int64_t>(args->modular_lossy_palette),
              JXL_ENC_FRAME_SETTING_LOSSY_PALETTE, params);
  ProcessFlag<int64_t>(
      "modular_palette_colors", args->modular_palette_colors,
      JXL_ENC_FRAME_SETTING_PALETTE_COLORS, params,
      [](int64_t x) { return (-1 <= x); },
      "Valid values are: -1 or non-negative.");
  ProcessFlag<float>(
      "modular_channel_colors_global_percent",
      args->modular_channel_colors_global_percent,
      JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GLOBAL_PERCENT, params,
      [](float x) { return (-1 <= x && x <= 100); },
      "Valid range is [-1, 100].");
  ProcessFlag<float>(
      "modular_channel_colors_group_percent",
      args->modular_channel_colors_group_percent,
      JXL_ENC_FRAME_SETTING_CHANNEL_COLORS_GROUP_PERCENT, params,
      [](float x) { return (-1 <= x && x <= 100); },
      "Valid range is [-1, 100].");

  if (args->num_threads < -1) {
    std::cerr
        << "Invalid flag value for --num_threads: must be -1, 0 or positive.\n";
    exit(EXIT_FAILURE);
  }
  // JPEG specific options.
  if (jpeg_bytes) {
    ProcessBoolFlag(args->jpeg_reconstruction_cfl,
                    JXL_ENC_FRAME_SETTING_JPEG_RECON_CFL, params);
    ProcessFlag<int64_t>(
      "jpeg_reconstruction_lfs", args->jpeg_reconstruction_lfs,
      JXL_ENC_FRAME_SETTING_JPEG_RECON_LFS, params,
      [](int64_t x) { return (-1 <= x && x <= 1); },
      "Valid values are -1, 0, 1.");
    ProcessBoolFlag(args->compress_boxes,
                    JXL_ENC_FRAME_SETTING_JPEG_COMPRESS_BOXES, params);
  }
  // Set per-frame options.
  for (size_t num_frame = 0; num_frame < ppf.num_frames(); ++num_frame) {
    if (num_frame < args->frame_indexing.size() &&
        args->frame_indexing[num_frame] == '1') {
      int64_t value = 1;
      params->options.emplace_back(JXL_ENC_FRAME_INDEX_BOX, value, num_frame);
    }
  }
  // Copy over the rest of the non-option params.
  params->use_container = args->container == jxl::Override::kOn;
  params->jpeg_store_metadata = FROM_JXL_BOOL(args->allow_jpeg_reconstruction);
  params->intensity_target = args->intensity_target;
  params->override_bitdepth = args->override_bitdepth;
  params->codestream_level = args->codestream_level;
  params->premultiply = args->premultiply;
  params->compress_boxes = args->compress_boxes != jxl::Override::kOff;
  params->upsampling_mode = args->upsampling_mode;

  // If a metadata field is set to an empty value, it is stripped.
  // Make sure we also strip it when the input image is read with AddJPEGFrame
  (void)args->color_hints_proxy.target.Foreach(
      [&params](const std::string& key,
                const std::string& value) -> jxl::Status {
        if (value.empty()) {
          if (key == "exif") params->jpeg_strip_exif = true;
          if (key == "xmp") params->jpeg_strip_xmp = true;
          if (key == "jumbf") params->jpeg_strip_jumbf = true;
        }
        return true;
      });
}

struct JxlOutputProcessor {
  bool SetOutputPath(const std::string& path) {
    outfile = jxl::make_unique<FileWrapper>(path, "wb");
    if (!*outfile) {
      fprintf(stderr,
              "Could not open %s for writing\n"
              "Error: %s",
              path.c_str(), strerror(errno));
      return false;
    }
    return true;
  }

  JxlEncoderOutputProcessor GetOutputProcessor() {
    return JxlEncoderOutputProcessor{
        this, METHOD_TO_C_CALLBACK(&JxlOutputProcessor::GetBuffer),
        METHOD_TO_C_CALLBACK(&JxlOutputProcessor::ReleaseBuffer),
        METHOD_TO_C_CALLBACK(&JxlOutputProcessor::Seek),
        METHOD_TO_C_CALLBACK(&JxlOutputProcessor::SetFinalizedPosition)};
  }

  void* GetBuffer(size_t* size) {
    *size = std::min<size_t>(*size, 1u << 16);
    if (output.size() < *size) {
      output.resize(*size);
    }
    return output.data();
  }

  void ReleaseBuffer(size_t written_bytes) {
    if (outfile && *outfile &&
        fwrite(output.data(), 1, written_bytes, *outfile) != written_bytes) {
      JXL_WARNING("Failed to write %" PRIuS " bytes to output", written_bytes);
    }
    output.clear();
  }

  void Seek(uint64_t position) {  // NOLINT
    if (outfile && *outfile && fseek(*outfile, position, SEEK_SET) != 0) {
      JXL_WARNING("Failed to seek output.");
    }
  }

  void SetFinalizedPosition(uint64_t finalized_position) {
    this->finalized_position = finalized_position;
  }

  std::vector<uint8_t> output;
  size_t finalized_position = 0;
  std::unique_ptr<FileWrapper> outfile;
};

}  // namespace tools
}  // namespace jpegxl

int main(int argc, char** argv) {
  std::string version = jpegxl::tools::CodecConfigString(JxlEncoderVersion());
  jpegxl::tools::CompressArgs args;
  jpegxl::tools::CommandLineParser cmdline;
  args.AddCommandLineOptions(&cmdline);

  if (!cmdline.Parse(argc, const_cast<const char**>(argv))) {
    // Parse already printed the actual error cause.
    fprintf(stderr, "Use '%s -h' for more information\n", argv[0]);
    return jpegxl::tools::CjxlRetCode::ERR_PARSE;
  }

  if (args.version) {
    fprintf(stdout, "cjxl %s\n", version.c_str());
    fprintf(stdout, "Copyright (c) the JPEG XL Project\n");
    return jpegxl::tools::CjxlRetCode::OK;
  }

  if (!args.quiet) {
    fprintf(stderr, "JPEG XL encoder %s\n", version.c_str());
  }

  if (cmdline.HelpFlagPassed() || !args.file_in) {
    cmdline.PrintHelp();
    return jpegxl::tools::CjxlRetCode::OK;
  }

  if (!args.file_out && !args.disable_output) {
    std::cerr
        << "No output file specified and --disable_output flag not passed.\n";
    exit(EXIT_FAILURE);
  }

  if (args.file_out && args.disable_output && !args.quiet) {
    fprintf(stderr,
            "Encoding will be performed, but the result will be discarded.\n");
  }

  jxl::extras::JXLCompressParams params;
  jxl::extras::PackedPixelFile ppf;
  jxl::extras::Codec codec = jxl::extras::Codec::kUnknown;
  std::vector<uint8_t> image_data;
  std::vector<uint8_t>* jpeg_bytes = nullptr;
  size_t input_bytes = 0;
  double decode_mps = 0;
  size_t pixels = 0;
  bool try_non_streaming = true;
  jxl::extras::ChunkedPNMDecoder pnm_dec;
  if (args.streaming_input) {
    bool ok = [&]() -> jxl::Status {
      JXL_ASSIGN_OR_RETURN(pnm_dec,
                           jxl::extras::ChunkedPNMDecoder::Init(args.file_in));
      return true;
    }();
    if (!ok) {
      std::cerr << "Warning PPM/PGM streaming decoding failed, trying "
                   "non-streaming mode.\n";
    } else {  // ok
      if (!pnm_dec.InitializePPF(args.color_hints_proxy.target, &ppf)) {
        std::cerr
            << "Failed to initialize decoding with the given color hints\n";
        exit(EXIT_FAILURE);
      }
      codec = jxl::extras::Codec::kPNM;
      args.lossless_jpeg = JXL_FALSE;
      pixels = static_cast<size_t>(ppf.info.xsize) * ppf.info.ysize;
      try_non_streaming = false;
    }
  }
  if (try_non_streaming) {
    // Loading the input.
    // Depending on flags-settings, we want to either load a JPEG and
    // faithfully convert it to JPEG XL, or load (JPEG or non-JPEG)
    // pixel data.
    jpegxl::tools::FileWrapper f(args.file_in, "rb");
    if (!f) {
      std::cerr << "Reading image data failed.\n";
      exit(EXIT_FAILURE);
    }
    if (!jpegxl::tools::ReadFile(f, &image_data)) {
      std::cerr << "Reading image data failed.\n";
      exit(EXIT_FAILURE);
    }
    input_bytes = image_data.size();
    if (!jpegxl::tools::IsJPG(image_data)) args.lossless_jpeg = JXL_FALSE;
    ProcessFlags(codec, ppf, jpeg_bytes, &cmdline, &args, &params);
    if (!FROM_JXL_BOOL(args.lossless_jpeg)) {
      const double t0 = jxl::Now();
      jxl::Status status = jxl::extras::DecodeBytes(
          jxl::Bytes(image_data), args.color_hints_proxy.target, &ppf, nullptr,
          &codec, nullptr, /*coalescing=*/false);

      if (!status) {
        std::cerr << "Getting pixel data failed.\n";
        exit(EXIT_FAILURE);
      }
      if (ppf.frames.empty()) {
        std::cerr << "No frames on input file.\n";
        exit(EXIT_FAILURE);
      }
      pixels = static_cast<size_t>(ppf.info.xsize) * ppf.info.ysize;
      const double t1 = jxl::Now();
      decode_mps = pixels * ppf.info.num_color_channels * 1E-6 / (t1 - t0);
    }

    if (FROM_JXL_BOOL(args.lossless_jpeg) && jpegxl::tools::IsJPG(image_data)) {
      if (!cmdline.GetOption(args.opt_lossless_jpeg_id)->matched()) {
        std::cerr << "Note: Implicit-default for JPEG is lossless-transcoding. "
                  << "To silence this message, set --lossless_jpeg=(1|0).\n";
      }
      jpeg_bytes = &image_data;
      if (args.allow_jpeg_reconstruction) {
        (void)args.color_hints_proxy.target.Foreach([](const std::string& key,
                                                       const std::string& value)
                                                        -> jxl::Status {
          if (value.empty()) {
            if (key != "jumbf") {
              std::cerr
                  << "Cannot strip " << key
                  << " metadata, try setting --allow_jpeg_reconstruction=0. "
                     "Note that with that setting byte exact reconstruction "
                     "of the JPEG file won't be possible.\n";
              exit(EXIT_FAILURE);
            }
          }
          return true;
        });
      }
    }
  }

  ProcessFlags(codec, ppf, jpeg_bytes, &cmdline, &args, &params);

  if (!args.quiet) {
    PrintMode(ppf, decode_mps, input_bytes, args, cmdline);
  }

  if (!ppf.metadata.exif.empty()) {
    jxl::InterpretExif(ppf.metadata.exif, &ppf.info.orientation);
  }

  if (!ppf.metadata.exif.empty() || !ppf.metadata.xmp.empty() ||
      !ppf.metadata.jhgm.empty() || !ppf.metadata.jumbf.empty() ||
      !ppf.metadata.iptc.empty() ||
      (FROM_JXL_BOOL(args.lossless_jpeg) &&
       FROM_JXL_BOOL(args.allow_jpeg_reconstruction))) {
    if (args.container == jxl::Override::kDefault) {
      args.container = jxl::Override::kOn;
    } else if (args.container == jxl::Override::kOff) {
      cmdline.VerbosePrintf(
          1, "Stripping all metadata due to explicit container=0\n");
      ppf.metadata.exif.clear();
      ppf.metadata.xmp.clear();
      ppf.metadata.jumbf.clear();
      ppf.metadata.jhgm.clear();
      ppf.metadata.iptc.clear();
      args.allow_jpeg_reconstruction = JXL_FALSE;
    }
  }

  size_t num_worker_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads();
  int64_t flag_num_worker_threads = args.num_threads;
  if (flag_num_worker_threads > -1) {
    num_worker_threads = flag_num_worker_threads;
  }
  JxlThreadParallelRunnerPtr runner = JxlThreadParallelRunnerMake(
      /*memory_manager=*/nullptr, num_worker_threads);
  params.runner = JxlThreadParallelRunner;
  params.runner_opaque = runner.get();

  params.options.emplace_back(JXL_ENC_FRAME_SETTING_OUTPUT_MODE,
                              args.output_mode, 0);

  jpegxl::tools::SpeedStats stats;
  jpegxl::tools::JxlOutputProcessor output_processor;
  bool have_file_out = (args.file_out != nullptr);
  if (args.streaming_output) {
    params.output_processor = output_processor.GetOutputProcessor();
  }
  // Let the encoder validate settings before diagnosing this combination
  // or opening the streaming destination for writing.
  const bool missing_tree =
      jpeg_bytes == nullptr && args.modular == jxl::Override::kOn &&
      params.distance > 0 && args.modular_ma_tree_learning_percent == 0;
  const bool stream_to_file =
      args.streaming_output && have_file_out && !args.disable_output;
  bool reported_error = false;
  std::function<bool()> before_output;
  if (args.num_reps != 0 && (missing_tree || stream_to_file)) {
    before_output = [&]() {
      if (missing_tree) {
        std::cerr
            << "Lossy modular encoding requires MA tree learning. "
               "Remove -I 0 (--iterations=0) or use a positive percentage.\n";
      } else if (output_processor.outfile ||
                 output_processor.SetOutputPath(args.file_out)) {
        return true;
      }
      reported_error = true;
      return false;
    };
  }
  std::vector<uint8_t> compressed;
  for (size_t num_rep = 0; num_rep < args.num_reps; ++num_rep) {
    if (args.streaming_output) {
      output_processor.Seek(0);
      output_processor.SetFinalizedPosition(0);
    }
    const double t0 = jxl::Now();
    if (!EncodeImageJXL(params, ppf, jpeg_bytes,
                        args.streaming_output ? nullptr : &compressed,
                        before_output)) {
      if (!reported_error) fprintf(stderr, "EncodeImageJXL() failed.\n");
      return EXIT_FAILURE;
    }
    const double t1 = jxl::Now();
    stats.NotifyElapsed(t1 - t0);
    stats.SetImageSize(ppf.info.xsize, ppf.info.ysize);
  }
  size_t compressed_size = args.streaming_output
                               ? output_processor.finalized_position
                               : compressed.size();

  if (args.num_reps != 0 && !args.streaming_output && have_file_out &&
      !args.disable_output) {
    if (!jpegxl::tools::WriteFile(args.file_out, compressed)) {
      std::cerr << "Could not write jxl file.\n";
      return EXIT_FAILURE;
    }
  }
  if (!args.quiet) {
    if (compressed_size < 100000) {
      cmdline.VerbosePrintf(0, "Compressed to %" PRIuS " bytes ",
                            compressed_size);
    } else {
      cmdline.VerbosePrintf(0, "Compressed to %.1f kB ",
                            compressed_size * 0.001);
    }
    // For lossless jpeg-reconstruction, we don't print some stats, since we
    // don't have easy access to the image dimensions.
    if (args.container == jxl::Override::kOn) {
      cmdline.VerbosePrintf(0, "including container ");
    }
    if (!FROM_JXL_BOOL(args.lossless_jpeg)) {
      const double bpp =
          static_cast<double>(compressed_size * jxl::kBitsPerByte) / pixels;
      cmdline.VerbosePrintf(0, "(%.3f bpp%s).\n", bpp / ppf.num_frames(),
                            ppf.num_frames() == 1 ? "" : "/frame");
      JPEGXL_TOOLS_CHECK(stats.Print(num_worker_threads));
    } else {
      cmdline.VerbosePrintf(0, "\n");
    }
  }
  return EXIT_SUCCESS;
}
