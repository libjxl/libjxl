// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/enc_icc_codec.h"

#include <jxl/memory_manager.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/enc_ans.h"
#include "lib/jxl/enc_ans_params.h"
#include "lib/jxl/enc_aux_out.h"
#include "lib/jxl/fields.h"
#include "lib/jxl/icc_codec_common.h"
#include "lib/jxl/padded_bytes.h"

// Keep direct buffer arithmetic out of the ICC encoder.
#ifdef __clang__
#pragma clang diagnostic push
#if __has_warning("-Wunsafe-buffer-usage")
#pragma clang diagnostic error "-Wunsafe-buffer-usage"
#endif
#endif

namespace jxl {
namespace {

// Append the prediction residuals in de-interleaved order. For example,
// width 2 with a zero predictor turns "AaBbCcDd" into "ABCDabcd".
// The input must not alias result, which can reallocate when resized.
template <typename Predict>
Status AppendUnshuffled(Bytes input, size_t width, Predict predict,
                        PaddedBytes* result) {
  JXL_ENSURE(width == 1 || width == 2 || width == 4);
  if (input.empty()) return true;
  const size_t start = result->size();
  size_t end;
  if (!SafeAdd(start, input.size(), end)) {
    return JXL_FAILURE("ICC output size overflow");
  }
  JXL_RETURN_IF_ERROR(result->resize(end));
  const Span<uint8_t> bytes(result->data(), result->size());
  JXL_ASSIGN_OR_RETURN(Span<uint8_t> output,
                       bytes.subspan(start, input.size()));

  // Each row visits one residue class modulo height, so even a partial
  // last row needs no padding. Read the input once in prediction order.
  const size_t height = DivCeil(input.size(), width);
  size_t i = 0;
  for (size_t row = 0; row < height; ++row) {
    for (size_t j = row; j < output.size(); j += height) {
      output[j] = static_cast<uint8_t>(input[i] - predict(i));
      ++i;
    }
  }
  return true;
}

// This is performed by the encoder, the encoder must be able to encode any
// random byte stream (not just byte streams that are a valid ICC profile), so
// an error returned by this function is an implementation error.
Status PredictAndShuffle(size_t stride, size_t width, int order, size_t num,
                         Bytes data, size_t* pos, PaddedBytes* result) {
  JXL_ASSIGN_OR_RETURN(Bytes input, data.subspan(*pos, num));
  // The specification requires 4 * stride < *pos. Compare without multiplying.
  if (*pos == 0 || stride > (*pos - 1) / 4) {
    return JXL_FAILURE("Invalid stride");
  }
  const size_t start = *pos;
  const auto predict = [=](size_t i) {
    return LinearPredictICCValue(data.data(), start, i, stride, width, order);
  };
  JXL_RETURN_IF_ERROR(AppendUnshuffled(input, width, predict, result));
  *pos += input.size();
  return true;
}

inline Status EncodeVarInt(uint64_t value, PaddedBytes* data) {
  while (value > 127) {
    JXL_RETURN_IF_ERROR(
        data->push_back(static_cast<uint8_t>((value & 127) | 128)));
    value >>= 7;
  }
  return data->push_back(static_cast<uint8_t>(value));
}

constexpr size_t kSizeLimit = std::numeric_limits<uint32_t>::max() >> 2;

}  // namespace

// Outputs a transformed form of the given icc profile. The result itself is
// not particularly smaller than the input data in bytes, but it will be in a
// form that is easier to compress (more zeroes, ...) and will compress better
// with brotli.
Status PredictICC(const uint8_t* icc, size_t size, PaddedBytes* result) {
  JxlMemoryManager* memory_manager = result->memory_manager();
  PaddedBytes commands{memory_manager};
  PaddedBytes data{memory_manager};

  static_assert(sizeof(size_t) >= 4, "size_t is too short");
  // Fuzzer expects that PredictICC can accept any input,
  // but 1GB should be enough for any purpose.
  if (size > kSizeLimit) {
    return JXL_FAILURE("ICC profile is too large");
  }

  const Bytes profile(icc, size);
  JXL_RETURN_IF_ERROR(EncodeVarInt(size, result));

  // Header
  PaddedBytes header{memory_manager};
  JXL_RETURN_IF_ERROR(header.append(ICCInitialHeaderPrediction(size)));
  for (size_t i = 0; i < kICCHeaderSize && i < size; i++) {
    ICCPredictHeader(icc, size, header.data(), i);
    JXL_RETURN_IF_ERROR(data.push_back(profile[i] - header[i]));
  }
  if (size <= kICCHeaderSize) {
    JXL_RETURN_IF_ERROR(EncodeVarInt(0, result));  // 0 commands
    return result->append(data);
  }

  std::vector<Tag> tags;
  std::vector<size_t> tagstarts;
  std::vector<size_t> tagsizes;
  std::map<size_t, size_t> tagmap;

  const Span<const Tag* const> tag_strings(kTagStrings);
  const Span<const Tag* const> type_strings(kTypeStrings);

  // Tag list
  size_t pos = kICCHeaderSize;
  if (pos + 4 <= size) {
    uint64_t numtags = DecodeUint32(icc, size, pos);
    pos += 4;
    JXL_RETURN_IF_ERROR(EncodeVarInt(numtags + 1, &commands));
    uint64_t prevtagstart = kICCHeaderSize + numtags * 12;
    uint32_t prevtagsize = 0;
    for (size_t i = 0; i < numtags; i++) {
      if (pos + 12 > size) break;

      Tag tag = DecodeKeyword(icc, size, pos + 0);
      uint32_t tagstart = DecodeUint32(icc, size, pos + 4);
      uint32_t tagsize = DecodeUint32(icc, size, pos + 8);
      pos += 12;

      tags.push_back(tag);
      tagstarts.push_back(tagstart);
      tagsizes.push_back(tagsize);
      tagmap[tagstart] = tags.size() - 1;

      uint8_t tagcode = kCommandTagUnknown;
      for (size_t j = 0; j < tag_strings.size(); j++) {
        if (tag == *tag_strings[j]) {
          tagcode = j + kCommandTagStringFirst;
          break;
        }
      }

      if (tag == kRtrcTag && pos + 24 < size) {
        bool ok = true;
        ok &= DecodeKeyword(icc, size, pos + 0) == kGtrcTag;
        ok &= DecodeKeyword(icc, size, pos + 12) == kBtrcTag;
        ok &= DecodeUint32(icc, size, pos + 4) == tagstart;
        ok &= DecodeUint32(icc, size, pos + 8) == tagsize;
        ok &= DecodeUint32(icc, size, pos + 16) == tagstart;
        ok &= DecodeUint32(icc, size, pos + 20) == tagsize;
        if (ok) {
          tagcode = kCommandTagTRC;
          pos += 24;
          i += 2;
        }
      }

      if (tag == kRxyzTag && pos + 24 < size) {
        bool ok = true;
        ok &= DecodeKeyword(icc, size, pos + 0) == kGxyzTag;
        ok &= DecodeKeyword(icc, size, pos + 12) == kBxyzTag;
        uint32_t offsetr = tagstart;
        uint32_t offsetg = DecodeUint32(icc, size, pos + 4);
        uint32_t offsetb = DecodeUint32(icc, size, pos + 16);
        uint32_t sizer = tagsize;
        uint32_t sizeg = DecodeUint32(icc, size, pos + 8);
        uint32_t sizeb = DecodeUint32(icc, size, pos + 20);
        ok &= sizer == 20;
        ok &= sizeg == 20;
        ok &= sizeb == 20;
        ok &= (offsetg == offsetr + 20);
        ok &= (offsetb == offsetr + 40);
        if (ok) {
          tagcode = kCommandTagXYZ;
          pos += 24;
          i += 2;
        }
      }

      uint8_t command = tagcode;
      uint64_t predicted_tagstart = prevtagstart + prevtagsize;
      if (predicted_tagstart != tagstart) command |= kFlagBitOffset;
      size_t predicted_tagsize = prevtagsize;
      if (tag == kRxyzTag || tag == kGxyzTag || tag == kBxyzTag ||
          tag == kKxyzTag || tag == kWtptTag || tag == kBkptTag ||
          tag == kLumiTag) {
        predicted_tagsize = 20;
      }
      if (predicted_tagsize != tagsize) command |= kFlagBitSize;
      JXL_RETURN_IF_ERROR(commands.push_back(command));
      if (tagcode == 1) {
        JXL_RETURN_IF_ERROR(AppendKeyword(tag, &data));
      }
      if (command & kFlagBitOffset)
        JXL_RETURN_IF_ERROR(EncodeVarInt(tagstart, &commands));
      if (command & kFlagBitSize)
        JXL_RETURN_IF_ERROR(EncodeVarInt(tagsize, &commands));

      prevtagstart = tagstart;
      prevtagsize = tagsize;
    }
  }
  // Indicate end of tag list or varint indicating there's none
  JXL_RETURN_IF_ERROR(commands.push_back(0));

  // Main content
  // The main content in a valid ICC profile contains tagged elements, with the
  // tag types (4 letter names) given by the tag list above, and the tag list
  // pointing to the start and indicating the size of each tagged element. It is
  // allowed for tagged elements to overlap, e.g. the curve for R, G and B could
  // all point to the same one.
  Tag tag;
  size_t tagstart = 0;
  size_t tagsize = 0;
  size_t clutstart = 0;

  // Should always check tag_sane before doing math with tagsize.
  const auto tag_sane = [&tagsize]() {
    return (tagsize > 8) && (tagsize < kSizeLimit);
  };

  size_t last0 = pos;
  // This loop appends commands to the output, processing some sub-section of a
  // current tagged element each time. We need to keep track of the tagtype of
  // the current element, and update it when we encounter the boundary of a
  // next one.
  // It is not required that the input data is a valid ICC profile, if the
  // encoder does not recognize the data it will still be able to output bytes
  // but will not predict as well.
  while (pos <= size) {
    size_t last1 = pos;
    PaddedBytes commands_add{memory_manager};
    PaddedBytes data_add{memory_manager};

    // This means the loop brought the position beyond the tag end.
    // If tagsize is nonsensical, any pos looks "ok-ish".
    if (tagsize < kSizeLimit && pos > tagstart + tagsize) {
      tag = {{0, 0, 0, 0}};  // nonsensical value
    }

    if (commands_add.empty() && data_add.empty() && tagmap.count(pos) &&
        pos + 4 <= size) {
      size_t index = tagmap[pos];
      tag = DecodeKeyword(icc, size, pos);
      tagstart = tagstarts[index];
      tagsize = tagsizes[index];

      if (tag == kMlucTag && tag_sane() && pos + tagsize <= size &&
          DecodeUint32(icc, size, pos + 4) == 0) {
        size_t num = tagsize - 8;
        JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandTypeStartFirst + 3));
        pos += 8;
        JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandShuffle2));
        JXL_RETURN_IF_ERROR(EncodeVarInt(num, &commands_add));
        JXL_ASSIGN_OR_RETURN(Bytes text, profile.subspan(pos, num));
        JXL_RETURN_IF_ERROR(
            AppendUnshuffled(text, 2, [](size_t) { return 0; }, &data_add));
        pos += text.size();
      }

      if (tag == kCurvTag && tag_sane() && pos + tagsize <= size &&
          DecodeUint32(icc, size, pos + 4) == 0) {
        size_t num = tagsize - 8;
        if (num > 16 && num < (1 << 28) && pos + num <= size && pos > 0) {
          JXL_RETURN_IF_ERROR(
              commands_add.push_back(kCommandTypeStartFirst + 5));
          pos += 8;
          JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandPredict));
          int order = 1;
          int width = 2;
          int stride = width;
          JXL_RETURN_IF_ERROR(
              commands_add.push_back((order << 2) | (width - 1)));
          JXL_RETURN_IF_ERROR(EncodeVarInt(num, &commands_add));
          JXL_RETURN_IF_ERROR(PredictAndShuffle(stride, width, order, num,
                                                profile, &pos, &data_add));
        }
      }
    }

    if (tag == kMab_Tag || tag == kMba_Tag) {
      Tag subTag = DecodeKeyword(icc, size, pos);
      if (pos + 12 < size && (subTag == kCurvTag || subTag == kVcgtTag) &&
          DecodeUint32(icc, size, pos + 4) == 0) {
        size_t num;
        if (SafeMul(DecodeUint32(icc, size, pos + 8), 2, num) && num > 16 &&
            num < (1 << 28) && pos + 12 + num <= size) {
          pos += 12;
          last1 = pos;
          JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandPredict));
          int order = 1;
          int width = 2;
          int stride = width;
          JXL_RETURN_IF_ERROR(
              commands_add.push_back((order << 2) | (width - 1)));
          JXL_RETURN_IF_ERROR(EncodeVarInt(num, &commands_add));
          JXL_RETURN_IF_ERROR(PredictAndShuffle(stride, width, order, num,
                                                profile, &pos, &data_add));
        }
      }

      if (pos == tagstart + 24 && pos + 4 < size) {
        // Note that this value can be remembered for next iterations of the
        // loop, so the "pos == clutstart" if below can trigger during a later
        // iteration.
        const size_t offset = DecodeUint32(icc, size, pos);
        clutstart = offset <= size - tagstart ? tagstart + offset : 0;
      }

      if (pos == clutstart && size - pos > 16) {
        JXL_ASSIGN_OR_RETURN(Bytes channels, profile.subspan(tagstart + 8, 2));
        JXL_ASSIGN_OR_RETURN(Bytes clut, profile.subspan(pos));
        const size_t numi = channels[0];
        const size_t numo = channels[1];
        const size_t width = clut[16];
        const size_t stride = width * numo;
        size_t num = stride;
        for (size_t i = 0; i < numi && i < clut.size(); i++) {
          // SafeMul sets num to zero on overflow, skipping this prediction.
          if (!SafeMul(num, clut[i], num)) break;
        }
        if ((width == 1 || width == 2) && num > 64 && num < (1 << 28) &&
            num <= size - pos && pos > stride * 4) {
          JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandPredict));
          int order = 1;
          uint8_t flags =
              (order << 2) | (width - 1) | (stride == width ? 0 : 16);
          JXL_RETURN_IF_ERROR(commands_add.push_back(flags));
          if (flags & 16) {
            JXL_RETURN_IF_ERROR(EncodeVarInt(stride, &commands_add));
          }
          JXL_RETURN_IF_ERROR(EncodeVarInt(num, &commands_add));
          JXL_RETURN_IF_ERROR(PredictAndShuffle(stride, width, order, num,
                                                profile, &pos, &data_add));
        }
      }
    }

    if (commands_add.empty() && data_add.empty() && tag == kGbd_Tag &&
        tag_sane() && pos == tagstart + 8 && pos + tagsize - 8 <= size &&
        pos > 16) {
      size_t width = 4;
      size_t order = 0;
      size_t stride = width;
      size_t num = tagsize - 8;
      uint8_t flags = (order << 2) | (width - 1) | (stride == width ? 0 : 16);
      JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandPredict));
      JXL_RETURN_IF_ERROR(commands_add.push_back(flags));
      if (flags & 16) {
        JXL_RETURN_IF_ERROR(EncodeVarInt(stride, &commands_add));
      }
      JXL_RETURN_IF_ERROR(EncodeVarInt(num, &commands_add));
      JXL_RETURN_IF_ERROR(PredictAndShuffle(stride, width, order, num, profile,
                                            &pos, &data_add));
    }

    if (commands_add.empty() && data_add.empty() && pos + 20 <= size) {
      Tag subTag = DecodeKeyword(icc, size, pos);
      if (subTag == kXyz_Tag && DecodeUint32(icc, size, pos + 4) == 0) {
        JXL_RETURN_IF_ERROR(commands_add.push_back(kCommandXYZ));
        pos += 8;
        JXL_ASSIGN_OR_RETURN(Bytes xyz, profile.subspan(pos, 12));
        JXL_RETURN_IF_ERROR(data_add.append(xyz));
        pos += xyz.size();
      }
    }

    if (commands_add.empty() && data_add.empty() && pos + 8 <= size) {
      if (DecodeUint32(icc, size, pos + 4) == 0) {
        Tag subTag = DecodeKeyword(icc, size, pos);
        for (size_t i = 0; i < type_strings.size(); i++) {
          if (subTag == *type_strings[i]) {
            JXL_RETURN_IF_ERROR(
                commands_add.push_back(kCommandTypeStartFirst + i));
            pos += 8;
            break;
          }
        }
      }
    }

    if (!(commands_add.empty() && data_add.empty()) || pos == size) {
      if (last0 < last1) {
        JXL_RETURN_IF_ERROR(commands.push_back(kCommandInsert));
        JXL_RETURN_IF_ERROR(EncodeVarInt(last1 - last0, &commands));
        JXL_ASSIGN_OR_RETURN(Bytes literal,
                             profile.subspan(last0, last1 - last0));
        JXL_RETURN_IF_ERROR(data.append(literal));
      }
      JXL_RETURN_IF_ERROR(commands.append(commands_add));
      JXL_RETURN_IF_ERROR(data.append(data_add));
      last0 = pos;
    }
    if (commands_add.empty() && data_add.empty()) {
      pos++;
    }
  }

  JXL_RETURN_IF_ERROR(EncodeVarInt(commands.size(), result));
  JXL_RETURN_IF_ERROR(result->append(commands));
  return result->append(data);
}

Status WriteICC(const Span<const uint8_t> icc, BitWriter* JXL_RESTRICT writer,
                LayerType layer, AuxOut* JXL_RESTRICT aux_out) {
  if (icc.empty()) return JXL_FAILURE("ICC must be non-empty");
  JxlMemoryManager* memory_manager = writer->memory_manager();
  PaddedBytes enc{memory_manager};
  JXL_RETURN_IF_ERROR(PredictICC(icc.data(), icc.size(), &enc));
  std::vector<std::vector<Token>> tokens(1);
  JXL_RETURN_IF_ERROR(writer->WithMaxBits(128, layer, aux_out, [&] {
    return U64Coder::Write(enc.size(), writer);
  }));

  for (size_t i = 0; i < enc.size(); i++) {
    uint32_t ctx = static_cast<uint32_t>(
        ICCANSContext(i, i > 0 ? enc[i - 1] : 0, i > 1 ? enc[i - 2] : 0));
    tokens[0].emplace_back(ctx, enc[i]);
  }
  HistogramParams params;
  params.lz77_method = enc.size() < 16384 ? HistogramParams::LZ77Method::kOptc256
                                         : HistogramParams::LZ77Method::kLZ77b3w3t;
  EntropyEncodingData code;
  params.force_huffman = true;
  JXL_ASSIGN_OR_RETURN(size_t cost, BuildAndEncodeHistograms(
                                        memory_manager, params, kNumICCContexts,
                                        tokens, &code, writer, layer, aux_out));
  (void)cost;
  JXL_RETURN_IF_ERROR(WriteTokens(tokens[0], code, 0, writer, layer, aux_out));
  return true;
}

}  // namespace jxl

#ifdef __clang__
#pragma clang diagnostic pop
#endif
