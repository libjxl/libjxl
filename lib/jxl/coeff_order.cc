// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/coeff_order.h"

#include <jxl/memory_manager.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "lib/jxl/ac_strategy.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/span.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/coeff_order_fwd.h"
#include "lib/jxl/dec_ans.h"
#include "lib/jxl/dec_bit_reader.h"
#include "lib/jxl/frame_dimensions.h"
#include "lib/jxl/lehmer_code.h"
#include "lib/jxl/modular/encoding/encoding.h"

namespace jxl {

static_assert(AcStrategy::kNumValidStrategies == kStrategyOrder.size(),
              "Update this array when adding or removing AC strategies.");

uint32_t CoeffOrderContext(uint32_t val) {
  uint32_t token, nbits, bits;
  HybridUintConfig(0, 0, 0).Encode(val, &token, &nbits, &bits);
  return std::min(token, kPermutationContexts - 1);
}

namespace {
Status ReadPermutation(size_t skip, size_t size, Span<coeff_order_t> order,
                       BitReader* br, ANSSymbolReader* reader,
                       const std::vector<uint8_t>& context_map) {
  if (size == 0 || size > kMaxLehmerN) {
    return JXL_FAILURE("Invalid permutation size");
  }
  if (skip > size) {
    return JXL_FAILURE("Invalid permutation skip");
  }
  if (!order.empty() && order.size() != size) {
    return JXL_FAILURE("Invalid permutation output buffer size");
  }
  // temp space needs to be as large as the next power of 2, so doubling the
  // allocated size is enough.
  size_t temp_size = 0;
  if (!SafeMul(size, size_t{2}, temp_size)) {
    return JXL_FAILURE("Permutation size too large");
  }
  // Check the encoded delta against `size - skip` before adding `skip` so a
  // near-UINT32_MAX delta cannot wrap past `size`.
  const size_t end_minus_skip = reader->ReadHybridUint(
      CoeffOrderContext(static_cast<uint32_t>(size)), br, context_map);
  if (end_minus_skip > size - skip) {
    return JXL_FAILURE("Invalid permutation size");
  }
  const size_t end = skip + end_minus_skip;
  std::vector<LehmerT> lehmer(size);
  uint32_t last = 0;
  for (size_t i = skip; i < end; ++i) {
    const size_t val =
        reader->ReadHybridUint(CoeffOrderContext(last), br, context_map);
    if (val >= size - i) {
      return JXL_FAILURE("Invalid lehmer code");
    }
    lehmer[i] = static_cast<LehmerT>(val);
    last = lehmer[i];
  }
  if (order.empty()) return true;
  std::vector<uint32_t> temp(temp_size);
  JXL_RETURN_IF_ERROR(DecodeLehmerCode(Span<const LehmerT>(lehmer),
                                       Span<uint32_t>(temp.data(), temp.size()),
                                       order));
  return true;
}

}  // namespace

Status DecodePermutation(JxlMemoryManager* memory_manager, size_t skip,
                         Span<coeff_order_t> order, BitReader* br) {
  if (order.empty()) {
    return JXL_FAILURE("Empty permutation output");
  }
  std::vector<uint8_t> context_map;
  ANSCode code;
  JXL_RETURN_IF_ERROR(DecodeHistograms(memory_manager, br, kPermutationContexts,
                                       &code, &context_map));
  JXL_ASSIGN_OR_RETURN(ANSSymbolReader reader,
                       ANSSymbolReader::Create(&code, br));
  JXL_RETURN_IF_ERROR(
      ReadPermutation(skip, order.size(), order, br, &reader, context_map));
  if (!reader.CheckANSFinalState()) {
    return JXL_FAILURE("Invalid ANS stream");
  }
  return true;
}

namespace {

Status DecodeCoeffOrder(AcStrategy acs, Span<coeff_order_t> order,
                        BitReader* br, ANSSymbolReader* reader,
                        Span<const coeff_order_t> natural_order,
                        const std::vector<uint8_t>& context_map) {
  const size_t llf = acs.covered_blocks_x() * acs.covered_blocks_y();
  const size_t size = kDCTBlockSize * llf;
  JXL_ENSURE(natural_order.size() >= size);

  JXL_RETURN_IF_ERROR(
      ReadPermutation(llf, size, order, br, reader, context_map));
  if (order.empty()) return true;
  JXL_ENSURE(order.size() == size);
  for (size_t k = 0; k < size; ++k) {
    if (order[k] >= natural_order.size()) {
      return JXL_FAILURE("Invalid coefficient order index");
    }
    order[k] = natural_order[order[k]];
  }
  return true;
}

}  // namespace

Status DecodeCoeffOrders(JxlMemoryManager* memory_manager, uint16_t used_orders,
                         uint32_t used_acs, Span<coeff_order_t> order,
                         BitReader* br) {
  if (used_orders >= (1u << kNumOrders)) {
    return JXL_FAILURE("Invalid used_orders mask");
  }
  uint16_t computed = 0;
  std::vector<uint8_t> context_map;
  ANSCode code;
  ANSSymbolReader reader;
  std::vector<coeff_order_t> natural_order;
  // Bitstream does not have histograms if no coefficient order is used.
  if (used_orders != 0) {
    JXL_RETURN_IF_ERROR(DecodeHistograms(
        memory_manager, br, kPermutationContexts, &code, &context_map));
    JXL_ASSIGN_OR_RETURN(reader, ANSSymbolReader::Create(&code, br));
  }
  uint32_t acs_mask = 0;
  for (uint8_t o = 0; o < AcStrategy::kNumValidStrategies; ++o) {
    if ((used_acs & (1u << o)) == 0) continue;
    acs_mask |= 1u << kStrategyOrder[o];
  }
  for (uint8_t o = 0; o < AcStrategy::kNumValidStrategies; ++o) {
    uint8_t ord = kStrategyOrder[o];
    if (computed & (1u << ord)) continue;
    computed |= static_cast<uint16_t>(1u << ord);
    AcStrategy acs = AcStrategy::FromRawStrategy(o);
    bool used = (acs_mask & (1u << ord)) != 0;

    const size_t llf = acs.covered_blocks_x() * acs.covered_blocks_y();
    const size_t size = kDCTBlockSize * llf;

    if (used || (used_orders & (1u << ord))) {
      if (natural_order.size() < size) natural_order.resize(size);
      acs.ComputeNaturalCoeffOrder(natural_order.data());
    }

    if ((used_orders & (1u << ord)) == 0) {
      // No need to set the default order if no ACS uses this order.
      if (used) {
        for (size_t c = 0; c < 3; c++) {
          JXL_ASSIGN_OR_RETURN(Span<coeff_order_t> dest,
                               order.subspan(CoeffOrderOffset(ord, c), size));
          for (size_t k = 0; k < size; ++k) {
            dest[k] = natural_order[k];
          }
        }
      }
    } else {
      JXL_ASSIGN_OR_RETURN(
          Span<const coeff_order_t> natural_order_slice,
          Span<const coeff_order_t>(natural_order).subspan(0, size));
      for (size_t c = 0; c < 3; c++) {
        Span<coeff_order_t> dest;
        if (used) {
          JXL_ASSIGN_OR_RETURN(dest,
                               order.subspan(CoeffOrderOffset(ord, c), size));
        }
        JXL_RETURN_IF_ERROR(DecodeCoeffOrder(acs, dest, br, &reader,
                                             natural_order_slice, context_map));
      }
    }
  }
  if (used_orders && !reader.CheckANSFinalState()) {
    return JXL_FAILURE("Invalid ANS stream");
  }
  return true;
}

}  // namespace jxl
