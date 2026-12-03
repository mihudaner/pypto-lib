// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT
#ifdef __cpp_concepts
#undef __cpp_concepts
#endif
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include "tensor.h"
#include "intrinsic.h"
#include "wv_device.hpp"
#include "ffn_band.hpp"
#include "hc_device.hpp"

template <typename T>
__aicore__ inline __gm__ T* wvo_arg(__gm__ int64_t* args, int index) {
    __gm__ Tensor* view = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(view->buffer.addr) + view->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace deep_gemm::experimental;
    const WvOProjArgs launch {
        .x = wvo_arg<float8_e4m3_t>(args, 0), .x_sf = reinterpret_cast<__gm__ int16_t*>(wvo_arg<uint8_t>(args, 1)),
        .wv = wvo_arg<float8_e4m3_t>(args, 2), .wv_sf = wvo_arg<int16_t>(args, 3),
        .o = wvo_arg<float8_e4m3_t>(args, 4), .mid = wvo_arg<float8_e4m3_t>(args, 6),
        .mid_sf = wvo_arg<int16_t>(args, 7), .shape_m = 96, .x_sf_stride = 96,
        .o_sf = wvo_arg<int16_t>(args, 5), .y = nullptr
    };
    const uint32_t block = get_block_idx(args), lane = get_sub_block_id(args);
    run_simpler_wv_o<96,true,true>(launch, block, lane);
    // 原生 WV/O 的 AIV drain 已由 AIC 消费。现用同一编号反向通知最终 BF16 写完。
    if ASCEND_IS_AIC {
        deep_gemm::set_intra_block(PIPE_FIX, 0, kODrainSlot);
        deep_gemm::set_intra_block(PIPE_FIX, 1, kODrainSlot);
        project_ffn_band(wvo_arg<float>(args, 12), wvo_arg<float>(args, 13), block);
    } else {
        post_output_tile(wvo_arg<float>(args, 8), wvo_arg<float>(args, 9),
                         wvo_arg<float>(args, 10), wvo_arg<float>(args, 11), block, lane);
    }
}
