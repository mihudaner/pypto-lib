// SPDX-License-Identifier: MIT
#pragma once

namespace deep_gemm::experimental {

// 本入口固定 T96，WV 使用单次 epilogue（槽 9）。槽 10/26 专用于两条 AIV
// 在 MTE3 提交最后一片 L1 数据后各通知一次，由 AIC 的 MTE1 各消费一次。
inline constexpr uint32_t kFfnL1ReadySlot = 10;
inline constexpr uint32_t kFfnStreams = 4;
inline constexpr uint32_t kFfnBandWidth = 160;
inline constexpr uint32_t kFfnRowsPerLane = 48;
inline constexpr l1_ptr<float, Major::K> kFfnBandL1(kFfnRowsPerLane, kFfnBandWidth, 0);

// 每个簇负责 160 列。HF32 乘法按标准算子的半值远离零模式舍入。
__aicore__ inline void project_ffn_band(__gm__ float* function, __gm__ float* partials, uint32_t block) {
    constexpr uint32_t T = 96, D = 5120, K = kFfnBandWidth, N = 24, M = kFfnRowsPerLane;
    constexpr l1_ptr<float, Major::K> rhs(32, K, kFfnBandL1.offset(2 * kFfnStreams));
    static_assert(rhs.offset(kFfnStreams) <= L1SizeBytes);
    constexpr l0a_ptr<float> l0a(M, K, 0);
    constexpr l0b_ptr<float> l0b(32, K, 0);
    constexpr l0c_ptr<float> l0c(M, 32, 0);
    const gm_ptr<float, Major::K> weight(kFfnStreams * D, reinterpret_cast<uintptr_t>(function));
    constexpr auto rd = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto wr = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint64_t saved_ctrl = get_ctrl();
    asc_enable_hf32();
    asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_AWAY);
    asc_set_mmad_direction_n();
    for (uint32_t s = 0; s < kFfnStreams; ++s) {
        copy_gm_to_l1(rhs[s], weight.index(0, s * D + block * K), N, K, rd);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (uint32_t lane = 0; lane < 2; ++lane) {
        wait_intra_block(PIPE_MTE1, lane, kFfnL1ReadySlot);
        for (uint32_t s = 0; s < kFfnStreams; ++s) {
            copy_l1_to_l0a(l0a, kFfnBandL1[lane * kFfnStreams + s], 0, 0);
            copy_l1_to_l0b(l0b, rhs[s], 0, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            mad(l0c, l0a, l0b, M, N, K,
                s + 1 == kFfnStreams ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, s == 0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        copy_l0c_to_gm(partials + (block * T + lane * M) * 32, l0c, M, N, 32, wr);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
}
