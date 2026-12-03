// SPDX-License-Identifier: MIT
#pragma once

namespace deep_gemm::experimental {

inline constexpr uint32_t kFfnStreams = 4;
inline constexpr uint32_t kFfnBandWidth = 160;
inline constexpr uint32_t kFfnRowsPerLane = 48;
inline constexpr uint32_t kFfnTileRows = 16;
inline constexpr uint32_t kFfnTiles = kFfnRowsPerLane / kFfnTileRows;
inline constexpr uint32_t kFfnStreamsPerPair = 2;
inline constexpr uint32_t kFfnStreamPairs = kFfnStreams / kFfnStreamsPerPair;
// T96 的 WV/O 使用单次 epilogue。每条 AIV 用空闲的槽 10、12、14 分别公布三批行。
__aicore__ inline uint32_t ffn_tile_ready_slot(uint32_t tile) { return 10 + 2 * tile; }

// 每个流片在 L1 中连续存放两条 AIV 各自的 16 行。相邻两片可合为一个 K320 操作数。
inline constexpr l1_ptr<float, Major::K> kFfnBandL1(2 * kFfnTileRows, kFfnBandWidth, 0);

// 每个簇负责 160 列。HF32 乘法按标准算子的半值远离零模式舍入。
__aicore__ inline void project_ffn_band(__gm__ float* function, __gm__ float* partials, uint32_t block) {
    constexpr uint32_t T = 96, D = 5120, K = kFfnBandWidth, N = 24, M = 2 * kFfnTileRows;
    constexpr uint32_t pair_k = kFfnStreamsPerPair * K;
    constexpr uint32_t rhs_offset = kFfnBandL1.offset(kFfnTiles * kFfnStreams);
    constexpr l1_ptr<float, Major::K> rhs(32, K, rhs_offset);
    static_assert(rhs.offset(kFfnStreams) <= L1SizeBytes);
    constexpr l1_ptr<float, Major::K> lhs_pair(M, pair_k, 0);
    constexpr l1_ptr<float, Major::K> rhs_pair(32, pair_k, rhs_offset);
    constexpr l0a_ptr<float> l0a(M, pair_k, 0);
    constexpr l0b_ptr<float> l0b(32, pair_k, 0);
    constexpr l0c_ptr<float> l0c(M, 32, 0);
    static_assert(l0a.offset(1) <= L0ASizeBytes && l0b.offset(1) <= L0BSizeBytes);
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
    for (uint32_t tile = 0; tile < kFfnTiles; ++tile) {
        wait_intra_block(PIPE_MTE1, 0, ffn_tile_ready_slot(tile));
        wait_intra_block(PIPE_MTE1, 1, ffn_tile_ready_slot(tile));
        for (uint32_t pair = 0; pair < kFfnStreamPairs; ++pair) {
            copy_l1_to_l0a(l0a, lhs_pair[tile * kFfnStreamPairs + pair], 0, 0);
            copy_l1_to_l0b(l0b, rhs_pair[pair], 0, 0);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            mad(l0c, l0a, l0b, M, N, pair_k,
                pair + 1 == kFfnStreamPairs ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                pair == 0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        auto* dst = partials + (block * T + tile * kFfnTileRows) * 32;
        copy_l0c_to_gm(dst, l0c, kFfnTileRows, N, 32, wr);
        copy_l0c_to_gm(dst + kFfnRowsPerLane * 32, l0c.offset_nz_m(kFfnTileRows), kFfnTileRows, N, 32, wr);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
}
