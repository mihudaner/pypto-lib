// SPDX-License-Identifier: MIT
#pragma once
namespace deep_gemm::experimental {

// 17 行的 NZ 步长包含一个填充行，MTE3 将各个 K8 分块拼入 L1 的 48 行。
inline constexpr uint32_t kFfnFractal = 8, kFfnNzPitch = 17;
inline constexpr uint32_t kFfnNzStream = kFfnBandWidth * kFfnNzPitch;
inline constexpr uint32_t kFfnNzUbBase = 152 * 1024;
static_assert(kFfnNzUbBase + kFfnStreams * kFfnNzStream * sizeof(float) <= UBSizeBytes);

__simd_vf__ inline void vf_post_output(__ubuf__ bfloat16_t* y, __ubuf__ float* streams,
                                       __ubuf__ float* post, __ubuf__ float* mix, __ubuf__ float* nz) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto tail = asc_create_mask_b32(PAT_VL32);
    for (uint16_t row = 0; row < 16; ++row) {
        vector_float wp[4], wm[16];
        #pragma unroll
        for (uint16_t h = 0; h < 4; ++h) {
            asc_loadalign_brc(wp[h], post + row * 4 + h);
            #pragma unroll
            for (uint16_t r = 0; r < 4; ++r) {
                asc_loadalign_brc(wm[r*4+h], mix + row * 16 + r*4+h);
            }
        }
        #pragma unroll
        for (uint16_t chunk = 0; chunk < 3; ++chunk) {
            auto* source = streams + row * 4 * 160 + chunk * 64;
            const auto mask = chunk == 2 ? tail : all;
            vector_bfloat16_t yb;
            vector_float x, r0, r1, r2, r3;
            asc_loadalign_unpack(yb, y + row * 160 + chunk * 64);
            asc_bfloat162float(x, yb, all);
            asc_loadalign(r0, source);
            asc_loadalign(r1, source + 160);
            asc_loadalign(r2, source + 320);
            asc_loadalign(r3, source + 480);
            #pragma unroll
            for (uint16_t h = 0; h < 4; ++h) {
                vector_float v;
                asc_mul(v, x, wp[h], mask);
                asc_mula(v, r0, wm[h], mask);
                asc_mula(v, r1, wm[4+h], mask);
                asc_mula(v, r2, wm[8+h], mask);
                asc_mula(v, r3, wm[12+h], mask);
                asc_storealign(source + h * 160, v, mask);
                asc_storealign(nz + h * kFfnNzStream + chunk * 64 * kFfnNzPitch + row * kFfnFractal,
                               v, kFfnNzPitch, 0, mask);
            }
        }
    }
}

__aicore__ inline void post_output_tile(__gm__ float* residual,
                                       __gm__ float* post, __gm__ float* mix, __gm__ float* output,
                                       uint32_t block, uint32_t lane) {
    constexpr uint32_t d = 5120, n = 160, rows = 48;
    constexpr auto load_policy = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto store_policy = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto* value = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    auto* wp = reinterpret_cast<__ubuf__ float*>(144 * 1024);
    auto* wm = reinterpret_cast<__ubuf__ float*>(148 * 1024);
    constexpr uint32_t tile_rows = 16;
    auto load_residual = [&](uint32_t tile) __aicore__ {
        auto* buf = reinterpret_cast<__ubuf__ float*>((32 + tile % 2 * 48) * 1024);
        auto* src = residual + (lane * rows + tile * tile_rows) * 4 * d + block * n;
        asc_copy_gm2ub_align(buf, src, tile_rows * 4, n*4, 0, 0, false, load_policy, d*4, n*4);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(tile % 2));
    };
    asc_copy_gm2ub_align(wp, post + lane * rows * 4, 1, rows * 4 * 4, 0, 0, false, load_policy, 0, 0);
    asc_copy_gm2ub_align(wm, mix + lane * rows * 16, 1, rows * 16 * 4, 0, 0, false, load_policy, 0, 0);
    load_residual(0);
    load_residual(1);
    deep_gemm::wait_intra_block(PIPE_V, lane, kODrainSlot);
    auto* nz = reinterpret_cast<__ubuf__ float*>(kFfnNzUbBase);
    #pragma unroll
    for (uint32_t tile = 0; tile < 3; ++tile) {
        auto evt = static_cast<event_t>(tile % 2);
        auto* buf = reinterpret_cast<__ubuf__ float*>((32 + tile % 2 * 48) * 1024);
        auto* dst = output + (lane * rows + tile * tile_rows) * 4 * d + block * n;
        wait_flag(PIPE_MTE2, PIPE_V, evt);
        if (tile != 0) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
        vf_post_output(value + tile * tile_rows * n, buf, wp + tile * tile_rows * 4, wm + tile * tile_rows * 16, nz);
        set_flag(PIPE_V, PIPE_MTE3, evt);
        wait_flag(PIPE_V, PIPE_MTE3, evt);
        for (uint32_t stream = 0; stream < kFfnStreams; ++stream) {
            auto* dst_l1 = kFfnBandL1[lane * kFfnStreams + stream].ptr() + tile * tile_rows * kFfnFractal;
            asc_copy_ub2l1(dst_l1, nz + stream * kFfnNzStream, kFfnBandWidth / kFfnFractal, tile_rows,
                           kFfnNzPitch - tile_rows, kFfnRowsPerLane - tile_rows);
        }
        if (tile == 2) {
            set_intra_block(PIPE_MTE3, lane, kFfnL1ReadySlot);
        }
        asc_copy_ub2gm_align(dst, buf, tile_rows * 4, n * 4, store_policy, uint64_t(d) * 4, n * 4);
        if (tile == 0) {
            set_flag(PIPE_MTE3, PIPE_MTE2, evt);
            wait_flag(PIPE_MTE3, PIPE_MTE2, evt);
            load_residual(2);
        }
    }
    pipe_barrier(PIPE_ALL);
}
}
