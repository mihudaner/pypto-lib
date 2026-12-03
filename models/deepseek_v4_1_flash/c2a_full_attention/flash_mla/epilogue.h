// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0

// 只旋转最后 64 维。FP32 乘、加/减后再次按 RNE 舍入到 BF16。
template <class K>
__simd_vf__ void pto_o_rope(__ubuf__ typename K::UnifiedBufferMemoryPlan &ub, uint32_t slot) {
    auto row = reinterpret_cast<__ubuf__ bf16 *>(ub.output_accum[3]);
    vector_float c, s;
    asc_loadalign(c, ub.rope_cos_sin_buf[slot]);
    asc_loadalign(s, ub.rope_cos_sin_buf[slot] + 32);
    auto live = asc_create_mask_b8(PAT_ALL);
    auto output = asc_create_mask_b16(PAT_VL64);
    for (uint16_t h = 0; h < 32; ++h) {
        auto tail = row + h * 128 + 64;
        vector_bf16 original, rounded_a, rounded_b;
        vector_float even, odd, r, i, m0, m1;
        asc_loadalign(original, tail);
        asc_bfloat162float(even, original, live, ASC_POSITION_EVEN);
        asc_bfloat162float(odd, original, live, ASC_POSITION_ODD);
        asc_mul(m0, even, c, live);
        asc_mul(m1, odd, s, live);
        asc_add(r, m0, m1, live);
        asc_mul(m0, odd, c, live);
        asc_mul(m1, even, s, live);
        asc_sub(i, m0, m1, live);
        asc_float2bfloat16_rn(rounded_a, r, live);
        asc_float2bfloat16_rn_v2(rounded_b, i, live);
        asc_or((vector_uint16_t &)rounded_a, (vector_uint16_t &)rounded_a, (vector_uint16_t &)rounded_b,
               output);
        asc_storealign(tail, rounded_a, output);
    }
}

// 共享指数为 0 时保留每个输入元素的符号位，生成 PyPTO 使用的有符号零。
__simd_vf__ inline void pto_clear_zero_groups(__ubuf__ uint8_t *q, __ubuf__ uint8_t *sf) {
    auto full = asc_create_mask_b32(PAT_ALL);
    auto low_half = asc_create_mask_b32(PAT_VL32);
    vector_uint32_t lanes, three, shifts, byte_mask, sign;
    asc_arange((vector_int32_t &)lanes, int32_t(0));
    asc_duplicate_scalar(three, 3u);
    asc_duplicate_scalar(byte_mask, 255u);
    asc_duplicate_scalar(sign, 0x80808080u);
    asc_shiftright_scalar(shifts, lanes, 3, full);
    asc_and(shifts, shifts, three, full);
    asc_shiftleft_scalar(shifts, shifts, 3, full);
    for (uint16_t row = 0; row < 16; ++row) {
        vector_uint32_t lo, hi, sel, words, zeros;
        asc_loadalign_brc(lo, reinterpret_cast<__ubuf__ uint32_t *>(sf) + 2 * row);
        asc_loadalign_brc(hi, reinterpret_cast<__ubuf__ uint32_t *>(sf) + 2 * row + 1);
        asc_select(sel, lo, hi, low_half);
        vshr(sel, sel, (vector_int32_t &)shifts, full, MODE_ZEROING);
        asc_and(sel, sel, byte_mask, full);
        vector_bool is_zero;
        asc_eq_scalar(is_zero, sel, 0u, full);
        asc_loadalign(words, reinterpret_cast<__ubuf__ uint32_t *>(q) + 64 * row);
        asc_and(zeros, words, sign, full);
        asc_select(words, zeros, words, is_zero);
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t *>(q) + 64 * row, words, full);
    }
}

#ifdef C2A_WVO_FLASH_SCALES
// 四个 128 列 fragment 每头各产出一个四字节 E8M0 字，直接在 UB 整理为 [头, 16 字节]。
__simd_vf__ inline void pack_head_scales(__ubuf__ uint32_t *src, __ubuf__ uint32_t *dst) {
    uint32_t remaining = 32;
    const auto live = asc_update_mask_b32(remaining);
    vector_int32_t lanes;
    asc_arange(lanes, int32_t(0));
    vector_uint32_t positions;
    asc_shiftleft_scalar(positions, reinterpret_cast<vector_uint32_t&>(lanes), uint16_t(2), live);
#pragma unroll
    for (uint32_t frag = 0; frag < 4; ++frag) {
        vector_uint32_t codes;
        asc_loadalign(codes, src + frag * 32);
        asc_scatter(dst + frag, codes, positions, live);
    }
}
#endif
__simd_vf__ inline void interleave_half_scales(__ubuf__ uint32_t *src, __ubuf__ uint32_t *dst) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t half = 0; half < 2; ++half) {
        vector_uint32_t a, b, out, unused;
        asc_loadalign(a, src + half * 64);
        asc_loadalign(b, src + half * 64 + 32);
        asc_intlv(out, unused, a, b);
        asc_storealign(dst + half * 64, out, mask);
    }
}
// 一个 FP32 fragment 有 16 KiB。低 8 KiB 存舍入后的 BF16，高半区容纳 FP8。
template <class K>
__aicore__ __forceinline__ void pto_o_quant(__ubuf__ typename K::UnifiedBufferMemoryPlan &ub) {
    using namespace pto;
    using Input = Tile<TileType::Vec, bfloat16_t, 32, 128, BLayout::RowMajor, 32, 128>;
    using Output = Tile<TileType::Vec, int8_t, 32, 128, BLayout::RowMajor, 32, 128>;
    using Codes = Tile<TileType::Vec, uint8_t, 1, 128, BLayout::RowMajor, 1, 128>;
    using Work = Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 128>;
#pragma unroll
    for (uint32_t frag = 0; frag < 4; frag++) {
        Input input;
        Output out;
        Codes codes;
        Work max_work, recip;
        auto raw = reinterpret_cast<__ubuf__ uint8_t *>(ub.output_accum[frag]);
        auto payload = raw + 32 * 128 * sizeof(bfloat16_t);
        auto scale = ub.o_scale_factors + frag * 128;
        TASSIGN(input, (uint64_t)raw);
        TASSIGN(out, (uint64_t)payload);
        TASSIGN(codes, (uint64_t)scale);
        TASSIGN(max_work, (uint64_t)&ub.o_block_max[0]);
        TASSIGN(recip, (uint64_t)&ub.o_block_max[128]);
        TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(out, input, &codes, &max_work, &recip);
        pto_clear_zero_groups(payload, scale);
    }
}
