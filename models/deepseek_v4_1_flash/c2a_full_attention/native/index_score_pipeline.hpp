// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT
// A5 分页打分流水源自 DeepGEMM-Ascend 的 mqa_logits.hpp，授权见 LICENSE.DeepGEMM。
#pragma once
#include <deep_gemm/mqa_logits.hpp>
#include <pto/pto-inst.hpp>

namespace c2a_score {
using namespace deep_gemm;
__aicore__ inline void normalize_index_weights(__ubuf__ bfloat16_t *dst, __ubuf__ bfloat16_t *src,
                                               __ubuf__ float *scratch, uint32_t count) {
#if defined(__DAV_VEC__)
    using B = pto::Tile<pto::TileType::Vec, bfloat16_t, 1, 64, pto::BLayout::RowMajor, 1, pto::DYNAMIC>;
    using F = pto::Tile<pto::TileType::Vec, float, 1, 64, pto::BLayout::RowMajor, 1, pto::DYNAMIC>;
    B in(count), out(count);
    F f(count);
    pto::TASSIGN(in, reinterpret_cast<uintptr_t>(src));
    pto::TASSIGN(out, reinterpret_cast<uintptr_t>(dst));
    pto::TASSIGN(f, reinterpret_cast<uintptr_t>(scratch));
    pto::TCVT(f, in, pto::RoundMode::CAST_RINT);
    pto::TMULS(f, f, 0.015625f);
    pto::TCVT(out, f, pto::RoundMode::CAST_RINT);
    asc_sync_pipe(PIPE_V);
#endif
}

template <class Scheduler>
__aicore__ inline void run_pipeline(gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv,
                                    __gm__ int16_t *sf_q, __gm__ int16_t *sf_kv,
                                    gm_ptr<bfloat16_t, Major::K> weights, gm_ptr<bfloat16_t, Major::K> logits,
                                    Scheduler scheduler, uint32_t sub_id) {
    constexpr uint32_t kNumHeads = 32, kHeadDim = 128, kPageSize = 64;
    constexpr uint32_t kSplitKV = 512, kMadM = 64, kNumQHTilesPerBlock = 8;
    constexpr uint32_t kNumCDStages = 2, kNumQStages = 2, kNumKVStages = 4;
    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t kNumQTokensPerTile = kMadM / kNumHeads;
    constexpr uint32_t kNumQTokensPerBlock = kNumQHTilesPerBlock * kNumQTokensPerTile;
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    using qk_dtype_t = float4_e2m1x2_t;
    constexpr l1_ptr<qk_dtype_t, Major::K> l1q(kNumQHTilesPerBlock * kMadM, kHeadDim, 0);
    constexpr l1_ptr<qk_dtype_t, Major::K> l1kv(kSplitKV, kHeadDim, l1q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q(l1q.shape_mn, kSFPairs, l1kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> l1_sf_kv(kSplitKV, kSFPairs, l1_sf_q.offset(kNumQStages));
    constexpr l0a_ptr<qk_dtype_t> l0a(kMadM, kHeadDim);
    constexpr l0b_ptr<qk_dtype_t> l0b(kSplitKV, kHeadDim);
    constexpr uint32_t kNumL0BStages = 1;

    constexpr uint32_t kNumL0AStages = 4;
    constexpr uint32_t kNumL0ATilesPerStage = kNumQHTilesPerBlock / kNumL0AStages;
    static_assert(kNumQHTilesPerBlock % kNumL0AStages == 0);
    static_assert(kNumL0AStages + kNumL0BStages <= 8, "Operand event overflow");
    constexpr l0c_ptr<float> l0c(kMadM, kSplitKV);

    constexpr uint32_t kNumWeightStages = 2;
    constexpr uint32_t kUBBudgetBytes = 248 * 1024;
    constexpr uint32_t kWeightStride = aligned(kNumHeads, kLogitsAlignElems);
    constexpr uint32_t kNumSFUBStages = kNumKVStages / 2;
    constexpr uint32_t kSFUBRows = kSplitKV;
    constexpr uint32_t kSharedUBBytes =
        kNumWeightStages * kNumQTokensPerBlock * kWeightStride * sizeof(bfloat16_t) +
        kNumSFUBStages * kSFUBRows * kSFPairs * sizeof(int16_t) + asc_get_vf_len();

    constexpr uint32_t kScoreStageBytes = (kMadM + 2 * kNumQTokensPerTile) * kSplitKV * sizeof(bfloat16_t);
    constexpr uint32_t kScoreCapacity = (kUBBudgetBytes - kSharedUBBytes) / kScoreStageBytes;
    constexpr uint32_t kNumScoreStages = kScoreCapacity < 3 ? kScoreCapacity : 3;
    static_assert(kNumScoreStages >= 2);
    constexpr ub_ptr<bfloat16_t> ub_accum(kMadM, kSplitKV, 0);
    constexpr ub_ptr<bfloat16_t> ub_weights(kNumQTokensPerBlock, kWeightStride,
                                            ub_accum.offset(kNumScoreStages));
    constexpr ub_ptr<bfloat16_t> ub_logits(kNumQTokensPerTile, kSplitKV, ub_weights.offset(kNumWeightStages));
    constexpr ub_ptr<bfloat16_t> ub_logits_head(1, asc_get_vf_len() / sizeof(bfloat16_t),
                                                ub_logits.offset(2 * kNumScoreStages));
    constexpr ub_ptr<int16_t> ub_sf_kv(kSFUBRows, kSFPairs, ub_logits_head.offset(1));

    constexpr uint32_t kSFIntraFlagBase = 3;
    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumQHTilesPerBlock) <= L0ASizeBytes, "L0A overflow");
    static_assert(l0b.offset(kNumL0BStages) <= L0BSizeBytes, "L0B overflow");
    static_assert(l0c.offset(kNumCDStages) <= L0CSizeBytes, "L0C overflow");
    static_assert(ub_sf_kv.offset(kNumSFUBStages) <= kUBBudgetBytes, "Dynamic UB overflow");
    static_assert(kSFIntraFlagBase + kNumKVStages <= 16, "Scale flag overflow");

    const gm_ptr<int16_t, Major::K> sf_q_t(kSFPairs, reinterpret_cast<uintptr_t>(sf_q));
    const gm_ptr<qk_dtype_t, Major::K> q_t(q.stride_outer, q.addr, q.stride_batch);
    const gm_ptr<qk_dtype_t, Major::K> kv_t(kv.stride_outer, kv.addr, kv.stride_batch);
    uint32_t q_block_idx, kv_token_base, num_kv_splits;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        constexpr uint32_t kQEventBase = 0;
        constexpr uint32_t kKVEventBase = kNumQStages;
        set_flags<PIPE_M, PIPE_MTE1, kNumL0BStages + kNumL0AStages>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumQStages, kQEventBase>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, kKVEventBase>();

        for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
            set_intra_block(PIPE_MTE1, (stage_idx ^ 1u) & 1u, kSFIntraFlagBase + stage_idx);

        uint32_t q_stage_idx = 0, l0a_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        // 首块就绪后立即交给第一条 AIV，其后两条 AIV 交替接收完整批次。
        uint32_t cd_stage_idx = 0, num_active_tiles = 0;
        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, kMadM);

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(kQEventBase + q_stage_idx));

            fill_mn_tail_block(l1q[q_stage_idx], num_qh_rows_in_block,
                               aligned(num_qh_rows_in_block, FRAC_MN));
            copy_gm_to_l1(l1q[q_stage_idx], q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block, kHeadDim,
                          asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_l1_mx(l1_sf_q[q_stage_idx], sf_q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block,
                             kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);

            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(kQEventBase + q_stage_idx));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(kQEventBase + q_stage_idx));
            const uint32_t num_l0a_stages = ceil_div(num_qh_tiles_in_block, kNumL0ATilesPerStage);
            const uint32_t l0a_tile_base = l0a_stage_idx * kNumL0ATilesPerStage;
            const auto q_ready_event_idx = event_t(kNumL0BStages + l0a_stage_idx);
            for (uint32_t stage_idx = 0; stage_idx < num_l0a_stages; ++stage_idx)
                asc_sync_wait(PIPE_M, PIPE_MTE1,
                              event_t(kNumL0BStages + (l0a_stage_idx + stage_idx) % kNumL0AStages));
            for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                const uint32_t qh_base = qh_tile_idx * kMadM;
                const uint32_t qh_padded_base = qh_tile_idx * kMadM;
                const uint32_t num_m_rows = min(kMadM, num_qh_rows_in_block - qh_base);
                const auto l0a_tile = l0a[(l0a_tile_base + qh_tile_idx) % kNumQHTilesPerBlock].as_mad_aligned(
                    num_m_rows, kHeadDim);
                copy_l1_to_l0a(l0a_tile, l1q[q_stage_idx], qh_padded_base, 0);
                copy_l1_to_l0a_mx(l0a_tile, l1_sf_q[q_stage_idx], qh_padded_base, 0, kHeadDim);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, q_ready_event_idx);

            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end)
                                            __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base;
                     q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++q_idx) {
                    const uint32_t row = q_base + q_idx;

                    if (kv_idx < scheduler.context_lens[row])
                        return true;
                }
                return false;
            };

            asc_sync_wait(PIPE_MTE1, PIPE_M, q_ready_event_idx);
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(kKVEventBase + kv_stage_idx));

                fill_mn_tail_block(l1kv[kv_stage_idx], actual_kv, issued_n);

                const asc_load_l2_cache_mode kv_load_hint = scheduler.has_multiple_q_blocks()
                                                                ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                                : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                const uint32_t num_pages = ceil_div(actual_kv, kPageSize);

                for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                    uint32_t first_page, page_gap;
                    const uint32_t num_batch = scheduler.get_physical_page_batch(
                        kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                    const auto page_src = kv_t + scheduler.get_kv_page_offset_bytes(first_page);

                    const auto page_dst = l1kv[kv_stage_idx].offset_bytes(compact_page * kPageSize * 32u);
                    const uint32_t valid_rows = min(kPageSize, actual_kv - compact_page * kPageSize);
                    copy_gm_to_l1<false>(page_dst, page_src, valid_rows, kHeadDim, kv_load_hint, num_batch,
                                         kPageSize, page_gap * scheduler.kv_page_stride_bytes);
                }

                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(kKVEventBase + kv_stage_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(kKVEventBase + kv_stage_idx));

                asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(kv_stage_idx % kNumL0BStages));
                const auto l0b_tile = l0b[kv_stage_idx % kNumL0BStages].as_mad_aligned(issued_n, kHeadDim);

                copy_l1_to_l0b(l0b_tile, l1kv[kv_stage_idx], 0, 0);
                wait_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kSFIntraFlagBase + kv_stage_idx);
                copy_l1_to_l0b_mx(l0b_tile, l1_sf_kv[kv_stage_idx], 0, 0, kHeadDim);
                set_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kSFIntraFlagBase + kv_stage_idx);

                asc_sync_notify(PIPE_MTE1, PIPE_M, event_t(kv_stage_idx % kNumL0BStages));
                asc_sync_wait(PIPE_MTE1, PIPE_M, event_t(kv_stage_idx % kNumL0BStages));

                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * kMadM;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;

                    const uint32_t num_m_rows = min(kMadM, num_qh_rows_in_block - qh_base);
                    const auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    const uint32_t accum_owner =
                        ((num_active_tiles + kNumScoreStages - 1u) / kNumScoreStages) & 1u;
                    const uint32_t accum_stage_idx =
                        num_active_tiles ? (num_active_tiles - 1u) % kNumScoreStages : 0;
                    mad(l0c_tile, l0a[(l0a_tile_base + qh_tile_idx) % kNumQHTilesPerBlock], l0b_tile,
                        num_m_rows, issued_n, kHeadDim, asc_unit_flag_mode::ENABLE_UPDATE, true);
                    if (!accum_stage_idx)
                        wait_intra_block(PIPE_FIX, accum_owner, 0);
                    const auto accum_tile = ub_accum[accum_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    copy_l0c_to_ub(accum_tile, l0c_tile, num_m_rows, issued_n,
                                   asc_dual_dst_mode::DUAL_DST_DISABLE, accum_owner,
                                   infer_quant_mode<bfloat16_t, float>(), true, false,
                                   asc_unit_flag_mode::ENABLE_UPDATE);
                    set_intra_block(PIPE_FIX, accum_owner, 0);
                    ++num_active_tiles;
                    cd_stage_idx = (cd_stage_idx + 1) % kNumCDStages;
                }
                asc_sync_notify(PIPE_M, PIPE_MTE1, event_t(kv_stage_idx % kNumL0BStages));
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(kKVEventBase + kv_stage_idx));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            for (uint32_t stage_idx = 0; stage_idx < num_l0a_stages; ++stage_idx)
                asc_sync_notify(PIPE_M, PIPE_MTE1,
                                event_t(kNumL0BStages + (l0a_stage_idx + stage_idx) % kNumL0AStages));
            l0a_stage_idx = (l0a_stage_idx + num_l0a_stages) % kNumL0AStages;
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(kQEventBase + q_stage_idx));
            q_stage_idx = (q_stage_idx + 1) % kNumQStages;
        }

        for (uint32_t i = 0; i < kNumL0BStages + kNumL0AStages; ++i)
            asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(i));
        for (uint32_t i = 0; i < kNumQStages + kNumKVStages; ++i)
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(i));
        for (uint32_t owner = 0; owner < 2; ++owner)
            wait_intra_block(PIPE_FIX, owner, 0);
        for (uint32_t owner = 0; owner < 2; ++owner)
            set_intra_block(PIPE_FIX, owner, 1);
        for (uint32_t owner = 0; owner < 2; ++owner)
            wait_intra_block(PIPE_FIX, owner, 1);
    } else {

        constexpr uint32_t kSFLoadEventIdx = kNumWeightStages;
        constexpr uint32_t kSFStoreEventBase = 4;
        static_assert(kSFStoreEventBase + kNumSFUBStages <= 8);
        set_flags<PIPE_MTE3, PIPE_MTE2, kNumSFUBStages, kSFLoadEventIdx>();
        uint32_t kv_stage_idx = 0;

        auto sf_scheduler = scheduler;
        uint32_t sf_q_block_idx = 0, sf_kv_token_base = 0, num_sf_splits = 0, sf_split_idx = 0;
        uint32_t sf_num_pages[kNumSFUBStages] = {};
        // 两条 AIV 用相同的分页游标预取 scale，空槽作为最后一批的结束标志。
        struct QBlockInfo {
            PagedMQARequestInfo request;
            uint32_t q_block_idx, kv_token_base, num_splits;
        };
        QBlockInfo q_block_infos[kNumKVStages];
        const auto prefetch_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            const uint32_t sf_stage_idx = kv_stage_idx / 2;
            if (sf_split_idx == num_sf_splits) {
                if (!sf_scheduler.next_q_block(sf_q_block_idx, sf_kv_token_base, num_sf_splits)) {

                    q_block_infos[kv_stage_idx].num_splits = 0;
                    if (sub_id == ((kv_stage_idx ^ 1u) & 1u))
                        sf_num_pages[sf_stage_idx] = 0;
                    return;
                }
                sf_split_idx = 0;
            }

            q_block_infos[kv_stage_idx] = {sf_scheduler.request, sf_q_block_idx, sf_kv_token_base,
                                           num_sf_splits};

            const uint32_t kv_split_idx = sf_split_idx++;
            const uint32_t num_pages =
                ceil_div(sf_scheduler.get_num_kv_block_tokens(sf_kv_token_base, kv_split_idx), kPageSize);
            const auto pages =
                sf_scheduler.block_table +
                static_cast<uint64_t>(sf_scheduler.indices[sf_scheduler.request.q_token_start]) *
                    sf_scheduler.block_table_row_stride +
                sf_scheduler.get_kv_token_offset(sf_kv_token_base, kv_split_idx) / kPageSize;
            const uintptr_t page_line = reinterpret_cast<uintptr_t>(pages) & ~uintptr_t{63};
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t *>(page_line), 0);
            if (reinterpret_cast<uintptr_t>(pages + num_pages - 1) - page_line >= 64)
                asc_datacache_preload(reinterpret_cast<__gm__ uint64_t *>(page_line), 64);
            if (sub_id != ((kv_stage_idx ^ 1u) & 1u))
                return;
            sf_num_pages[sf_stage_idx] = num_pages;
            const asc_load_l2_cache_mode sf_load_hint = sf_scheduler.has_multiple_q_blocks()
                                                            ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                            : asc_load_l2_cache_mode::NOTALLOC_KEEP;
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + sf_stage_idx));
            for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                uint32_t first_page, page_gap;
                const uint32_t num_batch = sf_scheduler.get_physical_page_batch(
                    sf_kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                const auto sf_page_src = reinterpret_cast<__gm__ int16_t *>(
                    reinterpret_cast<uintptr_t>(sf_kv) + sf_scheduler.get_kv_page_offset_bytes(first_page));
                copy_gm_to_ub(ub_sf_kv[sf_stage_idx].ptr() + compact_page * kPageSize * kSFPairs, sf_page_src,
                              num_batch, kPageSize * kSFPairs, page_gap * sf_scheduler.kv_page_stride_bytes,
                              sf_load_hint);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(kSFLoadEventIdx + sf_stage_idx));
        };
        const auto publish_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if (sub_id != ((kv_stage_idx ^ 1u) & 1u))
                return;
            const uint32_t sf_stage_idx = kv_stage_idx / 2;
            const uint32_t num_pages = sf_num_pages[sf_stage_idx];
            if (!num_pages)
                return;
            asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(kSFLoadEventIdx + sf_stage_idx));
            vf_mqa_logits_pack_scales(ub_sf_kv[sf_stage_idx].ptr(), num_pages * kPageSize * kSFPairs);
            asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(kSFStoreEventBase + sf_stage_idx));
            asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(kSFStoreEventBase + sf_stage_idx));
            wait_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + kv_stage_idx);
            asc_copy_ub2l1(l1_sf_kv[kv_stage_idx].ptr(), ub_sf_kv[sf_stage_idx].ptr(),
                           num_pages * kPageSize * kSFPairs * sizeof(int16_t));
            set_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + kv_stage_idx);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + sf_stage_idx));
        };

        for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
            prefetch_sf_kv(stage_idx);
        for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
            publish_sf_kv(stage_idx);

        auto scratch = ub_logits_head.ptr();
        struct LogitsStore {
            __gm__ bfloat16_t *dst;
            uint32_t src_offset, num_elems;
        };
        // 当前批在 V 流水归约时，MTE3 写回上一批的 logits。
        LogitsStore pending_logits_stores[kNumScoreStages * kNumQTokensPerTile];
        uint32_t num_pending_logits_stores = 0, pending_batch_idx = 0, logits_batch_idx = 0;
        const auto store_pending_logits = [&]() __aicore__ {
            auto pending_logits = ub_logits[pending_batch_idx * kNumScoreStages].ptr();
            for (uint32_t store_idx = 0; store_idx < num_pending_logits_stores; ++store_idx) {
                const auto store = pending_logits_stores[store_idx];
                if (!store.num_elems)
                    continue;
                auto src = pending_logits + store_idx * kSplitKV + store.src_offset;
                const uint32_t num_prefix_elems =
                    min(store.num_elems, (kLogitsAlignElems - (store.src_offset & (kLogitsAlignElems - 1))) &
                                             (kLogitsAlignElems - 1));
                if (num_prefix_elems) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    vf_mqa_logits_stage_head(scratch, src);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    asc_copy_ub2gm_align(store.dst, scratch, 1, num_prefix_elems * sizeof(bfloat16_t),
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                         num_prefix_elems * sizeof(bfloat16_t),
                                         num_prefix_elems * sizeof(bfloat16_t));
                }
                if (num_prefix_elems < store.num_elems) {
                    const uint32_t num_bytes = (store.num_elems - num_prefix_elems) * sizeof(bfloat16_t);
                    asc_copy_ub2gm_align(store.dst + num_prefix_elems, src + num_prefix_elems, 1, num_bytes,
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, num_bytes, num_bytes);
                }
            }
        };

        constexpr uint32_t kNumWeightTiles = kNumScoreStages;
        static_assert(2 * kNumScoreStages * kNumQTokensPerTile * kWeightStride * sizeof(bfloat16_t) +
                          64 * sizeof(float) <=
                      kNumWeightStages * kNumQTokensPerBlock * kWeightStride * sizeof(bfloat16_t));
        uint32_t weight_queries[kNumWeightTiles];
        for (uint32_t i = 0; i < kNumWeightTiles; ++i)
            weight_queries[i] = 0xffffffffu;

        set_intra_block(PIPE_MTE3, sub_id, 0);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);

        uint32_t num_active_tiles = 0, num_score_tiles = 0;
        struct TileInfo {
            uint32_t q_idx, num_q_tokens_in_tile, weight_idx, kv_idx, actual_kv, issued_n;
        };
        TileInfo tile_desc[kNumScoreStages];
        uint32_t score_reversed_pairs[kNumScoreStages];

        const auto consume_score_tiles = [&]() __aicore__ {
            if (!num_score_tiles)
                return;

            // 新搬入的 BF16 权重先缩放到独立的 UB 槽，复用槽时沿用归一化结果。
            uint32_t reloaded_weights = 0;

            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++stage_idx) {
                auto &desc = tile_desc[stage_idx];
                const uint32_t weight_idx = stage_idx;
                if (weight_queries[weight_idx] != desc.q_idx) {
                    auto weight = ub_weights.ptr() +
                                  (weight_idx + kNumScoreStages) * kNumQTokensPerTile * kWeightStride;
                    asc_copy_gm2ub_align(weight, weights.index(desc.q_idx, 0).ptr(),
                                         desc.num_q_tokens_in_tile, kNumHeads * sizeof(bfloat16_t), 0, 0,
                                         false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                         weights.stride_outer * sizeof(bfloat16_t),
                                         kWeightStride * sizeof(bfloat16_t));
                    reloaded_weights |= 1u << stage_idx;
                    weight_queries[weight_idx] = desc.q_idx;
                }
                desc.weight_idx = weight_idx;
            }

            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++stage_idx)
                wait_intra_block(PIPE_MTE2, sub_id, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);

            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++stage_idx) {
                const auto desc = tile_desc[stage_idx];
                uint32_t reversed_pairs = 0;
                reversed_pairs = score_reversed_pairs[stage_idx];

                auto weight = ub_weights.ptr() + desc.weight_idx * kNumQTokensPerTile * kWeightStride;
                if (reloaded_weights & (1u << stage_idx))
                    normalize_index_weights(
                        weight, weight + kNumScoreStages * kNumQTokensPerTile * kWeightStride,
                        reinterpret_cast<__ubuf__ float *>(
                            ub_weights.ptr() + 2 * kNumScoreStages * kNumQTokensPerTile * kWeightStride),
                        desc.num_q_tokens_in_tile * kNumHeads);
                auto lines = ub_logits[logits_batch_idx * kNumScoreStages + stage_idx].ptr();
                for (uint32_t q_token_idx = 0; q_token_idx < desc.num_q_tokens_in_tile;)
                    q_token_idx +=
                        mqa_logits_reduce_queries<kPageSize, kNumQTokensPerTile, kNumHeads, kSplitKV>(
                            ub_accum[stage_idx].ptr(), weight, lines + q_token_idx * kSplitKV, q_token_idx,
                            desc.num_q_tokens_in_tile, desc.issued_n, reversed_pairs);
            }

            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            store_pending_logits();
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            set_intra_block(PIPE_MTE3, sub_id, 0);

            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++stage_idx) {
                const auto desc = tile_desc[stage_idx];
                for (uint32_t q_token_idx = 0; q_token_idx < kNumQTokensPerTile; ++q_token_idx) {
                    auto &store = pending_logits_stores[stage_idx * kNumQTokensPerTile + q_token_idx];
                    store.num_elems = 0;
                    const uint32_t q_idx = desc.q_idx + q_token_idx;
                    if (q_token_idx >= desc.num_q_tokens_in_tile)
                        continue;

                    const uint32_t kv_token_begin = scheduler.get_kv_token_begin(q_idx),
                                   kv_token_end = scheduler.get_kv_token_end(q_idx);
                    const uint32_t begin = max(desc.kv_idx, kv_token_begin),
                                   end = min(desc.kv_idx + desc.actual_kv, kv_token_end);
                    store.num_elems = end > begin ? end - begin : 0;
                    store.src_offset = begin - desc.kv_idx;
                    store.dst = logits.index(q_idx, begin - kv_token_begin).ptr();
                }
            }

            num_pending_logits_stores = num_score_tiles * kNumQTokensPerTile;
            pending_batch_idx = logits_batch_idx;
            logits_batch_idx ^= 1;
            num_score_tiles = 0;
        };

        // 尾部不足一个批次时也要发布并归还所有握手信号。
        bool drain = false;
        while (!drain) {

            const auto &desc = q_block_infos[kv_stage_idx];
            drain = desc.num_splits == 0;
            if (!drain) {
                scheduler.request = desc.request;
                q_block_idx = desc.q_block_idx;
                kv_token_base = desc.kv_token_base;
                num_kv_splits = desc.num_splits;
            }

            const uint32_t q_base = drain ? 0 : scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens = drain ? 0 : scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_tiles = ceil_div(num_q_tokens * kNumHeads, kMadM);

            for (uint32_t kv_split_idx = 0; kv_split_idx < (drain ? 1u : num_kv_splits); ++kv_split_idx) {
                uint32_t kv_idx = 0, actual_kv = 0, issued_n = 0, reversed_pairs = 0;
                if (!drain) {
                    prefetch_sf_kv(kv_stage_idx);
                    kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                    actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                    issued_n = aligned(actual_kv, kNumVecElems);

                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    for (uint32_t compact_page = 0; compact_page + 1 < num_pages; compact_page += 2)
                        reversed_pairs |=
                            static_cast<uint32_t>(
                                scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page) >
                                scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page + 1))
                            << (compact_page / 2);
                }

                for (uint32_t tile_idx = 0; tile_idx < (drain ? 1u : num_tiles); ++tile_idx) {
                    if (!drain) {
                        bool active = false;
                        for (uint32_t q_token_idx = tile_idx * kNumQTokensPerTile;
                             q_token_idx <
                             min(num_q_tokens, tile_idx * kNumQTokensPerTile + kNumQTokensPerTile);
                             ++q_token_idx)
                            active |= kv_idx < scheduler.get_kv_token_end(q_base + q_token_idx) and
                                      scheduler.get_kv_token_begin(q_base + q_token_idx) < kv_idx + actual_kv;
                        if (!active)
                            continue;

                        const uint32_t owner =
                            ((num_active_tiles + kNumScoreStages - 1u) / kNumScoreStages) & 1u;
                        ++num_active_tiles;
                        if (owner != sub_id)
                            continue;

                        score_reversed_pairs[num_score_tiles] = reversed_pairs;
                        tile_desc[num_score_tiles++] = {
                            q_base + tile_idx * kNumQTokensPerTile,
                            min(kNumQTokensPerTile, num_q_tokens - tile_idx * kNumQTokensPerTile),
                            tile_idx,
                            kv_idx,
                            actual_kv,
                            issued_n};
                        if (num_score_tiles != kNumScoreStages and num_active_tiles != 1u)
                            continue;
                    }
                    consume_score_tiles();
                }

                if (!drain) {
                    publish_sf_kv(kv_stage_idx);
                    kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
                }
            }
        }

        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        store_pending_logits();

        for (uint32_t i = 0; i < kNumKVStages; ++i)
            if (sub_id == ((i ^ 1u) & 1u))
                wait_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + i);
        for (uint32_t i = 0; i < kNumSFUBStages; ++i)
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + i));

        wait_intra_block(PIPE_V, sub_id, 1);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        set_intra_block(PIPE_MTE3, sub_id, 1);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}
} // namespace c2a_score
