// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT
#ifdef __cpp_concepts
#undef __cpp_concepts
#endif
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include "tensor.h"
#include "intrinsic.h"
#include "index_score_pipeline.hpp"

namespace c2a_score {
using BaseScheduler = PagedMQALogitsScheduler<16, 512, 64, 32>;

class RequestScheduler : public BaseScheduler {
    __aicore__ inline void load_request() {
        request = make_paged_mqa_request<16>(q_token_idx, num_q_tokens, context_lens, indices);
        // 每个请求内的不同草稿行可以有不同可见长度。
        for (uint32_t i = 0; i + 1 < request.num_q_tokens; ++i)
            request.context_len = max(request.context_len, context_lens[q_token_idx + i]);
    }

  public:
    __aicore__ inline RequestScheduler(uint32_t worker, uint32_t active, __gm__ uint32_t *lengths,
                                       __gm__ uint32_t *requests, __gm__ uint32_t *metadata,
                                       __gm__ uint32_t *pages, uint32_t table_stride, uint64_t page_stride)
        : BaseScheduler(worker, active, lengths, requests, metadata, pages, table_stride, page_stride) {
        // Simpler 图内生成的元数据以 512 个键为单位。
        kv_token_idx *= 512;
        end_kv_token_idx *= 512;
        if (!done())
            load_request();
    }
    __aicore__ inline bool next_q_block(uint32_t &block, uint32_t &first, uint32_t &count) {
        while (!done()) {
            const uint32_t end =
                request.q_token_start == end_q_token_idx ? end_kv_token_idx : request.context_len;
            if (current_q_block_idx == request.num_q_blocks) {
                current_q_block_idx = 0;
                kv_token_idx = end;
            }
            if (kv_token_idx < end) {
                block = current_q_block_idx++;
                first = kv_token_idx;
                count = ceil_div(end - first, 512u);
                return true;
            }
            if (request.q_token_start == end_q_token_idx)
                break;
            q_token_idx = request.q_token_start + request.num_q_tokens;
            kv_token_idx = 0;
            if (!done())
                load_request();
        }
        return false;
    }
    __aicore__ inline uint32_t get_physical_page(uint32_t first, uint32_t split, uint32_t page) const {
        const uint32_t logical = get_kv_token_offset(first, split) / 64 + page;
        return block_table[uint64_t(indices[request.q_token_start]) * block_table_row_stride + logical];
    }
    __aicore__ inline uint32_t get_physical_page_batch(uint32_t first, uint32_t split, uint32_t page,
                                                       uint32_t pages, uint32_t &lower, uint32_t &gap) const {
        const uint32_t count = min(2u, pages - page);
        const uint32_t a = get_physical_page(first, split, page);
        const uint32_t b = count == 2 ? get_physical_page(first, split, page + 1) : a;
        lower = min(a, b);
        gap = max(a, b) - lower;
        return count;
    }
};
template <class T> __aicore__ inline __gm__ T *data(__gm__ int64_t *args, uint32_t slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor *>(args[slot]);
    return reinterpret_cast<__gm__ T *>(tensor->buffer.addr) + tensor->start_offset;
}
} // namespace c2a_score
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace c2a_score;
    const uint32_t block = get_block_idx(args);
    uint32_t lane = 0;
#if defined(__DAV_VEC__)
    lane = get_sub_block_id(args);
#endif
    // 持久化 worker 使用 Simpler 的逻辑簇和向量核编号，进入前收齐双方流水。
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_CUBE__)
    asc_sync_intra_arrive(PIPE_FIX, 8);
    asc_sync_intra_arrive(PIPE_FIX, 24);
    asc_sync_intra_wait(PIPE_FIX, 9);
    asc_sync_intra_wait(PIPE_FIX, 25);
    asc_sync_notify(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
#elif defined(__DAV_VEC__)
    asc_sync_intra_wait(PIPE_V, 8);
    asc_sync_intra_arrive(PIPE_V, 9);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
#endif
    const auto saved = get_ctrl();
    asc_init();
    auto key = reinterpret_cast<__gm__ Tensor *>(args[3]);
    auto tab = reinterpret_cast<__gm__ Tensor *>(args[5]);
    auto result = reinterpret_cast<__gm__ Tensor *>(args[9]);
    const auto q = gm_ptr<uint8_t, Major::K>(64, reinterpret_cast<uintptr_t>(data<uint8_t>(args, 0)));
    const auto k = gm_ptr<uint8_t, Major::K>(64, reinterpret_cast<uintptr_t>(data<uint8_t>(args, 3)));
    const auto weights =
        gm_ptr<bfloat16_t, Major::K>(32, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 2)));
    const auto logits = gm_ptr<bfloat16_t, Major::K>(result->strides[0],
                                                     reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 9)));
    // 每页先存 64 行 FP4，再存各行的四个 E8M0。
    auto *scales = reinterpret_cast<__gm__ int16_t *>(data<uint8_t>(args, 4) + 64 * 64);
    RequestScheduler plan(block, uint32_t(args[10]), data<uint32_t>(args, 7), data<uint32_t>(args, 6),
                          data<uint32_t>(args, 8), data<uint32_t>(args, 5), tab->strides[0], key->strides[0]);
    run_pipeline(q, k, reinterpret_cast<__gm__ int16_t *>(data<uint8_t>(args, 1)), scales, weights, logits,
                 plan, lane);
    asc_sync();
    set_ctrl(saved);
}
