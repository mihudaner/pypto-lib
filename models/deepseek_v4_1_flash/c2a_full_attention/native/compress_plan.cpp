// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0
#include <c_api/asc_simd.h>
#include "tensor.h"
#include "intrinsic.h"
#if defined(__DAV_VEC__)
#include <simt_api/asc_simt.h>

namespace {
constexpr int kCapacity = 96;
constexpr int kPlanRows = kCapacity + 1;
constexpr int kTokenBase = 128;
constexpr int kRing = 8;

template <typename T>
__aicore__ inline __gm__ T* input(__gm__ int64_t* args, int i) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

// 逻辑行所属请求由边界决定。传入的请求号也必须相符，该行才可读写状态页。
__simt_callee__ __aicore__ inline int owner_request(
    int row, int request, int requests, __gm__ const int32_t* starts) {
    if (request >= 0 && request < requests && row >= starts[request] && row < starts[request + 1]) {
        return request;
    }
    if (row < starts[0]) return requests;
    for (int q = 0; q < requests; ++q) {
        if (row >= starts[q] && row < starts[q + 1]) return q;
    }
    return requests + 1;
}

__simt_vf__ __aicore__ __launch_bounds__(128) inline void make_plan(
    __gm__ const int32_t* ids, __gm__ const int32_t* positions, __gm__ const int64_t* slots,
    __gm__ const int32_t* starts, __gm__ const int32_t* pages, __gm__ int64_t* plan,
    __ubuf__ int32_t* owners, __ubuf__ int64_t* state_rows, __ubuf__ int64_t* destinations,
    int active, int requests, int state_blocks, int workers) {
    const int row = threadIdx.x;
    int64_t previous = -1;
    if (row < active) {
        const int owner = owner_request(row, ids[row], requests, starts);
        const int page = owner < requests ? pages[owner] : -1;
        const bool valid_page = page >= 0 && page < state_blocks;
        const int pos = positions[row];
        owners[row] = (valid_page ? page : owner) % workers;
        int64_t state = -1;
        if (owner < requests && owner == ids[row] && valid_page && pos >= 0) {
            const int64_t first_slot = static_cast<int64_t>(page) * kRing;
            const int end = min(active, starts[owner + 1]);
            if (row >= end - kRing) state = first_slot + pos % kRing;
            if (pos % 2) {
                previous = row > max(0, starts[owner]) ? row - 1 : -2 - first_slot - (pos - 1) % kRing;
            }
        }
        state_rows[row] = state;
        destinations[row] = previous == -1 ? -1 : slots[row];
    }
    asc_syncthreads();

    if (row < active) {
        const int owner = owners[row];
        int entry = 1;
        for (int i = 0; i < row; ++i) entry += owners[i] == owner;
        int64_t target = destinations[row];
        if (target >= 0) {
            for (int i = row + 1; i < active; ++i) {
                if (destinations[i] == target) {
                    target = -1;
                    break;
                }
            }
        }
        // 源 token 和目标槽均连续时，一次二维搬运即可更新整段状态。
        int length = 0;
        if (state_rows[row] >= 0) {
            for (int i = row; i < min(row + kRing, active); ++i) {
                if (owners[i] != owner || state_rows[i] != state_rows[row] + (i - row)) break;
                ++length;
            }
        }
        auto dst = plan + (owner * kPlanRows + entry) * 4;
        dst[0] = length * kTokenBase + row;
        dst[1] = previous;
        dst[2] = target;
        dst[3] = state_rows[row];
    }
    if (row < workers) {
        int count = 0;
        for (int i = 0; i < active; ++i) count += owners[i] == row;
        plan[row * kPlanRows * 4] = count;
    }
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    auto pages = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto plan = reinterpret_cast<__gm__ Tensor*>(args[5]);
    const uint64_t ctrl = get_ctrl();
    asc_init();
    auto owners = reinterpret_cast<__ubuf__ int32_t*>(0);
    auto state_rows = reinterpret_cast<__ubuf__ int64_t*>(owners + kCapacity);
    auto destinations = state_rows + kCapacity;
    asc_vf_call<make_plan>(cce::dim3(128), input<int32_t>(args, 0), input<int32_t>(args, 1),
        input<int64_t>(args, 2), input<int32_t>(args, 3), input<int32_t>(args, 4), input<int64_t>(args, 5),
        owners, state_rows, destinations, static_cast<int>(args[6]), pages->shapes[0],
        static_cast<int>(args[7]), plan->shapes[0] / kPlanRows);
    asc_sync();
    set_ctrl(ctrl);
#endif
}
