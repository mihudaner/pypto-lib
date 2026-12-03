// SPDX-License-Identifier: CANN-Open-Software-License-2.0
#ifdef __cpp_concepts
#undef __cpp_concepts
#endif
#define FLASH_MLA_IS_BUILD_ON_ASCEND 1
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include "tensor.h"
#include "intrinsic.h"
#include <kernel_operator.h>
#include "config.h"

template <class T> __aicore__ inline __gm__ T *field(__gm__ int64_t *argv, uint32_t i) {
    auto tensor = reinterpret_cast<__gm__ Tensor *>(argv[i]);
    return reinterpret_cast<__gm__ T *>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *argv) {
    using K = ascend::prefill::sparse_fwd::Kernel<0>;
    K::Params p{};
    auto primary = reinterpret_cast<__gm__ Tensor *>(argv[1]);
    auto secondary = reinterpret_cast<__gm__ Tensor *>(argv[3]);
    auto query = reinterpret_cast<__gm__ Tensor *>(argv[0]);
    p.b = query->shapes[0];
    p.s_q = 1;
    p.h_q = 64;
    p.h_kv = 1;
    p.d_qk = p.d_v = 512;
    p.sm_scale = 0.04419417382415922f;
    p.sm_scale_div_log2 = 0.06375871541229934f;
    // C2A 的原始页固定为 128 行，压缩页固定为 64 行。
    p.num_blocks = primary->shapes[0];
    p.page_block_size = primary->shapes[1];
    p.topk = 128;
    p.extra_num_blocks = secondary->shapes[0];
    p.extra_page_block_size = secondary->shapes[1];
    p.extra_topk = 512;
    p.model_type = ModelType::V41;
    p.extra_model_type = ModelType::V41_FP4;
    p.q = field<bf16>(argv, 0);
    p.kv = field<bf16>(argv, 1);
    p.indices = field<int32_t>(argv, 2);
    p.extra_kv = field<bf16>(argv, 3);
    p.extra_indices = field<int32_t>(argv, 4);
    p.attn_sink = field<float>(argv, 5);
    p.out = nullptr;
    p.lse = field<float>(argv, 10);
    p.enable_q_norm = false;
    p.is_rope_neox_style = false;
    p.rope_dim = 64;
    p.cos_sin_cache = field<float>(argv, 6);
    p.pto_sine_rows = field<float>(argv, 7);
    p.n_wv_group = 8;
    p.wv_group_size = 8;
    p.num_per_channels = 32;
    p.use_tma_aligned_col_major_sf = true;
    p.round_sf = true;
    p.use_packed_ue8m0 = true;
    // 输入张量的 start_offset 以各自的逻辑元素计量。默认 scale 是 E8M0 字节。
    p.out_fp8 = field<fp8_e4m3>(argv, 8);
    p.out_sf = reinterpret_cast<__gm__ uint32_t *>(field<uint8_t>(argv, 9));

    p.stride_q_b = p.stride_q_s_q = 64 * 512;
    p.stride_q_h_q = 512;
    p.stride_o_b = p.stride_o_s_q = 64 * 512;
    p.stride_o_h_q = 512;
    p.stride_indices_b = p.stride_indices_s_q = 128;
    p.stride_extra_indices_b = p.stride_extra_indices_s_q = 512;
    p.stride_kv_block = p.page_block_size * 528;
    p.stride_kv_row = 528;
    p.stride_extra_kv_block = p.extra_page_block_size * 288;
    p.stride_extra_kv_row = 288;
    p.stride_lse_b = p.stride_lse_s_q = 64;
    p.num_sm = 32;
    // 两个页长的整数除法常量，均由高位乘 2^31 再右移实现。
    K::AuxParams aux{};
    aux.page_block_size_fast_div_mod.multiplier = 0x80000000u;
    aux.page_block_size_fast_div_mod.right_shift_amount = 6;
    aux.extra_page_block_size_fast_div_mod.multiplier = 0x80000000u;
    aux.extra_page_block_size_fast_div_mod.right_shift_amount = 5;
    const uint32_t block = get_block_idx(argv);
    if (block / K::NUM_HEAD_SPLITS >= static_cast<uint32_t>(p.b)) return;
    K::sparse_attn_fwd_kernel_devfunc(p, aux, block, get_sub_block_id(argv));
    // 退出时在使用该缓冲的流水线上回收空槽。标量流水线提前领取可能越过
    // 末行仍在执行的 FixPipe 搬运，在触发 softmax 重缩放时破坏分片结果。
    if ASC_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_P_EMPTY);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_P_EMPTY + 16);
        for (uint32_t i = 0; i < K::NUM_OUTPUT_FRAG_BUFS; i++) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_O_FRAG_EMPTY + i);
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_O_FRAG_EMPTY + i + 16);
        }
        for (uint32_t i = 0; i < K::NUM_OUTPUT_FRAGS; i++) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_O_ACCUM_EMPTY + i);
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(K::CrossCoreFlags::UBUF_O_ACCUM_EMPTY + i + 16);
        }
        for (uint32_t i = 0; i < K::NUM_UB_Q_FRAG_BUFS; i++) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(K::CrossCoreFlags::UBUF_Q_FRAG_EMPTY + i);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(K::CrossCoreFlags::UBUF_Q_FRAG_EMPTY + i + 16);
        }
        for (uint32_t i = 0; i < K::NUM_L1_Q_BUFS; i++)
            wait_flag(PIPE_MTE1, PIPE_MTE2, event_t(K::CubeCoreFlags::L1_Q_EMPTY + i));
    } else {
        for (uint32_t i = 0; i < K::NUM_ROPE_COS_SIN_BUFS; i++)
            wait_flag(PIPE_V, PIPE_MTE2, event_t(K::VectorCoreFlags::ROPE_COS_SIN_BUF_EMPTY + i));
        for (uint32_t i = 0; i < K::NUM_UB_Q_FRAG_BUFS; i++)
            wait_flag(PIPE_MTE3, PIPE_V, event_t(K::VectorCoreFlags::Q_FRAG_BUF_EMPTY + i));
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(K::CrossCoreFlags::L1_S_EMPTY);
        for (uint32_t i = 0; i < K::NUM_L1_KV_BUFS; i++)
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(K::CrossCoreFlags::L1_KV_BUF_EMPTY + i);
    }
    pipe_barrier(PIPE_ALL);
}

#include "kernel_body.h"
