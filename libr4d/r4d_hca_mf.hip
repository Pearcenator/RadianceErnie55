/* r4d_hca_mf.hip -- ERNIE-5.5 RDNA4 (gfx1201) vectorized/WMMA multi-kernel chain fusions
 * (adapted from Code000 RadianceErnie55 with dual RAD_F32 / RAD_BF16 `part` support, 128-bit
 * coalesced vector loads/stores, zero-barrier wave reductions, 16-head part amortization,
 * RDNA4 WMMA partial projection, and r4d_chain_rows_ok(M) chaining for TP2 + TP4):
 *   - r4d_rad_hca_kv_norm_rope_store: RMSNorm(512) -> GPT-J YaRN RoPE -> paged BF16 KV store
 *   - r4d_rad_hca_q_norm_rope: per-head weightless RMSNorm(512) -> shared-angle YaRN RoPE
 *   - r4d_rad_hca_irope_vha_partial: inverse YaRN RoPE [448, 512) -> VHA postmix partial (f32/bf16)
 *   - r4d_rad_vha_finish_had_quant_i8g: VHA postmix finish (f32/bf16) -> FWHT128 int8 group-256 quant
 *   - r4d_rad_vha_finish_gate_had_quant_i8g: VHA finish -> sigmoid gate mul -> FWHT128 int8 quant
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_plugin.h"
#include "rad_yarn.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

typedef short v8s_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

static inline bool is_bf16(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)  { return t && t->dtype == (uint32_t)RAD_I32; }

static bool parse_head_mat_bf16(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if (!is_bf16(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

static bool parse_head_mat_part(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if ((!is_f32(t) && !is_bf16(t)) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

static bool parse_inner_contig_bf16(const RadTensor* t, long min_rows, long width, long* ps) {
    if (!is_bf16(t) || t->rank < 2 || t->shape[0] < min_rows) return false;
    long long prod = 1;
    long long expected = 1;
    for (int d = (int)t->rank - 1; d >= 1; --d) {
        if (t->shape[d] <= 0 || t->stride[d] != expected) return false;
        prod *= t->shape[d];
        expected *= t->shape[d];
    }
    if (prod != width || t->stride[0] < width) return false;
    *ps = (long)t->stride[0];
    return true;
}

__device__ __forceinline__ void load16_bf16_f32(const uint16_t* __restrict__ p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const uint4* v = (const uint4*)p;
        const uint4 v0 = v[0], v1 = v[1];
        const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[2 * j]     = bf16_to_f32((uint16_t)(w[j] & 0xffffu));
            out[2 * j + 1] = bf16_to_f32((uint16_t)(w[j] >> 16));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = bf16_to_f32(p[j]);
    }
}

__device__ __forceinline__ void load16_f32(const float* __restrict__ p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const float4* v = (const float4*)p;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 f = v[j];
            out[4 * j + 0] = f.x;
            out[4 * j + 1] = f.y;
            out[4 * j + 2] = f.z;
            out[4 * j + 3] = f.w;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = p[j];
    }
}

__device__ __forceinline__ void store16_bf16(uint16_t* __restrict__ p, const uint16_t in[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        uint4* v = (uint4*)p;
        v[0] = make_uint4((uint32_t)in[0] | ((uint32_t)in[1] << 16),
                          (uint32_t)in[2] | ((uint32_t)in[3] << 16),
                          (uint32_t)in[4] | ((uint32_t)in[5] << 16),
                          (uint32_t)in[6] | ((uint32_t)in[7] << 16));
        v[1] = make_uint4((uint32_t)in[8] | ((uint32_t)in[9] << 16),
                          (uint32_t)in[10] | ((uint32_t)in[11] << 16),
                          (uint32_t)in[12] | ((uint32_t)in[13] << 16),
                          (uint32_t)in[14] | ((uint32_t)in[15] << 16));
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = in[j];
    }
}

__device__ __forceinline__ void load4_bf16_f32(const uint16_t* __restrict__ p, float out[4]) {
    if (((uintptr_t)p & 7u) == 0u) {
        const uint2 v = *(const uint2*)p;
        out[0] = bf16_to_f32((uint16_t)(v.x & 0xffffu));
        out[1] = bf16_to_f32((uint16_t)(v.x >> 16));
        out[2] = bf16_to_f32((uint16_t)(v.y & 0xffffu));
        out[3] = bf16_to_f32((uint16_t)(v.y >> 16));
    } else {
        out[0] = bf16_to_f32(p[0]);
        out[1] = bf16_to_f32(p[1]);
        out[2] = bf16_to_f32(p[2]);
        out[3] = bf16_to_f32(p[3]);
    }
}

/* 3-Stage Fused Kernel: RMSNorm(512) -> GPT-J YaRN RoPE([448, 512)) -> Paged KV Store BF16.
 * 1 wave (32 lanes) per token, 8 tokens per CTA: 2 x uint4 coalesced loads/stores, zero LDS,
 * zero barriers, parallel 32-lane sincosf + __shfl broadcast to lanes 28..31. */
template <bool WF32, class CH = R4dUnchained, bool KV_I8 = false>
__global__ __launch_bounds__(256) void radmath_hca_kv_norm_rope_store_kernel(
    const uint16_t* __restrict__ kv_tmp,
    const void* __restrict__ w_norm,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ slot_mapping,
    void* __restrict__ kv_cache,
    uint32_t M,
    uint32_t kv_ld,
    long pos_stride,
    uint32_t block_size,
    uint32_t n_blocks,
    float eps,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t m    = blockIdx.x * 8u + wave;

    if (m < M) {
        const uint32_t c0 = lane * 16u;
        float x[16], g[16];
        load16_bf16_f32(kv_tmp + (size_t)m * kv_ld + c0, x);
        if constexpr (WF32) load16_f32((const float*)w_norm + c0, g);
        else                load16_bf16_f32((const uint16_t*)w_norm + c0, g);

        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) ss = fmaf(x[j], x[j], ss);
        const float total_ss = r4d_wave_sum(ss);
        const float inv_rms  = rsqrtf(total_ss / 512.0f + eps);

        uint16_t b[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) b[j] = f32_to_bf16(x[j] * inv_rms * g[j]);

        /* Compute all 32 GPT-J RoPE pairs in parallel across the 32 lanes, then shuffle to
         * lanes 28..31 (which hold dims [448, 512)). All 32 lanes are active (m < M is uniform
         * per wave), so __shfl has full EXEC coverage with zero LDS and zero barriers. */
        const float div = rscale != 0.0f ? rscale : 1.0f;
        const float p0  = (float)pos[(long)m * pos_stride] / div;
        float inv = 1.0f / powf(theta, (float)(2u * lane) / 64.0f);
        inv = yarn.frequency(inv, (int)lane);
        float sn, cs;
        sincosf(p0 * inv, &sn, &cs);
        if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }

#pragma unroll
        for (uint32_t p = 0; p < 8u; ++p) {
            const int src = (lane >= 28u) ? (int)((lane - 28u) * 8u + p) : 0;
            const float cs_p = __shfl(cs, src);
            const float sn_p = __shfl(sn, src);
            if (lane >= 28u) {
                const float r0 = bf16_to_f32(b[2u * p]);
                const float r1 = bf16_to_f32(b[2u * p + 1u]);
                b[2u * p]      = f32_to_bf16(r0 * cs_p - r1 * sn_p);
                b[2u * p + 1u] = f32_to_bf16(r0 * sn_p + r1 * cs_p);
            }
        }

        const int32_t s = slot_mapping[m];
        if (s >= 0 && (uint32_t)s / block_size < n_blocks) {
            const uint32_t blk = (uint32_t)s / block_size;
            const uint32_t off = (uint32_t)s % block_size;
            if constexpr (KV_I8) {
                float bf[16];
                float am = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    bf[j] = bf16_to_f32(b[j]);
                    am = fmaxf(am, fabsf(bf[j]));
                }
                am = r4d_xor_max<16>(am);
                const __fp16 s16 = (__fp16)fminf(am / 127.0f, 515.0f);
                const float sc = (float)s16;
                uint32_t out4[4] = {};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t w = 0;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float vq = sc > 0.0f ? rintf(bf[4 * q + e] / sc) : 0.0f;
                        const int8_t code = (int8_t)(int)fminf(fmaxf(vq, -127.0f), 127.0f);
                        w |= ((uint32_t)(uint8_t)code) << (8 * e);
                    }
                    out4[q] = w;
                }
                uint8_t* __restrict__ dst8 =
                    (uint8_t*)kv_cache + ((size_t)blk * block_size + (size_t)off) * 516u;
                uint32_t* __restrict__ dst32 = (uint32_t*)(dst8 + c0);
                dst32[0] = out4[0];
                dst32[1] = out4[1];
                dst32[2] = out4[2];
                dst32[3] = out4[3];
                if (lane == 0u)  *(uint16_t*)(dst8 + 512) = __builtin_bit_cast(uint16_t, s16);
                if (lane == 16u) *(uint16_t*)(dst8 + 514) = __builtin_bit_cast(uint16_t, s16);
            } else {
                uint16_t* __restrict__ dst =
                    (uint16_t*)kv_cache + ((size_t)blk * block_size + (size_t)off) * 512u + c0;
                store16_bf16(dst, b);
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* 3-Stage / 2-Stage Fused Kernel: VHA_Postmix_Finish [-> Sigmoid_Gate_Mul] -> FWHT128_Had_Quant_I8G(256).
 * 16 heads per CTA (8 waves x 2 heads/wave) halves global traffic on `part` vs 8 heads/CTA;
 * sm_p[RANK][256] is 16-byte aligned with zero bank conflicts for float4 ds_read_b128;
 * `v` weights are hoisted into registers (vk[RANK]); `x` and `gate` use 64-bit uint2 loads. */
template <int RANK, bool PartBF16, bool GATED, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_vha_finish_had_quant_i8g_impl(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ v,
    const void* __restrict__ part,
    const uint16_t* __restrict__ gate,
    long g_rs,
    uint8_t* __restrict__ q,
    float* __restrict__ s,
    int M,
    int heads,
    int hd,
    long x_rs,
    long x_hs,
    long v_rs,
    long v_ds,
    long p_rs,
    long p_hs,
    uint32_t q_ld,
    uint32_t s_ld) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ __align__(16) float sm_p[RANK][256];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const int n_col_blocks = hd / 256;
    const int blk_x = (int)blockIdx.x;
    const int hg    = blk_x / n_col_blocks;
    const int c256  = (blk_x % n_col_blocks) * 256;
    const int m     = (int)blockIdx.y;
    const int head0 = hg * 16;

    if (m < M) {
        /* Load sm_p[RANK][256] with 4-element vector loads when aligned. */
        const int k4 = (int)(tid >> 6);        /* 0..3 */
        const int c4 = (int)(tid & 63u) * 4;   /* 0, 4, ..., 252 */
#pragma unroll
        for (int kb = 0; kb < RANK; kb += 4) {
            const int k = kb + k4;
            const long po = (long)m * p_rs + (long)k * p_hs + c256 + c4;
            if constexpr (PartBF16) {
                float pf[4];
                load4_bf16_f32((const uint16_t*)part + po, pf);
                *(float4*)(&sm_p[k][c4]) = make_float4(pf[0], pf[1], pf[2], pf[3]);
            } else {
                const float* pp = (const float*)part + po;
                if (((uintptr_t)pp & 15u) == 0u) {
                    *(float4*)(&sm_p[k][c4]) = *(const float4*)pp;
                } else {
                    *(float4*)(&sm_p[k][c4]) = make_float4(pp[0], pp[1], pp[2], pp[3]);
                }
            }
        }
        lds_barrier();

#pragma unroll
        for (int lh = 0; lh < 2; ++lh) {
            const int head = head0 + lh * 8 + (int)wave;
            if (head >= heads) break;

            float vk[RANK];
            const uint16_t* vp = v + (long)head * v_rs;
#pragma unroll
            for (int k = 0; k < RANK; ++k) vk[k] = bf16_to_f32(vp[(long)k * v_ds]);

            float fv[2][4];
            float amax = 0.0f;
            const uint16_t* xp = x + (long)m * x_rs + (long)head * x_hs + c256;
            const uint16_t* gp = GATED ? (gate + (long)m * g_rs + (long)head * hd + c256) : nullptr;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int c_off = sub * 128 + (int)lane * 4;
                float acc[4];
                load4_bf16_f32(xp + c_off, acc);
#pragma unroll
                for (int k = 0; k < RANK; ++k) {
                    const float4 pv = *(const float4*)(&sm_p[k][c_off]);
                    const float vk_val = vk[k];
                    acc[0] = fmaf(vk_val, pv.x, acc[0]);
                    acc[1] = fmaf(vk_val, pv.y, acc[1]);
                    acc[2] = fmaf(vk_val, pv.z, acc[2]);
                    acc[3] = fmaf(vk_val, pv.w, acc[3]);
                }
                if constexpr (GATED) {
                    float gv[4];
                    load4_bf16_f32(gp + c_off, gv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint16_t h = f32_to_bf16(acc[j]);
                        const uint16_t ab = f32_to_bf16(1.0f / (1.0f + expf(-gv[j])));
                        h = f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(h));
                        fv[sub][j] = bf16_to_f32(h);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        fv[sub][j] = bf16_to_f32(f32_to_bf16(acc[j]));
                }
                r4d_fwht_wave<128>(fv[sub], (int)lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(fv[sub][j]));
            }

            amax = r4d_wave_max(amax);
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const uint32_t kb = (uint32_t)((head * hd + c256) / 256);
            if (lane == 0u) s[(size_t)m * s_ld + kb] = sc;
            const float inv = 1.0f / sc;

            uint8_t* __restrict__ qr = q + (size_t)m * q_ld + (size_t)head * hd + c256;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t packed = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = (int)rintf(fminf(fmaxf(fv[sub][j] * inv, -127.0f), 127.0f));
                    packed |= ((uint32_t)qi & 0xFFu) << (8 * j);
                }
                *(uint32_t*)(qr + sub * 128 + lane * 4u) = packed;
            }
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* 2-Stage Fused Kernel: Per-Head Query RMSNorm_P(512) + Shared-Angle YaRN GPT-J RoPE.
 * 8 waves (256 threads) = 8 heads in parallel per CTA: 1 single barrier for shared RoPE
 * angles, wave-level RMSNorm (zero reduction barriers), 2 x uint4 coalesced loads/stores. */
template <int HEADS_PER_CTA = 8, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_hca_q_norm_rope_kernel(
    const uint16_t* q_raw,
    const int32_t* __restrict__ pos,
    uint16_t* q_out,
    uint32_t M,
    uint32_t n_heads,
    uint32_t q_raw_rs,
    uint32_t q_out_rs,
    long pos_stride,
    float eps,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float s_cs[2][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x * HEADS_PER_CTA + wave;

    if (m < M) {
        if (tid < 32u) {
            const float div = rscale != 0.0f ? rscale : 1.0f;
            const float p0  = (float)pos[(long)m * pos_stride] / div;
            float inv = 1.0f / powf(theta, (float)(2u * tid) / 64.0f);
            inv = yarn.frequency(inv, (int)tid);
            float sn, cs;
            sincosf(p0 * inv, &sn, &cs);
            if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
            s_cs[0][tid] = cs;
            s_cs[1][tid] = sn;
        }
        lds_barrier();

        if (h < n_heads) {
            const uint32_t c0 = lane * 16u;
            const uint16_t* xr = q_raw + (size_t)m * q_raw_rs + (size_t)h * 512u + c0;
            uint16_t* yr       = q_out + (size_t)m * q_out_rs + (size_t)h * 512u + c0;

            float x[16];
            load16_bf16_f32(xr, x);
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) ss = fmaf(x[j], x[j], ss);
            const float tot     = r4d_wave_sum(ss);
            const float inv_rms = rsqrtf(tot / 512.0f + eps);

            uint16_t b[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) b[j] = f32_to_bf16(x[j] * inv_rms);

            if (lane >= 28u) {
                const uint32_t pbase = (lane - 28u) * 8u;
#pragma unroll
                for (uint32_t p = 0; p < 8u; ++p) {
                    const float x0 = bf16_to_f32(b[2u * p]);
                    const float x1 = bf16_to_f32(b[2u * p + 1u]);
                    const float cs = s_cs[0][pbase + p];
                    const float sn = s_cs[1][pbase + p];
                    b[2u * p]      = f32_to_bf16(x0 * cs - x1 * sn);
                    b[2u * p + 1u] = f32_to_bf16(x0 * sn + x1 * cs);
                }
            }
            store16_bf16(yr, b);
        }
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* 2-Stage Fused Kernel (WMMA kTile=64 fast path): Inverse GPT-J YaRN RoPE([448, 512)) +
 * VHA_Postmix_Partial (f32/bf16). 4 waves (128 threads), 64 columns/block (128B coalesced
 * uint4 loads per head), bf16 LDS transpose, RDNA4 WMMA_F32_16x16x16_BF16, vectorized output. */
template <int HEADS, int RANK, bool PartBF16, class CH = R4dUnchained>
__global__ __launch_bounds__(128) void radmath_hca_irope_vha_partial_wmma_kernel(
    uint16_t* __restrict__ x,
    const int32_t* __restrict__ pos,
    const uint16_t* __restrict__ u,
    void* __restrict__ part,
    int M,
    int rows_per_block,
    long x_rs,
    long x_hs,
    long pos_stride,
    long u_rs,
    long u_ds,
    long p_rs,
    long p_hs,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    static_assert((HEADS == 16 || HEADS == 32) && RANK == 16, "HEADS 16 or 32, RANK 16");
    constexpr int kTile  = 64;
    constexpr int kHG    = HEADS / 16;      /* 1 (TP4) or 2 (TP2) */
    constexpr int kPitch = HEADS + 8;       /* 24 or 40 bf16 (16-byte aligned rows) */
    constexpr int kItems = 4 * HEADS;       /* 64 (H=16) or 128 (H=32) head-pair x 8-col items */

    __shared__ __align__(16) uint16_t s_ut[16 * kPitch];
    __shared__ __align__(16) uint16_t s_xt[kTile * kPitch];
    __shared__ float s_cs[2][32];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n    = lane & 15;
    const int hh   = lane >> 4;
    const int col0 = (int)blockIdx.x * kTile;
    const int m0   = (int)blockIdx.y * rows_per_block;
    const int m_end = min(M, m0 + rows_per_block);

    for (int idx = tid; idx < HEADS * RANK; idx += 128) {
        const int h = idx / RANK, k = idx % RANK;
        s_ut[k * kPitch + h] = u[(long)h * u_rs + (long)k * u_ds];
    }
    lds_barrier();

    v8s_t uf[kHG];
#pragma unroll
    for (int kc = 0; kc < kHG; ++kc)
        uf[kc] = __builtin_bit_cast(v8s_t, *(const uint4*)(s_ut + n * kPitch + kc * 16 + 8 * hh));

    const bool do_rope = (col0 == 448);
    const int q  = tid & 7;      /* 0..7 -> 8-col chunk */
    const int jp = tid >> 3;     /* 0..(HEADS/2 - 1) -> head pair (2*jp, 2*jp+1) */

    auto rotate_u4 = [&](uint4 v) __attribute__((always_inline)) -> uint4 {
        uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x0 = bf16_to_f32((uint16_t)(w[p] & 0xffffu));
            const float x1 = bf16_to_f32((uint16_t)(w[p] >> 16));
            const float cs = s_cs[0][q * 4 + p];
            const float sn = s_cs[1][q * 4 + p];
            w[p] = (uint32_t)f32_to_bf16(x0 * cs - x1 * sn) |
                   ((uint32_t)f32_to_bf16(x0 * sn + x1 * cs) << 16);
        }
        return make_uint4(w[0], w[1], w[2], w[3]);
    };

    auto transpose_store = [&](uint4 pa, uint4 pb) __attribute__((always_inline)) {
        const unsigned a4[4] = { pa.x, pa.y, pa.z, pa.w };
        const unsigned b4[4] = { pb.x, pb.y, pb.z, pb.w };
        unsigned* col = (unsigned*)s_xt + (8 * q) * (kPitch / 2) + jp;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            col[(2 * w) * (kPitch / 2)]     = (a4[w] & 0xffffu) | (b4[w] << 16);
            col[(2 * w + 1) * (kPitch / 2)] = (a4[w] >> 16) | (b4[w] & 0xffff0000u);
        }
    };

    uint4 pa = make_uint4(0u, 0u, 0u, 0u), pb = make_uint4(0u, 0u, 0u, 0u);
    auto fetch_plain = [&](int m) __attribute__((always_inline)) {
        if (tid < kItems) {
            const uint16_t* xp = x + (long)m * x_rs + (long)(2 * jp) * x_hs + col0 + 8 * q;
            pa = *(const uint4*)xp;
            pb = *(const uint4*)(xp + x_hs);
        }
    };

    if (!do_rope && m0 < m_end) fetch_plain(m0);

    for (int m = m0; m < m_end; ++m) {
        if (do_rope) {
            if (tid < 32) {
                const float div = rscale != 0.0f ? rscale : 1.0f;
                const float p0  = (float)pos[(long)m * pos_stride] / div;
                float inv = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
                inv = yarn.frequency(inv, tid);
                float sn, cs;
                sincosf(p0 * inv, &sn, &cs);
                if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
                s_cs[0][tid] = cs;
                s_cs[1][tid] = -sn;
            }
            lds_barrier();
            if (tid < kItems) {
                uint16_t* xp = x + (long)m * x_rs + (long)(2 * jp) * x_hs + col0 + 8 * q;
                uint4 ra = rotate_u4(*(const uint4*)xp);
                uint4 rb = rotate_u4(*(const uint4*)(xp + x_hs));
                *(uint4*)xp          = ra;
                *(uint4*)(xp + x_hs) = rb;
                transpose_store(ra, rb);
            }
            lds_barrier();
        } else {
            if (m > m0) lds_barrier();
            if (tid < kItems) transpose_store(pa, pb);
            lds_barrier();
            if (m + 1 < m_end) fetch_plain(m + 1);
        }

        v8f_t acc;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
        for (int kc = 0; kc < kHG; ++kc) {
            const v8s_t xf = __builtin_bit_cast(
                v8s_t, *(const uint4*)(s_xt + (wave * 16 + n) * kPitch + kc * 16 + 8 * hh));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xf, uf[kc], acc);
        }

        const long po = (long)m * p_rs + (long)n * p_hs + col0 + wave * 16 + 8 * hh;
        if constexpr (PartBF16) {
            *(uint4*)((uint16_t*)part + po) = make_uint4(
                (uint32_t)f32_to_bf16(acc[0]) | ((uint32_t)f32_to_bf16(acc[1]) << 16),
                (uint32_t)f32_to_bf16(acc[2]) | ((uint32_t)f32_to_bf16(acc[3]) << 16),
                (uint32_t)f32_to_bf16(acc[4]) | ((uint32_t)f32_to_bf16(acc[5]) << 16),
                (uint32_t)f32_to_bf16(acc[6]) | ((uint32_t)f32_to_bf16(acc[7]) << 16));
        } else {
            float* dst = (float*)part + po;
            *(float4*)(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *(float4*)(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
        if (do_rope && m + 1 < m_end) lds_barrier();
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* Fallback scalar kTile=16 path for unaligned tensors only. */
template <int HEADS, int RANK, bool PartBF16, class CH = R4dUnchained>
__global__ __launch_bounds__(256) void radmath_hca_irope_vha_partial_scalar_kernel(
    uint16_t* __restrict__ x,
    const int32_t* __restrict__ pos,
    const uint16_t* __restrict__ u,
    void* __restrict__ part,
    int M,
    int rows_per_block,
    int hd,
    long x_rs,
    long x_hs,
    long pos_stride,
    long u_rs,
    long u_ds,
    long p_rs,
    long p_hs,
    float theta,
    float rscale,
    RadYarn yarn) {
    if constexpr (CH::on) r4d_chain_wait();
    constexpr int kTile = 16;
    constexpr int kStride = 17;
    __shared__ float sm_x[HEADS * kStride];
    __shared__ float sm_u[HEADS * kStride];
    __shared__ float s_cs[2][8];

    const int m0   = (int)blockIdx.y * rows_per_block;
    const int col0 = (int)blockIdx.x * kTile;
    const int tid  = (int)threadIdx.x;

    for (int idx = tid; idx < HEADS * RANK; idx += 256) {
        const int h = idx / RANK, k = idx % RANK;
        sm_u[h * kStride + k] = bf16_to_f32(u[(long)h * u_rs + (long)k * u_ds]);
    }

    const int m_end = min(M, m0 + rows_per_block);
    for (int m = m0; m < m_end; ++m) {
        if (col0 >= 448 && col0 < 512) {
            if (tid < 8) {
                const int pair_i = ((col0 - 448) >> 1) + tid;
                const float div = rscale != 0.0f ? rscale : 1.0f;
                const float p0  = (float)pos[(long)m * pos_stride] / div;
                float inv = 1.0f / powf(theta, (float)(2 * pair_i) / 64.0f);
                inv = yarn.frequency(inv, pair_i);
                float sn, cs;
                sincosf(p0 * inv, &sn, &cs);
                if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
                s_cs[0][tid] = cs;
                s_cs[1][tid] = -sn;
            }
            lds_barrier();
            if (tid < HEADS * 8) {
                const int j = tid >> 3, p = tid & 7;
                const int d0 = col0 + 2 * p;
                uint16_t* __restrict__ xp = x + (long)m * x_rs + (long)j * x_hs + d0;
                const float x0 = bf16_to_f32(xp[0]), x1 = bf16_to_f32(xp[1]);
                const float cs = s_cs[0][p], sn = s_cs[1][p];
                const uint16_t r0 = f32_to_bf16(x0 * cs - x1 * sn);
                const uint16_t r1 = f32_to_bf16(x0 * sn + x1 * cs);
                xp[0] = r0;
                xp[1] = r1;
                sm_x[j * kStride + 2 * p]     = bf16_to_f32(r0);
                sm_x[j * kStride + 2 * p + 1] = bf16_to_f32(r1);
            }
        } else {
            for (int idx = tid; idx < HEADS * kTile; idx += 256) {
                const int j = idx / kTile, c = idx % kTile, d = col0 + c;
                sm_x[j * kStride + c] =
                    d < hd ? bf16_to_f32(x[(long)m * x_rs + (long)j * x_hs + d]) : 0.0f;
            }
        }
        lds_barrier();

        if (tid < RANK * kTile) {
            const int k = tid / kTile, c = tid % kTile, d = col0 + c;
            if (d < hd) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < HEADS; ++j)
                    acc += sm_x[j * kStride + c] * sm_u[j * kStride + k];
                const long po = (long)m * p_rs + (long)k * p_hs + d;
                if constexpr (PartBF16) ((uint16_t*)part)[po] = f32_to_bf16(acc);
                else                    ((float*)part)[po]    = acc;
            }
        }
        if (m + 1 < m_end) lds_barrier();
    }
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void radmath_ozaki_bf16x3_pair(
    float va, float vb, unsigned& p0, unsigned& p1, unsigned& p2) {
    const uint16_t a0 = f32_to_bf16(va);
    const float fa0 = bf16_to_f32(a0);
    const float ra1 = __builtin_isfinite(fa0) ? (va - fa0) : 0.0f;
    const uint16_t a1 = f32_to_bf16(ra1);
    const float ra2 = ra1 - bf16_to_f32(a1);
    const uint16_t a2 = f32_to_bf16(ra2);

    const uint16_t b0 = f32_to_bf16(vb);
    const float fb0 = bf16_to_f32(b0);
    const float rb1 = __builtin_isfinite(fb0) ? (vb - fb0) : 0.0f;
    const uint16_t b1 = f32_to_bf16(rb1);
    const float rb2 = rb1 - bf16_to_f32(b1);
    const uint16_t b2 = f32_to_bf16(rb2);

    p0 = (unsigned)a0 | ((unsigned)b0 << 16);
    p1 = (unsigned)a1 | ((unsigned)b1 << 16);
    p2 = (unsigned)a2 | ((unsigned)b2 << 16);
}

/* Prefill WMMA VHA_Finish [+ Sigmoid_Gate] + FWHT128_HadQuant_I8G (M >= 64, TP2 H=32 / TP4 H=16):
 *   - PartBF16 == false (RAD_F32 part): Code000 exact Ozaki-BF16x3 (max_ulp = 1) via 3 WMMA passes.
 *   - PartBF16 == true  (RAD_BF16 part): exact 1-limb BF16 WMMA pass (3x fewer WMMAs, 1/3 LDS). */
template <int H, bool PartBF16, bool GATED>
__global__ __launch_bounds__(128) void radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ v,
    const void* __restrict__ part,
    const uint16_t* __restrict__ gate,
    long g_rs,
    uint8_t* __restrict__ q,
    float* __restrict__ s,
    int M,
    int rows_per_block,
    int hd,
    long x_rs,
    long x_hs,
    long v_rs,
    long v_ds,
    long p_rs,
    long p_hs,
    uint32_t q_ld,
    uint32_t s_ld) {
    static_assert(H == 16 || H == 32, "H must be 16 (TP=4) or 32 (TP=2)");
    constexpr int kHG = H / 16;
    constexpr int kVPitch = 24;
    constexpr int kOutPitch = 264;
    constexpr int kLimbs = PartBF16 ? 1 : 3;
    constexpr int kPtCols = PartBF16 ? 256 : 64;

    __shared__ __align__(16) uint16_t s_pt[kLimbs][kPtCols * kVPitch];
    __shared__ __align__(16) uint16_t s_out[H * kOutPitch];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n    = lane & 15;
    const int hh   = lane >> 4;
    const int c256 = (int)blockIdx.x * 256;
    const int m0   = (int)blockIdx.y * rows_per_block;

    for (int idx = tid; idx < H * 16; idx += 128) {
        const int h = idx >> 4, k = idx & 15;
        s_pt[0][h * kVPitch + k] = v[(long)h * v_rs + (long)k * v_ds];
    }
    lds_barrier();

    v8s_t vf[kHG];
#pragma unroll
    for (int ic = 0; ic < kHG; ++ic)
        vf[ic] = __builtin_bit_cast(
            v8s_t, *(const uint4*)(s_pt[0] + (ic * 16 + n) * kVPitch + 8 * hh));

    const int m_end = min(M, m0 + rows_per_block);
    const int q4 = tid & 15;
    const int kp = tid >> 4;
    for (int m = m0; m < m_end; ++m) {
        if constexpr (PartBF16) {
            /* Stage all 256 columns of bf16 `part` once per row (2 x uint2 -> 256*24*2 = 12 KiB
             * LDS, <32 KiB total for both TP4 and TP2), dropping 9 __syncthreads() to 2 lds_barrier(). */
            lds_barrier(); /* protect vf[] loads from s_pt[0] on m == m0 and s_out reads on m > m0 */
            for (int c64 = 0; c64 < 256; c64 += 64) {
                const uint16_t* pa_ptr =
                    (const uint16_t*)part + (long)m * p_rs + (long)(2 * kp) * p_hs + c256 + c64 + 4 * q4;
                const uint2 ha = *(const uint2*)pa_ptr;
                const uint2 hb = *(const uint2*)(pa_ptr + p_hs);
                const unsigned a4[4] = {
                    ha.x & 0xffffu, ha.x >> 16, ha.y & 0xffffu, ha.y >> 16
                };
                const unsigned b4[4] = {
                    hb.x & 0xffffu, hb.x >> 16, hb.y & 0xffffu, hb.y >> 16
                };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row_off = (c64 + 4 * q4 + e) * (kVPitch / 2) + kp;
                    ((unsigned*)s_pt[0])[row_off] = a4[e] | (b4[e] << 16);
                }
            }
            lds_barrier();
        }
        for (int c64 = 0; c64 < 256; c64 += 64) {
            if constexpr (!PartBF16) {
                lds_barrier();
                const float* pa_ptr =
                    (const float*)part + (long)m * p_rs + (long)(2 * kp) * p_hs + c256 + c64 + 4 * q4;
                const float4 fa = *(const float4*)pa_ptr;
                const float4 fb = *(const float4*)(pa_ptr + p_hs);
                const float va[4] = { fa.x, fa.y, fa.z, fa.w };
                const float vb[4] = { fb.x, fb.y, fb.z, fb.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    unsigned u0, u1, u2;
                    radmath_ozaki_bf16x3_pair(va[e], vb[e], u0, u1, u2);
                    const int row_off = (4 * q4 + e) * (kVPitch / 2) + kp;
                    ((unsigned*)s_pt[0])[row_off] = u0;
                    ((unsigned*)s_pt[1])[row_off] = u1;
                    ((unsigned*)s_pt[2])[row_off] = u2;
                }
                lds_barrier();
            }

            const int r_pt = (PartBF16 ? c64 : 0) + wave * 16 + n;
            const v8s_t pf0 = __builtin_bit_cast(v8s_t, *(const uint4*)(s_pt[0] + r_pt * kVPitch + 8 * hh));
            v8s_t pf1, pf2;
            if constexpr (!PartBF16) {
                pf1 = __builtin_bit_cast(v8s_t, *(const uint4*)(s_pt[1] + r_pt * kVPitch + 8 * hh));
                pf2 = __builtin_bit_cast(v8s_t, *(const uint4*)(s_pt[2] + r_pt * kVPitch + 8 * hh));
            }

#pragma unroll
            for (int ic = 0; ic < kHG; ++ic) {
                v8f_t acc;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
                if constexpr (!PartBF16) {
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf2, vf[ic], acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf1, vf[ic], acc);
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf0, vf[ic], acc);

                const int head_i = ic * 16 + n;
                const int col_l  = c64 + wave * 16 + 8 * hh;
                const uint4 xv   = *(const uint4*)(x + (long)m * x_rs + (long)head_i * x_hs + c256 + col_l);
                const unsigned xw[4] = { xv.x, xv.y, xv.z, xv.w };
                uint16_t hb[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    hb[2 * w]     = f32_to_bf16(acc[2 * w]     + bf16_to_f32((uint16_t)(xw[w] & 0xffffu)));
                    hb[2 * w + 1] = f32_to_bf16(acc[2 * w + 1] + bf16_to_f32((uint16_t)(xw[w] >> 16)));
                }
                if constexpr (GATED) {
                    const uint4 gv = *(const uint4*)(gate + (long)m * g_rs + (long)head_i * hd + c256 + col_l);
                    const unsigned gw[4] = { gv.x, gv.y, gv.z, gv.w };
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float g0 = bf16_to_f32((uint16_t)(gw[w] & 0xffffu));
                        const float g1 = bf16_to_f32((uint16_t)(gw[w] >> 16));
                        const uint16_t ab0 = f32_to_bf16(1.0f / (1.0f + expf(-g0)));
                        const uint16_t ab1 = f32_to_bf16(1.0f / (1.0f + expf(-g1)));
                        hb[2 * w]     = f32_to_bf16(bf16_to_f32(ab0) * bf16_to_f32(hb[2 * w]));
                        hb[2 * w + 1] = f32_to_bf16(bf16_to_f32(ab1) * bf16_to_f32(hb[2 * w + 1]));
                    }
                }
                *(uint4*)(s_out + head_i * kOutPitch + col_l) = make_uint4(
                    (unsigned)hb[0] | ((unsigned)hb[1] << 16),
                    (unsigned)hb[2] | ((unsigned)hb[3] << 16),
                    (unsigned)hb[4] | ((unsigned)hb[5] << 16),
                    (unsigned)hb[6] | ((unsigned)hb[7] << 16));
            }
        }
        lds_barrier();

        for (int h = wave; h < H; h += 4) {
            const uint16_t* row_out = s_out + h * kOutPitch;
            float fv[2][4];
            float amax = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const uint2 u2 = *(const uint2*)(row_out + sub * 128 + lane * 4);
                fv[sub][0] = bf16_to_f32((uint16_t)(u2.x & 0xffffu));
                fv[sub][1] = bf16_to_f32((uint16_t)(u2.x >> 16));
                fv[sub][2] = bf16_to_f32((uint16_t)(u2.y & 0xffffu));
                fv[sub][3] = bf16_to_f32((uint16_t)(u2.y >> 16));
                r4d_fwht_wave<128>(fv[sub], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(fv[sub][j]));
            }
            amax = r4d_wave_max(amax);
            const float sc_v = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            const uint32_t kb = (uint32_t)((h * hd + c256) / 256);
            if (lane == 0) s[(size_t)m * s_ld + kb] = sc_v;
            const float inv = 1.0f / sc_v;
            uint8_t* __restrict__ qr = q + (size_t)m * q_ld + (size_t)h * hd + c256;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t packed = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = (int)rintf(fminf(fmaxf(fv[sub][j] * inv, -127.0f), 127.0f));
                    packed |= ((uint32_t)qi & 0xFFu) << (8 * j);
                }
                *(uint32_t*)(qr + sub * 128 + lane * 4) = packed;
            }
        }
    }
}

} // namespace

extern "C" int r4d_rad_hca_kv_norm_rope_store(const RadArgs* a, RadStream s) {
    const RadTensor* kv_tmp = r4d_opt(a, 0);
    const RadTensor* w_norm = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* sm     = r4d_opt(a, 3);
    const RadTensor* kv     = r4d_opt(a, 4);
    if (!kv_tmp || !w_norm || !pos || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    const bool kv_i8 = kv->dtype == (uint32_t)RAD_I8;
    if (!is_bf16(kv_tmp) || (!is_bf16(kv) && !kv_i8) || !is_i32(sm) || !is_i32(pos) ||
        (!is_f32(w_norm) && !is_bf16(w_norm)))
        return R4D_NO(RAD_E_DTYPE);
    const long n  = (long)r4d_geti_or(a, "n", 512);
    const long bs = (long)r4d_geti_or(a, "block_size", 16);
    const long M  = (long)r4d_numel(sm);
    long kv_ld = 0;
    if (n != 512 || bs < 1 || M < 1 || M > 65535) return R4D_NO(RAD_E_UNSUPPORTED);
    if (!parse_inner_contig_bf16(kv_tmp, M, 512, &kv_ld)) return R4D_NO(RAD_E_SHAPE);
    if ((long)r4d_numel(w_norm) < 512 || !r4d_contig(w_norm) || !r4d_contig(sm) || !r4d_contig(kv))
        return R4D_NO(RAD_E_STRIDE);
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs || kv->shape[3] != (kv_i8 ? 516 : 512))
        return R4D_NO(RAD_E_SHAPE);
    if (kv_i8 && ((uintptr_t)kv->data & 3u) != 0) return R4D_NO(RAD_E_ALIGN);
    const long Mp = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    if (Mp < M) return R4D_NO(RAD_E_SHAPE);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const bool wf32    = is_f32(w_norm);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const dim3 grid((uint32_t)((M + 7) / 8));
    auto emit_kn = [&](auto wf, auto ch, auto ki8) {
        constexpr bool WF = decltype(wf)::value, KI8 = decltype(ki8)::value;
        using CH = decltype(ch);
        return R4D_EMIT(s, (radmath_hca_kv_norm_rope_store_kernel<WF, CH, KI8>), grid, dim3(256), 0,
                        (const uint16_t*)kv_tmp->data, w_norm->data, (const int32_t*)pos->data,
                        (const int32_t*)sm->data, kv->data, (uint32_t)M, (uint32_t)kv_ld,
                        pos_s, (uint32_t)bs, (uint32_t)kv->shape[0], eps, theta, rscale, yarn);
    };
    auto emit_wf = [&](auto ch, auto ki8) {
        return wf32 ? emit_kn(std::true_type{}, ch, ki8) : emit_kn(std::false_type{}, ch, ki8);
    };
    if (kv_i8)
        return chain ? emit_wf(r4dchain{}, std::true_type{}) : emit_wf(R4dUnchained{}, std::true_type{});
    return chain ? emit_wf(r4dchain{}, std::false_type{}) : emit_wf(R4dUnchained{}, std::false_type{});
}

extern "C" int r4d_rad_hca_q_norm_rope(const RadArgs* a, RadStream s) {
    const RadTensor* q_raw = r4d_opt(a, 0);
    const RadTensor* pos   = r4d_opt(a, 1);
    const RadTensor* q_out = r4d_opt(a, 2);
    if (!q_raw || !pos || !q_out) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(q_raw) || !is_bf16(q_out) || !is_i32(pos)) return R4D_NO(RAD_E_DTYPE);
    const long n_heads = (long)r4d_geti_or(a, "n_head", 0);
    const long hd      = (long)r4d_geti_or(a, "head_dim", 0);
    const long M_pos   = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    const long M       = std::min(M_pos, (long)r4d_geti_or(a, "M", M_pos));
    if (M < 1 || M > 65535 || hd != 512 || n_heads < 1 || n_heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long qr_rs = 0, qr_hs = 0, qo_rs = 0, qo_hs = 0;
    if (!parse_head_mat_bf16(q_raw, M, n_heads, 512, &qr_rs, &qr_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(q_out, M, n_heads, 512, &qo_rs, &qo_hs)) return R4D_NO(RAD_E_SHAPE);
    if (qr_hs != 512 || qo_hs != 512) return R4D_NO(RAD_E_STRIDE);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const dim3 grid((uint32_t)((n_heads + 7) / 8), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    return chain
        ? R4D_EMIT(s, (radmath_hca_q_norm_rope_kernel<8, r4dchain>), grid, dim3(256), 0,
                   (const uint16_t*)q_raw->data, (const int32_t*)pos->data, (uint16_t*)q_out->data,
                   (uint32_t)M, (uint32_t)n_heads, (uint32_t)qr_rs, (uint32_t)qo_rs,
                   pos_s, eps, theta, rscale, yarn)
        : R4D_EMIT(s, (radmath_hca_q_norm_rope_kernel<8, R4dUnchained>), grid, dim3(256), 0,
                   (const uint16_t*)q_raw->data, (const int32_t*)pos->data, (uint16_t*)q_out->data,
                   (uint32_t)M, (uint32_t)n_heads, (uint32_t)qr_rs, (uint32_t)qo_rs,
                   pos_s, eps, theta, rscale, yarn);
}

extern "C" int r4d_rad_hca_irope_vha_partial(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* pos  = r4d_opt(a, 1);
    const RadTensor* u    = r4d_opt(a, 2);
    const RadTensor* part = r4d_opt(a, 3);
    if (!x || !pos || !u || !part) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_i32(pos) || !is_bf16(u) || (!is_f32(part) && !is_bf16(part)))
        return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long M_pos = pos->rank >= 2 ? (long)pos->shape[1] : (long)r4d_numel(pos);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(std::min(M_t, M_pos), (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || (heads != 32 && heads != 16) || hd != 512 || rank != 16)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_part(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (u->rank != 2 || u->shape[0] != heads || u->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    const float theta  = (float)r4d_getf(a, "theta", 160000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const long pos_s   = pos->rank >= 2 ? (long)pos->stride[1] : (long)pos->stride[0];
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const bool pbf16   = is_bf16(part);
    const bool aligned = (((uintptr_t)x->data & 15u) == 0u) && ((x_rs & 7) == 0) && ((x_hs & 7) == 0) &&
                         (((uintptr_t)part->data & 15u) == 0u) &&
                         (pbf16 ? (((p_rs & 7) == 0) && ((p_hs & 7) == 0))
                                : (((p_rs & 3) == 0) && ((p_hs & 3) == 0)));
    if (aligned) {
        const int rows_per_block = (M <= 4) ? 1 : ((M <= 16) ? 2 : 8);
        const dim3 grid((uint32_t)(hd / 64), (uint32_t)((M + rows_per_block - 1) / rows_per_block));
        auto emit_w = [&](auto h_tag, auto pb_tag) {
            constexpr int H = decltype(h_tag)::value;
            constexpr bool PB = decltype(pb_tag)::value;
            return chain
                ? R4D_EMIT(s, (radmath_hca_irope_vha_partial_wmma_kernel<H, 16, PB, r4dchain>),
                           grid, dim3(128), 0,
                           (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data,
                           part->data, (int)M, rows_per_block, x_rs, x_hs, pos_s,
                           (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn)
                : R4D_EMIT(s, (radmath_hca_irope_vha_partial_wmma_kernel<H, 16, PB, R4dUnchained>),
                           grid, dim3(128), 0,
                           (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data,
                           part->data, (int)M, rows_per_block, x_rs, x_hs, pos_s,
                           (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn);
        };
        if (heads == 32) {
            return pbf16 ? emit_w(std::integral_constant<int, 32>{}, std::true_type{})
                         : emit_w(std::integral_constant<int, 32>{}, std::false_type{});
        }
        return pbf16 ? emit_w(std::integral_constant<int, 16>{}, std::true_type{})
                     : emit_w(std::integral_constant<int, 16>{}, std::false_type{});
    }

    const int rows_per_block = (M <= 2) ? 1 : ((M <= 8) ? (int)((M + 1) / 2) : 8);
    const dim3 grid((uint32_t)(hd / 16), (uint32_t)((M + rows_per_block - 1) / rows_per_block));
    auto emit = [&](auto h_tag, auto pb_tag) {
        constexpr int H = decltype(h_tag)::value;
        constexpr bool PB = decltype(pb_tag)::value;
        return chain
            ? R4D_EMIT(s, (radmath_hca_irope_vha_partial_scalar_kernel<H, 16, PB, r4dchain>), grid, dim3(256), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, part->data,
                       (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                       (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn)
            : R4D_EMIT(s, (radmath_hca_irope_vha_partial_scalar_kernel<H, 16, PB, R4dUnchained>), grid, dim3(256), 0,
                       (uint16_t*)x->data, (const int32_t*)pos->data, (const uint16_t*)u->data, part->data,
                       (int)M, rows_per_block, (int)hd, x_rs, x_hs, pos_s,
                       (long)u->stride[0], (long)u->stride[1], p_rs, p_hs, theta, rscale, yarn);
    };
    if (heads == 32) {
        return pbf16 ? emit(std::integral_constant<int, 32>{}, std::true_type{})
                     : emit(std::integral_constant<int, 32>{}, std::false_type{});
    }
    return pbf16 ? emit(std::integral_constant<int, 16>{}, std::true_type{})
                 : emit(std::integral_constant<int, 16>{}, std::false_type{});
}

extern "C" int r4d_rad_vha_finish_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* v    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    const RadTensor* q    = r4d_opt(a, 3);
    const RadTensor* sc   = r4d_opt(a, 4);
    if (!x || !v || !part || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || (!is_f32(part) && !is_bf16(part)) || !is_f32(sc) ||
        (q->dtype != (uint32_t)RAD_I8 && q->dtype != (uint32_t)RAD_U8))
        return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long grp   = (long)r4d_geti_or(a, "group", 256);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(M_t, (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || rank != 16 || grp != 256 || (hd % 256) != 0 || heads < 1 || heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_part(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    if (q->rank != 2 || q->shape[0] < M || q->shape[1] != heads * hd || q->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (sc->rank != 2 || sc->shape[0] < M || sc->shape[1] != (heads * hd) / 256 || sc->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    const bool pbf16 = is_bf16(part);
    const bool wmma_ok = M >= 64 && (heads == 32 || heads == 16) &&
                         (((uintptr_t)x->data & 15u) == 0u) && ((x_rs | x_hs) & 7l) == 0l &&
                         (pbf16 ? ((((uintptr_t)part->data & 7u) == 0u) && ((p_rs | p_hs) & 3l) == 0l)
                                : ((((uintptr_t)part->data & 15u) == 0u) && ((p_rs | p_hs) & 3l) == 0l)) &&
                         (((uintptr_t)q->data & 3u) == 0u) && ((q->stride[0] & 3l) == 0l);
    if (wmma_ok) {
        const int rpb = (M >= 256) ? 4 : 2;
        const dim3 wgrid((uint32_t)(hd / 256), (uint32_t)((M + rpb - 1) / rpb));
        auto emit_w = [&](auto h_tag, auto pb_tag) {
            constexpr int HH = decltype(h_tag)::value;
            constexpr bool PB = decltype(pb_tag)::value;
            return R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<HH, PB, false>),
                            wgrid, dim3(128), 0,
                            (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                            (const uint16_t*)nullptr, 0L, (uint8_t*)q->data, (float*)sc->data,
                            (int)M, rpb, (int)hd, x_rs, x_hs, (long)v->stride[0],
                            (long)v->stride[1], p_rs, p_hs, (uint32_t)q->stride[0],
                            (uint32_t)sc->stride[0]);
        };
        if (heads == 32)
            return pbf16 ? emit_w(std::integral_constant<int, 32>{}, std::true_type{})
                         : emit_w(std::integral_constant<int, 32>{}, std::false_type{});
        return pbf16 ? emit_w(std::integral_constant<int, 16>{}, std::true_type{})
                     : emit_w(std::integral_constant<int, 16>{}, std::false_type{});
    }
    const dim3 grid((uint32_t)((hd / 256) * ((heads + 15) / 16)), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    auto emit = [&](auto pb_tag) {
        constexpr bool PB = decltype(pb_tag)::value;
        return chain
            ? R4D_EMIT(s, (radmath_vha_finish_had_quant_i8g_impl<16, PB, false, r4dchain>),
                       grid, dim3(256), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                       (const uint16_t*)nullptr, 0L,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
            : R4D_EMIT(s, (radmath_vha_finish_had_quant_i8g_impl<16, PB, false, R4dUnchained>),
                       grid, dim3(256), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                       (const uint16_t*)nullptr, 0L,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
    };
    return pbf16 ? emit(std::true_type{}) : emit(std::false_type{});
}

extern "C" int r4d_rad_vha_finish_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* v    = r4d_opt(a, 1);
    const RadTensor* part = r4d_opt(a, 2);
    const RadTensor* gate = r4d_opt(a, 3);
    const RadTensor* q    = r4d_opt(a, 4);
    const RadTensor* sc   = r4d_opt(a, 5);
    if (!x || !v || !part || !gate || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(v) || (!is_f32(part) && !is_bf16(part)) || !is_bf16(gate) || !is_f32(sc) ||
        (q->dtype != (uint32_t)RAD_I8 && q->dtype != (uint32_t)RAD_U8))
        return R4D_NO(RAD_E_DTYPE);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long hd    = (long)r4d_geti_or(a, "head_dim", 0);
    const long rank  = (long)r4d_geti_or(a, "rank", 0);
    const long grp   = (long)r4d_geti_or(a, "group", 256);
    const long M_t   = x->rank >= 2 ? (long)x->shape[0] : 0;
    const long M     = std::min(M_t, (long)r4d_geti_or(a, "M", M_t));
    if (M < 1 || M > 65535 || rank != 16 || grp != 256 || (hd % 256) != 0 || heads < 1 || heads > 64)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long x_rs = 0, x_hs = 0, p_rs = 0, p_hs = 0, g_rs = 0;
    if (!parse_head_mat_bf16(x, M, heads, hd, &x_rs, &x_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_part(part, M, rank, hd, &p_rs, &p_hs)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_inner_contig_bf16(gate, M, heads * hd, &g_rs)) return R4D_NO(RAD_E_SHAPE);
    if (v->rank != 2 || v->shape[0] != heads || v->shape[1] != rank) return R4D_NO(RAD_E_SHAPE);
    if (q->rank != 2 || q->shape[0] < M || q->shape[1] != heads * hd || q->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (sc->rank != 2 || sc->shape[0] < M || sc->shape[1] != (heads * hd) / 256 || sc->stride[1] != 1)
        return R4D_NO(RAD_E_SHAPE);
    const bool pbf16 = is_bf16(part);
    const bool wmma_ok = M >= 64 && (heads == 32 || heads == 16) &&
                         (((uintptr_t)x->data & 15u) == 0u) && (((uintptr_t)gate->data & 15u) == 0u) &&
                         ((x_rs | x_hs | g_rs | hd) & 7l) == 0l &&
                         (pbf16 ? ((((uintptr_t)part->data & 7u) == 0u) && ((p_rs | p_hs) & 3l) == 0l)
                                : ((((uintptr_t)part->data & 15u) == 0u) && ((p_rs | p_hs) & 3l) == 0l)) &&
                         (((uintptr_t)q->data & 3u) == 0u) && ((q->stride[0] & 3l) == 0l);
    if (wmma_ok) {
        const int rpb = 2;
        const dim3 wgrid((uint32_t)(hd / 256), (uint32_t)((M + rpb - 1) / rpb));
        auto emit_w = [&](auto h_tag, auto pb_tag) {
            constexpr int HH = decltype(h_tag)::value;
            constexpr bool PB = decltype(pb_tag)::value;
            return R4D_EMIT(s, (radmath_vha_finish_opt_gate_had_quant_i8g_wmma_kernel<HH, PB, true>),
                            wgrid, dim3(128), 0,
                            (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                            (const uint16_t*)gate->data, g_rs, (uint8_t*)q->data, (float*)sc->data,
                            (int)M, rpb, (int)hd, x_rs, x_hs, (long)v->stride[0],
                            (long)v->stride[1], p_rs, p_hs, (uint32_t)q->stride[0],
                            (uint32_t)sc->stride[0]);
        };
        if (heads == 32)
            return pbf16 ? emit_w(std::integral_constant<int, 32>{}, std::true_type{})
                         : emit_w(std::integral_constant<int, 32>{}, std::false_type{});
        return pbf16 ? emit_w(std::integral_constant<int, 16>{}, std::true_type{})
                     : emit_w(std::integral_constant<int, 16>{}, std::false_type{});
    }
    const dim3 grid((uint32_t)((hd / 256) * ((heads + 15) / 16)), (uint32_t)M);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    auto emit = [&](auto pb_tag) {
        constexpr bool PB = decltype(pb_tag)::value;
        return chain
            ? R4D_EMIT(s, (radmath_vha_finish_had_quant_i8g_impl<16, PB, true, r4dchain>),
                       grid, dim3(256), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                       (const uint16_t*)gate->data, g_rs,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0])
            : R4D_EMIT(s, (radmath_vha_finish_had_quant_i8g_impl<16, PB, true, R4dUnchained>),
                       grid, dim3(256), 0,
                       (const uint16_t*)x->data, (const uint16_t*)v->data, part->data,
                       (const uint16_t*)gate->data, g_rs,
                       (uint8_t*)q->data, (float*)sc->data, (int)M, (int)heads, (int)hd,
                       x_rs, x_hs, (long)v->stride[0], (long)v->stride[1], p_rs, p_hs,
                       (uint32_t)q->stride[0], (uint32_t)sc->stride[0]);
    };
    return pbf16 ? emit(std::true_type{}) : emit(std::false_type{});
}
