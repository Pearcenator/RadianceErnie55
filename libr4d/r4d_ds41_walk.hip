// r4d_ds41_walk.hip -- DeepSeek-V4.1's DSpark Markov walk over the whole vocabulary, one walk step on
// one rank's vocabulary shard (op dspark_walk_step; specs and row r4d_ds41_walk.inc, operands
// r4d_ds41_walk_shapes.inc).
//
// The DSpark head proposes a block of `steps` tokens; position l's token is
//
//   tok[l] = argmax_v  logits[l][v] + sum_r pred[prev][r] * succ[v][r]       prev = anchor (l = 0), tok[l-1]
//
// over the WHOLE vocabulary (the reference, exllamav3 and vLLM), ties to the lower id. The walk without
// `dspark-walk` (dflash_select over row_topk's candidates) re-ranks only the head's top 32. Under tensor parallelism the
// head's logits are vocabulary-sharded, so each step is a per-rank partial argmax and a cross-rank max:
//
//   dspark_walk_step(step l):  prev = the max of step l-1's gathered keys (the anchor at l = 0); the rank's
//                              block 0 writes it to tokens[s][l-1]; every column j of this rank's shard is
//                              scored and the shard's best key max-ed into keys[s] (pre-zeroed);
//   all_gather(keys)        :  the plugin issues it between steps (world > 1), so step l+1 reads every rank's;
//   dspark_walk_step(steps) :  only the last token's merge (tokens[s][steps-1]).
//
// THE ARITHMETIC, fixed so a host reference reproduces it bit for bit (tests/r4d_emu/test_ds41walk.cpp):
//   acc = 0; for r = 0 .. R-1: acc = fma(pred[prev][r], succ[v][r], acc)   (one thread a token, r ascending)
//   score = logits[l][v] + acc                                            (f32, round to nearest)
// pred / succ are bf16, widened exactly; an id outside [0, n_vocab) as predecessor contributes zeros. A NaN
// score is never chosen; -0 counts as +0; no valid score at all gives token 0.
//
// THE KEY: (ordered bits of the score) << 32 | (~id), an unsigned 64-bit integer whose order is the score's
// with ties to the lower id, so the rank-local reduction is one atomicMax per (block, sequence) and the
// cross-rank one a max over the gathered keys: both are order-independent, so every rank derives the same
// token from the same gathered bytes. Key 0 is "none" (a valid key's high word is at least 0x007fffff).
// A key travels in a 16-byte SLOT (R4D_DS41_WALK_SLOT f32: the key, then 8 bytes nobody reads), because the
// card's all-gather moves whole 16-byte words a row (r4d_ar_gather_admit.h); keys is [M, 4] f32 and the
// gathered prev [M, world * 4] f32, rank w's key of sequence s at prev's u64 [s][2 w].
//
// One thread a vocabulary column, 128 a block, every sequence of the call in passes of eight (their
// predecessor rows staged in LDS as f32); form 0: a thread reads its succ row once a pass in 16-byte pieces; form 1
// (`form` 1): the block's rows come through LDS as whole 128-byte lines, the same chain a thread.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <type_traits>
#include "r4d_gdn_args.h"
#include "r4d_dflash_conv_body.h"   // r4d_bf2f, r4d_u16, r4d_u32x4, R4dV8
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int kWalkThreads = 128;
constexpr int kWalkWaves = kWalkThreads / 32;
constexpr int kWalkSeqs = 8;          // sequences a pass
constexpr int kWalkMaxRank = 512;

__device__ __forceinline__ unsigned walk_ord(unsigned b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/* The key of `score` at global id `gid`; 0 for a NaN score. */
__device__ __forceinline__ unsigned long long walk_key(float score, int gid) {
    unsigned b = __float_as_uint(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;   // NaN: never chosen
    if ((b << 1) == 0u) b = 0u;                          // -0 -> +0
    return ((unsigned long long)walk_ord(b) << 32) | (unsigned long long)(~(unsigned)gid);
}
__device__ __forceinline__ int walk_token(unsigned long long k) {
    return k ? (int)(~(unsigned)(k & 0xffffffffull)) : 0;
}
__device__ __forceinline__ unsigned long long walk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}
/* The wave's largest key (wave32), every lane. */
__device__ __forceinline__ unsigned long long walk_wave_max(unsigned long long k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned hi = __shfl_xor((unsigned)(k >> 32), o, 32);
        const unsigned lo = __shfl_xor((unsigned)(k & 0xffffffffull), o, 32);
        k = walk_umax(k, ((unsigned long long)hi << 32) | lo);
    }
    return k;
}
__device__ __forceinline__ unsigned walk_wave_or(unsigned x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x |= __shfl_xor(x, o, 32);
    return x;
}

constexpr int kTopkMax = 8;
constexpr int kTopkS2Threads = 256;
constexpr int kTopkS2Waves = kTopkS2Threads / 32;

/* STAGED (form 1): the block's 128 succ rows go through LDS in 64-element chunks, each chunk read from
 * global memory as whole 128-byte lines (16 bytes a lane, eight lanes a row) one chunk ahead in registers, then
 * every thread runs ITS id's fma chain over the chunk from LDS: the same chain, r ascending, as form 0 (which reads
 * its own row in 16-byte pieces, 512 bytes apart across a wave's lanes), so the same bits. The LDS rows are 33 dwords
 * apart, so a wave's 32 rows sit in 32 different banks on the reads and a piece's four dwords on the writes. */
constexpr int kStageElems = 64;                       // bf16 a row a chunk
constexpr int kStagePitch = kStageElems / 2 + 1;      // dwords a row in LDS (33: bank-free)
constexpr int kStagePieces = kWalkThreads * kStageElems / 8 / kWalkThreads;   // 16-byte pieces a thread a chunk (8)
constexpr int kStageMaxRank = 256;                    // form 1's predecessor rows in LDS (8 KB): more LDS, fewer waves

template <bool STAGED, bool HAS_MM, class CH = R4dUnchained>
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_step_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r4d_u16* __restrict__ pred, const r4d_u16* __restrict__ succ,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int R, int V, int N, int voff, int succ_voff,
    const void* __restrict__ mm_r, unsigned mm_r_dt, const void* __restrict__ mm_t, unsigned mm_t_dt) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ float su[kWalkSeqs * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[kWalkSeqs];
    __shared__ unsigned long long sbest[kWalkSeqs * kWalkWaves];
    __shared__ unsigned sw[STAGED ? kWalkThreads * kStagePitch : 1];
    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if constexpr (HAS_MM) {
        auto ld4 = [](const void* p, unsigned dt, int idx) -> float {
            return dt == RAD_F32 ? ((const float*)p)[idx] : r4d_bf2f(((const r4d_u16*)p)[idx]);
        };
        mr0 = ld4(mm_r, mm_r_dt, 0); mr1 = ld4(mm_r, mm_r_dt, 1);
        mr2 = ld4(mm_r, mm_r_dt, 2); mr3 = ld4(mm_r, mm_r_dt, 3);
        mt0 = ld4(mm_t, mm_t_dt, 0); mt1 = ld4(mm_t, mm_t_dt, 1);
        mt2 = ld4(mm_t, mm_t_dt, 2); mt3 = ld4(mm_t, mm_t_dt, 3);
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int j = blockIdx.x * kWalkThreads + tid;
    const bool live = step < steps && j < N;

    for (int g0 = 0; g0 < S; g0 += kWalkSeqs) {
        const int ng = S - g0 < kWalkSeqs ? S - g0 : kWalkSeqs;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;   // the last merge only (one block): nothing to score
        __syncthreads();
        for (int i = tid; i < ng * R; i += kWalkThreads) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? r4d_bf2f(pred[(long)p * R + r]) : 0.0f;
        }
        __syncthreads();

        float acc[kWalkSeqs];
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) acc[sl] = 0.0f;
        if constexpr (STAGED) {
            const int base = blockIdx.x * kWalkThreads;
            const int nrows = N - base < kWalkThreads ? N - base : kWalkThreads;
            const int nch = (R + kStageElems - 1) / kStageElems;
            r4d_u32x4 pre[kStagePieces];
            /* chunk c's pieces of this thread: piece q = p * 128 + tid -> row q / 8, 16-byte column q % 8, so a wave
             * reads four rows' 128-byte chunk lines whole; R a multiple of 32 makes a chunk 4 or 8 pieces a row. */
            auto load = [&](int c) {
                const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (row < nrows && c4 < n4)
                        z = *(const r4d_u32x4*)(succ + (long)(succ_voff + base + row) * R + c * kStageElems + c4 * 8);
                    pre[p] = z;
                }
            };
            load(0);
            for (int c = 0; c < nch; ++c) {
                __syncthreads();   // the previous chunk's reads are done
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    unsigned* d = sw + row * kStagePitch + c4 * 4;
                    d[0] = pre[p].x; d[1] = pre[p].y; d[2] = pre[p].z; d[3] = pre[p].w;
                }
                if (c + 1 < nch) load(c + 1);
                __syncthreads();
                if (live) {
                    const int nd = (R - c * kStageElems) / 2 < kStageElems / 2 ? (R - c * kStageElems) / 2 : kStageElems / 2;
                    const unsigned* wr = sw + tid * kStagePitch;
                    for (int dd = 0; dd < nd; ++dd) {
                        const unsigned w2 = wr[dd];
                        const float w0 = r4d_bf2f((r4d_u16)(w2 & 0xffffu)), w1 = r4d_bf2f((r4d_u16)(w2 >> 16));
                        const int r = c * kStageElems + 2 * dd;
#pragma unroll
                        for (int sl = 0; sl < kWalkSeqs; ++sl) {
                            if (sl < ng) {
                                acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                            }
                        }
                    }
                }
            }
        } else if (live) {
            const r4d_u16* __restrict__ w = succ + (long)(succ_voff + j) * R;
            /* R is a multiple of 32: four 16-byte pieces of the row in flight. */
#pragma unroll 4
            for (int r0 = 0; r0 < R; r0 += 8) {
                R4dV8 v;
                v.v = *(const r4d_u32x4*)(w + r0);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = r4d_bf2f(v.h[q]);
#pragma unroll
                for (int sl = 0; sl < kWalkSeqs; ++sl) {
                    if (sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            }
        }
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) {
            if (sl < ng) {
                unsigned long long k = 0ull;
                if (live) {
                    float v = logits[(long)((g0 + sl) * steps + step) * lpitch + j] + acc[sl];
                    if constexpr (HAS_MM) {
                        const float d0 = fmaxf(0.0f, mr0 - v);
                        const float d1 = fmaxf(0.0f, v - mr1);
                        const float d2 = fmaxf(0.0f, mr2 - v);
                        const float d3 = fmaxf(0.0f, v - mr3);
                        v = v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
                    }
                    k = walk_key(v, voff + j);
                }
                k = walk_wave_max(k);
                if (lane == 0) sbest[sl * kWalkWaves + wave] = k;
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) k = walk_umax(k, sbest[tid * kWalkWaves + w]);
            if (k) atomicMax(&keys[(long)(g0 + tid) * kpitch], k);
        }
        __syncthreads();   // sprev / su / sbest are the next pass's
    }
    if constexpr (CH::on) r4d_chain_done();
}

template <bool STAGED, bool HAS_MM>
__device__ __forceinline__ void dspark_walk_topk_stage1_body(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const int* __restrict__ prev, long ppitch, const r4d_u16* __restrict__ pred,
    const r4d_u16* __restrict__ succ, unsigned long long* __restrict__ out_k,
    float* __restrict__ out_v, int S, int step, int steps, int top_k, int R, int V, int N,
    int voff, int succ_voff, int n_blocks, const void* __restrict__ mm_r, unsigned mm_r_dt,
    const void* __restrict__ mm_t, unsigned mm_t_dt) {
    constexpr int kT = STAGED ? 128 : 256;
    constexpr int kW = kT / 32;
    if ((int)blockIdx.x >= n_blocks) return;

    __shared__ float su[kWalkSeqs * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[kWalkSeqs];
    __shared__ unsigned long long sk_w[kW * kTopkMax];
    __shared__ float sv_w[kW * kTopkMax];
    __shared__ unsigned sw[STAGED ? kT * kStagePitch : 1];

    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if constexpr (HAS_MM) {
        auto ld4 = [](const void* p, unsigned dt, int idx) -> float {
            return dt == RAD_F32 ? ((const float*)p)[idx] : r4d_bf2f(((const r4d_u16*)p)[idx]);
        };
        mr0 = ld4(mm_r, mm_r_dt, 0); mr1 = ld4(mm_r, mm_r_dt, 1);
        mr2 = ld4(mm_r, mm_r_dt, 2); mr3 = ld4(mm_r, mm_r_dt, 3);
        mt0 = ld4(mm_t, mm_t_dt, 0); mt1 = ld4(mm_t, mm_t_dt, 1);
        mt2 = ld4(mm_t, mm_t_dt, 2); mt3 = ld4(mm_t, mm_t_dt, 3);
    }

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int j = (int)blockIdx.x * kT + tid;
    const bool live = j < N;
    if (tid < kW * kTopkMax) { sk_w[tid] = 0ull; sv_w[tid] = -INFINITY; }

    for (int g0 = 0; g0 < S; g0 += kWalkSeqs) {
        const int ng = S - g0 < kWalkSeqs ? S - g0 : kWalkSeqs;
        if (tid < ng) {
            const int s = g0 + tid;
            sprev[tid] = (step == 0) ? anchor[(long)s * astride] : prev[(long)s * ppitch];
        }
        lds_barrier();
        for (int i = tid; i < ng * R; i += kT) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? r4d_bf2f(pred[(long)p * R + r]) : 0.0f;
        }
        lds_barrier();

        float acc[kWalkSeqs];
#pragma unroll
        for (int sl = 0; sl < kWalkSeqs; ++sl) acc[sl] = 0.0f;
        if constexpr (STAGED) {
            const int base = (int)blockIdx.x * kT;
            const int nrows = N - base < kT ? N - base : kT;
            const int nch = (R + kStageElems - 1) / kStageElems;
            r4d_u32x4 pre[kStagePieces];
            auto load = [&](int c) {
                const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kT + tid, row = q >> 3, c4 = q & 7;
                    r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (row < nrows && c4 < n4)
                        z = *(const r4d_u32x4*)(succ + (long)(succ_voff + base + row) * R +
                                                c * kStageElems + c4 * 8);
                    pre[p] = z;
                }
            };
            load(0);
            for (int c = 0; c < nch; ++c) {
                lds_barrier();
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kT + tid, row = q >> 3, c4 = q & 7;
                    unsigned* d = sw + row * kStagePitch + c4 * 4;
                    d[0] = pre[p].x; d[1] = pre[p].y; d[2] = pre[p].z; d[3] = pre[p].w;
                }
                if (c + 1 < nch) load(c + 1);
                lds_barrier();
                if (live) {
                    const int nd = (R - c * kStageElems) / 2 < kStageElems / 2
                                       ? (R - c * kStageElems) / 2
                                       : kStageElems / 2;
                    const unsigned* wr = sw + tid * kStagePitch;
                    for (int dd = 0; dd < nd; ++dd) {
                        const unsigned w2 = wr[dd];
                        const float w0 = r4d_bf2f((r4d_u16)(w2 & 0xffffu));
                        const float w1 = r4d_bf2f((r4d_u16)(w2 >> 16));
                        const int r = c * kStageElems + 2 * dd;
#pragma unroll
                        for (int sl = 0; sl < kWalkSeqs; ++sl) {
                            if (sl < ng) {
                                acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                            }
                        }
                    }
                }
            }
        } else if (live) {
            const r4d_u16* __restrict__ w = succ + (long)(succ_voff + j) * R;
#pragma unroll 4
            for (int r0 = 0; r0 < R; r0 += 8) {
                R4dV8 v;
                v.v = *(const r4d_u32x4*)(w + r0);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = r4d_bf2f(v.h[q]);
#pragma unroll
                for (int sl = 0; sl < kWalkSeqs; ++sl) {
                    if (sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            }
        }

        for (int sl = 0; sl < ng; ++sl) {
            float v = -INFINITY;
            unsigned long long k = 0ull;
            if (live) {
                v = logits[(long)((g0 + sl) * steps + step) * lpitch + j] + acc[sl];
                if constexpr (HAS_MM) {
                    const float d0 = fmaxf(0.0f, mr0 - v);
                    const float d1 = fmaxf(0.0f, v - mr1);
                    const float d2 = fmaxf(0.0f, mr2 - v);
                    const float d3 = fmaxf(0.0f, v - mr3);
                    v = v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
                }
                k = walk_key(v, voff + j);
            }
            for (int r = 0; r < top_k; ++r) {
                const unsigned long long m = walk_wave_max(k);
                const unsigned wb = walk_wave_or((m && k == m) ? __float_as_uint(v) : 0u);
                if (m && k == m) k = 0ull;
                if (lane == 0) {
                    sk_w[wave * kTopkMax + r] = m;
                    sv_w[wave * kTopkMax + r] = m ? __uint_as_float(wb) : -INFINITY;
                }
            }
            lds_barrier();
            if (wave == 0) {
                unsigned long long kA = sk_w[lane];
                float vA = sv_w[lane];
                unsigned long long kB = (kW * kTopkMax > 32) ? sk_w[lane + 32] : 0ull;
                float vB = (kW * kTopkMax > 32) ? sv_w[lane + 32] : -INFINITY;
                if (kB > kA) {
                    const unsigned long long tk = kA; kA = kB; kB = tk;
                    const float tv = vA; vA = vB; vB = tv;
                }
                for (int r = 0; r < top_k; ++r) {
                    const unsigned long long m = walk_wave_max(kA);
                    const unsigned wb = walk_wave_or((m && kA == m) ? __float_as_uint(vA) : 0u);
                    if (m && kA == m) { kA = kB; vA = vB; kB = 0ull; vB = -INFINITY; }
                    if (lane == 0) {
                        const long dst = ((long)(g0 + sl) * n_blocks + (long)blockIdx.x) * top_k + r;
                        out_k[dst] = m;
                        out_v[dst] = m ? __uint_as_float(wb) : -INFINITY;
                    }
                }
            }
            lds_barrier();
        }
    }
}

template <bool STAGED, bool HAS_MM, class CH = R4dUnchained>
__global__ __launch_bounds__(STAGED ? 128 : 256) void dspark_walk_topk_stage1_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const int* __restrict__ prev, long ppitch, const r4d_u16* __restrict__ pred,
    const r4d_u16* __restrict__ succ, unsigned long long* __restrict__ out_k,
    float* __restrict__ out_v, int S, int step, int steps, int top_k, int R, int V, int N,
    int voff, int succ_voff, int n_blocks, const void* __restrict__ mm_r, unsigned mm_r_dt,
    const void* __restrict__ mm_t, unsigned mm_t_dt) {
    if constexpr (CH::on) r4d_chain_wait();
    dspark_walk_topk_stage1_body<STAGED, HAS_MM>(
        logits, lpitch, anchor, astride, prev, ppitch, pred, succ, out_k, out_v, S, step, steps,
        top_k, R, V, N, voff, succ_voff, n_blocks, mm_r, mm_r_dt, mm_t, mm_t_dt);
    if constexpr (CH::on) r4d_chain_done();
}

/* SUBWAVE-8 ZERO-LDS COALESCED STAGE 1 (form 2, R == 256):
 * 256 threads (8 waves) own 32 vocabulary rows (8 adjacent lanes per row, 16 bytes/lane = one 128-byte
 * cache line per 8 lanes, four 128-byte lines per row across 4 vector uint4 loads, zero sw LDS staging,
 * zero chunk barriers). Three warp XOR shuffles sum across the 8 lanes, and wave 0 extracts top_k directly
 * from the block's 32 row scores in one pass. */
constexpr int kSub8Threads = 256;
constexpr int kSub8Rows    = kSub8Threads / 8;   // 32 rows per block

template <bool SINGLE_S, bool HAS_MM>
__device__ __forceinline__ void dspark_walk_topk_sub8_stage1_body(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const int* __restrict__ prev, long ppitch, const r4d_u16* __restrict__ pred,
    const r4d_u16* __restrict__ succ, unsigned long long* __restrict__ out_k,
    float* __restrict__ out_v, int S, int step, int steps, int top_k, int V, int N,
    int voff, int succ_voff, int n_blocks, const void* __restrict__ mm_r, unsigned mm_r_dt,
    const void* __restrict__ mm_t, unsigned mm_t_dt) {
    if ((int)blockIdx.x >= n_blocks) return;
    constexpr int R = 256;
    constexpr int kSeqCap = SINGLE_S ? 1 : kWalkSeqs;

    __shared__ float su[kSeqCap * R];
    __shared__ int sprev[kSeqCap];
    __shared__ unsigned long long sk_32[kSub8Rows];
    __shared__ float sv_32[kSub8Rows];

    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if constexpr (HAS_MM) {
        auto ld4 = [](const void* p, unsigned dt, int idx) -> float {
            return dt == RAD_F32 ? ((const float*)p)[idx] : r4d_bf2f(((const r4d_u16*)p)[idx]);
        };
        mr0 = ld4(mm_r, mm_r_dt, 0); mr1 = ld4(mm_r, mm_r_dt, 1);
        mr2 = ld4(mm_r, mm_r_dt, 2); mr3 = ld4(mm_r, mm_r_dt, 3);
        mt0 = ld4(mm_t, mm_t_dt, 0); mt1 = ld4(mm_t, mm_t_dt, 1);
        mt2 = ld4(mm_t, mm_t_dt, 2); mt3 = ld4(mm_t, mm_t_dt, 3);
    }

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int sub = tid & 7;
    const int row_in_blk = tid >> 3;
    const int j = (int)blockIdx.x * kSub8Rows + row_in_blk;
    const bool live = j < N;

    for (int g0 = 0; g0 < S; g0 += kSeqCap) {
        const int ng = SINGLE_S ? 1 : (S - g0 < kWalkSeqs ? S - g0 : kWalkSeqs);
        if (tid < ng) {
            const int s = g0 + tid;
            sprev[tid] = (step == 0) ? anchor[(long)s * astride] : prev[(long)s * ppitch];
        }
        lds_barrier();
        for (int i = tid; i < ng * R; i += kSub8Threads) {
            const int sl = SINGLE_S ? 0 : (i >> 8);
            const int r = SINGLE_S ? i : (i & 255);
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? r4d_bf2f(pred[(long)p * R + r]) : 0.0f;
        }
        lds_barrier();

        float acc[kSeqCap];
#pragma unroll
        for (int sl = 0; sl < kSeqCap; ++sl) acc[sl] = 0.0f;

        if (live) {
            const r4d_u16* __restrict__ w = succ + (long)(succ_voff + j) * R;
            R4dV8 v0, v1, v2, v3;
            v0.v = *(const r4d_u32x4*)(w + 0 * 64 + sub * 8);
            v1.v = *(const r4d_u32x4*)(w + 1 * 64 + sub * 8);
            v2.v = *(const r4d_u32x4*)(w + 2 * 64 + sub * 8);
            v3.v = *(const r4d_u32x4*)(w + 3 * 64 + sub * 8);
            auto fold_chunk = [&](const R4dV8& vc, int cbase) {
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = r4d_bf2f(vc.h[q]);
                const int r0 = cbase + sub * 8;
#pragma unroll
                for (int sl = 0; sl < kSeqCap; ++sl) {
                    if (SINGLE_S || sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            };
            fold_chunk(v0, 0);
            fold_chunk(v1, 64);
            fold_chunk(v2, 128);
            fold_chunk(v3, 192);
        }

        for (int sl = 0; sl < ng; ++sl) {
            float ssum = acc[sl];
            ssum += __shfl_xor(ssum, 4, 32);
            ssum += __shfl_xor(ssum, 2, 32);
            ssum += __shfl_xor(ssum, 1, 32);
            if (sub == 0) {
                float v = -INFINITY;
                unsigned long long k = 0ull;
                if (live) {
                    v = logits[(long)((g0 + sl) * steps + step) * lpitch + j] + ssum;
                    if constexpr (HAS_MM) {
                        const float d0 = fmaxf(0.0f, mr0 - v);
                        const float d1 = fmaxf(0.0f, v - mr1);
                        const float d2 = fmaxf(0.0f, mr2 - v);
                        const float d3 = fmaxf(0.0f, v - mr3);
                        v = v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
                    }
                    k = walk_key(v, voff + j);
                }
                sk_32[row_in_blk] = k;
                sv_32[row_in_blk] = v;
            }
            lds_barrier();
            if (tid < 32) {
                unsigned long long kA = sk_32[lane];
                const float vA = sv_32[lane];
                for (int r = 0; r < top_k; ++r) {
                    const unsigned long long m = walk_wave_max(kA);
                    const unsigned wb = walk_wave_or((m && kA == m) ? __float_as_uint(vA) : 0u);
                    if (m && kA == m) kA = 0ull;
                    if (lane == 0) {
                        const long dst = ((long)(g0 + sl) * n_blocks + (long)blockIdx.x) * top_k + r;
                        out_k[dst] = m;
                        out_v[dst] = m ? __uint_as_float(wb) : -INFINITY;
                    }
                }
            }
            lds_barrier();
        }
    }
}

template <bool SINGLE_S, bool HAS_MM, class CH = R4dUnchained>
__global__ __launch_bounds__(kSub8Threads) void dspark_walk_topk_sub8_stage1_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const int* __restrict__ prev, long ppitch, const r4d_u16* __restrict__ pred,
    const r4d_u16* __restrict__ succ, unsigned long long* __restrict__ out_k,
    float* __restrict__ out_v, int S, int step, int steps, int top_k, int V, int N,
    int voff, int succ_voff, int n_blocks, const void* __restrict__ mm_r, unsigned mm_r_dt,
    const void* __restrict__ mm_t, unsigned mm_t_dt) {
    if constexpr (CH::on) r4d_chain_wait();
    dspark_walk_topk_sub8_stage1_body<SINGLE_S, HAS_MM>(
        logits, lpitch, anchor, astride, prev, ppitch, pred, succ, out_k, out_v, S, step, steps,
        top_k, V, N, voff, succ_voff, n_blocks, mm_r, mm_r_dt, mm_t, mm_t_dt);
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void dspark_walk_topk_stage2_body(
    const unsigned long long* __restrict__ in_k, const float* __restrict__ in_v,
    int* __restrict__ idx_out, long ipitch, float* __restrict__ val_out, long vpitch,
    float* __restrict__ pairs_out, int n_blocks, int top_k) {
    __shared__ unsigned long long sk_w[kTopkS2Waves * kTopkMax];
    __shared__ float sv_w[kTopkS2Waves * kTopkMax];

    const int s = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    if (tid < kTopkS2Waves * kTopkMax) { sk_w[tid] = 0ull; sv_w[tid] = -INFINITY; }

    unsigned long long bk[kTopkMax];
    float bv[kTopkMax];
#pragma unroll
    for (int q = 0; q < kTopkMax; ++q) { bk[q] = 0ull; bv[q] = -INFINITY; }

    const long n_cand = (long)n_blocks * top_k;
    if (n_cand > 0) {
        const unsigned long long* __restrict__ pk = in_k + (long)s * n_cand;
        const float* __restrict__ pv = in_v + (long)s * n_cand;
        for (long i = tid; i < n_cand; i += kTopkS2Threads) {
            const unsigned long long k = pk[i];
            if (k > bk[kTopkMax - 1]) {
                const float v = pv[i];
                unsigned long long ck = k;
                float cv = v;
#pragma unroll
                for (int q = 0; q < kTopkMax; ++q) {
                    const bool swp = ck > bk[q];
                    const unsigned long long hk = swp ? ck : bk[q];
                    const float hv = swp ? cv : bv[q];
                    ck = swp ? bk[q] : ck;
                    cv = swp ? bv[q] : cv;
                    bk[q] = hk;
                    bv[q] = hv;
                }
            }
        }
    }

    for (int r = 0; r < top_k; ++r) {
        const unsigned long long m = walk_wave_max(bk[0]);
        const unsigned wb = walk_wave_or((m && bk[0] == m) ? __float_as_uint(bv[0]) : 0u);
        if (m && bk[0] == m) {
#pragma unroll
            for (int q = 0; q < kTopkMax - 1; ++q) { bk[q] = bk[q + 1]; bv[q] = bv[q + 1]; }
            bk[kTopkMax - 1] = 0ull;
            bv[kTopkMax - 1] = -INFINITY;
        }
        if (lane == 0) {
            sk_w[wave * kTopkMax + r] = m;
            sv_w[wave * kTopkMax + r] = m ? __uint_as_float(wb) : -INFINITY;
        }
    }
    lds_barrier();

    if (wave == 0) {
        unsigned long long kA = sk_w[lane];
        float vA = sv_w[lane];
        unsigned long long kB = sk_w[lane + 32];
        float vB = sv_w[lane + 32];
        if (kB > kA) {
            const unsigned long long tk = kA; kA = kB; kB = tk;
            const float tv = vA; vA = vB; vB = tv;
        }
        for (int r = 0; r < top_k; ++r) {
            const unsigned long long m = walk_wave_max(kA);
            const unsigned wb = walk_wave_or((m && kA == m) ? __float_as_uint(vA) : 0u);
            if (m && kA == m) { kA = kB; vA = vB; kB = 0ull; vB = -INFINITY; }
            if (lane == 0) {
                const int out_id = m ? (int)(~(unsigned)(m & 0xffffffffull)) : -1;
                const float out_val = m ? __uint_as_float(wb) : -INFINITY;
                idx_out[(long)s * ipitch + r] = out_id;
                val_out[(long)s * vpitch + r] = out_val;
                if (pairs_out) {
                    float* const q = pairs_out + ((long)s * top_k + r) * 2;
                    __builtin_memcpy(q, &out_id, sizeof(int));
                    q[1] = out_val;
                }
            }
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kTopkS2Threads) void dspark_walk_topk_stage2_kernel(
    const unsigned long long* __restrict__ in_k, const float* __restrict__ in_v,
    int* __restrict__ idx_out, long ipitch, float* __restrict__ val_out, long vpitch,
    float* __restrict__ pairs_out, int n_blocks, int top_k) {
    if constexpr (CH::on) r4d_chain_wait();
    dspark_walk_topk_stage2_body(in_k, in_v, idx_out, ipitch, val_out, vpitch, pairs_out, n_blocks,
                                 top_k);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

/* ------------------------------------------------------------------ plugin entry */
enum { WK_LOGITS = 0, WK_ANCHOR, WK_PREV, WK_PRED, WK_SUCC, WK_KEYS, WK_TOKENS, WK_MM_R, WK_MM_T };

/* An f32 [rows, 2 * width] plane read as [rows, width] u64 (a key slot is two of them): its row pitch in u64,
 * or -1. */
static long long wk_u64_plane(const RadTensor* t, long long rows, long long width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r4d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7)) return -1;
    return p / 2;
}

extern "C" int r4d_rad_dspark_walk_step(const RadArgs* a, RadStream stream) {
    const RadTensor* logits = r4d_opt(a, WK_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WK_ANCHOR);
    const RadTensor* prev = r4d_opt(a, WK_PREV);
    const RadTensor* pred = r4d_opt(a, WK_PRED);
    const RadTensor* succ = r4d_opt(a, WK_SUCC);
    const RadTensor* keys = r4d_opt(a, WK_KEYS);
    const RadTensor* tokens = r4d_opt(a, WK_TOKENS);
    const RadTensor* mm_r = r4d_opt(a, WK_MM_R);
    const RadTensor* mm_t = r4d_opt(a, WK_MM_T);
    if (!logits || !anchor || !pred || !succ || !tokens || ((mm_r == nullptr) != (mm_t == nullptr)))
        return R4D_NO(RAD_E_INVAL);
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r4d_contig(t) && r4d_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return R4D_NO(RAD_E_SHAPE);
    }

    const long long step = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long world = r4d_geti_or(a, "world", 1), astride = r4d_geti_or(a, "anchor_stride", 1);
    /* form 0: a thread reads its own succ row (16-byte pieces); 1: the block's rows staged through LDS as whole lines.
     * The same fma chain a id, the same bits. */
    const long long form = r4d_geti_or(a, "form", 0);
    const long long succ_sharded = r4d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 1 || succ_sharded < 0 || succ_sharded > 1) return R4D_NO(RAD_E_INVAL);
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > kWalkMaxRank || R % 32 ||
        V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V || world < 1 || world > 64 || astride < 1)
        return R4D_NO(RAD_E_INVAL);

    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps) return R4D_NO(RAD_E_SHAPE);
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return R4D_NO(RAD_E_SHAPE);
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long succ_rows = succ_sharded ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) || !r4d_contig(succ) ||
        r4d_numel(pred) < V * R || r4d_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15))
        return R4D_NO(RAD_E_SHAPE);
    const int succ_voff = succ_sharded ? 0 : (int)voff;
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return R4D_NO(RAD_E_SHAPE);
    if (step < steps) {
        if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return R4D_NO(RAD_E_SHAPE);
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return R4D_NO(RAD_E_SHAPE);
    }
    /* A rank whose shard is empty still merges and writes the tokens: one block. */
    const unsigned blocks = step < steps && N > 0 ? (unsigned)((N + kWalkThreads - 1) / kWalkThreads) : 1u;
    const float* lg = (const float*)logits->data;
    const unsigned long long* pv = step > 0 ? (const unsigned long long*)prev->data : nullptr;
    unsigned long long* ks = step < steps ? (unsigned long long*)keys->data : nullptr;
    /* form 1 holds the predecessor rows of a rank up to 256 (DeepSeek-V4.1's); past it form 0 runs, the same bits */
    const bool staged = form == 1 && R <= kStageMaxRank;
    const bool has_mm = mm_r != nullptr && step < steps;
    const bool chain  = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(S);
    auto launch = [&](auto st_tag, auto mm_tag) -> int {
        constexpr bool ST = decltype(st_tag)::value;
        constexpr bool MM = decltype(mm_tag)::value;
        return chain
            ? R4D_EMIT(stream, (dspark_walk_step_kernel<ST, MM, r4dchain>), dim3(blocks), dim3(kWalkThreads), 0,
                       lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                       (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                       (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                       (int)voff, succ_voff, mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                       mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u)
            : R4D_EMIT(stream, (dspark_walk_step_kernel<ST, MM, R4dUnchained>), dim3(blocks), dim3(kWalkThreads), 0,
                       lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                       (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                       (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                       (int)voff, succ_voff, mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                       mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u);
    };
    if (staged) return has_mm ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{});
    return has_mm ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{});
}

enum { WT_LOGITS = 0, WT_ANCHOR, WT_PREV, WT_PRED, WT_SUCC, WT_MM_R, WT_MM_T, WT_IDX, WT_VAL, WT_PAIRS };

extern "C" int64_t r4d_rad_dspark_walk_topk_scratch(const RadArgs* a) {
    long long M = r4d_geti_or(a, "M", 0);
    if (M <= 0 && r4d_opt(a, WT_IDX)) M = r4d_opt(a, WT_IDX)->shape[0];
    const long long N = r4d_geti_or(a, "N", 0);
    const long long R = r4d_geti_or(a, "rank", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    const long long form = r4d_geti_or(a, "form", 0);
    if (M <= 0 || N <= 0 || top_k < 1 || top_k > kTopkMax) return 0;
    const bool sub8 = (form == 2 && R == 256);
    const bool staged = (!sub8 && form == 1 && R > 0 && R <= kStageMaxRank);
    const long long tile = sub8 ? (long long)kSub8Rows : (staged ? 128LL : 256LL);
    const long long n_blocks = (N + tile - 1) / tile;
    return ((int64_t)M * n_blocks * top_k * 12LL + 15LL) & ~15LL;
}

extern "C" int r4d_rad_dspark_walk_topk(const RadArgs* a, RadStream stream) {
    const RadTensor* logits = r4d_opt(a, WT_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WT_ANCHOR);
    const RadTensor* prev   = r4d_opt(a, WT_PREV);
    const RadTensor* pred   = r4d_opt(a, WT_PRED);
    const RadTensor* succ   = r4d_opt(a, WT_SUCC);
    const RadTensor* mm_r   = r4d_opt(a, WT_MM_R);
    const RadTensor* mm_t   = r4d_opt(a, WT_MM_T);
    const RadTensor* idx    = r4d_opt(a, WT_IDX);
    const RadTensor* val    = r4d_opt(a, WT_VAL);
    const RadTensor* pairs  = r4d_opt(a, WT_PAIRS);
    if (!logits || !anchor || !pred || !succ || !idx || !val ||
        ((mm_r == nullptr) != (mm_t == nullptr)))
        return R4D_NO(RAD_E_INVAL);
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r4d_contig(t) && r4d_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return R4D_NO(RAD_E_SHAPE);
    }

    if (const char* dt = r4d_gets(a, "dtype")) {
        if (std::strcmp(dt, "f32") != 0) return R4D_NO(RAD_E_DTYPE);
    }
    const long long step = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0), R = r4d_geti_or(a, "rank", 0);
    const long long V = r4d_geti_or(a, "n_vocab", 0), N = r4d_geti_or(a, "N", 0);
    const long long voff = r4d_geti_or(a, "vocab_off", 0), astride = r4d_geti_or(a, "anchor_stride", 1);
    const long long form = r4d_geti_or(a, "form", 0), succ_sharded = r4d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 2 || succ_sharded < 0 || succ_sharded > 1) return R4D_NO(RAD_E_INVAL);
    if (steps < 1 || steps > INT_MAX || step < 0 || step >= steps ||
        top_k < 1 || top_k > kTopkMax || R < 32 || R > kWalkMaxRank || (R % 32) ||
        V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V || astride < 1)
        return R4D_NO(RAD_E_INVAL);

    if (idx->dtype != RAD_I32 || val->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (idx->rank != 2 || idx->shape[1] < top_k || val->rank != 2 || val->shape[1] < top_k)
        return R4D_NO(RAD_E_SHAPE);
    const long long M_t = idx->shape[0];
    const long long M_p = r4d_geti_or(a, "M", M_t);
    if (M_p < 1 || M_p > INT_MAX / steps || M_t < M_p || val->shape[0] < M_p)
        return R4D_NO(RAD_E_SHAPE);
    const long long S = M_p;
    const long long ipitch = r4d_row_pitch(idx), vpitch = r4d_row_pitch(val);
    if (ipitch < top_k || vpitch < top_k) return R4D_NO(RAD_E_SHAPE);

    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1)
        return R4D_NO(RAD_E_SHAPE);
    long long ppitch = 0;
    if (step > 0) {
        if (!prev) return R4D_NO(RAD_E_INVAL);
        if (prev->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
        if (prev->rank == 1) {
            if (prev->shape[0] < S || prev->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
            ppitch = prev->stride[0];
        } else if (prev->rank == 2) {
            if (prev->shape[0] < S || prev->shape[1] < 1 || prev->stride[1] != 1)
                return R4D_NO(RAD_E_SHAPE);
            ppitch = prev->stride[0];
        } else {
            return R4D_NO(RAD_E_SHAPE);
        }
    }

    const long long succ_rows = succ_sharded ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(pred) || !r4d_contig(succ) || r4d_numel(pred) < V * R ||
        r4d_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15))
        return R4D_NO(RAD_E_SHAPE);

    long long lpitch = 0;
    if (logits->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (N > 0) {
        if (logits->rank != 2 || logits->shape[0] < S * steps || logits->shape[1] < N ||
            (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return R4D_NO(RAD_E_SHAPE);
    }
    if (pairs) {
        if (pairs->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (!r4d_contig(pairs) || r4d_numel(pairs) < S * top_k * 2) return R4D_NO(RAD_E_SHAPE);
    }

    const int succ_voff = succ_sharded ? 0 : (int)voff;
    const bool sub8 = (form == 2 && R == 256);
    const bool staged = (!sub8 && form == 1 && R <= kStageMaxRank);
    const long long tile = sub8 ? (long long)kSub8Rows : (staged ? 128LL : 256LL);
    const long long n_blocks = N > 0 ? (N + tile - 1) / tile : 0LL;
    const int64_t need = ((int64_t)S * n_blocks * top_k * 12LL + 15LL) & ~15LL;
    if (need > 0 && (!a->scratch || a->scratch_bytes < need)) return R4D_NO(RAD_E_SCRATCH);

    unsigned long long* sk = need > 0 ? (unsigned long long*)a->scratch : nullptr;
    float* sv = need > 0 ? (float*)(sk + S * n_blocks * top_k) : nullptr;
    const bool has_mm = mm_r != nullptr;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(S);

    int rc = RAD_OK;
    if (n_blocks > 0) {
        const unsigned wpw = staged ? 4u : 8u;
        const unsigned blocks = r4d_cliff_rows((unsigned)n_blocks, 1u, wpw);
        const unsigned tpb = staged ? 128u : 256u;
        if (sub8) {
            auto launch_sub8 = [&](auto s1_tag, auto mm_tag) -> int {
                constexpr bool S1 = decltype(s1_tag)::value;
                constexpr bool MM = decltype(mm_tag)::value;
                return chain
                    ? R4D_EMIT(stream, (dspark_walk_topk_sub8_stage1_kernel<S1, MM, r4dchain>),
                               dim3(blocks), dim3(kSub8Threads), 0, (const float*)logits->data,
                               (long)lpitch, (const int*)anchor->data, (long)astride,
                               step > 0 ? (const int*)prev->data : (const int*)nullptr,
                               (long)ppitch, (const r4d_u16*)pred->data,
                               (const r4d_u16*)succ->data, sk, sv, (int)S, (int)step, (int)steps,
                               (int)top_k, (int)V, (int)N, (int)voff, succ_voff, (int)n_blocks,
                               mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                               mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u)
                    : R4D_EMIT(stream,
                               (dspark_walk_topk_sub8_stage1_kernel<S1, MM, R4dUnchained>),
                               dim3(blocks), dim3(kSub8Threads), 0, (const float*)logits->data,
                               (long)lpitch, (const int*)anchor->data, (long)astride,
                               step > 0 ? (const int*)prev->data : (const int*)nullptr,
                               (long)ppitch, (const r4d_u16*)pred->data,
                               (const r4d_u16*)succ->data, sk, sv, (int)S, (int)step, (int)steps,
                               (int)top_k, (int)V, (int)N, (int)voff, succ_voff, (int)n_blocks,
                               mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                               mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u);
            };
            if (S == 1)
                rc = has_mm ? launch_sub8(std::true_type{}, std::true_type{})
                            : launch_sub8(std::true_type{}, std::false_type{});
            else
                rc = has_mm ? launch_sub8(std::false_type{}, std::true_type{})
                            : launch_sub8(std::false_type{}, std::false_type{});
        } else {
            auto launch1 = [&](auto st_tag, auto mm_tag) -> int {
                constexpr bool ST = decltype(st_tag)::value;
                constexpr bool MM = decltype(mm_tag)::value;
                return chain
                    ? R4D_EMIT(stream, (dspark_walk_topk_stage1_kernel<ST, MM, r4dchain>), dim3(blocks),
                               dim3(tpb), 0, (const float*)logits->data, (long)lpitch,
                               (const int*)anchor->data, (long)astride,
                               step > 0 ? (const int*)prev->data : (const int*)nullptr, (long)ppitch,
                               (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, sk, sv,
                               (int)S, (int)step, (int)steps, (int)top_k, (int)R, (int)V, (int)N,
                               (int)voff, succ_voff, (int)n_blocks, mm_r ? mm_r->data : nullptr,
                               mm_r ? mm_r->dtype : 0u, mm_t ? mm_t->data : nullptr,
                               mm_t ? mm_t->dtype : 0u)
                    : R4D_EMIT(stream, (dspark_walk_topk_stage1_kernel<ST, MM, R4dUnchained>),
                               dim3(blocks), dim3(tpb), 0, (const float*)logits->data, (long)lpitch,
                               (const int*)anchor->data, (long)astride,
                               step > 0 ? (const int*)prev->data : (const int*)nullptr, (long)ppitch,
                               (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, sk, sv,
                               (int)S, (int)step, (int)steps, (int)top_k, (int)R, (int)V, (int)N,
                               (int)voff, succ_voff, (int)n_blocks, mm_r ? mm_r->data : nullptr,
                               mm_r ? mm_r->dtype : 0u, mm_t ? mm_t->data : nullptr,
                               mm_t ? mm_t->dtype : 0u);
            };
            if (staged)
                rc = has_mm ? launch1(std::true_type{}, std::true_type{})
                            : launch1(std::true_type{}, std::false_type{});
            else
                rc = has_mm ? launch1(std::false_type{}, std::true_type{})
                            : launch1(std::false_type{}, std::false_type{});
        }
        if (rc != RAD_OK) return rc;
    }

    float* const pf = pairs ? (float*)pairs->data : nullptr;
    return chain
        ? R4D_EMIT(stream, (dspark_walk_topk_stage2_kernel<r4dchain>), dim3((unsigned)S),
                   dim3(kTopkS2Threads), 0, (const unsigned long long*)sk, (const float*)sv,
                   (int*)idx->data, (long)ipitch, (float*)val->data, (long)vpitch, pf,
                   (int)n_blocks, (int)top_k)
        : R4D_EMIT(stream, (dspark_walk_topk_stage2_kernel<R4dUnchained>), dim3((unsigned)S),
                   dim3(kTopkS2Threads), 0, (const unsigned long long*)sk, (const float*)sv,
                   (int*)idx->data, (long)ipitch, (float*)val->data, (long)vpitch, pf,
                   (int)n_blocks, (int)top_k);
}
