/* rad_block_ernie_dsa.h -- ERNIE-5.5 D-layer token-level DSA Indexer + sparse Absorbed MLA.
 *
 * Replicated on every rank (all 64 heads), IQ8R trunk linears (rotated int8 at group 256):
 *   q_a IQ8R -> q_a_layernorm -> had_quant_act_i8g (256) -> q_b IQ8R -> GPT-J plain RoPE (8e6) on [192, 256)
 *   kv_a split ([0,512) IQ8R latent, [512,576) bf16 rope) -> kv_a_norm, GPT-J RoPE -> latent KV
 *   indexer: wq_b IQ8R -> NeoX RoPE [0,64) -> dsa_query (WHT + pow2 E4M3)
 *            wk bf16 -> LayerNorm(bias) -> NeoX RoPE [0,64) -> dsa_query -> dsa_index_store
 *            weights_proj bf16 -> gemm_nt_f32 -> chunked dsa_token_score -> dsa_token_select
 *   MLA: mla_project absorb (d=192, stride=448, off=0) -> mla_attn_sparse (bf16 sink)
 *        -> mla_project expand (d=256, stride=448, off=192) -> vha_postmix
 *        -> * sigmoid(gate_proj(c_q)) -> had_quant_act_i8g -> o_proj IQ8R
 */
#ifndef RAD_BLOCK_ERNIE_DSA_H
#define RAD_BLOCK_ERNIE_DSA_H

#include <arch/rad_arch.h>
#include <arch/rad_glm_tp.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rad {
namespace arch {

struct ErnieDsa {
    static constexpr int64_t kEmbd = 4096;
    static constexpr int64_t kHeads = 64;
    static constexpr int64_t kQLora = 1024;
    static constexpr int64_t kLatent = 512;
    static constexpr int64_t kNope = 192;
    static constexpr int64_t kRope = 64;
    static constexpr int64_t kQHead = kNope + kRope;   /* 256 */
    static constexpr int64_t kVHead = 256;
    static constexpr int64_t kKvBStride = kNope + kVHead; /* 448 */
    static constexpr int64_t kIdxDim = 128;
    static constexpr int64_t kTopk = 2048;
    static constexpr int64_t kWin = 128;
    static constexpr int64_t kMaxSel = kTopk + kWin;   /* 2176 */
    static constexpr int64_t kKvBlock = 16;
    static constexpr int64_t kIdxBytes = 132;          /* 128 E4M3 + 4B f32 scale */
    static constexpr int64_t kVhaRank = 16;
    static constexpr int64_t kScoreMaxBytes = 256LL << 20;
    static constexpr double  kTheta = 8000000.0;

    struct Wire {
        ActQ    in{};
        rad_buf out = 0;

        /* Shared scratch across the 6 DSA layers. */
        rad_buf q_a_raw = 0;
        ActQ    c_q{};
        rad_buf q_b = 0, q_abs = 0;
        rad_buf kv_lat_raw = 0, kv_mqa = 0;
        rad_buf idx_q_raw = 0, idx_qq = 0, idx_qs = 0;
        rad_buf idx_k_raw = 0, idx_k = 0, idx_kq = 0, idx_ks = 0;
        rad_buf idx_gate = 0, scores = 0, slots = 0, length = 0;
        rad_buf cu_step = 0, cu_part = 0;
        rad_buf slots_part = 0, len_part = 0, cu_split = 0;
        rad_buf lat_out = 0, v_out = 0, o_mix = 0, part = 0, gate = 0;
        rad_buf q_b_1 = 0, q_abs_1 = 0;
        rad_buf lat_out_1 = 0, v_out_1 = 0, o_mix_1 = 0;
        ActQ    gated{};
    };

    struct Caches {
        rad_kvgroup latent = 0, index = 0;
    };

    Geom    g{};
    Wire    w{};
    Caches  caches{};
    int     layer = 0;
    int64_t score_cols = 0;
    int64_t score_rows = 0;
    bool    attn_zero = false;
    bool    head_sharded = false;
    bool    head_alias = false;
    bool    calib_gated = false;
    int64_t local_heads = kHeads;
    int64_t local_heads_1 = kHeads;
    int64_t v_dim = kHeads * kVHead;
    int64_t v_off = 0;

    struct Split {
        int  aw = 1;
        bool heads = false;
        bool out = false;
    };
    static Split split_of(const Geom& g) {
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        const bool heads = g.attn_shard != 0 && aw > 1 &&
                           kHeads % aw == 0 && (kHeads * kVHead) % aw == 0;
        const bool out = (aw > 1 && aw < g.world) || heads;
        return { aw, heads, out };
    }
    static bool head_alias_ok(const Geom& g) {
        const Split sp = split_of(g);
        return !sp.heads && sp.out && sp.aw > 1 &&
               kHeads % sp.aw == 0 && (kHeads * kVHead) % sp.aw == 0 && g.max_tok >= 2 &&
               !rad_deterministic_on();
    }

    LinearQ    q_a{}, q_b{}, q_b_1{}, kv_a_lat{}, kv_a_rope{}, idx_wq_b{}, idx_wk{}, gate_proj{}, o_proj{};
    QuantAct   q_quant{}, gated_quant{};
    rad_weight w_qa_norm = 0, w_kva_norm = 0, w_kv_b = 0, w_kv_b_1 = 0;
    rad_weight w_knorm_w = 0, w_knorm_b = 0, w_idx_gate = 0;
    rad_weight w_sink = 0, w_u = 0, w_v = 0;
    rad_weight w_sink_1 = 0, w_u_1 = 0, w_v_1 = 0;

    NormQuantPair qa_nq{};
    static int64_t multi_max_m() {
        static const int64_t v = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_ERNIE_MULTI_MAX_M");
            if (!s || !*s) return 32;
            const int64_t n = std::strtoll(s, nullptr, 10);
            return n >= 1 && n <= 64 ? n : 32;
        }();
        return v;
    }
    rad_op op_qkv_multi = 0;
    rad_op op_q_rope = 0;
    rad_op op_kva_norm = 0, op_k_rope = 0, op_kv_store = 0;
    rad_op op_idx_q_rope = 0, op_idx_qq = 0;
    rad_op op_idx_knorm = 0, op_idx_k_rope = 0, op_idx_kq = 0, op_idx_store = 0;
    rad_op op_idx_gate = 0, op_score = 0, op_select = 0, op_cu_fill = 0, op_cu_add0 = 0, op_cu_add = 0;
    rad_op op_score_part = 0, op_select_part = 0, op_gather_slots = 0, op_gather_len = 0;
    rad_op op_absorb = 0, op_attn = 0, op_expand = 0, op_vha = 0, op_act_mul = 0, op_gate_hq = 0;
    rad_op op_vha_partial = 0, op_vha_finish = 0, op_part_ar = 0, op_part_ar_ov = 0, op_fill = 0;
    int    ar_overlap = 0;
    rad_op op_q_rope_1 = 0;
    rad_op op_absorb_1 = 0, op_attn_1 = 0, op_expand_1 = 0, op_act_mul_1 = 0, op_gate_hq_1 = 0;
    rad_op op_vha_partial_1 = 0, op_vha_finish_1 = 0, op_part_ar_1 = 0, op_fill_1 = 0;
    rad_op op_vha_finish_gate_hq = 0, op_vha_finish_gate_hq_1 = 0;

    static int64_t split_part_rows(int64_t rows, int world) {
        return GlmTp::run_rows(rows, world, 4);
    }

    static int64_t score_max_bytes() {
        static const int64_t val = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_DSA_SCORE_MIB");
            if (!s || !*s) return 64LL << 20;
            const long long v = std::strtoll(s, nullptr, 10);
            return (v >= 16 && v <= 512) ? (v << 20) : (64LL << 20);
        }();
        return val;
    }

    static int64_t plane_rows(const Geom& g) {
        const int64_t c = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        return std::max<int64_t>(1, score_max_bytes() / std::max<int64_t>(1, c * (int64_t)sizeof(float)));
    }

    static void score_bounds(const Geom& g, int64_t* cols, int64_t* rows) {
        *cols = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        *rows = std::min<int64_t>(g.max_tok, plane_rows(g));
    }

    static rad_op decl_plain_rope(RadBuilder* b, int64_t max_tok, int64_t head_dim,
                                  int64_t n_head, const char* mode, int64_t rotary_dim,
                                  int64_t rotary_offset, int64_t min_tok = 1) {
        const RadParam ps[] = {
            RAD_RANGE("M", min_tok, max_tok), RAD_INT("head_dim", head_dim),
            RAD_INT("n_head", n_head), RAD_INT("n_head_kv", 0),
            RAD_F64("theta", kTheta), RAD_F64("scale", 1.0),
            RAD_STR("mode", mode), RAD_INT("rotary_dim", rotary_dim),
            RAD_INT("rotary_offset", rotary_offset),
        };
        return rad_decl_op(b, "rope", ps, rotary_offset ? 9 : 8, RAD_NOWEIGHTS);
    }

    static bool part_is_bf16(const Geom& g) {
        if (!g.wire_exact) return true;
        static const bool env_bf16 = []() {
            const char* e = std::getenv("RADIANCE_ERNIE_PART_BF16");
            return e && std::atoi(e) != 0;
        }();
        return env_bf16;
    }

    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w, int64_t real_tok = 0,
                            const char* pfx = "dsa", bool skip_dead_x = false) {
        if (!b || !w || g.n_embd != kEmbd || g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        const Split sp = split_of(g);
        const bool alias_w = head_alias_ok(g);
        const uint32_t part_dt = part_is_bf16(g) ? RAD_BF16 : RAD_F32;
        if (g.attn_zero) {
            if (!w->part)
                w->part = sp.heads ? decl_b(b, nm.f("%s.part", pfx), part_dt, { T, kVhaRank * kVHead })
                        : alias_w  ? decl_b(b, nm.f("%s.part", pfx), part_dt, { 1, kVhaRank * kVHead })
                                   : 0;
            return (!(sp.heads || alias_w) || w->part) ? RAD_OK : RAD_E_INVAL;
        }
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        int64_t sc_cols = 0, sc_rows = 0;
        score_bounds(g, &sc_cols, &sc_rows);

        char stem[96];
        w->q_a_raw = decl_b(b, nm.f("%s.q_a_raw", pfx), RAD_BF16, { T, kQLora });
        w->c_q.x = decl_b(b, nm.f("%s.c_q", pfx), RAD_BF16, { T, kQLora });
        std::snprintf(stem, sizeof stem, "%s.c_q", pfx);
        RAD_ARCH_TRY(w->c_q.declare_trunk(b, nm, g, stem, kQLora));
        const int64_t local_heads = sp.heads ? kHeads / sp.aw : kHeads;
        w->q_b = decl_b(b, nm.f("%s.q_b", pfx), RAD_BF16, { T, local_heads, kQHead });
        w->q_abs = decl_b(b, nm.f("%s.q_abs", pfx), RAD_BF16, { T, local_heads * kLatent });

        w->kv_lat_raw = decl_b(b, nm.f("%s.kv_lat_raw", pfx), RAD_BF16, { T, kLatent });
        w->kv_mqa = decl_b(b, nm.f("%s.kv_mqa", pfx), RAD_BF16, { T, kLatent + kRope });

        const int64_t TP = g.world > 1 ? split_part_rows(T, g.world) * g.world : T;
        const int64_t part = g.world > 1 ? split_part_rows(T, g.world) : 0;

        w->idx_q_raw = decl_b(b, nm.f("%s.idx_q_raw", pfx), RAD_BF16, { TP, kHeads * kIdxDim });
        w->idx_qq = decl_b(b, nm.f("%s.idx_qq", pfx), RAD_F8E4M3, { TP * kHeads, kIdxDim });
        w->idx_qs = decl_b(b, nm.f("%s.idx_qs", pfx), RAD_F32, { TP * kHeads, 1 });
        w->idx_k_raw = decl_b(b, nm.f("%s.idx_k_raw", pfx), RAD_BF16, { T, kIdxDim });
        w->idx_k = decl_b(b, nm.f("%s.idx_k", pfx), RAD_BF16, { T, kIdxDim });
        w->idx_kq = decl_b(b, nm.f("%s.idx_kq", pfx), RAD_F8E4M3, { T, kIdxDim });
        w->idx_ks = decl_b(b, nm.f("%s.idx_ks", pfx), RAD_F32, { T, 1 });
        w->idx_gate = decl_b(b, nm.f("%s.idx_gate", pfx), RAD_F32, { TP, kHeads });
        w->scores = decl_b(b, nm.f("%s.scores", pfx), RAD_F32, { sc_rows, sc_cols });
        if (!w->slots)  w->slots  = decl_b(b, nm.f("%s.slots", pfx), RAD_I32, { TP, kMaxSel });
        if (!w->length) w->length = decl_b(b, nm.f("%s.length", pfx), RAD_I32, { TP });
        if (g.world > 1) {
            if (!w->slots_part) w->slots_part = decl_b(b, nm.f("%s.slots_part", pfx), RAD_I32, { part, kMaxSel });
            if (!w->len_part)   w->len_part   = decl_b(b, nm.f("%s.len_part", pfx), RAD_I32, { part });
            w->cu_split = decl_b(b, nm.f("%s.cu_split", pfx), RAD_I32, { g.max_seqs + 1 });
        }
        const int64_t chunk_tok = real_tok > 0 ? real_tok : T;
        const bool multi_chunk = chunk_tok > plane_rows(g) && g.max_seqs > 1;
        if (multi_chunk) {
            w->cu_step = decl_b(b, nm.f("%s.cu_step", pfx), RAD_I32, { 1 });
            w->cu_part = decl_b(b, nm.f("%s.cu_part", pfx), RAD_I32, { g.max_seqs + 1 });
        }

        const int64_t w_vdim = sp.out ? (kHeads * kVHead) / sp.aw : (kHeads * kVHead);

        w->lat_out = decl_b(b, nm.f("%s.lat_out", pfx), RAD_BF16, { T, local_heads * kLatent });
        w->v_out = decl_b(b, nm.f("%s.v_out", pfx), RAD_BF16, { T, local_heads * kVHead });
        if (!w->part)
            w->part = sp.heads ? decl_b(b, nm.f("%s.part", pfx), part_dt, { T, kVhaRank * kVHead })
                    : alias_w  ? decl_b(b, nm.f("%s.part", pfx), part_dt, { 1, kVhaRank * kVHead })
                               : 0;
        if (alias_w) {
            const int64_t lh1 = kHeads / sp.aw;
            w->q_b_1 = decl_b(b, nm.f("%s.q_b_1", pfx), RAD_BF16, { 1, lh1, kQHead });
            w->q_abs_1 = decl_b(b, nm.f("%s.q_abs_1", pfx), RAD_BF16, { 1, lh1 * kLatent });
            w->lat_out_1 = decl_b(b, nm.f("%s.lat_out_1", pfx), RAD_BF16, { 1, lh1 * kLatent });
            w->v_out_1 = decl_b(b, nm.f("%s.v_out_1", pfx), RAD_BF16, { 1, lh1 * kVHead });
            w->o_mix_1 = decl_b(b, nm.f("%s.o_mix_1", pfx), RAD_BF16, { 1, lh1 * kVHead });
            if (!w->q_b_1 || !w->q_abs_1 || !w->lat_out_1 || !w->v_out_1 || !w->o_mix_1)
                return RAD_E_INVAL;
        }
        w->gate = decl_b(b, nm.f("%s.gate", pfx), RAD_BF16, { T, w_vdim });
        std::snprintf(stem, sizeof stem, "%s.gated", pfx);
        RAD_ARCH_TRY(w->gated.declare_trunk(b, nm, g, stem, w_vdim));
        const bool skip_gx = skip_dead_x && w->gated.q8_fed && w->gated.q8_rot &&
                             rad_op_declared(b, "gate_had_quant_i8g") != 0;
        w->gated.x = skip_gx ? 0 : decl_b(b, nm.f("%s.gated", pfx), RAD_BF16, { T, w_vdim });
        const bool skip_omix = skip_gx && sp.heads && w->gated.g8 == 256 &&
                               local_heads * kVHead == w_vdim &&
                               rad_op_declared(b, "vha_finish_gate_had_quant_i8g") != 0;
        w->o_mix = skip_omix ? 0 : decl_b(b, nm.f("%s.o_mix", pfx), RAD_BF16,
                                          { T, sp.heads ? local_heads * kVHead : kHeads * kVHead });

        if (!w->q_a_raw || !w->c_q.x || !w->q_b || !w->q_abs ||
            !w->kv_lat_raw || !w->kv_mqa ||
            !w->idx_q_raw || !w->idx_qq || !w->idx_qs ||
            !w->idx_k_raw || !w->idx_k || !w->idx_kq || !w->idx_ks || !w->idx_gate ||
            !w->scores || !w->slots || !w->length ||
            (g.world > 1 && (!w->slots_part || !w->len_part || !w->cu_split)) ||
            (multi_chunk && (!w->cu_step || !w->cu_part)) ||
            !w->lat_out || !w->v_out || (!skip_omix && !w->o_mix) || !w->gate ||
            (!skip_gx && !w->gated.x) || ((sp.heads || alias_w) && !w->part))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt_attn, Caches* out_caches, bool calib_gated_out = false,
                int64_t real_tok = 0) {
        g = geom;
        w = wire;
        layer = l;
        calib_gated = calib_gated_out;
        if (!b || !ckpt_attn || !out_caches || g.n_embd != kEmbd || g.n_head != kHeads ||
            g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1)
            return RAD_E_INVAL;

        score_bounds(g, &score_cols, &score_rows);
        const auto wg = grp_layer(l);
        const int64_t T = g.max_tok;
        const Split sp = split_of(g);
        const bool rep_kv = sp.aw == g.world;
        attn_zero = g.attn_zero;
        head_sharded = sp.heads;
        head_alias = head_alias_ok(g);
        local_heads_1 = head_alias ? kHeads / sp.aw : kHeads;
        const bool i8_kv     = g.kv_dtype && !std::strcmp(g.kv_dtype, "i8");
        const char* kvd      = i8_kv ? "i8" : "bf16";
        const uint32_t kv_dt = i8_kv ? RAD_I8 : RAD_BF16;
        if (attn_zero) {
            if (!out_caches->latent) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = kv_dt;
                d.n_head_kv = 1;
                d.head_dim = (kLatent + kRope) / 2;
                out_caches->latent = rad_decl_kv_group(b, nm.f("kv_dsa_latent"), &d);
                if (!out_caches->latent) return RAD_E_INVAL;
                if (!rw(b, RAD_OP(b, "kv_store",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T),
                                             RAD_INT("head_dim", (kLatent + kRope) / 2),
                                             RAD_INT("n_head_kv", 1), RAD_INT("block_size", kKvBlock),
                                             RAD_STR("kv_dtype", kvd)),
                                  RAD_NOWEIGHTS),
                        {}, {}))
                    return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->latent));
            if (!out_caches->index) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = RAD_U8;
                d.n_head_kv = 1;
                d.head_dim = kIdxBytes / 2;
                out_caches->index = rad_decl_kv_group(b, nm.f("kv_dsa_index"), &d);
                if (!out_caches->index) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
                if (!rw(b, RAD_OP(b, "dsa_index_store",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                             RAD_INT("block_size", kKvBlock)),
                                  RAD_NOWEIGHTS),
                        {}, {}))
                    return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
            if (head_sharded || head_alias) {
                if (!w.part) return RAD_E_INVAL;
                const int64_t pt = head_sharded ? T : 1;
                const char* pdt = part_is_bf16(g) ? "bf16" : "f32";
                rad_op& rf = head_sharded ? op_fill : op_fill_1;
                rad_op& ra = head_sharded ? op_part_ar : op_part_ar_1;
                rf = rw(b, RAD_OP(b, "fill",
                                  RAD_PARAMS(RAD_RANGE("M", 1, pt),
                                             RAD_INT("n", kVhaRank * kVHead),
                                             RAD_STR("dtype", pdt)),
                                  RAD_NOWEIGHTS),
                        {}, { w.part });
                ra = rw(b, RAD_OP(b, "all_reduce",
                                  RAD_PARAMS(RAD_INT("world_size", g.world),
                                             RAD_RANGE("numel", kVhaRank * kVHead,
                                                       pt * kVhaRank * kVHead),
                                             RAD_STR("dtype", pdt),
                                             RAD_INT("exact", g.wire_exact ? 1 : 0),
                                             RAD_INT("min_bytes", g.wire_min_bytes)),
                                  RAD_NOWEIGHTS),
                        { w.part }, { w.part });
                if (!rf || !ra) return RAD_E_INVAL;
            }
            caches = *out_caches;
            return RAD_OK;
        }
        const bool no_gx = w.gated.q8_fed && w.gated.q8_rot && !calib_gated &&
                           rad_op_declared(b, "gate_had_quant_i8g") != 0;
        const bool no_omix = no_gx && head_sharded && w.gated.g8 == 256 &&
                             rad_op_declared(b, "vha_finish_gate_had_quant_i8g") != 0;
        if (!w.in.x || !w.out || !w.q_a_raw || !w.c_q.x || !w.q_b || !w.q_abs ||
            !w.kv_lat_raw || !w.kv_mqa || !w.idx_q_raw ||
            !w.idx_qq || !w.idx_qs || !w.idx_k_raw || !w.idx_k || !w.idx_kq ||
            !w.idx_ks || !w.idx_gate || !w.scores || !w.slots || !w.length || !w.lat_out ||
            !w.v_out || (!no_omix && !w.o_mix) || !w.gate || (!no_gx && !w.gated.x) ||
            (w.o_mix && w.v_out == w.o_mix) ||
            ((head_sharded || head_alias) && !w.part) ||
            (head_alias && (!w.q_b_1 || !w.q_abs_1 || !w.lat_out_1 || !w.v_out_1 || !w.o_mix_1)))
            return RAD_E_INVAL;
        const bool out_sharded = sp.out;
        if (out_sharded && ((kHeads * kVHead) % sp.aw != 0)) return RAD_E_UNSUPPORTED;
        v_dim = out_sharded ? (kHeads * kVHead) / sp.aw : (kHeads * kVHead);
        v_off = out_sharded ? (int64_t)g.attn_rank * v_dim : 0;

        /* 1. Query path: q_a -> q_a_layernorm -> quant -> q_b -> GPT-J plain RoPE [192,256). */
        RAD_ARCH_TRY(q_a.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), kQLora, kEmbd,
                                 RAD_SHARD_NONE, wg, { nm.ckpt("%s.q_a_proj.weight", ckpt_attn) },
                                 w.in, w.q_a_raw));
        const char* qa_nm = nm.f("blk.%d.attn_q_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, qa_nm, nm.ckpt("%s.q_a_layernorm.weight", ckpt_attn)));
        w_qa_norm = decl_w(b, qa_nm, RAD_F32, { kQLora }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_qa_norm) return RAD_E_INVAL;
        RAD_ARCH_TRY(qa_nq.declare(b, g, w_qa_norm, w.q_a_raw, w.c_q, kQLora));
        const int head_shard_row = head_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        local_heads = head_sharded ? kHeads / sp.aw : kHeads;
        const int64_t local_qdim = local_heads * kQHead;
        const int64_t q_lo = head_sharded ? (int64_t)g.attn_rank * local_qdim : 0;
        const int64_t q_hi = head_sharded ? q_lo + local_qdim : 0;
        const int64_t lo_w = head_alias ? 2 : 1;
        if (head_alias) q_b.min_rows = 2;
        RAD_ARCH_TRY(q_b.declare(b, nm, g, nm.f("blk.%d.attn_q_b", l), local_qdim, kQLora,
                                 head_shard_row, wg, { nm.ckpt("%s.q_b_proj.weight", ckpt_attn) },
                                 w.c_q, w.q_b, 0, {}, q_lo, q_hi));
        op_q_rope = rw(b, decl_plain_rope(b, T, kQHead, local_heads, "gptj", kRope, kNope, lo_w),
                       { w.q_b }, { w.q_b });
        if (!op_q_rope) return RAD_E_INVAL;
        if (head_alias) {
            const int64_t q1_dim = local_heads_1 * kQHead;
            const int64_t q1_lo = (int64_t)g.attn_rank * q1_dim;
            RAD_ARCH_TRY(q_b_1.declare_alias(b, nm, g, nm.f("blk.%d.attn_q_b_1", l), q_b, q1_dim,
                                             q1_lo, RAD_SHARD_ROW, wg, w.c_q, w.q_b_1, 1, 1, q1_lo,
                                             q1_lo + q1_dim));
            op_q_rope_1 = rw(b, decl_plain_rope(b, 1, kQHead, local_heads_1, "gptj", kRope, kNope),
                             { w.q_b_1 }, { w.q_b_1 });
            if (!op_q_rope_1) return RAD_E_INVAL;
        }

        /* 2. KV-a split ([0,512) IQ8R latent, [512,576) BF16 rope piece) directly into kv_mqa. */
        const char* kva_src = nm.ckpt("%s.kv_a_proj_with_mqa.weight", ckpt_attn);
        const char* kva_lat_wn = nm.f("blk.%d.attn_kv_a_lat.weight", l);
        const char* kva_rope_wn = nm.f("blk.%d.attn_kv_a_rope.weight", l);
        RAD_ARCH_TRY(map_rows(b, kva_lat_wn, { { kva_src, 0, kLatent } }));
        RAD_ARCH_TRY(map_rows(b, kva_rope_wn, { { kva_src, kLatent, kRope } }));
        kv_a_lat.mapped = true;
        RAD_ARCH_TRY(kv_a_lat.declare(b, nm, g, nm.f("blk.%d.attn_kv_a_lat", l), kLatent, kEmbd,
                                      RAD_SHARD_NONE, wg, { kva_src }, w.in, w.kv_lat_raw));
        const bool multi_ok = []() {
            const char* e = std::getenv("RADIANCE_ERNIE_MULTI_GEMM");
            return !(e && e[0] == '0');
        }();
        if (multi_ok && w.in.q8_fed && w.in.q8_rot && w.in.g8 == RAD_I8_GROUP_WIDE &&
            q_a.i8_rot && !q_a.iqr && !q_a.op_q && !q_a.viewed &&
            kv_a_lat.i8_rot && !kv_a_lat.iqr && !kv_a_lat.op_q && !kv_a_lat.viewed &&
            rad_op_declared(b, "gemm_nt_q_multi")) {
            const int64_t m_hi = std::min<int64_t>(T, multi_max_m());
            const rad_op o = RAD_OP_OPT(
                b, "gemm_nt_q_multi",
                RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", kEmbd),
                           RAD_INT("group", RAD_I8_GROUP_WIDE), RAD_STR("dtype", "i8a8h"),
                           RAD_INT("N0", kQLora), RAD_INT("N1", kLatent),
                           RAD_INT("src0", 0), RAD_INT("src1", 0)),
                RAD_WEIGHTS(q_a.w, q_a.ws, kv_a_lat.w, kv_a_lat.ws));
            if (o && rad_op_resolved(b, o))
                op_qkv_multi = rw(b, o, { w.in.q8, w.in.s8 }, { w.q_a_raw, w.kv_lat_raw });
        }
        Geom bg = g;
        bg.w_bf16 = true;
        kv_a_rope.mapped = true;
        RAD_ARCH_TRY(kv_a_rope.declare(b, nm, bg, nm.f("blk.%d.attn_kv_a_rope", l), kRope, kEmbd,
                                       RAD_SHARD_NONE, wg, { kva_src }, w.in, w.kv_mqa));

        const char* kva_norm_nm = nm.f("blk.%d.attn_kv_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kva_norm_nm, nm.ckpt("%s.kv_a_layernorm.weight", ckpt_attn)));
        w_kva_norm = decl_w(b, kva_norm_nm, RAD_F32, { kLatent }, RAD_ACCESS_PER_TOKEN,
                            RAD_SHARD_NONE, wg);
        if (!w_kva_norm) return RAD_E_INVAL;
        op_kva_norm = rw(b,
                         RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kLatent),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_kva_norm)),
                         { w.kv_lat_raw }, { w.kv_mqa });
        op_k_rope = rw(b, decl_plain_rope(b, T, kRope, 1, "gptj", kRope, 0),
                       { w.kv_mqa }, { w.kv_mqa });
        if (!op_kva_norm || !op_k_rope)
            return RAD_E_INVAL;

        if (!out_caches->latent) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = kv_dt;
            d.n_head_kv = 1;
            d.head_dim = (kLatent + kRope) / 2; /* row 576 = 2 * 288 */
            out_caches->latent = rad_decl_kv_group(b, nm.f("kv_dsa_latent"), &d);
            if (!out_caches->latent) return RAD_E_INVAL;
            if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->latent));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->latent));
        op_kv_store = rw(b,
                         RAD_OP(b, "kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, T),
                                           RAD_INT("head_dim", (kLatent + kRope) / 2),
                                           RAD_INT("n_head_kv", 1),
                                           RAD_INT("block_size", kKvBlock),
                                           RAD_STR("kv_dtype", kvd)),
                                RAD_NOWEIGHTS),
                         { w.kv_mqa }, {});
        if (!op_kv_store || rad_kv_block_size(b, out_caches->latent) != kKvBlock)
            return RAD_E_INVAL;

        /* 3. Indexer: replicated over all 64 heads (dsa_token_score reduces over all heads into
         * a single score plane before top-k selection). */
        RAD_ARCH_TRY(idx_wq_b.declare(
            b, nm, g, nm.f("blk.%d.attn_idx_wq_b", l), kHeads * kIdxDim, kQLora, RAD_SHARD_NONE,
            wg, { nm.ckpt("%s.core_attention.indexer.wq_b.weight", ckpt_attn) }, w.c_q, w.idx_q_raw));
        op_idx_q_rope = rw(b, decl_plain_rope(b, T, kIdxDim, kHeads, "neox", kRope, 0),
                           { w.idx_q_raw }, { w.idx_q_raw });
        op_idx_qq = rw(b,
                       RAD_OP(b, "dsa_query",
                              RAD_PARAMS(RAD_RANGE("M", 1, T * kHeads), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { w.idx_q_raw }, { w.idx_qq, w.idx_qs });

        RAD_ARCH_TRY(idx_wk.declare(
            b, nm, bg, nm.f("blk.%d.attn_idx_wk", l), kIdxDim, kEmbd, RAD_SHARD_NONE, wg,
            { nm.ckpt("%s.core_attention.indexer.wk.weight", ckpt_attn) }, w.in, w.idx_k_raw));
        const char* knw_nm = nm.f("blk.%d.attn_idx_knorm.weight", l);
        const char* knb_nm = nm.f("blk.%d.attn_idx_knorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, knw_nm, nm.ckpt("%s.core_attention.indexer.k_norm.weight", ckpt_attn)));
        RAD_ARCH_TRY(map_copy(b, knb_nm, nm.ckpt("%s.core_attention.indexer.k_norm.bias", ckpt_attn)));
        w_knorm_w = decl_w(b, knw_nm, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_knorm_b = decl_w(b, knb_nm, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_knorm_w || !w_knorm_b) return RAD_E_INVAL;
        op_idx_knorm = rw(b,
                          RAD_OP(b, "layernorm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                            RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(w_knorm_w, w_knorm_b)),
                          { w.idx_k_raw }, { w.idx_k });
        op_idx_k_rope = rw(b, decl_plain_rope(b, T, kIdxDim, 1, "neox", kRope, 0),
                           { w.idx_k }, { w.idx_k });
        op_idx_kq = rw(b,
                       RAD_OP(b, "dsa_query",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { w.idx_k }, { w.idx_kq, w.idx_ks });

        if (!out_caches->index) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_U8;
            d.n_head_kv = 1;
            d.head_dim = kIdxBytes / 2; /* 132 B row = 2 * 66 U8 */
            out_caches->index = rad_decl_kv_group(b, nm.f("kv_dsa_index"), &d);
            if (!out_caches->index) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
            if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->index));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
        op_idx_store = rw(b,
                          RAD_OP(b, "dsa_index_store",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                            RAD_INT("block_size", kKvBlock)),
                                 RAD_NOWEIGHTS),
                          { w.idx_kq, w.idx_ks }, {});
        if (!op_idx_store || rad_kv_block_size(b, out_caches->index) != kKvBlock)
            return RAD_E_INVAL;

        const char* gate_nm = nm.f("blk.%d.attn_idx_weights.weight", l);
        RAD_ARCH_TRY(map_copy(
            b, gate_nm, nm.ckpt("%s.core_attention.indexer.weights_proj.weight", ckpt_attn)));
        w_idx_gate = decl_w(b, gate_nm, RAD_BF16, { kHeads, kEmbd }, RAD_ACCESS_PER_TOKEN,
                            RAD_SHARD_NONE, wg);
        if (!w_idx_gate) return RAD_E_INVAL;
        op_idx_gate = rw(b,
                         RAD_OP(b, "gemm_nt_f32",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", kHeads),
                                           RAD_INT("K", kEmbd), RAD_STR("dtype", "bf16"),
                                           RAD_STR("w_dtype", "bf16")),
                                RAD_WEIGHTS(w_idx_gate)),
                         { w.in.x }, { w.idx_gate });
        const int64_t p_rows = plane_rows(g);
        const int64_t chunk_tok = real_tok > 0 ? real_tok : T;
        const bool multi_chunk = chunk_tok > p_rows && g.max_seqs > 1;
        if (multi_chunk) {
            if (!w.cu_step || !w.cu_part) return RAD_E_INVAL;
            op_cu_fill = rw(b,
                            RAD_OP(b, "fill",
                                   RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                              RAD_STR("dtype", "i32"),
                                              RAD_F64("value", -(double)p_rows)),
                                   RAD_NOWEIGHTS),
                            {}, { w.cu_step });
            op_cu_add0 = rw(b,
                            RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                              RAD_STR("dtype", "i32")),
                                   RAD_NOWEIGHTS),
                            { w.cu_step }, { w.cu_part });
            op_cu_add = rw(b,
                           RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                             RAD_STR("dtype", "i32")),
                                  RAD_NOWEIGHTS),
                           { w.cu_part, w.cu_step }, { w.cu_part });
            if (!op_cu_fill || !op_cu_add0 || !op_cu_add) return RAD_E_INVAL;
        }
        op_score = rw(b,
                      RAD_OP(b, "dsa_token_score",
                             RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("n", kIdxDim),
                                        RAD_INT("heads", kHeads), RAD_INT("window", kWin),
                                        RAD_INT("block_size", kKvBlock),
                                        RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                             RAD_NOWEIGHTS),
                      { w.idx_qq, w.idx_qs, w.idx_gate }, { w.scores });
        op_select = rw(b,
                       RAD_OP(b, "dsa_token_select",
                              RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("topk", kTopk),
                                         RAD_INT("window", kWin), RAD_INT("block_size", kKvBlock),
                                         RAD_INT("seqs", g.max_seqs)),
                              RAD_NOWEIGHTS),
                       { w.scores }, { w.slots, w.length });
        if (multi_chunk) {
            if (op_score) RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(w.cu_part)));
            if (op_select) RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.cu_part)));
        }
        if (g.world > 1 && w.slots_part && w.len_part && w.cu_split) {
            const int64_t part = split_part_rows(T, g.world);
            const int64_t part_sc = std::min(part, score_rows);
            op_score_part =
                rw(b,
                   RAD_OP(b, "dsa_token_score",
                          RAD_PARAMS(RAD_RANGE("M", 1, part_sc), RAD_INT("n", kIdxDim),
                                     RAD_INT("heads", kHeads), RAD_INT("window", kWin),
                                     RAD_INT("block_size", kKvBlock),
                                     RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3"),
                                     RAD_INT("row_part", g.rank)),
                          RAD_NOWEIGHTS),
                   { w.idx_qq, w.idx_qs, w.idx_gate }, { w.scores, w.cu_split });
            op_select_part =
                rw(b,
                   RAD_OP(b, "dsa_token_select",
                          RAD_PARAMS(RAD_RANGE("M", 1, part_sc), RAD_INT("topk", kTopk),
                                     RAD_INT("window", kWin), RAD_INT("block_size", kKvBlock),
                                     RAD_INT("seqs", g.max_seqs)),
                          RAD_NOWEIGHTS),
                   { w.scores, w.cu_split }, { w.slots_part, w.len_part });
            op_gather_slots =
                rw(b,
                   RAD_OP(b, "all_gather",
                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                     RAD_RANGE("numel", 4 * kMaxSel, part * kMaxSel),
                                     RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                   { w.slots_part }, { w.slots });
            op_gather_len =
                rw(b,
                   RAD_OP(b, "all_gather",
                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                     RAD_RANGE("numel", 4, part),
                                     RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                   { w.len_part }, { w.length });
            if (!op_score_part || !op_select_part || !op_gather_slots || !op_gather_len)
                return RAD_E_INVAL;
        }
        if (!op_idx_q_rope || !op_idx_qq || !op_idx_knorm || !op_idx_k_rope ||
            !op_idx_kq || !op_idx_gate || !op_score || !op_select)
            return RAD_E_INVAL;

        /* 4. Absorbed MLA + mla_attn_sparse (bf16 softmax_offset sink) + expand + vha_postmix. */
        const char* kvb_nm = nm.f("blk.%d.attn_kv_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, kvb_nm, nm.ckpt("%s.kv_b_proj.weight", ckpt_attn)));
        const int64_t head0 = head_sharded ? (int64_t)g.attn_rank * local_heads : 0;
        const int64_t head1 = head0 + local_heads;
        w_kv_b = decl_w(b, kvb_nm, RAD_BF16, { local_heads * kKvBStride, kLatent },
                        RAD_ACCESS_PER_TOKEN, head_shard_row, wg);
        if (head_sharded)
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_kv_b, head0 * kKvBStride,
                                               head1 * kKvBStride));
        const char* sink_nm = nm.f("blk.%d.attn_sink.weight", l);
        RAD_ARCH_TRY(map_copy(b, sink_nm, nm.ckpt("%s.core_attention.softmax_offset", ckpt_attn)));
        w_sink = decl_w(b, sink_nm, RAD_BF16, { local_heads }, RAD_ACCESS_PER_TOKEN,
                        head_shard_row, wg);
        if (head_sharded) RAD_ARCH_TRY(rad_weight_shard_span(b, w_sink, head0, head1));
        const char* u_nm = nm.f("blk.%d.attn_vha_u.weight", l);
        const char* v_nm = nm.f("blk.%d.attn_vha_v.weight", l);
        RAD_ARCH_TRY(map_copy(b, u_nm, nm.ckpt("%s.vha_postmix_U", ckpt_attn)));
        RAD_ARCH_TRY(map_copy(b, v_nm, nm.ckpt("%s.vha_postmix_V", ckpt_attn)));
        w_u = decl_w(b, u_nm, RAD_BF16, { local_heads, kVhaRank }, RAD_ACCESS_PER_TOKEN,
                     head_shard_row, wg);
        if (head_sharded) RAD_ARCH_TRY(rad_weight_shard_span(b, w_u, head0, head1));
        w_v = decl_w(b, v_nm, RAD_BF16, { local_heads, kVhaRank }, RAD_ACCESS_PER_TOKEN,
                     head_shard_row, wg);
        if (head_sharded) RAD_ARCH_TRY(rad_weight_shard_span(b, w_v, head0, head1));
        if (!w_kv_b || !w_sink || !w_u || !w_v) return RAD_E_INVAL;

        op_absorb = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads),
                                         RAD_INT("head_dim", kNope), RAD_INT("latent_dim", kLatent),
                                         RAD_STR("mode", "absorb"), RAD_STR("dtype", "bf16"),
                                         RAD_INT("w_stride", kKvBStride), RAD_INT("w_offset", 0)),
                              RAD_WEIGHTS(w_kv_b)),
                       { w.q_b }, { w.q_abs });
        /* Keep score inputs live across the chunked score/select loop (T > score_rows). */
        if (op_absorb) {
            RAD_ARCH_TRY(rad_op_reads(b, op_absorb, RAD_BUFS(w.idx_qq, w.idx_qs, w.idx_gate)));
            if (multi_chunk)
                RAD_ARCH_TRY(rad_op_reads(b, op_absorb, RAD_BUFS(w.cu_step, w.cu_part)));
        }
        op_attn = rw(b,
                     RAD_OP(b, "mla_attn_sparse",
                            RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads),
                                       RAD_INT("latent_dim", kLatent), RAD_INT("rope_dim", kRope),
                                       RAD_INT("block_size", kKvBlock),
                                       RAD_F64("scale", 1.0 / 16.0), RAD_STR("dtype", "bf16"),
                                       RAD_STR("kv_dtype", kvd)),
                            RAD_WEIGHTS(w_sink)),
                     { w.q_abs, w.q_b, w.slots, w.length }, { w.lat_out });
        op_expand = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads),
                                         RAD_INT("head_dim", kVHead), RAD_INT("latent_dim", kLatent),
                                         RAD_STR("mode", "expand"), RAD_STR("dtype", "bf16"),
                                         RAD_INT("w_stride", kKvBStride),
                                         RAD_INT("w_offset", kNope)),
                              RAD_WEIGHTS(w_kv_b)),
                       { w.lat_out }, { w.v_out });
        if (head_sharded) {
            const char* pdt = part_is_bf16(g) ? "bf16" : "f32";
            op_vha_partial = rw(b,
                                RAD_OP(b, "vha_postmix_partial",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                  RAD_INT("heads", local_heads),
                                                  RAD_INT("head_dim", kVHead),
                                                  RAD_INT("rank", kVhaRank),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(w_u)),
                                { w.v_out }, { w.part });
            op_part_ar = rw(b, RAD_OP(b, "all_reduce",
                                      RAD_PARAMS(RAD_INT("world_size", g.world),
                                                 RAD_RANGE("numel", kVhaRank * kVHead,
                                                           T * kVhaRank * kVHead),
                                                 RAD_STR("dtype", pdt),
                                                 RAD_INT("exact", g.wire_exact ? 1 : 0),
                                                 RAD_INT("min_bytes", g.wire_min_bytes)),
                                      RAD_NOWEIGHTS),
                              { w.part }, { w.part });
            if (ar_overlap > 0) {
                op_part_ar_ov = rw(b, RAD_OP(b, "all_reduce",
                                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                                        RAD_RANGE("numel", kVhaRank * kVHead,
                                                                  T * kVhaRank * kVHead),
                                                        RAD_STR("dtype", pdt),
                                                        RAD_INT("exact", g.wire_exact ? 1 : 0),
                                                        RAD_INT("min_bytes", g.wire_min_bytes),
                                                        RAD_INT("overlap", ar_overlap)),
                                             RAD_NOWEIGHTS),
                                     { w.part }, { w.part });
                if (!op_part_ar_ov) return RAD_E_INVAL;
            }
            if (w.o_mix) {
                op_vha_finish = rw(b,
                                   RAD_OP(b, "vha_postmix_finish",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                     RAD_INT("heads", local_heads),
                                                     RAD_INT("head_dim", kVHead),
                                                     RAD_INT("rank", kVhaRank),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_WEIGHTS(w_v)),
                                   { w.v_out, w.part }, { w.o_mix });
            }
        } else {
            op_vha = rw(b,
                        RAD_OP(b, "vha_postmix",
                               RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads),
                                          RAD_INT("head_dim", kVHead), RAD_INT("rank", kVhaRank),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_u, w_v)),
                        { w.v_out }, { w.o_mix });
        }
        if (head_alias) {
            const int64_t h1_lo = (int64_t)g.attn_rank * local_heads_1;
            const int64_t h1_hi = h1_lo + local_heads_1;
            w_kv_b_1 = decl_w_alias(b, w_kv_b, nm.f("blk.%d.attn_kv_b_1.weight", l), RAD_BF16,
                                    { local_heads_1 * kKvBStride, kLatent }, RAD_ACCESS_PER_TOKEN,
                                    RAD_SHARD_ROW, wg, h1_lo * kKvBStride);
            w_sink_1 = decl_w_alias(b, w_sink, nm.f("blk.%d.attn_sink_1.weight", l), RAD_BF16,
                                    { local_heads_1 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, wg, h1_lo);
            w_u_1 = decl_w_alias(b, w_u, nm.f("blk.%d.attn_vha_u_1.weight", l), RAD_BF16,
                                 { local_heads_1, kVhaRank }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                                 wg, h1_lo);
            w_v_1 = decl_w_alias(b, w_v, nm.f("blk.%d.attn_vha_v_1.weight", l), RAD_BF16,
                                 { local_heads_1, kVhaRank }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                                 wg, h1_lo);
            if (!w_kv_b_1 || !w_sink_1 || !w_u_1 || !w_v_1) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_kv_b_1, h1_lo * kKvBStride, h1_hi * kKvBStride));
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_sink_1, h1_lo, h1_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_u_1, h1_lo, h1_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_v_1, h1_lo, h1_hi));
            op_absorb_1 = rw(b,
                             RAD_OP(b, "mla_project",
                                    RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1),
                                               RAD_INT("head_dim", kNope), RAD_INT("latent_dim", kLatent),
                                               RAD_STR("mode", "absorb"), RAD_STR("dtype", "bf16"),
                                               RAD_INT("w_stride", kKvBStride), RAD_INT("w_offset", 0)),
                                    RAD_WEIGHTS(w_kv_b_1)),
                             { w.q_b_1 }, { w.q_abs_1 });
            if (op_absorb_1)
                RAD_ARCH_TRY(rad_op_reads(b, op_absorb_1, RAD_BUFS(w.idx_qq, w.idx_qs, w.idx_gate)));
            op_attn_1 = rw(b,
                           RAD_OP(b, "mla_attn_sparse",
                                  RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1),
                                             RAD_INT("latent_dim", kLatent), RAD_INT("rope_dim", kRope),
                                             RAD_INT("block_size", kKvBlock),
                                             RAD_F64("scale", 1.0 / 16.0), RAD_STR("dtype", "bf16"),
                                             RAD_STR("kv_dtype", kvd)),
                                  RAD_WEIGHTS(w_sink_1)),
                           { w.q_abs_1, w.q_b_1, w.slots, w.length }, { w.lat_out_1 });
            op_expand_1 = rw(b,
                             RAD_OP(b, "mla_project",
                                    RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1),
                                               RAD_INT("head_dim", kVHead), RAD_INT("latent_dim", kLatent),
                                               RAD_STR("mode", "expand"), RAD_STR("dtype", "bf16"),
                                               RAD_INT("w_stride", kKvBStride),
                                               RAD_INT("w_offset", kNope)),
                                    RAD_WEIGHTS(w_kv_b_1)),
                             { w.lat_out_1 }, { w.v_out_1 });
            const char* pdt1 = part_is_bf16(g) ? "bf16" : "f32";
            op_vha_partial_1 = rw(b,
                                  RAD_OP(b, "vha_postmix_partial",
                                         RAD_PARAMS(RAD_RANGE("M", 1, 1),
                                                    RAD_INT("heads", local_heads_1),
                                                    RAD_INT("head_dim", kVHead),
                                                    RAD_INT("rank", kVhaRank),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_WEIGHTS(w_u_1)),
                                  { w.v_out_1 }, { w.part });
            op_part_ar_1 = rw(b, RAD_OP(b, "all_reduce",
                                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                                   RAD_RANGE("numel", kVhaRank * kVHead,
                                                             kVhaRank * kVHead),
                                                   RAD_STR("dtype", pdt1),
                                                   RAD_INT("exact", g.wire_exact ? 1 : 0),
                                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                                        RAD_NOWEIGHTS),
                              { w.part }, { w.part });
            op_vha_finish_1 = rw(b,
                                 RAD_OP(b, "vha_postmix_finish",
                                        RAD_PARAMS(RAD_RANGE("M", 1, 1),
                                                   RAD_INT("heads", local_heads_1),
                                                   RAD_INT("head_dim", kVHead),
                                                   RAD_INT("rank", kVhaRank),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(w_v_1)),
                                 { w.v_out_1, w.part }, { w.o_mix_1 });
            if (!op_absorb_1 || !op_attn_1 || !op_expand_1 || !op_vha_partial_1 || !op_part_ar_1 ||
                !op_vha_finish_1)
                return RAD_E_INVAL;
        }

        /* 5. Output gate + act_mul sigmoid + had_quant_act_i8g + o_proj (head-sharded when attn_world < world or attn_shard). */
        const int out_shard_row = out_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int out_shard_col = out_sharded ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const int64_t v_hi = out_sharded ? v_off + v_dim : 0;
        RAD_ARCH_TRY(gate_proj.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), v_dim,
                                       kQLora, out_shard_row, wg,
                                       { nm.ckpt("%s.gate_proj.weight", ckpt_attn) },
                                       w.c_q, w.gate, 0, {}, v_off, v_hi));
        const bool use_gate_hq = w.gated.q8_fed && w.gated.q8_rot &&
                                 rad_op_declared(b, "gate_had_quant_i8g") != 0;
        if (use_gate_hq) {
            auto decl_gq = [&](int64_t lo, int64_t hi, rad_buf mix) {
                return calib_gated
                    ? rw(b,
                         RAD_OP(b, "gate_had_quant_i8g",
                                RAD_PARAMS(RAD_RANGE("M", lo, hi), RAD_INT("n", v_dim),
                                           RAD_INT("group", w.gated.g8), RAD_STR("dtype", "bf16"),
                                           RAD_STR("act", "sigmoid")),
                                RAD_NOWEIGHTS),
                         { w.gate, mix }, { w.gated.cq(), w.gated.cs(), w.gated.x })
                    : rw(b,
                         RAD_OP(b, "gate_had_quant_i8g",
                                RAD_PARAMS(RAD_RANGE("M", lo, hi), RAD_INT("n", v_dim),
                                           RAD_INT("group", w.gated.g8), RAD_STR("dtype", "bf16"),
                                           RAD_STR("act", "sigmoid")),
                                RAD_NOWEIGHTS),
                         { w.gate, mix }, { w.gated.cq(), w.gated.cs() });
            };
            if (w.o_mix) op_gate_hq = decl_gq(lo_w, T, w.o_mix);
            if (head_alias) {
                op_gate_hq_1 = decl_gq(1, 1, w.o_mix_1);
                if (!op_gate_hq_1) return RAD_E_INVAL;
            }
            if (!calib_gated && w.gated.g8 == 256 && rad_op_declared(b, "vha_finish_gate_had_quant_i8g") != 0) {
                if (head_sharded && local_heads * kVHead == v_dim) {
                    const RadParam ps[] = {
                        RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads), RAD_INT("head_dim", kVHead),
                        RAD_INT("rank", kVhaRank), RAD_INT("group", 256), RAD_STR("dtype", "bf16")
                    };
                    rad_op h = rad_decl_op_optional(b, "vha_finish_gate_had_quant_i8g", ps, 6, &w_v, 1);
                    if (h && rad_op_resolved(b, h))
                        op_vha_finish_gate_hq = rw(b, h, { w.v_out, w.part, w.gate },
                                                   { w.gated.cq(), w.gated.cs() });
                }
                if (head_alias && local_heads_1 * kVHead == v_dim) {
                    const RadParam ps1[] = {
                        RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1), RAD_INT("head_dim", kVHead),
                        RAD_INT("rank", kVhaRank), RAD_INT("group", 256), RAD_STR("dtype", "bf16")
                    };
                    rad_op h1 = rad_decl_op_optional(b, "vha_finish_gate_had_quant_i8g", ps1, 6, &w_v_1, 1);
                    if (h1 && rad_op_resolved(b, h1))
                        op_vha_finish_gate_hq_1 = rw(b, h1, { w.v_out_1, w.part, w.gate },
                                                     { w.gated.cq(), w.gated.cs() });
                }
            }
        } else {
            op_act_mul = rw(b,
                            RAD_OP(b, "act_mul",
                                   RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("n", v_dim),
                                              RAD_STR("act", "sigmoid"), RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                            { w.gate, w.o_mix }, { w.gated.x });
            if (head_alias) {
                op_act_mul_1 = rw(b,
                                  RAD_OP(b, "act_mul",
                                         RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", v_dim),
                                                    RAD_STR("act", "sigmoid"),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                                  { w.gate, w.o_mix_1 }, { w.gated.x });
                if (!op_act_mul_1) return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(gated_quant.declare(b, g, w.gated, v_dim));
        }
        RAD_ARCH_TRY(o_proj.declare(b, nm, g, nm.f("blk.%d.attn_output", l), kEmbd,
                                    v_dim, out_shard_col, wg,
                                    { nm.ckpt("%s.o_proj.weight", ckpt_attn) }, w.gated, w.out,
                                    0, {}, v_off, v_hi));
        if (!op_absorb || !op_attn || !op_expand ||
            (use_gate_hq ? (w.o_mix ? !op_gate_hq : !op_vha_finish_gate_hq) : !op_act_mul))
            return RAD_E_INVAL;
        if (head_sharded ? (!op_vha_partial || !op_part_ar || (w.o_mix ? !op_vha_finish : !op_vha_finish_gate_hq))
                         : !op_vha)
            return RAD_E_INVAL;
        /* Keep lane-1 gather and head/tail deep_pipe slices non-aliasing in per-layer plans. */
        {
            rad_buf pre_keep[12];
            int n_pre = 0;
            pre_keep[n_pre++] = w.q_a_raw;
            pre_keep[n_pre++] = w.kv_lat_raw;
            pre_keep[n_pre++] = w.kv_mqa;
            pre_keep[n_pre++] = w.idx_q_raw;
            pre_keep[n_pre++] = w.idx_k_raw;
            pre_keep[n_pre++] = w.idx_k;
            pre_keep[n_pre++] = w.idx_kq;
            pre_keep[n_pre++] = w.idx_ks;
            if (op_gather_slots && w.slots_part && w.len_part) {
                pre_keep[n_pre++] = w.slots_part;
                pre_keep[n_pre++] = w.len_part;
            }
            RAD_ARCH_TRY(rad_op_reads(b, op_absorb, pre_keep, n_pre));
        }
        if (op_vha_partial) {
            const rad_buf mla_keep[] = { w.q_b, w.q_abs, w.slots, w.length, w.lat_out };
            RAD_ARCH_TRY(rad_op_reads(b, op_vha_partial, mla_keep, 5));
        }
        if (o_proj.op) {
            rad_buf post_keep[8];
            int n_post = 0;
            if (w.c_q.x)    post_keep[n_post++] = w.c_q.x;
            if (w.c_q.cq()) post_keep[n_post++] = w.c_q.cq();
            if (w.c_q.cs()) post_keep[n_post++] = w.c_q.cs();
            if (w.gate)     post_keep[n_post++] = w.gate;
            if (w.v_out)    post_keep[n_post++] = w.v_out;
            if (w.part)     post_keep[n_post++] = w.part;
            if (n_post > 0) RAD_ARCH_TRY(rad_op_reads(b, o_proj.op, post_keep, n_post));
        }
        if (ar_overlap > 0) {
            for (rad_buf v : { w.part, w.slots_part, w.len_part, w.slots, w.length })
                if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        }

        caches = *out_caches;
        return RAD_OK;
    }

    void step(RadCtx* ctx, const RadBatch* batch) const {
        if (attn_zero) {
            if (!ctx || !batch || batch->n_tok < 1) return;
            const int64_t T = batch->n_tok;
            const bool use_alias = T == 1 && head_alias;
            if (!op_part_ar && !(use_alias && op_part_ar_1)) return;
            RAD_ISSUE_N(ctx, use_alias ? op_fill_1 : op_fill, T, brows(w.part, T));
            RAD_ISSUE_N(ctx, use_alias ? op_part_ar_1 : op_part_ar,
                        T * kVhaRank * kVHead, brows(w.part, T), RAD_NONE);
            return;
        }
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        const auto* lb = kv_batch(batch, caches.latent);
        const auto* ib = kv_batch(batch, caches.index);
        if (!lb || !ib || !lb->slot_mapping || !ib->slot_mapping || !lb->block_table ||
            !ib->block_table || ib->block_table_pitch < 1 || lb->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "ernie_dsa: missing latent/index KV batch or sequence bounds");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "ernie_dsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }
        const bool use_alias = T == 1 && head_alias;
        const rad_buf qb_b = use_alias ? w.q_b_1 : w.q_b;
        const rad_buf qabs_b = use_alias ? w.q_abs_1 : w.q_abs;
        const rad_buf lat_b = use_alias ? w.lat_out_1 : w.lat_out;
        const rad_buf vout_b = use_alias ? w.v_out_1 : w.v_out;
        const rad_buf omix_b = use_alias ? w.o_mix_1 : w.o_mix;

        /* 1. Query path (strided q_b views serve q_nope [0,192) and q_pe [192,256) directly). */
        const bool qkv_fused = op_qkv_multi && T <= multi_max_m();
        if (qkv_fused) {
            RAD_ISSUE_N(ctx, op_qkv_multi, T,
                        brows(w.in.q8, T), brows(w.in.s8, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(q_a.w), RAD_W(q_a.ws),
                        RAD_W(kv_a_lat.w), RAD_W(kv_a_lat.ws),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.q_a_raw, T), brows(w.kv_lat_raw, T),
                        RAD_NONE, RAD_NONE, RAD_NONE);
        } else {
            q_a.step(ctx, w.in, w.q_a_raw, T);
        }
        qa_nq.step(ctx, T, w_qa_norm, w.q_a_raw, w.c_q);
        (use_alias ? q_b_1 : q_b).step(ctx, w.c_q, qb_b, T);
        RAD_ISSUE_N(ctx, use_alias ? op_q_rope_1 : op_q_rope, T, brows(qb_b, T),
                    rope_pos1(batch, T));

        /* 2. KV-a split + norm + RoPE directly into kv_mqa, then store into latent KV. */
        if (!qkv_fused) kv_a_lat.step(ctx, w.in, w.kv_lat_raw, T);
        if (kv_a_rope.bf16 || kv_a_rope.ggml)
            RAD_ISSUE_N(ctx, kv_a_rope.op, T, brows(w.in.x, T), RAD_W(kv_a_rope.w),
                        bcol(w.kv_mqa, kLatent, kRope, T));
        else {
            rad_step_fail(ctx, "ernie_dsa: kv_a_rope must be bf16");
            return;
        }
        RAD_ISSUE_N(ctx, op_kva_norm, T, brows(w.kv_lat_raw, T), RAD_W(w_kva_norm),
                    bcol(w.kv_mqa, 0, kLatent, T));
        RAD_ISSUE_N(ctx, op_k_rope, T, bcol(w.kv_mqa, kLatent, kRope, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_kv_store, T,
                    bcol(w.kv_mqa, 0, (kLatent + kRope) / 2, T),
                    bcol(w.kv_mqa, (kLatent + kRope) / 2, (kLatent + kRope) / 2, T),
                    praw(lb->slot_mapping, RAD_I32, T),
                    kv_cache(caches.latent, layer));

        /* 3. Indexer keys & queries (NeoX RoPE [0,64) BEFORE dsa_query), store, score, select. */
        idx_wk.step(ctx, w.in, w.idx_k_raw, T);
        RAD_ISSUE_N(ctx, op_idx_knorm, T, brows(w.idx_k_raw, T), RAD_W(w_knorm_w),
                    RAD_W(w_knorm_b), brows(w.idx_k, T));
        RAD_ISSUE_N(ctx, op_idx_k_rope, T, brows(w.idx_k, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_idx_kq, T, brows(w.idx_k, T), brows(w.idx_kq, T),
                    brows(w.idx_ks, T));
        RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.idx_kq, T), brows(w.idx_ks, T),
                    praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));

        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool takes_all = ((int64_t)batch->max_ctx_len + T) <= (kTopk + kWin);
        const int64_t R_sp = g.world > 1 ? split_part_rows(T, g.world) : 0;
        const bool do_split = !takes_all && op_gather_slots && GlmTp::splits(T, g.world) &&
                              (S == 1 || (R_sp <= score_rows && g.world * R_sp == T));

        if (takes_all) {
            /* Every row's history fits inside topk + window: dsa_token_select never reads scores,
             * so skip the query projection, RoPE, FP8 quantiser, head gate and score GEMM. */
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T), brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_select, rn, RAD_NONE,
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        } else if (do_split) {
            /* Row-split the 64-head indexer query, scoring and top-k selection across TP ranks,
             * then all-gather only the compact [T, kMaxSel] slot table and [T] lengths. */
            const int64_t r0 = (int64_t)g.rank * R_sp;
            const int64_t rn = std::max<int64_t>(0, std::min<int64_t>(R_sp, T - r0));
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            if (rn > 0) {
                idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T, r0, rn);
                RAD_ISSUE_N(ctx, op_idx_q_rope, rn,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            praw(pos_src + r0, RAD_I32, rn));
                RAD_ISSUE_N(ctx, op_idx_qq, rn * kHeads,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                            brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1));
                RAD_ISSUE_N(ctx, op_idx_gate, rn,
                            brow_slice(w.in.x, r0, rn, kEmbd), RAD_W(w_idx_gate),
                            brow_slice(w.idx_gate, r0, rn, kHeads));
                if (S > 1) {
                    RAD_ISSUE_N(ctx, op_score_part, R_sp,
                                brows(w.idx_qq, T * kHeads),
                                brows(w.idx_qs, T * kHeads),
                                brows(w.idx_gate, T),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1),
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                brows(w.cu_split, S + 1));
                    RAD_ISSUE_N(ctx, op_select_part, R_sp,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, R_sp),
                                brows(w.cu_split, S + 1),
                                brows(w.slots_part, R_sp),
                                brows(w.len_part, R_sp));
                } else {
                    for (int64_t sub = 0; sub < rn; sub += score_rows) {
                        const int64_t sn = std::min(score_rows, rn - sub);
                        const int64_t row_at = r0 + sub;
                        RAD_ISSUE_N(ctx, op_score, sn,
                                    brow_slice(w.idx_qq, row_at * kHeads, sn * kHeads, kIdxDim),
                                    brow_slice(w.idx_qs, row_at * kHeads, sn * kHeads, 1),
                                    brow_slice(w.idx_gate, row_at, sn, kHeads),
                                    kv_cache(caches.index, layer),
                                    praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    RAD_NONE);
                        RAD_ISSUE_N(ctx, op_select_part, sn,
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    brow_slice(w.slots_part, sub, sn, kMaxSel),
                                    brow_slice(w.len_part, sub, sn, 1));
                    }
                }
            }
            RAD_ISSUE_N(ctx, op_gather_slots, R_sp * kMaxSel, brows(w.slots_part, R_sp),
                        brows(w.slots, g.world * R_sp));
            RAD_ISSUE_N(ctx, op_gather_len, R_sp, brows(w.len_part, R_sp),
                        brows(w.length, g.world * R_sp));
        } else {
            idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T);
            RAD_ISSUE_N(ctx, op_idx_q_rope, T, brows(w.idx_q_raw, T), rope_pos1(batch, T));
            RAD_ISSUE_N(ctx, op_idx_qq, T * kHeads, brows(w.idx_q_raw, T),
                        brows(w.idx_qq, T * kHeads), brows(w.idx_qs, T * kHeads));
            RAD_ISSUE_N(ctx, op_idx_gate, T, brows(w.in.x, T), RAD_W(w_idx_gate),
                        brows(w.idx_gate, T));
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_score, T,
                            brows(w.idx_qq, T * kHeads),
                            brows(w.idx_qs, T * kHeads),
                            brows(w.idx_gate, T),
                            kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, T,
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T),
                            brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_score, rn,
                                brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                                brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1),
                                brow_slice(w.idx_gate, r0, rn, kHeads),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                RAD_NONE);
                    RAD_ISSUE_N(ctx, op_select, rn,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        }

        /* 4. Absorbed MLA + sparse attention + expand + VHA + gate + o_proj. */
        RAD_ISSUE_N(ctx, use_alias ? op_absorb_1 : op_absorb, T, bcol(qb_b, 0, kNope, T),
                    RAD_W(use_alias ? w_kv_b_1 : w_kv_b), brows(qabs_b, T));
        RAD_ISSUE_N(ctx, use_alias ? op_attn_1 : op_attn, T,
                    brows(qabs_b, T), bcol(qb_b, kNope, kRope, T), kv_cache(caches.latent, layer),
                    brows(w.slots, T), brows(w.length, T),
                    RAD_W(use_alias ? w_sink_1 : w_sink), brows(lat_b, T));
        RAD_ISSUE_N(ctx, use_alias ? op_expand_1 : op_expand, T, brows(lat_b, T),
                    RAD_W(use_alias ? w_kv_b_1 : w_kv_b), brows(vout_b, T));
        bool gate_hq_done = false;
        if (use_alias || op_vha_partial) {
            RAD_ISSUE_N(ctx, use_alias ? op_vha_partial_1 : op_vha_partial, T, brows(vout_b, T),
                        RAD_W(use_alias ? w_u_1 : w_u), brows(w.part, T));
            RAD_ISSUE_N(ctx, use_alias ? op_part_ar_1 : op_part_ar,
                        T * kVhaRank * kVHead, brows(w.part, T), RAD_NONE);
            const rad_op vf_ghq = use_alias ? op_vha_finish_gate_hq_1 : op_vha_finish_gate_hq;
            if (vf_ghq) {
                gate_proj.step(ctx, w.c_q, w.gate, T);
                RAD_ISSUE_N(ctx, vf_ghq, T, brows(vout_b, T), RAD_W(use_alias ? w_v_1 : w_v),
                            brows(w.part, T), brows(w.gate, T),
                            brows(w.gated.cq(), T), brows(w.gated.cs(), T));
                gate_hq_done = true;
            } else {
                RAD_ISSUE_N(ctx, use_alias ? op_vha_finish_1 : op_vha_finish, T, brows(vout_b, T),
                            RAD_W(use_alias ? w_v_1 : w_v), brows(w.part, T), brows(omix_b, T));
            }
        } else {
            RAD_ISSUE_N(ctx, op_vha, T, brows(vout_b, T), RAD_W(w_u), RAD_W(w_v), brows(omix_b, T));
        }
        if (!gate_hq_done) {
            gate_proj.step(ctx, w.c_q, w.gate, T);
            if (op_gate_hq) {
                const rad_op gq = use_alias ? op_gate_hq_1 : op_gate_hq;
                const RadOperand mix = (use_alias || head_sharded) ? brows(omix_b, T)
                                                                   : bcol(omix_b, v_off, v_dim, T);
                if (calib_gated)
                    RAD_ISSUE_N(ctx, gq, T, brows(w.gate, T), mix, brows(w.gated.cq(), T),
                                brows(w.gated.cs(), T), brows(w.gated.x, T));
                else
                    RAD_ISSUE_N(ctx, gq, T, brows(w.gate, T), mix, brows(w.gated.cq(), T),
                                brows(w.gated.cs(), T));
            } else {
                if (use_alias)
                    RAD_ISSUE_N(ctx, op_act_mul_1, T, brows(w.gate, T), brows(omix_b, T),
                                brows(w.gated.x, T));
                else
                    RAD_ISSUE_N(ctx, op_act_mul, T, brows(w.gate, T),
                                head_sharded ? brows(omix_b, T) : bcol(omix_b, v_off, v_dim, T),
                                brows(w.gated.x, T));
                gated_quant.step(ctx, T);
            }
        }
        o_proj.step(ctx, w.gated, w.out, T);
    }

    /* Pipelined prefill stages (head/tail VHA partial + all_reduce overlapped beside next slice). */
    void step_pre_vha(RadCtx* ctx, const RadBatch* batch, bool lane1 = false) const {
        if (attn_zero) {
            if (head_sharded && op_fill) {
                RAD_ISSUE_N(ctx, op_fill, batch ? batch->n_tok : 1, brows(w.part, batch ? batch->n_tok : 1));
            } else if (head_alias && op_fill_1) {
                RAD_ISSUE_N(ctx, op_fill_1, 1, brows(w.part, 1));
            }
            return;
        }
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const auto* lb = kv_batch(batch, caches.latent);
        const auto* ib = kv_batch(batch, caches.index);
        if (!lb || !ib || !lb->slot_mapping || !ib->slot_mapping || !lb->block_table ||
            !ib->block_table || ib->block_table_pitch < 1 || lb->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "ernie_dsa: missing latent/index KV batch or sequence bounds");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "ernie_dsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }
        if (op_qkv_multi && T <= multi_max_m()) {
            RAD_ISSUE_N(ctx, op_qkv_multi, T,
                        brows(w.in.q8, T), brows(w.in.s8, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(q_a.w), RAD_W(q_a.ws),
                        RAD_W(kv_a_lat.w), RAD_W(kv_a_lat.ws),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.q_a_raw, T), brows(w.kv_lat_raw, T),
                        RAD_NONE, RAD_NONE, RAD_NONE);
        } else {
            q_a.step(ctx, w.in, w.q_a_raw, T);
            kv_a_lat.step(ctx, w.in, w.kv_lat_raw, T);
        }
        qa_nq.step(ctx, T, w_qa_norm, w.q_a_raw, w.c_q);
        q_b.step(ctx, w.c_q, w.q_b, T);
        RAD_ISSUE_N(ctx, op_q_rope, T, brows(w.q_b, T), rope_pos1(batch, T));

        if (kv_a_rope.bf16 || kv_a_rope.ggml)
            RAD_ISSUE_N(ctx, kv_a_rope.op, T, brows(w.in.x, T), RAD_W(kv_a_rope.w),
                        bcol(w.kv_mqa, kLatent, kRope, T));
        else {
            rad_step_fail(ctx, "ernie_dsa: kv_a_rope must be bf16");
            return;
        }
        RAD_ISSUE_N(ctx, op_kva_norm, T, brows(w.kv_lat_raw, T), RAD_W(w_kva_norm),
                    bcol(w.kv_mqa, 0, kLatent, T));
        RAD_ISSUE_N(ctx, op_k_rope, T, bcol(w.kv_mqa, kLatent, kRope, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_kv_store, T,
                    bcol(w.kv_mqa, 0, (kLatent + kRope) / 2, T),
                    bcol(w.kv_mqa, (kLatent + kRope) / 2, (kLatent + kRope) / 2, T),
                    praw(lb->slot_mapping, RAD_I32, T),
                    kv_cache(caches.latent, layer));

        idx_wk.step(ctx, w.in, w.idx_k_raw, T);
        RAD_ISSUE_N(ctx, op_idx_knorm, T, brows(w.idx_k_raw, T), RAD_W(w_knorm_w),
                    RAD_W(w_knorm_b), brows(w.idx_k, T));
        RAD_ISSUE_N(ctx, op_idx_k_rope, T, brows(w.idx_k, T), rope_pos1(batch, T));
        RAD_ISSUE_N(ctx, op_idx_kq, T, brows(w.idx_k, T), brows(w.idx_kq, T), brows(w.idx_ks, T));
        RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.idx_kq, T), brows(w.idx_ks, T),
                    praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));

        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool takes_all = ((int64_t)batch->max_ctx_len + T) <= (kTopk + kWin);
        const int64_t R_sp = g.world > 1 ? split_part_rows(T, g.world) : 0;
        const bool do_split = !takes_all && op_gather_slots && GlmTp::splits(T, g.world) &&
                              (S == 1 || (R_sp <= score_rows && g.world * R_sp == T));
        bool gather_pending = false;

        if (takes_all) {
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T), brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_select, rn, RAD_NONE,
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        } else if (do_split) {
            const int64_t r0 = (int64_t)g.rank * R_sp;
            const int64_t rn = std::max<int64_t>(0, std::min<int64_t>(R_sp, T - r0));
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            if (rn > 0) {
                idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T, r0, rn);
                RAD_ISSUE_N(ctx, op_idx_q_rope, rn,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            praw(pos_src + r0, RAD_I32, rn));
                RAD_ISSUE_N(ctx, op_idx_qq, rn * kHeads,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                            brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1));
                RAD_ISSUE_N(ctx, op_idx_gate, rn,
                            brow_slice(w.in.x, r0, rn, kEmbd), RAD_W(w_idx_gate),
                            brow_slice(w.idx_gate, r0, rn, kHeads));
                if (S > 1) {
                    RAD_ISSUE_N(ctx, op_score_part, R_sp,
                                brows(w.idx_qq, T * kHeads),
                                brows(w.idx_qs, T * kHeads),
                                brows(w.idx_gate, T),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1),
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                brows(w.cu_split, S + 1));
                    RAD_ISSUE_N(ctx, op_select_part, R_sp,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, R_sp),
                                brows(w.cu_split, S + 1),
                                brows(w.slots_part, R_sp),
                                brows(w.len_part, R_sp));
                } else {
                    for (int64_t sub = 0; sub < rn; sub += score_rows) {
                        const int64_t sn = std::min(score_rows, rn - sub);
                        const int64_t row_at = r0 + sub;
                        RAD_ISSUE_N(ctx, op_score, sn,
                                    brow_slice(w.idx_qq, row_at * kHeads, sn * kHeads, kIdxDim),
                                    brow_slice(w.idx_qs, row_at * kHeads, sn * kHeads, 1),
                                    brow_slice(w.idx_gate, row_at, sn, kHeads),
                                    kv_cache(caches.index, layer),
                                    praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    RAD_NONE);
                        RAD_ISSUE_N(ctx, op_select_part, sn,
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    brow_slice(w.slots_part, sub, sn, kMaxSel),
                                    brow_slice(w.len_part, sub, sn, 1));
                    }
                }
            }
            if (lane1) {
                rad_lane(ctx, 1);
                rad_lane_join(ctx, 0, 1);
                RAD_ISSUE_N(ctx, op_gather_slots, R_sp * kMaxSel, brows(w.slots_part, R_sp),
                            brows(w.slots, g.world * R_sp));
                RAD_ISSUE_N(ctx, op_gather_len, R_sp, brows(w.len_part, R_sp),
                            brows(w.length, g.world * R_sp));
                rad_lane(ctx, 0);
                gather_pending = true;
            } else {
                RAD_ISSUE_N(ctx, op_gather_slots, R_sp * kMaxSel, brows(w.slots_part, R_sp),
                            brows(w.slots, g.world * R_sp));
                RAD_ISSUE_N(ctx, op_gather_len, R_sp, brows(w.len_part, R_sp),
                            brows(w.length, g.world * R_sp));
            }
        } else {
            idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T);
            RAD_ISSUE_N(ctx, op_idx_q_rope, T, brows(w.idx_q_raw, T), rope_pos1(batch, T));
            RAD_ISSUE_N(ctx, op_idx_qq, T * kHeads, brows(w.idx_q_raw, T),
                        brows(w.idx_qq, T * kHeads), brows(w.idx_qs, T * kHeads));
            RAD_ISSUE_N(ctx, op_idx_gate, T, brows(w.in.x, T), RAD_W(w_idx_gate),
                        brows(w.idx_gate, T));
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_score, T,
                            brows(w.idx_qq, T * kHeads),
                            brows(w.idx_qs, T * kHeads),
                            brows(w.idx_gate, T),
                            kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, T,
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T),
                            brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_score, rn,
                                brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                                brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1),
                                brow_slice(w.idx_gate, r0, rn, kHeads),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                RAD_NONE);
                    RAD_ISSUE_N(ctx, op_select, rn,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        }

        /* op_absorb reads only w.q_b (no dependency on slots/length), so it overlaps with
         * lane-1 all_gather of slots_part/len_part when gather_pending is true. */
        RAD_ISSUE_N(ctx, op_absorb, T, bcol(w.q_b, 0, kNope, T), RAD_W(w_kv_b), brows(w.q_abs, T));
        if (gather_pending) rad_lane_join(ctx, 1, 0);
        RAD_ISSUE_N(ctx, op_attn, T,
                    brows(w.q_abs, T), bcol(w.q_b, kNope, kRope, T), kv_cache(caches.latent, layer),
                    brows(w.slots, T), brows(w.length, T), RAD_W(w_sink), brows(w.lat_out, T));
        RAD_ISSUE_N(ctx, op_expand, T, brows(w.lat_out, T), RAD_W(w_kv_b), brows(w.v_out, T));
    }

    void step_pre_proj(RadCtx* ctx, const RadBatch* batch, int64_t r0, int64_t rn) const {
        if (attn_zero || !ctx || !batch || rn < 1) return;
        const int64_t T = batch->n_tok;
        const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
        q_a.step(ctx, w.in, w.q_a_raw, T, r0, rn, r0);
        qa_nq.step(ctx, T, w_qa_norm, w.q_a_raw, w.c_q, r0, rn);
        q_b.step(ctx, w.c_q, w.q_b, T, r0, rn, r0);
        RAD_ISSUE_N(ctx, op_q_rope, rn, brow_slice(w.q_b, r0, rn, local_heads * kQHead),
                    praw(pos_src + r0, RAD_I32, rn));

        kv_a_lat.step(ctx, w.in, w.kv_lat_raw, T, r0, rn, r0);
        if (kv_a_rope.bf16 || kv_a_rope.ggml)
            RAD_ISSUE_N(ctx, kv_a_rope.op, rn, brow_slice(w.in.x, r0, rn, kEmbd),
                        RAD_W(kv_a_rope.w),
                        bcol_at(w.kv_mqa, r0, kLatent + kRope, kLatent, kRope, rn));
        else {
            rad_step_fail(ctx, "ernie_dsa: kv_a_rope must be bf16");
            return;
        }
        RAD_ISSUE_N(ctx, op_kva_norm, rn, brow_slice(w.kv_lat_raw, r0, rn, kLatent),
                    RAD_W(w_kva_norm), bcol_at(w.kv_mqa, r0, kLatent + kRope, 0, kLatent, rn));
        RAD_ISSUE_N(ctx, op_k_rope, rn,
                    bcol_at(w.kv_mqa, r0, kLatent + kRope, kLatent, kRope, rn),
                    praw(pos_src + r0, RAD_I32, rn));

        idx_wk.step(ctx, w.in, w.idx_k_raw, T, r0, rn, r0);
        RAD_ISSUE_N(ctx, op_idx_knorm, rn, brow_slice(w.idx_k_raw, r0, rn, kIdxDim),
                    RAD_W(w_knorm_w), RAD_W(w_knorm_b), brow_slice(w.idx_k, r0, rn, kIdxDim));
        RAD_ISSUE_N(ctx, op_idx_k_rope, rn, brow_slice(w.idx_k, r0, rn, kIdxDim),
                    praw(pos_src + r0, RAD_I32, rn));
        RAD_ISSUE_N(ctx, op_idx_kq, rn, brow_slice(w.idx_k, r0, rn, kIdxDim),
                    brow_slice(w.idx_kq, r0, rn, kIdxDim), brow_slice(w.idx_ks, r0, rn, 1));
    }

    void step_pre_index(RadCtx* ctx, const RadBatch* batch, bool lane1 = false) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        const auto* lb = kv_batch(batch, caches.latent);
        const auto* ib = kv_batch(batch, caches.index);
        if (!lb || !ib || !lb->slot_mapping || !ib->slot_mapping || !lb->block_table ||
            !ib->block_table || ib->block_table_pitch < 1 || lb->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "ernie_dsa: missing latent/index KV batch or sequence bounds");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "ernie_dsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }
        RAD_ISSUE_N(ctx, op_kv_store, T,
                    bcol(w.kv_mqa, 0, (kLatent + kRope) / 2, T),
                    bcol(w.kv_mqa, (kLatent + kRope) / 2, (kLatent + kRope) / 2, T),
                    praw(lb->slot_mapping, RAD_I32, T),
                    kv_cache(caches.latent, layer));
        RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.idx_kq, T), brows(w.idx_ks, T),
                    praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));

        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        const bool takes_all = ((int64_t)batch->max_ctx_len + T) <= (kTopk + kWin);
        const int64_t R_sp = g.world > 1 ? split_part_rows(T, g.world) : 0;
        const bool do_split = !takes_all && op_gather_slots && GlmTp::splits(T, g.world) &&
                              (S == 1 || (R_sp <= score_rows && g.world * R_sp == T));
        bool gather_pending = false;

        if (takes_all) {
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T), brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_select, rn, RAD_NONE,
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        } else if (do_split) {
            const int64_t r0 = (int64_t)g.rank * R_sp;
            const int64_t rn = std::max<int64_t>(0, std::min<int64_t>(R_sp, T - r0));
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            if (rn > 0) {
                idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T, r0, rn);
                RAD_ISSUE_N(ctx, op_idx_q_rope, rn,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            praw(pos_src + r0, RAD_I32, rn));
                RAD_ISSUE_N(ctx, op_idx_qq, rn * kHeads,
                            brow_slice(w.idx_q_raw, r0, rn, kHeads * kIdxDim),
                            brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                            brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1));
                RAD_ISSUE_N(ctx, op_idx_gate, rn,
                            brow_slice(w.in.x, r0, rn, kEmbd), RAD_W(w_idx_gate),
                            brow_slice(w.idx_gate, r0, rn, kHeads));
                if (S > 1) {
                    RAD_ISSUE_N(ctx, op_score_part, R_sp,
                                brows(w.idx_qq, T * kHeads),
                                brows(w.idx_qs, T * kHeads),
                                brows(w.idx_gate, T),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1),
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                brows(w.cu_split, S + 1));
                    RAD_ISSUE_N(ctx, op_select_part, R_sp,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, R_sp),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, R_sp),
                                brows(w.cu_split, S + 1),
                                brows(w.slots_part, R_sp),
                                brows(w.len_part, R_sp));
                } else {
                    for (int64_t sub = 0; sub < rn; sub += score_rows) {
                        const int64_t sn = std::min(score_rows, rn - sub);
                        const int64_t row_at = r0 + sub;
                        RAD_ISSUE_N(ctx, op_score, sn,
                                    brow_slice(w.idx_qq, row_at * kHeads, sn * kHeads, kIdxDim),
                                    brow_slice(w.idx_qs, row_at * kHeads, sn * kHeads, 1),
                                    brow_slice(w.idx_gate, row_at, sn, kHeads),
                                    kv_cache(caches.index, layer),
                                    praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    RAD_NONE);
                        RAD_ISSUE_N(ctx, op_select_part, sn,
                                    bcol_at(w.scores, 0, score_cols, 0, live_cols, sn),
                                    praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                    praw(batch->positions + row_at, RAD_I32, sn),
                                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    brow_slice(w.slots_part, sub, sn, kMaxSel),
                                    brow_slice(w.len_part, sub, sn, 1));
                    }
                }
            }
            if (lane1) {
                rad_lane(ctx, 1);
                rad_lane_join(ctx, 0, 1);
                RAD_ISSUE_N(ctx, op_gather_slots, R_sp * kMaxSel, brows(w.slots_part, R_sp),
                            brows(w.slots, g.world * R_sp));
                RAD_ISSUE_N(ctx, op_gather_len, R_sp, brows(w.len_part, R_sp),
                            brows(w.length, g.world * R_sp));
                rad_lane(ctx, 0);
                gather_pending = true;
            } else {
                RAD_ISSUE_N(ctx, op_gather_slots, R_sp * kMaxSel, brows(w.slots_part, R_sp),
                            brows(w.slots, g.world * R_sp));
                RAD_ISSUE_N(ctx, op_gather_len, R_sp, brows(w.len_part, R_sp),
                            brows(w.length, g.world * R_sp));
            }
        } else {
            idx_wq_b.step(ctx, w.c_q, w.idx_q_raw, T);
            RAD_ISSUE_N(ctx, op_idx_q_rope, T, brows(w.idx_q_raw, T), rope_pos1(batch, T));
            RAD_ISSUE_N(ctx, op_idx_qq, T * kHeads, brows(w.idx_q_raw, T),
                        brows(w.idx_qq, T * kHeads), brows(w.idx_qs, T * kHeads));
            RAD_ISSUE_N(ctx, op_idx_gate, T, brows(w.in.x, T), RAD_W(w_idx_gate),
                        brows(w.idx_gate, T));
            if (T <= score_rows) {
                RAD_ISSUE_N(ctx, op_score, T,
                            brows(w.idx_qq, T * kHeads),
                            brows(w.idx_qs, T * kHeads),
                            brows(w.idx_gate, T),
                            kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, T,
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                            praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.slots, T),
                            brows(w.length, T));
            } else {
                if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                    const int64_t rn = std::min(score_rows, T - r0);
                    if (S > 1 && r0 > 0) {
                        const bool first_shift = (r0 == score_rows);
                        const RadOperand cu_src = first_shift
                            ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                            : brows(w.cu_part, S + 1);
                        RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                    brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                    }
                    const RadOperand cu_opd = (S > 1 && r0 > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    RAD_ISSUE_N(ctx, op_score, rn,
                                brow_slice(w.idx_qq, r0 * kHeads, rn * kHeads, kIdxDim),
                                brow_slice(w.idx_qs, r0 * kHeads, rn * kHeads, 1),
                                brow_slice(w.idx_gate, r0, rn, kHeads),
                                kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                RAD_NONE);
                    RAD_ISSUE_N(ctx, op_select, rn,
                                bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                                praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch),
                                praw(batch->positions + r0, RAD_I32, rn),
                                cu_opd,
                                brow_slice(w.slots, r0, rn, kMaxSel),
                                brow_slice(w.length, r0, rn, 1));
                }
            }
        }
        RAD_ISSUE_N(ctx, op_absorb, T, bcol(w.q_b, 0, kNope, T), RAD_W(w_kv_b), brows(w.q_abs, T));
        if (gather_pending) rad_lane_join(ctx, 1, 0);
    }

    void step_mla_slice(RadCtx* ctx, int64_t r0, int64_t rn) const {
        if (attn_zero || !ctx || rn < 1) return;
        RAD_ISSUE_N(ctx, op_attn, rn,
                    brow_slice(w.q_abs, r0, rn, local_heads * kLatent),
                    bcol_at(w.q_b, r0, local_heads * kQHead, kNope, kRope, rn),
                    kv_cache(caches.latent, layer),
                    brow_slice(w.slots, r0, rn, kMaxSel),
                    brow_slice(w.length, r0, rn, 1),
                    RAD_W(w_sink),
                    brow_slice(w.lat_out, r0, rn, local_heads * kLatent));
        RAD_ISSUE_N(ctx, op_expand, rn,
                    brow_slice(w.lat_out, r0, rn, local_heads * kLatent),
                    RAD_W(w_kv_b),
                    brow_slice(w.v_out, r0, rn, local_heads * kVHead));
    }

    void step_vha_partial(RadCtx* ctx, int64_t r0, int64_t rn) const {
        if (!op_vha_partial) return;
        RAD_ISSUE_N(ctx, op_vha_partial, rn,
                    brow_slice(w.v_out, r0, rn, local_heads * kVHead),
                    RAD_W(w_u),
                    brow_slice(w.part, r0, rn, kVhaRank * kVHead));
    }

    void issue_part_ar(RadCtx* ctx, int64_t r0, int64_t rn, bool beside = true) const {
        if (!op_part_ar) return;
        RAD_ISSUE_N(ctx, beside && op_part_ar_ov ? op_part_ar_ov : op_part_ar,
                    rn * kVhaRank * kVHead,
                    brow_slice(w.part, r0, rn, kVhaRank * kVHead), RAD_NONE);
    }

    void step_gate(RadCtx* ctx, int64_t T) const {
        gate_proj.step(ctx, w.c_q, w.gate, T);
    }

    void step_post_vha(RadCtx* ctx, int64_t T, int64_t r0, int64_t rn) const {
        bool gate_hq_done = false;
        if (op_vha_partial) {
            if (op_vha_finish_gate_hq) {
                RAD_ISSUE_N(ctx, op_vha_finish_gate_hq, rn,
                            brow_slice(w.v_out, r0, rn, local_heads * kVHead),
                            RAD_W(w_v),
                            brow_slice(w.part, r0, rn, kVhaRank * kVHead),
                            brow_slice(w.gate, r0, rn, v_dim),
                            brows(w.gated.cq(), rn), brows(w.gated.cs(), rn));
                gate_hq_done = true;
            } else {
                RAD_ISSUE_N(ctx, op_vha_finish, rn,
                            brow_slice(w.v_out, r0, rn, local_heads * kVHead),
                            RAD_W(w_v),
                            brow_slice(w.part, r0, rn, kVhaRank * kVHead),
                            brows(w.o_mix, rn));
            }
        } else {
            RAD_ISSUE_N(ctx, op_vha, rn,
                        brow_slice(w.v_out, r0, rn, local_heads * kVHead),
                        RAD_W(w_u), RAD_W(w_v), brows(w.o_mix, rn));
        }
        if (!gate_hq_done) {
            if (op_gate_hq) {
                const RadOperand mix = head_sharded ? brows(w.o_mix, rn)
                                                    : bcol(w.o_mix, v_off, v_dim, rn);
                if (calib_gated)
                    RAD_ISSUE_N(ctx, op_gate_hq, rn, brow_slice(w.gate, r0, rn, v_dim), mix,
                                brows(w.gated.cq(), rn), brows(w.gated.cs(), rn), brows(w.gated.x, rn));
                else
                    RAD_ISSUE_N(ctx, op_gate_hq, rn, brow_slice(w.gate, r0, rn, v_dim), mix,
                                brows(w.gated.cq(), rn), brows(w.gated.cs(), rn));
            } else {
                RAD_ISSUE_N(ctx, op_act_mul, rn, brow_slice(w.gate, r0, rn, v_dim),
                            head_sharded ? brows(w.o_mix, rn) : bcol(w.o_mix, v_off, v_dim, rn),
                            brows(w.gated.x, rn));
                gated_quant.step(ctx, rn);
            }
        }
        o_proj.step(ctx, w.gated, w.out, T, 0, rn, r0);
    }
};

} // namespace arch
} // namespace rad
#endif
