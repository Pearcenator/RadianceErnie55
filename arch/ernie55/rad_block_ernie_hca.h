/* rad_block_ernie_hca.h -- ERNIE-5.5 Hierarchical Context Attention (HCA) block.
 *
 * Replicated on every rank (all 64 heads), IQ8R trunk linears (rotated int8 at group 256):
 *   q_down IQ8R -> q_layernorm -> had_quant_act_i8g (256) -> q_up IQ8R -> weightless per-head RMSNorm (512)
 *   -> GPT-J YaRN RoPE on [448, 512)
 *   kv_proj IQ8R -> kv_layernorm -> GPT-J YaRN RoPE on [448, 512) -> raw RAD_KV_WINDOW (bf16)
 *   compressor bf16 [wkv | wgate] -> qsa_work -> hca_compress -> comp RAD_KV_FULL -> qsa_tail_store
 *   -> hca_attn (raw_used rebased window + sink) -> inverse GPT-J YaRN RoPE -> vha_postmix
 *   -> 8-group had_quant_act_i8g + wo_a IQ8R * sigmoid(gate_proj(c_q)) -> had_quant_act_i8g -> o_proj IQ8R
 *
 * Config::block is the bundled DSpark drafter's stage attention (rad_block_ernie_dspark.h): no
 * compressor (ratio 0), and `hca_attn`'s anchor form, in which every row of a block sees the
 * window behind the block's first row and the whole block, over a RAD_KV_WINDOW group the caller
 * declares. store_kv() is the raw KV path alone, which the drafter's context pass runs over its
 * projected trunk features.
 */
#ifndef RAD_BLOCK_ERNIE_HCA_H
#define RAD_BLOCK_ERNIE_HCA_H

#include <arch/rad_arch.h>
#include <arch/rad_glm_tp.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace rad {
namespace arch {

struct ErnieHca {
    static constexpr int64_t kEmbd = 4096;
    static constexpr int64_t kHeads = 64;
    static constexpr int64_t kHeadDim = 512;
    static constexpr int64_t kRopeDim = 64;
    static constexpr int64_t kRopeOff = 448;
    static constexpr int64_t kQLora = 1024;
    static constexpr int64_t kQDim = kHeads * kHeadDim; /* 32768 */
    static constexpr int64_t kOGroups = 8;
    static constexpr int64_t kOGroupIn = kQDim / kOGroups;  /* 4096 */
    static constexpr int64_t kOGroupOut = 1024;             /* 8 * 128 */
    static constexpr int64_t kODim = kOGroups * kOGroupOut; /* 8192 */
    static constexpr int64_t kVhaRank = 16;
    static constexpr int64_t kRawBlock = 16;

    struct Config {
        int64_t ratio = 128;
        int64_t window = 128;
        double  theta = 160000.0;
        bool    yarn = true;
        /* A block drafter's stage (ratio 0 only): hca_attn's `anchor` form over the window group,
         * read through its own seqused. Off, ratio 0 is causal sliding-window `hca_attn`. */
        bool    block = false;
        /* History calibration on a block drafter stage: context() already populated kv.raw, so
         * step() skips store_kv() and attends causally (ratio 0, anchor 0) over those keys. */
        bool    calib_skip_kv_store = false;
        /* Keep gated.x populated alongside quantized codes when activation calibration records it. */
        bool    calib_gated = false;
    };

    struct Wire {
        ActQ    in{};
        rad_buf out = 0;

        /* Shared scratch across the 37 HCA layers. */
        rad_buf q_a_raw = 0;
        ActQ    c_q{};
        rad_buf q_raw = 0, q = 0;
        rad_buf kv_tmp = 0, k_raw = 0;
        rad_buf comp_kg = 0, stage = 0, page = 0, bpos = 0, nc = 0;
        rad_buf cq_q_part = 0, cq_s_part = 0, k_raw_part = 0, comp_kg_part = 0;
        rad_buf attn_out = 0;
        rad_buf o_mix = 0;   /* full-width: the sharded finish writes this rank's head range into it */
        rad_buf part = 0;    /* the f32 slab the attention ranks sum before the finish; only
                                under the head-sharded attention world */
        rad_buf q_raw_1 = 0, q_1 = 0, attn_out_1 = 0, o_mix_1 = 0; /* M == 1 head-aliased scratch */
        rad_buf gate = 0;
        ActQ    o_mix_act{};
        rad_buf wo_tmp = 0;
        ActQ    gated{};
    };

    struct Caches {
        rad_kvgroup raw = 0, comp = 0, state = 0;
    };

    Geom    g{};
    Config  c{};
    Wire    w{};
    Caches  caches{};
    int     layer = 0;
    int64_t max_work = 0;
    int64_t ring_cap = 0;
    bool    attn_zero = false;
    bool    head_sharded = false;
    bool    head_alias = false;
    int     og_base = 0;
    int     og_count = (int)kOGroups;
    int64_t local_qdim = kQDim;
    int64_t local_odim = kODim;
    int64_t local_heads = kHeads;
    int64_t local_heads_1 = kHeads;

    struct Split {
        int  aw = 1;
        bool heads = false;
        bool out = false;
    };
    static Split split_of(const Geom& g) {
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        const bool heads = g.attn_shard != 0 && aw > 1 && kHeads % aw == 0 && kOGroups % aw == 0;
        const bool out = (aw > 1 && aw < g.world) || heads;
        return { aw, heads, out };
    }
    /* When whole attention weights are loaded (`!sp.heads`) under an attention split (`sp.out`,
     * e.g. TP3 with --shard-attn off), alias the head projections for M == 1 single-row decode. */
    /* When whole attention weights are loaded (`!sp.heads`) under an attention split (`sp.out`,
     * e.g. TP3 with --shard-attn off), alias the head projections for M == 1 single-row decode.
     * Off under --deterministic so M == 1 decode and M > 1 verify keep identical reduction order. */
    static bool head_alias_ok(const Geom& g, bool block = false) {
        const Split sp = split_of(g);
        return !block && !sp.heads && sp.out && sp.aw > 1 &&
               kHeads % sp.aw == 0 && kOGroups % sp.aw == 0 && g.max_tok >= 2 &&
               !rad_deterministic_on();
    }

    LinearQ    q_down{}, q_up{}, q_up_1{}, kv_proj{}, comp_proj{}, gate_proj{}, o_proj{};
    LinearQ    wo_a[kOGroups]{};
    NormQuantPair q_nq{};
    QuantAct      gated_quant{};
    rad_weight w_q_norm = 0, w_kv_norm = 0, w_ape = 0, w_comp_norm = 0;
    rad_weight w_sink = 0, w_u = 0, w_v = 0;
    rad_weight w_sink_1 = 0, w_u_1 = 0, w_v_1 = 0;

    rad_op op_q_norm_p = 0, op_q_rope = 0;
    rad_op op_kv_norm = 0, op_k_rope = 0, op_kv_store = 0;
    rad_op op_gather_cq_q = 0, op_gather_cq_s = 0, op_gather_k_raw = 0, op_gather_comp_kg = 0;
    bool   split_proj = false;
    rad_op op_work = 0, op_comp = 0, op_tail = 0;
    rad_op op_attn = 0, op_attn_tail = 0, op_o_rope = 0, op_vha = 0;
    rad_op op_vha_partial = 0, op_vha_finish = 0, op_part_ar = 0, op_part_ar_ov = 0, op_fill = 0;
    int    ar_overlap = 0;
    rad_op op_q_norm_p_1 = 0, op_q_rope_1 = 0, op_attn_1 = 0, op_o_rope_1 = 0;
    rad_op op_vha_partial_1 = 0, op_vha_finish_1 = 0, op_part_ar_1 = 0, op_fill_1 = 0;
    /* radmath Multi-Kernel Fusions */
    rad_op op_q_norm_rope = 0, op_q_norm_rope_1 = 0;
    rad_op op_kv_norm_rope_store = 0;
    rad_op op_irope_vha_partial = 0, op_irope_vha_partial_1 = 0;
    rad_op op_vha_finish_hq = 0, op_vha_finish_hq_1 = 0;
    static int64_t multi_max_m() {
        static const int64_t v = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_ERNIE_MULTI_MAX_M");
            if (!s || !*s) return 32;
            const int64_t n = std::strtoll(s, nullptr, 10);
            return n >= 1 && n <= 64 ? n : 32;
        }();
        return v;
    }
    static constexpr int64_t kSplitProjMin = 256;
    static int64_t split_part_rows(int64_t rows, int world) {
        return GlmTp::run_rows(rows, world, 4);
    }
    static bool split_proj_ok(const Geom& g, const Config& cfg) {
        const char* e = std::getenv("RADIANCE_ERNIE_SPLIT_PROJ");
        if (!e || !*e || e[0] == '0') return false;
        return !g.attn_zero && !cfg.block && !cfg.calib_skip_kv_store && !cfg.calib_gated &&
               g.world > 1 && (g.attn_world <= 0 || g.attn_world == g.world) &&
               g.max_tok >= kSplitProjMin;
    }
    rad_op op_qkv_multi = 0;
    bool   qkv_multi_has_comp = false;
    rad_op op_wo_multi[kOGroups / 2]{};
    bool   wo_bf16 = false;
    rad_op op_wo_q = 0, op_gate_hq_all = 0;
    rad_op op_act_mul[kOGroups]{};

    /* YaRN find_correction_dim for rotary_dim=64, original_max_position_embeddings=65536. */
    static void yarn_bounds(double theta, double* low_out, double* high_out) {
        const double kPi = 3.14159265358979323846;
        auto corr = [&](double beta) {
            return (double)kRopeDim * std::log(65536.0 / (beta * 2.0 * kPi)) /
                   (2.0 * std::log(theta));
        };
        *low_out = std::max(0.0, std::floor(corr(32.0)));
        *high_out = std::min((double)(kRopeDim - 1), std::ceil(corr(1.0)));
    }

    static rad_op decl_hca_rope(RadBuilder* b, const Config& cfg, int64_t max_tok,
                                int64_t n_head, int inverse, int64_t min_tok = 1) {
        std::vector<RadParam> ps = {
            RAD_RANGE("M", min_tok, max_tok), RAD_INT("head_dim", kHeadDim),
            RAD_INT("n_head", n_head), RAD_INT("n_head_kv", 0),
            RAD_F64("theta", cfg.theta), RAD_F64("scale", 1.0),
            RAD_STR("mode", "gptj"), RAD_INT("rotary_dim", kRopeDim),
            RAD_INT("rotary_offset", kRopeOff),
        };
        if (inverse) ps.push_back(RAD_INT("inverse", 1));
        if (cfg.yarn) {
            double lo = 0.0, hi = 0.0;
            yarn_bounds(cfg.theta, &lo, &hi);
            ps.push_back(RAD_F64("yarn_factor", 16.0));
            ps.push_back(RAD_F64("yarn_low", lo));
            ps.push_back(RAD_F64("yarn_high", hi));
            ps.push_back(RAD_F64("yarn_magnitude", 1.0));
        }
        return rad_decl_op(b, "rope", ps.data(), (int)ps.size(), RAD_NOWEIGHTS);
    }

    static bool part_is_bf16(const Geom& g) {
        if (!g.wire_exact) return true;
        static const bool env_bf16 = []() {
            const char* e = std::getenv("RADIANCE_ERNIE_PART_BF16");
            return e && std::atoi(e) != 0;
        }();
        return env_bf16;
    }

    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const Config& cfg, Wire* w,
                            const char* pfx = "hca", bool skip_dead_x = false) {
        if (!b || !w || g.n_embd != kEmbd || g.max_tok < 1 || g.max_seqs < 1 ||
            cfg.window < 1 || (cfg.ratio != 0 && cfg.ratio != 128) || cfg.theta <= 0.0)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        const Split sp = split_of(g);
        const bool alias_w = head_alias_ok(g);
        const uint32_t part_dt = part_is_bf16(g) ? RAD_BF16 : RAD_F32;
        if (g.attn_zero) {
            if (!w->part)
                w->part = sp.heads ? decl_b(b, nm.f("%s.part", pfx), part_dt, { T, kVhaRank * kHeadDim })
                        : alias_w  ? decl_b(b, nm.f("%s.part", pfx), part_dt, { 1, kVhaRank * kHeadDim })
                                   : 0;
            return (!(sp.heads || alias_w) || w->part) ? RAD_OK : RAD_E_INVAL;
        }
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        const bool sp_proj = split_proj_ok(g, cfg);
        const int64_t P_sp = sp_proj ? split_part_rows(T, g.world) : 0;
        const int64_t T_cq = sp_proj ? std::max<int64_t>(T, P_sp * g.world) : T;
        char stem[96];
        w->q_a_raw = decl_b(b, nm.f("%s.q_a_raw", pfx), RAD_BF16, { T, kQLora });
        w->c_q.x = decl_b(b, nm.f("%s.c_q", pfx), RAD_BF16, { T, kQLora });
        std::snprintf(stem, sizeof stem, "%s.c_q", pfx);
        RAD_ARCH_TRY(w->c_q.declare_trunk(b, nm, g, stem, kQLora, T_cq));
        const int64_t qdim = sp.heads ? kQDim / sp.aw : kQDim;
        const bool inplace_q = skip_dead_x &&
                               rad_op_declared(b, "hca_q_norm_rope") != 0 && [] {
            const char* s = std::getenv("RADIANCE_ERNIE_INPLACE_Q");
            return !s || s[0] != '0';
        }();
        w->q = decl_b(b, nm.f("%s.q", pfx), RAD_BF16, { T, qdim });
        w->q_raw = inplace_q ? w->q : decl_b(b, nm.f("%s.q_raw", pfx), RAD_BF16, { T, qdim });
        if (!w->kv_tmp) w->kv_tmp = decl_b(b, nm.f("%s.kv_tmp", pfx), RAD_BF16, { T, kHeadDim });
        if (!w->k_raw)  w->k_raw  = decl_b(b, nm.f("%s.k_raw", pfx), RAD_BF16, { T_cq, kHeadDim });

        if (cfg.ratio > 0) {
            const int64_t mw = T / cfg.ratio + g.max_seqs;
            if (!w->comp_kg) w->comp_kg = decl_b(b, nm.f("%s.comp_kg", pfx), RAD_BF16, { T_cq, 2 * kHeadDim });
            if (!w->stage)   w->stage   = decl_b(b, nm.f("%s.stage", pfx), RAD_BF16, { mw * cfg.ratio, 2 * kHeadDim });
            if (!w->page)    w->page    = decl_b(b, nm.f("%s.page", pfx), RAD_I32, { mw });
            if (!w->bpos)    w->bpos    = decl_b(b, nm.f("%s.bpos", pfx), RAD_I32, { mw });
            if (!w->nc)      w->nc      = decl_b(b, nm.f("%s.nc", pfx), RAD_I32, { g.max_seqs });
            if (!w->comp_kg || !w->stage || !w->page || !w->bpos || !w->nc) return RAD_E_INVAL;
        }
        if (sp_proj) {
            const uint32_t cq_dt = w->c_q.q8_fed ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3;
            w->cq_q_part = decl_b(b, nm.f("%s.cq_q_part", pfx), cq_dt, { P_sp, kQLora });
            w->cq_s_part = decl_b(b, nm.f("%s.cq_s_part", pfx), RAD_F32,
                                  { P_sp, kQLora / w->c_q.cg() });
            w->k_raw_part = decl_b(b, nm.f("%s.k_raw_part", pfx), RAD_BF16, { P_sp, kHeadDim });
            if (cfg.ratio > 0)
                w->comp_kg_part = decl_b(b, nm.f("%s.comp_kg_part", pfx), RAD_BF16,
                                         { P_sp, 2 * kHeadDim });
            if (!w->cq_q_part || !w->cq_s_part || !w->k_raw_part ||
                (cfg.ratio > 0 && !w->comp_kg_part))
                return RAD_E_INVAL;
        }

        const int64_t w_groups = sp.out ? kOGroups / sp.aw : kOGroups;
        const int64_t w_odim = sp.out ? kODim / sp.aw : kODim;

        w->attn_out = decl_b(b, nm.f("%s.attn_out", pfx), RAD_BF16, { T, qdim });
        if (!w->part)
            w->part = sp.heads ? decl_b(b, nm.f("%s.part", pfx), part_dt, { T, kVhaRank * kHeadDim })
                    : alias_w  ? decl_b(b, nm.f("%s.part", pfx), part_dt, { 1, kVhaRank * kHeadDim })
                               : 0;
        if (alias_w) {
            const int64_t qdim_1 = kQDim / sp.aw;
            w->q_raw_1 = decl_b(b, nm.f("%s.q_raw_1", pfx), RAD_BF16, { 1, qdim_1 });
            w->q_1 = decl_b(b, nm.f("%s.q_1", pfx), RAD_BF16, { 1, qdim_1 });
            w->attn_out_1 = decl_b(b, nm.f("%s.attn_out_1", pfx), RAD_BF16, { 1, qdim_1 });
            w->o_mix_1 = decl_b(b, nm.f("%s.o_mix_1", pfx), RAD_BF16, { 1, qdim_1 });
            if (!w->q_raw_1 || !w->q_1 || !w->attn_out_1 || !w->o_mix_1) return RAD_E_INVAL;
        }
        w->gate = decl_b(b, nm.f("%s.gate", pfx), RAD_BF16, { T, w_odim });
        std::snprintf(stem, sizeof stem, "%s.o_mix", pfx);
        RAD_ARCH_TRY(w->o_mix_act.declare_trunk(b, nm, g, stem, w_groups * kOGroupIn, T));
        const int64_t local_heads = sp.heads ? kHeads / sp.aw : kHeads;
        const bool skip_omix = skip_dead_x && sp.heads && !g.w_bf16 && w->o_mix_act.q8_fed &&
                               w->o_mix_act.g8 == 256 && local_heads * kHeadDim == w_groups * kOGroupIn &&
                               rad_op_declared(b, "vha_finish_had_quant_i8g") != 0;
        w->o_mix = skip_omix ? 0 : decl_b(b, nm.f("%s.o_mix", pfx), RAD_BF16, { T, qdim });
        w->o_mix_act.x = w->o_mix;
        w->wo_tmp = decl_b(b, nm.f("%s.wo_tmp", pfx), RAD_BF16, { T * w_groups, kOGroupOut });
        std::snprintf(stem, sizeof stem, "%s.gated", pfx);
        RAD_ARCH_TRY(w->gated.declare_trunk(b, nm, g, stem, w_odim));
        const bool skip_gx = skip_dead_x && w->gated.q8_fed && w->gated.q8_rot &&
                             rad_op_declared(b, "gate_had_quant_i8g") != 0;
        w->gated.x = skip_gx ? 0 : decl_b(b, nm.f("%s.gated", pfx), RAD_BF16, { T, w_odim });

        if (!w->q_a_raw || !w->c_q.x || !w->q_raw || !w->q || !w->kv_tmp || !w->k_raw ||
            !w->attn_out || (!skip_omix && (!w->o_mix || !w->o_mix_act.x)) ||
            !w->gate || !w->wo_tmp || (!skip_gx && !w->gated.x) ||
            ((sp.heads || alias_w) && !w->part))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,
                const Wire& wire, const char* ckpt_attn, Caches* out_caches) {
        g = geom;
        c = cfg;
        w = wire;
        layer = l;
        if (!b || !ckpt_attn || !out_caches || g.n_embd != kEmbd || g.n_head != kHeads ||
            g.max_tok < 1 || g.max_seqs < 1 || c.window < 1 || c.theta <= 0.0)
            return RAD_E_INVAL;
        if (c.ratio != 128 && c.ratio != 0) return RAD_E_UNSUPPORTED;
        if (c.block && c.ratio != 0) {
            fprintf(stderr, "radiance: ernie_hca: layer %d: a drafter block stage has no "
                            "compressor (ratio 0); asked for ratio %lld\n", l, (long long)c.ratio);
            return RAD_E_INVAL;
        }

        const auto wg = grp_layer(l);
        const int64_t T = g.max_tok;
        const Split sp = split_of(g);
        const bool rep_kv = sp.aw == g.world;
        attn_zero = g.attn_zero;
        head_sharded = sp.heads;
        head_alias = head_alias_ok(g, c.block);
        local_heads_1 = head_alias ? kHeads / sp.aw : kHeads;
        const bool i8_kv = g.kv_dtype && !std::strcmp(g.kv_dtype, "i8");
        const char* kvd = i8_kv ? "i8" : "bf16";
        const uint32_t kv_dt = i8_kv ? RAD_I8 : RAD_BF16;
        if (attn_zero) {
            ring_cap = c.ratio > 0 ? (c.ratio + g.max_spec) : 0;
            auto decl_bs = [&](int64_t bs, int64_t hd, const char* dt) {
                return rw(b, RAD_OP(b, "kv_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                               RAD_INT("n_head_kv", 1), RAD_INT("block_size", bs),
                                               RAD_STR("kv_dtype", dt)),
                                    RAD_NOWEIGHTS),
                          {}, {});
            };
            if (!out_caches->raw) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_WINDOW;
                d.dtype = kv_dt;
                d.n_head_kv = 1;
                d.head_dim = kHeadDim / 2;
                d.window = c.window;
                out_caches->raw = rad_decl_kv_group(b, nm.f("kv_hca_raw"), &d);
                if (!out_caches->raw) return RAD_E_INVAL;
                if (!decl_bs(kRawBlock, kHeadDim / 2, kvd)) return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->raw));
            if (c.ratio > 0) {
                if (!out_caches->state) {
                    RadKVGroupDecl d{};
                    d.kind = RAD_KV_LINEAR;
                    d.dtype = RAD_BF16;
                    d.n_head_kv = 1;
                    d.state_dim[0] = ring_cap;
                    d.state_dim[1] = 2 * kHeadDim;
                    out_caches->state = rad_decl_kv_group(b, nm.f("kv_hca_state"), &d);
                    if (!out_caches->state) return RAD_E_INVAL;
                }
                RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->state));
                if (!out_caches->comp) {
                    RadKVGroupDecl d{};
                    d.kind = RAD_KV_FULL;
                    d.dtype = RAD_BF16;
                    d.n_head_kv = 1;
                    d.head_dim = 2;
                    out_caches->comp = rad_decl_kv_group(b, nm.f("kv_hca_comp"), &d);
                    if (!out_caches->comp) return RAD_E_INVAL;
                    RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->comp));
                    if (!decl_bs(c.ratio, 2, "bf16")) return RAD_E_INVAL;
                }
                RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->comp));
            }
            if (head_sharded || head_alias) {
                if (!w.part) return RAD_E_INVAL;
                const int64_t pt = head_sharded ? T : 1;
                const char* pdt = part_is_bf16(g) ? "bf16" : "f32";
                rad_op& rf = head_sharded ? op_fill : op_fill_1;
                rad_op& ra = head_sharded ? op_part_ar : op_part_ar_1;
                rf = rw(b, RAD_OP(b, "fill",
                                  RAD_PARAMS(RAD_RANGE("M", 1, pt),
                                             RAD_INT("n", kVhaRank * kHeadDim),
                                             RAD_STR("dtype", pdt)),
                                  RAD_NOWEIGHTS),
                        {}, { w.part });
                ra = rw(b, RAD_OP(b, "all_reduce",
                                  RAD_PARAMS(RAD_INT("world_size", g.world),
                                             RAD_RANGE("numel", kVhaRank * kHeadDim,
                                                       pt * kVhaRank * kHeadDim),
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
        const bool no_gx = w.gated.q8_fed && w.gated.q8_rot && !c.calib_gated &&
                           rad_op_declared(b, "gate_had_quant_i8g") != 0;
        const bool no_omix = head_sharded && !g.w_bf16 && w.o_mix_act.q8_fed &&
                             w.o_mix_act.g8 == 256 &&
                             rad_op_declared(b, "vha_finish_had_quant_i8g") != 0;
        if (!w.in.x || !w.out || !w.q_a_raw || !w.c_q.x || !w.q_raw || !w.q || !w.kv_tmp ||
            !w.k_raw || !w.attn_out || (!no_omix && !w.o_mix) || !w.gate ||
            (!no_omix && !w.o_mix_act.x) ||
            !w.o_mix_act.cq() || !w.o_mix_act.cs() || !w.wo_tmp || (!no_gx && !w.gated.x) ||
            (w.o_mix && w.attn_out == w.o_mix) ||
            ((head_sharded || head_alias) && !w.part) ||
            (head_alias && (!w.q_raw_1 || !w.q_1 || !w.attn_out_1 || !w.o_mix_1)) ||
            (c.ratio > 0 && (!w.comp_kg || !w.stage || !w.page || !w.bpos || !w.nc)))
            return RAD_E_INVAL;
        const bool out_sharded = sp.out;
        if (out_sharded && (kOGroups % sp.aw != 0)) return RAD_E_UNSUPPORTED;
        local_heads = head_sharded ? kHeads / sp.aw : kHeads;
        const int64_t w_qdim = local_heads * kHeadDim;
        og_count = out_sharded ? (int)(kOGroups / sp.aw) : (int)kOGroups;
        og_base = out_sharded ? g.attn_rank * og_count : 0;
        local_qdim = (int64_t)og_count * kOGroupIn;
        local_odim = (int64_t)og_count * kOGroupOut;
        max_work = c.ratio > 0 ? (T / c.ratio + g.max_seqs) : 0;
        ring_cap = c.ratio > 0 ? (c.ratio + g.max_spec) : 0;

        /* 1. Query down-projection + norm/quant (and optional row-split gather of c_q). */
        RAD_ARCH_TRY(q_down.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), kQLora, kEmbd,
                                    RAD_SHARD_NONE, wg,
                                    { nm.ckpt("%s.linear_q_down_proj.weight", ckpt_attn) },
                                    w.in, w.q_a_raw));
        const char* q_norm_nm = nm.f("blk.%d.attn_q_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, q_norm_nm, nm.ckpt("%s.q_layernorm.weight", ckpt_attn)));
        w_q_norm = decl_w(b, q_norm_nm, RAD_F32, { kQLora }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, wg);
        if (!w_q_norm) return RAD_E_INVAL;
        RAD_ARCH_TRY(q_nq.declare(b, g, w_q_norm, w.q_a_raw, w.c_q, kQLora));

        /* Row-split replicated q_down, kv_proj (+ norm/RoPE) and comp_proj across TP ranks on
         * prefill steps, gathering only compact quantised c_q codes/scales, k_raw and comp_kg. */
        split_proj = false;
        const bool try_split_proj = split_proj_ok(g, c) && !g.w_bf16 && w.cq_q_part &&
                                    w.cq_s_part && w.k_raw_part &&
                                    (c.ratio == 0 || w.comp_kg_part);
        const int64_t P_sp = try_split_proj ? split_part_rows(T, g.world) : 0;
        if (try_split_proj) {
            const int64_t cq_sc = kQLora / w.c_q.cg();
            const char* cqq_dt = w.c_q.q8_fed ? "i8" : "fp8_e4m3";
            op_gather_cq_q = rw(b, RAD_OP_OPT(b, "all_gather",
                                              RAD_PARAMS(RAD_INT("world_size", g.world),
                                                         RAD_RANGE("numel", 4 * kQLora,
                                                                   P_sp * kQLora),
                                                         RAD_STR("dtype", cqq_dt)),
                                              RAD_NOWEIGHTS),
                                { w.cq_q_part }, { w.c_q.cq() });
            if (op_gather_cq_q) {
                op_gather_cq_s = rw(b, RAD_OP_OPT(b, "all_gather",
                                                  RAD_PARAMS(RAD_INT("world_size", g.world),
                                                             RAD_RANGE("numel", 4 * cq_sc,
                                                                       P_sp * cq_sc),
                                                             RAD_STR("dtype", "f32")),
                                                  RAD_NOWEIGHTS),
                                    { w.cq_s_part }, { w.c_q.cs() });
            }
        }

        /* 2. Raw KV projection + compressor projection (all share w.in), then norm + RoPE. */
        RAD_ARCH_TRY(kv_proj.declare(b, nm, g, nm.f("blk.%d.attn_kv", l), kHeadDim, kEmbd,
                                     RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.linear_kv_proj.weight", ckpt_attn) },
                                     w.in, w.kv_tmp));
        if (c.ratio > 0) {
            const char* cproj_nm = nm.f("blk.%d.attn_comp_proj.weight", l);
            if (!comp_proj.mapped) {
                RAD_ARCH_TRY(map_concat(b, cproj_nm,
                                        { nm.ckpt("%s.core_attention.compressor.linear_wkv.weight",
                                                  ckpt_attn),
                                          nm.ckpt("%s.core_attention.compressor.linear_wgate.weight",
                                                  ckpt_attn) }));
                comp_proj.mapped = true;
            }
            RadEncoding cenc{};
            Geom bg = g;
            bg.w_bf16 = !(weight_enc(b, cproj_nm, &cenc) && linear_is_iq8r(cenc));
            RAD_ARCH_TRY(comp_proj.declare(
                b, nm, bg, nm.f("blk.%d.attn_comp_proj", l), 2 * kHeadDim, kEmbd, RAD_SHARD_NONE,
                wg,
                { nm.ckpt("%s.core_attention.compressor.linear_wkv.weight", ckpt_attn),
                  nm.ckpt("%s.core_attention.compressor.linear_wgate.weight", ckpt_attn) },
                w.in, w.comp_kg));
        }
        const bool multi_ok = []() {
            const char* e = std::getenv("RADIANCE_ERNIE_MULTI_GEMM");
            return !(e && e[0] == '0');
        }();
        qkv_multi_has_comp = false;
        if (multi_ok && !c.calib_skip_kv_store && w.in.q8_fed && w.in.q8_rot &&
            w.in.g8 == RAD_I8_GROUP_WIDE &&
            q_down.i8_rot && !q_down.iqr && !q_down.op_q && !q_down.viewed &&
            kv_proj.i8_rot && !kv_proj.iqr && !kv_proj.op_q && !kv_proj.viewed &&
            rad_op_declared(b, "gemm_nt_q_multi")) {
            const int64_t m_hi = std::min<int64_t>(T, multi_max_m());
            const bool comp_ok = c.ratio > 0 && comp_proj.i8_rot && !comp_proj.iqr &&
                                 !comp_proj.op_q && !comp_proj.viewed;
            if (comp_ok) {
                const rad_op o = RAD_OP_OPT(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", kEmbd),
                               RAD_INT("group", RAD_I8_GROUP_WIDE), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", kQLora), RAD_INT("N1", kHeadDim),
                               RAD_INT("N2", 2 * kHeadDim),
                               RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0)),
                    RAD_WEIGHTS(q_down.w, q_down.ws, kv_proj.w, kv_proj.ws,
                                comp_proj.w, comp_proj.ws));
                if (o && rad_op_resolved(b, o)) {
                    op_qkv_multi = rw(b, o, { w.in.q8, w.in.s8 },
                                      { w.q_a_raw, w.kv_tmp, w.comp_kg });
                    qkv_multi_has_comp = true;
                }
            }
            if (!op_qkv_multi) {
                const rad_op o = RAD_OP_OPT(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", kEmbd),
                               RAD_INT("group", RAD_I8_GROUP_WIDE), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", kQLora), RAD_INT("N1", kHeadDim),
                               RAD_INT("src0", 0), RAD_INT("src1", 0)),
                    RAD_WEIGHTS(q_down.w, q_down.ws, kv_proj.w, kv_proj.ws));
                if (o && rad_op_resolved(b, o))
                    op_qkv_multi = rw(b, o, { w.in.q8, w.in.s8 }, { w.q_a_raw, w.kv_tmp });
            }
        }
        /* 3. Query up-projection + rmsnorm_p + YaRN RoPE. */
        const int head_shard_row = head_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int64_t q_lo = head_sharded ? (int64_t)g.attn_rank * w_qdim : 0;
        const int64_t q_hi = head_sharded ? q_lo + w_qdim : 0;
        if (head_alias) q_up.min_rows = 2;
        RAD_ARCH_TRY(q_up.declare(b, nm, g, nm.f("blk.%d.attn_q_up", l), w_qdim, kQLora,
                                  head_shard_row, wg,
                                  { nm.ckpt("%s.linear_q_up_proj.weight", ckpt_attn) },
                                  w.c_q, w.q_raw, 0, {}, q_lo, q_hi));
        const int64_t lo_w = head_alias ? 2 : 1;
        op_q_norm_p = rw(b,
                         RAD_OP(b, "rmsnorm_p",
                                RAD_PARAMS(RAD_RANGE("M", lo_w, T * local_heads), RAD_INT("n", kHeadDim),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { w.q_raw }, { w.q });
        op_q_rope = rw(b, decl_hca_rope(b, c, T, local_heads, 0, lo_w), { w.q }, { w.q });
        if (!op_q_norm_p || !op_q_rope) return RAD_E_INVAL;
        if (head_alias) {
            const int64_t q1_dim = local_heads_1 * kHeadDim;
            const int64_t q1_lo = (int64_t)g.attn_rank * q1_dim;
            RAD_ARCH_TRY(q_up_1.declare_alias(b, nm, g, nm.f("blk.%d.attn_q_up_1", l), q_up,
                                            q1_dim, q1_lo, RAD_SHARD_ROW, wg, w.c_q, w.q_raw_1,
                                            1, 1, q1_lo, q1_lo + q1_dim));
            op_q_norm_p_1 = rw(b,
                               RAD_OP(b, "rmsnorm_p",
                                      RAD_PARAMS(RAD_RANGE("M", 1, local_heads_1), RAD_INT("n", kHeadDim),
                                                 RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                               { w.q_raw_1 }, { w.q_1 });
            op_q_rope_1 = rw(b, decl_hca_rope(b, c, 1, local_heads_1, 0), { w.q_1 }, { w.q_1 });
            if (!op_q_norm_p_1 || !op_q_rope_1) return RAD_E_INVAL;
        }
        auto try_mf_op = [&](const char* name, const std::vector<RadParam>& ps,
                             std::initializer_list<rad_weight> ws,
                             std::initializer_list<rad_buf> rds,
                             std::initializer_list<rad_buf> wrs) -> rad_op {
            if (!rad_op_declared(b, name)) return 0;
            rad_op h = rad_decl_op(b, name, ps.data(), (int)ps.size(),
                                   ws.size() ? ws.begin() : nullptr, (int)ws.size());
            if (!h || !rad_op_resolved(b, h)) return 0;
            return rw(b, h, rds, wrs);
        };
        auto append_yarn = [&](std::vector<RadParam>& ps) {
            if (c.yarn) {
                double lo = 0.0, hi = 0.0;
                yarn_bounds(c.theta, &lo, &hi);
                ps.push_back(RAD_F64("yarn_factor", 16.0));
                ps.push_back(RAD_F64("yarn_low", lo));
                ps.push_back(RAD_F64("yarn_high", hi));
                ps.push_back(RAD_F64("yarn_magnitude", 1.0));
            }
        };
        {
            std::vector<RadParam> qps = {
                RAD_RANGE("M", lo_w, T), RAD_INT("n_head", local_heads), RAD_INT("head_dim", kHeadDim),
                RAD_F64("eps", g.eps), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                RAD_STR("dtype", "bf16")
            };
            append_yarn(qps);
            op_q_norm_rope = try_mf_op("hca_q_norm_rope", qps, {}, { w.q_raw }, { w.q });
            if (w.q_raw == w.q && !op_q_norm_rope) return RAD_E_INVAL;
        }
        if (head_alias) {
            std::vector<RadParam> qps1 = {
                RAD_RANGE("M", 1, 1), RAD_INT("n_head", local_heads_1), RAD_INT("head_dim", kHeadDim),
                RAD_F64("eps", g.eps), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                RAD_STR("dtype", "bf16")
            };
            append_yarn(qps1);
            op_q_norm_rope_1 = try_mf_op("hca_q_norm_rope", qps1, {}, { w.q_raw_1 }, { w.q_1 });
        }

        const char* kv_norm_nm = nm.f("blk.%d.attn_kv_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kv_norm_nm, nm.ckpt("%s.kv_layernorm.weight", ckpt_attn)));
        w_kv_norm = decl_w(b, kv_norm_nm, RAD_F32, { kHeadDim }, RAD_ACCESS_PER_TOKEN,
                           RAD_SHARD_NONE, wg);
        if (!w_kv_norm) return RAD_E_INVAL;
        op_kv_norm = rw(b,
                        RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kHeadDim),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_kv_norm)),
                        { w.kv_tmp }, { w.k_raw });
        op_k_rope = rw(b, decl_hca_rope(b, c, T, 1, 0), { w.k_raw }, { w.k_raw });
        if (!op_kv_norm || !op_k_rope) return RAD_E_INVAL;

        if (op_gather_cq_q && op_gather_cq_s) {
            op_gather_k_raw = rw(b, RAD_OP_OPT(b, "all_gather",
                                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                                          RAD_RANGE("numel", 4 * kHeadDim,
                                                                    P_sp * kHeadDim),
                                                          RAD_STR("dtype", "bf16")),
                                               RAD_NOWEIGHTS),
                                 { w.k_raw_part }, { w.k_raw });
            if (c.ratio > 0)
                op_gather_comp_kg = rw(b, RAD_OP_OPT(b, "all_gather",
                                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                                RAD_RANGE("numel",
                                                                          4 * 2 * kHeadDim,
                                                                          P_sp * 2 * kHeadDim),
                                                                RAD_STR("dtype", "bf16")),
                                                     RAD_NOWEIGHTS),
                                       { w.comp_kg_part }, { w.comp_kg });
            if (op_gather_k_raw && (c.ratio == 0 || op_gather_comp_kg)) {
                split_proj = true;
                const rad_buf wr_cq[2] = { w.cq_q_part, w.cq_s_part };
                RAD_ARCH_TRY(rad_op_writes(b, q_nq.fused ? q_nq.op_norm : q_nq.q.op, wr_cq, 2));
                RAD_ARCH_TRY(rad_op_writes(b, op_kv_norm, &w.k_raw_part, 1));
                RAD_ARCH_TRY(rad_op_reads(b, op_k_rope, &w.k_raw_part, 1));
                RAD_ARCH_TRY(rad_op_writes(b, op_k_rope, &w.k_raw_part, 1));
                if (c.ratio > 0)
                    RAD_ARCH_TRY(rad_op_writes(b, comp_proj.op, &w.comp_kg_part, 1));
            }
        }

        if (!out_caches->raw) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_WINDOW;
            d.dtype = kv_dt;
            d.n_head_kv = 1;
            d.head_dim = kHeadDim / 2; /* row 512 = 2 * 256 */
            d.window = c.window;
            out_caches->raw = rad_decl_kv_group(b, nm.f("kv_hca_raw"), &d);
            if (!out_caches->raw) return RAD_E_INVAL;
            if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->raw));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->raw));
        op_kv_store = rw(b,
                         RAD_OP(b, "kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim / 2),
                                           RAD_INT("n_head_kv", 1), RAD_INT("block_size", kRawBlock),
                                           RAD_STR("kv_dtype", kvd)),
                                RAD_NOWEIGHTS),
                         { w.k_raw }, {});
        if (!op_kv_store || rad_kv_block_size(b, out_caches->raw) != kRawBlock)
            return RAD_E_INVAL;
        {
            std::vector<RadParam> kvps = {
                RAD_RANGE("M", 1, T), RAD_INT("n", kHeadDim), RAD_INT("block_size", kRawBlock),
                RAD_F64("eps", g.eps), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                RAD_STR("dtype", "bf16")
            };
            append_yarn(kvps);
            op_kv_norm_rope_store = try_mf_op("hca_kv_norm_rope_store", kvps, { w_kv_norm }, { w.kv_tmp }, {});
        }

        /* 4. Compressor: bf16 or IQ8R [wkv | wgate] -> state ring -> hca_compress -> comp KV. */
        if (c.ratio > 0) {

            if (!out_caches->state) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_LINEAR;
                d.dtype = RAD_BF16;
                d.n_head_kv = 1;
                d.state_dim[0] = ring_cap;
                d.state_dim[1] = 2 * kHeadDim;
                out_caches->state = rad_decl_kv_group(b, nm.f("kv_hca_state"), &d);
                if (!out_caches->state) return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->state));

            const char* ape_nm = nm.f("blk.%d.attn_comp_ape.weight", l);
            const char* cnorm_nm = nm.f("blk.%d.attn_comp_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, ape_nm,
                                  nm.ckpt("%s.core_attention.compressor.ape", ckpt_attn)));
            RAD_ARCH_TRY(map_copy(b, cnorm_nm,
                                  nm.ckpt("%s.core_attention.compressor.norm.weight", ckpt_attn)));
            w_ape = decl_w(b, ape_nm, RAD_F32, { c.ratio, kHeadDim }, RAD_ACCESS_PER_TOKEN,
                           RAD_SHARD_NONE, wg);
            w_comp_norm = decl_w(b, cnorm_nm, RAD_F32, { kHeadDim }, RAD_ACCESS_PER_TOKEN,
                                 RAD_SHARD_NONE, wg);
            if (!w_ape || !w_comp_norm) return RAD_E_INVAL;

            op_work = rw(b,
                         RAD_OP(b, "qsa_work",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 2 * kHeadDim),
                                           RAD_INT("ratio", c.ratio), RAD_INT("ring", ring_cap),
                                           RAD_INT("seqs", g.max_seqs), RAD_INT("work", max_work),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { w.comp_kg }, { w.stage, w.page, w.bpos, w.nc });

            if (!out_caches->comp) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = RAD_BF16;
                d.n_head_kv = 1;
                d.head_dim = 2; /* row 4 * block 128 = 512 elements per page */
                out_caches->comp = rad_decl_kv_group(b, nm.f("kv_hca_comp"), &d);
                if (!out_caches->comp) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->comp));
                if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->comp));
            }
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->comp));

            std::vector<RadParam> cp = {
                RAD_RANGE("M", 1, max_work), RAD_INT("n", kHeadDim),
                RAD_INT("ratio", c.ratio), RAD_INT("rotary_dim", kRopeDim),
                RAD_INT("rotary_offset", kRopeOff), RAD_INT("block_size", c.ratio),
                RAD_F64("eps", g.eps), RAD_F64("theta", c.theta),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "bf16"),
            };
            if (c.yarn) {
                double lo = 0.0, hi = 0.0;
                yarn_bounds(c.theta, &lo, &hi);
                cp.push_back(RAD_F64("yarn_factor", 16.0));
                cp.push_back(RAD_F64("yarn_low", lo));
                cp.push_back(RAD_F64("yarn_high", hi));
                cp.push_back(RAD_F64("yarn_magnitude", 1.0));
            }
            op_comp = rw(b, rad_decl_op(b, "hca_compress", cp.data(), (int)cp.size(),
                                        RAD_WEIGHTS(w_ape, w_comp_norm)),
                         { w.stage, w.page, w.bpos }, {});
            if (!op_comp || rad_kv_block_size(b, out_caches->comp) != c.ratio)
                return RAD_E_INVAL;

            op_tail = rw(b,
                         RAD_OP(b, "qsa_tail_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 2 * kHeadDim),
                                           RAD_INT("ratio", c.ratio), RAD_INT("ring", ring_cap),
                                           RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { w.comp_kg }, {});
            if (!op_work || !op_tail) return RAD_E_INVAL;
        }

        /* 4. HCA attention + inverse RoPE + VHA postmix. */
        const char* sink_nm = nm.f("blk.%d.attn_sink.weight", l);
        RAD_ARCH_TRY(map_copy(b, sink_nm, nm.ckpt("%s.core_attention.attn_sink", ckpt_attn)));
        const int64_t head0 = head_sharded ? (int64_t)g.attn_rank * local_heads : 0;
        const int64_t head1 = head0 + local_heads;
        w_sink = decl_w(b, sink_nm, RAD_F32, { local_heads }, RAD_ACCESS_PER_TOKEN,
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
        if (!w_sink || !w_u || !w_v) return RAD_E_INVAL;

        auto decl_hca_attn_op = [&](int64_t min_m, int64_t max_m, int64_t nh, rad_weight wsink,
                                    rad_buf qbuf, rad_buf obuf, int row_tail = 0) -> rad_op {
            if (c.ratio > 0) {
                if (row_tail) {
                    const rad_op o = RAD_OP_OPT(
                        b, "hca_attn",
                        RAD_PARAMS(RAD_RANGE("M", min_m, max_m), RAD_INT("heads", nh),
                                   RAD_INT("latent_dim", kHeadDim),
                                   RAD_INT("ratio", c.ratio), RAD_INT("window", c.window),
                                   RAD_INT("block_size", kRawBlock),
                                   RAD_F64("scale", 1.0 / std::sqrt((double)kHeadDim)),
                                   RAD_STR("dtype", "bf16"),
                                   RAD_INT("row_tail", 1)),
                        RAD_WEIGHTS(wsink));
                    return (o && rad_op_resolved(b, o)) ? rw(b, o, { qbuf }, { obuf }) : 0;
                }
                return rw(b, RAD_OP(b, "hca_attn",
                                    RAD_PARAMS(RAD_RANGE("M", min_m, max_m), RAD_INT("heads", nh),
                                               RAD_INT("latent_dim", kHeadDim),
                                               RAD_INT("ratio", c.ratio), RAD_INT("window", c.window),
                                               RAD_INT("block_size", kRawBlock),
                                               RAD_F64("scale", 1.0 / std::sqrt((double)kHeadDim)),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(wsink)),
                          { qbuf }, { obuf });
            }
            if (row_tail) {
                const rad_op o = RAD_OP_OPT(
                    b, "hca_attn",
                    RAD_PARAMS(RAD_RANGE("M", min_m, max_m), RAD_INT("heads", nh),
                               RAD_INT("latent_dim", kHeadDim), RAD_INT("ratio", 0),
                               RAD_INT("window", c.window),
                               RAD_INT("block_size", kRawBlock),
                               RAD_F64("scale", 1.0 / std::sqrt((double)kHeadDim)),
                               RAD_STR("dtype", "bf16"),
                               RAD_INT("anchor", c.block ? 1 : 0),
                               RAD_INT("row_tail", 1)),
                    RAD_WEIGHTS(wsink));
                return (o && rad_op_resolved(b, o)) ? rw(b, o, { qbuf }, { obuf }) : 0;
            }
            return rw(b, RAD_OP(b, "hca_attn",
                                RAD_PARAMS(RAD_RANGE("M", min_m, max_m), RAD_INT("heads", nh),
                                           RAD_INT("latent_dim", kHeadDim), RAD_INT("ratio", 0),
                                           RAD_INT("window", c.window),
                                           RAD_INT("block_size", kRawBlock),
                                           RAD_F64("scale", 1.0 / std::sqrt((double)kHeadDim)),
                                           RAD_STR("dtype", "bf16"),
                                           RAD_INT("anchor", c.block ? 1 : 0)),
                                RAD_WEIGHTS(wsink)),
                      { qbuf }, { obuf });
        };
        op_attn = decl_hca_attn_op(lo_w, T, local_heads, w_sink, w.q, w.attn_out);
        if (head_sharded && !c.block && ar_overlap > 0 && !head_alias) {
            op_attn_tail = decl_hca_attn_op(lo_w, T, local_heads, w_sink, w.q, w.attn_out, 1);
        }
        op_o_rope = rw(b, decl_hca_rope(b, c, T, local_heads, 1, lo_w), { w.attn_out }, { w.attn_out });
        if (head_sharded) {
            const char* pdt = part_is_bf16(g) ? "bf16" : "f32";
            op_vha_partial = rw(b,
                                RAD_OP(b, "vha_postmix_partial",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                  RAD_INT("heads", local_heads),
                                                  RAD_INT("head_dim", kHeadDim),
                                                  RAD_INT("rank", kVhaRank),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(w_u)),
                                { w.attn_out }, { w.part });
            op_part_ar = rw(b, RAD_OP(b, "all_reduce",
                                      RAD_PARAMS(RAD_INT("world_size", g.world),
                                                 RAD_RANGE("numel", kVhaRank * kHeadDim,
                                                           T * kVhaRank * kHeadDim),
                                                 RAD_STR("dtype", pdt),
                                                 RAD_INT("exact", g.wire_exact ? 1 : 0),
                                                 RAD_INT("min_bytes", g.wire_min_bytes)),
                                      RAD_NOWEIGHTS),
                              { w.part }, { w.part });
            if (ar_overlap > 0) {
                op_part_ar_ov = rw(b, RAD_OP(b, "all_reduce",
                                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                                        RAD_RANGE("numel", kVhaRank * kHeadDim,
                                                                  T * kVhaRank * kHeadDim),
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
                                                     RAD_INT("head_dim", kHeadDim),
                                                     RAD_INT("rank", kVhaRank),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_WEIGHTS(w_v)),
                                   { w.attn_out, w.part }, { w.o_mix });
            }
        } else {
            op_vha = rw(b,
                        RAD_OP(b, "vha_postmix",
                               RAD_PARAMS(RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads),
                                          RAD_INT("head_dim", kHeadDim), RAD_INT("rank", kVhaRank),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_u, w_v)),
                        { w.attn_out }, { w.o_mix });
        }
        if (!op_attn || !op_o_rope ||
            (head_sharded ? (!op_vha_partial || !op_part_ar || (w.o_mix && !op_vha_finish)) : !op_vha))
            return RAD_E_INVAL;
        if (head_alias) {
            const int64_t h1_lo = (int64_t)g.attn_rank * local_heads_1;
            const int64_t h1_hi = h1_lo + local_heads_1;
            w_sink_1 = decl_w_alias(b, w_sink, nm.f("blk.%d.attn_sink_1.weight", l), RAD_F32,
                                    { local_heads_1 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, wg, h1_lo);
            w_u_1 = decl_w_alias(b, w_u, nm.f("blk.%d.attn_vha_u_1.weight", l), RAD_BF16,
                                 { local_heads_1, kVhaRank }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                                 wg, h1_lo);
            w_v_1 = decl_w_alias(b, w_v, nm.f("blk.%d.attn_vha_v_1.weight", l), RAD_BF16,
                                 { local_heads_1, kVhaRank }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                                 wg, h1_lo);
            if (!w_sink_1 || !w_u_1 || !w_v_1) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_sink_1, h1_lo, h1_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_u_1, h1_lo, h1_hi));
            RAD_ARCH_TRY(rad_weight_shard_span(b, w_v_1, h1_lo, h1_hi));
            op_attn_1 = decl_hca_attn_op(1, 1, local_heads_1, w_sink_1, w.q_1, w.attn_out_1);
            op_o_rope_1 = rw(b, decl_hca_rope(b, c, 1, local_heads_1, 1),
                             { w.attn_out_1 }, { w.attn_out_1 });
            const char* pdt1 = part_is_bf16(g) ? "bf16" : "f32";
            op_vha_partial_1 = rw(b,
                                  RAD_OP(b, "vha_postmix_partial",
                                         RAD_PARAMS(RAD_RANGE("M", 1, 1),
                                                    RAD_INT("heads", local_heads_1),
                                                    RAD_INT("head_dim", kHeadDim),
                                                    RAD_INT("rank", kVhaRank),
                                                    RAD_STR("dtype", "bf16")),
                                         RAD_WEIGHTS(w_u_1)),
                                  { w.attn_out_1 }, { w.part });
            op_part_ar_1 = rw(b, RAD_OP(b, "all_reduce",
                                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                                   RAD_RANGE("numel", kVhaRank * kHeadDim,
                                                             kVhaRank * kHeadDim),
                                                   RAD_STR("dtype", pdt1),
                                                   RAD_INT("exact", g.wire_exact ? 1 : 0),
                                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                                        RAD_NOWEIGHTS),
                              { w.part }, { w.part });
            op_vha_finish_1 = rw(b,
                                 RAD_OP(b, "vha_postmix_finish",
                                        RAD_PARAMS(RAD_RANGE("M", 1, 1),
                                                   RAD_INT("heads", local_heads_1),
                                                   RAD_INT("head_dim", kHeadDim),
                                                   RAD_INT("rank", kVhaRank),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(w_v_1)),
                                 { w.attn_out_1, w.part }, { w.o_mix_1 });
            if (!op_attn_1 || !op_o_rope_1 || !op_vha_partial_1 || !op_part_ar_1 || !op_vha_finish_1)
                return RAD_E_INVAL;
        }

        /* 5. Output gate + 8-group wo_a (IQ8R, or 4-group per rank when attn_world < world) * sigmoid + o_proj. */
        const int out_shard_row = out_sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int out_shard_col = out_sharded ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const int64_t odim_lo = out_sharded ? (int64_t)g.attn_rank * local_odim : 0;
        const int64_t odim_hi = out_sharded ? odim_lo + local_odim : 0;
        RAD_ARCH_TRY(gate_proj.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), local_odim, kQLora,
                                       out_shard_row, wg,
                                       { nm.ckpt("%s.gate_proj.weight", ckpt_attn) },
                                       w.c_q, w.gate, 0, {}, odim_lo, odim_hi));

        const char* wo_src = nm.ckpt("%s.linear_o_group_proj", ckpt_attn); /* no .weight */
        const bool wo_i8 = w.o_mix_act.q8_fed;
        const bool use_gate_hq = w.gated.q8_fed && w.gated.q8_rot &&
                                 rad_op_declared(b, "gate_had_quant_i8g") != 0;
        if (w.o_mix || head_alias) {
            op_wo_q = rw(b,
                         wo_i8 ? RAD_OP(b, "had_quant_act_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", local_qdim),
                                                   RAD_INT("group", w.o_mix_act.g8),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_NOWEIGHTS)
                               : RAD_OP(b, "quant_act_fp8",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", local_qdim),
                                                   RAD_INT("group", w.o_mix_act.group),
                                                   RAD_STR("dtype", "bf16"), RAD_INT("ue8m0", 1)),
                                        RAD_NOWEIGHTS),
                         w.o_mix ? std::initializer_list<rad_buf>{ w.o_mix }
                                 : std::initializer_list<rad_buf>{},
                         { w.o_mix_act.cq(), w.o_mix_act.cs() });
            if (!op_wo_q) return RAD_E_INVAL;
            if (head_alias) RAD_ARCH_TRY(rad_op_reads(b, op_wo_q, &w.o_mix_1, 1));
        }
        if (head_sharded && (local_heads == 32 || local_heads == 16)) {
            std::vector<RadParam> ivps = {
                RAD_RANGE("M", lo_w, T), RAD_INT("heads", local_heads), RAD_INT("head_dim", kHeadDim),
                RAD_INT("rank", kVhaRank), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                RAD_STR("dtype", "bf16")
            };
            append_yarn(ivps);
            op_irope_vha_partial = try_mf_op("hca_irope_vha_partial", ivps, { w_u },
                                             { w.attn_out }, { w.attn_out, w.part });
        }
        if (head_alias && (local_heads_1 == 32 || local_heads_1 == 16)) {
            std::vector<RadParam> ivps1 = {
                RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1), RAD_INT("head_dim", kHeadDim),
                RAD_INT("rank", kVhaRank), RAD_F64("theta", c.theta), RAD_F64("scale", 1.0),
                RAD_STR("dtype", "bf16")
            };
            append_yarn(ivps1);
            op_irope_vha_partial_1 = try_mf_op("hca_irope_vha_partial", ivps1, { w_u_1 },
                                               { w.attn_out_1 }, { w.attn_out_1, w.part });
        }
        if (head_sharded && wo_i8 && w.o_mix_act.g8 == 256 && local_heads * kHeadDim == local_qdim) {
            std::vector<RadParam> vhq = {
                RAD_RANGE("M", 1, T), RAD_INT("heads", local_heads), RAD_INT("head_dim", kHeadDim),
                RAD_INT("rank", kVhaRank), RAD_INT("group", 256), RAD_STR("dtype", "bf16")
            };
            op_vha_finish_hq = try_mf_op("vha_finish_had_quant_i8g", vhq, { w_v },
                                         { w.attn_out, w.part }, { w.o_mix_act.cq(), w.o_mix_act.cs() });
        }
        if (head_sharded && !w.o_mix && !op_vha_finish_hq) return RAD_E_INVAL;
        if (head_alias && wo_i8 && w.o_mix_act.g8 == 256 && local_heads_1 * kHeadDim == local_qdim) {
            std::vector<RadParam> vhq1 = {
                RAD_RANGE("M", 1, 1), RAD_INT("heads", local_heads_1), RAD_INT("head_dim", kHeadDim),
                RAD_INT("rank", kVhaRank), RAD_INT("group", 256), RAD_STR("dtype", "bf16")
            };
            op_vha_finish_hq_1 = try_mf_op("vha_finish_had_quant_i8g", vhq1, { w_v_1 },
                                           { w.attn_out_1, w.part }, { w.o_mix_act.cq(), w.o_mix_act.cs() });
        }
        for (int i = 0; i < og_count; ++i) {
            const int gi = og_base + i;
            const char* wnm = nm.f("blk.%d.attn_wo_a.%d.weight", l, gi);
            RAD_ARCH_TRY(map_rows(b, wnm, { { wo_src, (int)(gi * kOGroupOut), (int)kOGroupOut } }));
            wo_a[i].mapped = true;
            RAD_ARCH_TRY(wo_a[i].declare(b, nm, g, nm.f("blk.%d.attn_wo_a.%d", l, gi),
                                         kOGroupOut, kOGroupIn, RAD_SHARD_NONE, wg, { wo_src },
                                         w.o_mix_act, w.wo_tmp));
            /* A bf16 wo_a is declared (rad-convert plans a conversion from bf16 weights through
             * this declare) but not served: its group slices are not a bf16 GEMM's input. */
            wo_bf16 = wo_a[i].bf16;
            if ((!wo_a[i].bf16 && wo_a[i].i8 != wo_i8) || wo_a[i].w4 || wo_a[i].iqr || wo_a[i].ggml)
                return RAD_E_DTYPE;
            if (!use_gate_hq) {
                op_act_mul[i] = rw(b,
                                   RAD_OP(b, "act_mul",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kOGroupOut),
                                                     RAD_STR("act", "sigmoid"),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_NOWEIGHTS),
                                   { w.gate, w.wo_tmp }, { w.gated.x });
                if (!op_act_mul[i]) return RAD_E_INVAL;
            }
        }
        if (multi_ok && wo_i8 && w.o_mix_act.q8_fed && w.o_mix_act.q8_rot &&
            w.o_mix_act.g8 == RAD_I8_GROUP_WIDE && og_count >= 2 && (og_count % 2) == 0 &&
            rad_op_declared(b, "gemm_nt_q_multi")) {
            const int64_t m_hi = std::min<int64_t>(T, multi_max_m());
            for (int p = 0; p < og_count / 2; ++p) {
                const LinearQ& w0 = wo_a[2 * p];
                const LinearQ& w1 = wo_a[2 * p + 1];
                if (w0.i8_rot && !w0.iqr && !w0.op_q && !w0.viewed &&
                    w1.i8_rot && !w1.iqr && !w1.op_q && !w1.viewed) {
                    const rad_op o = RAD_OP_OPT(
                        b, "gemm_nt_q_multi",
                        RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", kOGroupIn),
                                   RAD_INT("group", RAD_I8_GROUP_WIDE), RAD_STR("dtype", "i8a8h"),
                                   RAD_INT("N0", kOGroupOut), RAD_INT("N1", kOGroupOut),
                                   RAD_INT("src0", 0), RAD_INT("src1", 1)),
                        RAD_WEIGHTS(w0.w, w0.ws, w1.w, w1.ws));
                    if (o && rad_op_resolved(b, o))
                        op_wo_multi[p] = rw(b, o, { w.o_mix_act.cq(), w.o_mix_act.cs() }, { w.wo_tmp });
                }
            }
        }
        if (use_gate_hq) {
            const auto mk_ghq = [&](bool with_x) {
                const rad_op h = og_count > 1
                    ? RAD_OP(b, "gate_had_quant_i8g",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", local_odim),
                                        RAD_INT("group", w.gated.g8), RAD_STR("dtype", "bf16"),
                                        RAD_STR("act", "sigmoid"), RAD_INT("x_groups", og_count)),
                             RAD_NOWEIGHTS)
                    : RAD_OP(b, "gate_had_quant_i8g",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", local_odim),
                                        RAD_INT("group", w.gated.g8), RAD_STR("dtype", "bf16"),
                                        RAD_STR("act", "sigmoid")),
                             RAD_NOWEIGHTS);
                return with_x
                    ? rw(b, h, { w.gate, w.wo_tmp }, { w.gated.cq(), w.gated.cs(), w.gated.x })
                    : rw(b, h, { w.gate, w.wo_tmp }, { w.gated.cq(), w.gated.cs() });
            };
            op_gate_hq_all = mk_ghq(c.calib_gated);
            if (!op_gate_hq_all) return RAD_E_INVAL;
        }
        if (!use_gate_hq) RAD_ARCH_TRY(gated_quant.declare(b, g, w.gated, local_odim));
        RAD_ARCH_TRY(o_proj.declare(b, nm, g, nm.f("blk.%d.attn_output", l), kEmbd, local_odim,
                                    out_shard_col, wg,
                                    { nm.ckpt("%s.o_proj.weight", ckpt_attn) },
                                    w.gated, w.out, 0, {}, odim_lo, odim_hi));
        if (q_up.bf16 || gate_proj.bf16) split_proj = false;
        /* Keep slice-pipelined buffers non-aliasing across head/tail reorders in deep_pipe,
         * and keep c_q live across op_vha_finish_hq -> gate_proj. */
        if (op_vha_partial) {
            rad_buf pre_keep[10];
            int n_pre = 0;
            pre_keep[n_pre++] = w.q_a_raw;
            if (w.c_q.x)    pre_keep[n_pre++] = w.c_q.x;
            if (w.c_q.cq()) pre_keep[n_pre++] = w.c_q.cq();
            if (w.c_q.cs()) pre_keep[n_pre++] = w.c_q.cs();
            pre_keep[n_pre++] = w.kv_tmp;
            pre_keep[n_pre++] = w.k_raw;
            if (w.q_raw != w.q) pre_keep[n_pre++] = w.q_raw;
            pre_keep[n_pre++] = w.q;
            if (w.comp_kg) pre_keep[n_pre++] = w.comp_kg;
            RAD_ARCH_TRY(rad_op_reads(b, op_vha_partial, pre_keep, n_pre));
            if (op_irope_vha_partial)
                RAD_ARCH_TRY(rad_op_reads(b, op_irope_vha_partial, pre_keep, n_pre));
        }
        if (o_proj.op) {
            rad_buf post_keep[8];
            int n_post = 0;
            if (w.c_q.x)    post_keep[n_post++] = w.c_q.x;
            if (w.c_q.cq()) post_keep[n_post++] = w.c_q.cq();
            if (w.c_q.cs()) post_keep[n_post++] = w.c_q.cs();
            if (w.gate)     post_keep[n_post++] = w.gate;
            if (w.attn_out) post_keep[n_post++] = w.attn_out;
            if (w.part)     post_keep[n_post++] = w.part;
            if (n_post > 0) RAD_ARCH_TRY(rad_op_reads(b, o_proj.op, post_keep, n_post));
        }

        /* Exclude the KV-store and compressor scratch planes from sharing with the Query arm so
         * Ctx::haz_mark emits unordered launches across QKV and compressor stages without aliasing. */
        for (rad_buf v : { w.kv_tmp, w.k_raw, w.comp_kg, w.stage, w.page, w.bpos, w.nc })
            if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        if (ar_overlap > 0) {
            if (w.part) RAD_ARCH_TRY(rad_buf_concurrent(b, w.part));
            if (split_proj) {
                for (rad_buf v : { w.cq_q_part, w.cq_s_part, w.c_q.cq(), w.c_q.cs(),
                                   w.k_raw_part, w.comp_kg_part })
                    if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
            }
        }

        caches = *out_caches;
        return RAD_OK;
    }

    /* The raw KV path alone over Wire::in's rows: kv_proj -> kv_layernorm -> RoPE at the batch's
     * positions -> the raw group's store. step() runs it between the query path and the
     * attention; a block drafter's context pass runs it over the features it projected into
     * Wire::in. */
    void store_kv_from_tmp(RadCtx* ctx, const RadBatch* batch, int64_t r0 = 0,
                           int64_t rows = 0) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t rn = rows > 0 ? rows : T - r0;
        if (rn <= 0) return;
        const auto* rawb = kv_batch(batch, caches.raw);
        if (!rawb || !rawb->slot_mapping || !batch->positions) {
            rad_step_fail(ctx, "ernie_hca: missing raw KV batch or positions");
            return;
        }
        const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
        if (op_kv_norm_rope_store) {
            RAD_ISSUE_N(ctx, op_kv_norm_rope_store, rn, brows(w.kv_tmp, rn), RAD_W(w_kv_norm),
                        (r0 == 0 && rn == T) ? rope_pos1(batch, T)
                                             : praw(pos_src + r0, RAD_I32, rn),
                        praw(rawb->slot_mapping + r0, RAD_I32, rn),
                        kv_cache(caches.raw, layer));
        } else {
            RAD_ISSUE_N(ctx, op_kv_norm, rn, brows(w.kv_tmp, rn), RAD_W(w_kv_norm), brows(w.k_raw, rn));
            RAD_ISSUE_N(ctx, op_k_rope, rn, brows(w.k_raw, rn),
                        (r0 == 0 && rn == T) ? rope_pos1(batch, T)
                                             : praw(pos_src + r0, RAD_I32, rn));
            RAD_ISSUE_N(ctx, op_kv_store, rn,
                        bcol(w.k_raw, 0, kHeadDim / 2, rn),
                        bcol(w.k_raw, kHeadDim / 2, kHeadDim / 2, rn),
                        praw(rawb->slot_mapping + r0, RAD_I32, rn),
                        kv_cache(caches.raw, layer));
        }
    }

    void store_kv(RadCtx* ctx, const RadBatch* batch, int64_t r0 = 0, int64_t rows = 0,
                  int64_t in_r0 = -1) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t rn = rows > 0 ? rows : T - r0;
        if (rn <= 0) return;
        const int64_t src_r0 = in_r0 >= 0 ? in_r0 : r0;
        kv_proj.step(ctx, w.in, w.kv_tmp, T, src_r0, rn, 0);
        store_kv_from_tmp(ctx, batch, r0, rn);
    }

    void step(RadCtx* ctx, const RadBatch* batch) const {
        if (attn_zero) {
            /* The attention-zero rank joins the head-split slab's collective with a zero fill: it
             * carries no heads, so the only thing it contributes is a zero. */
            if (!ctx || !batch || batch->n_tok < 1) return;
            const int64_t T = batch->n_tok;
            const bool use_alias = T == 1 && head_alias;
            if (!op_part_ar && !(use_alias && op_part_ar_1)) return;
            RAD_ISSUE_N(ctx, use_alias ? op_fill_1 : op_fill, T, brows(w.part, T));
            RAD_ISSUE_N(ctx, use_alias ? op_part_ar_1 : op_part_ar,
                        T * kVhaRank * kHeadDim, brows(w.part, T), RAD_NONE);
            return;
        }
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        const auto* rawb = kv_batch(batch, caches.raw);
        if (!rawb || !rawb->slot_mapping || !batch->positions || !batch->cu_seqlens ||
            !rawb->block_table) {
            rad_step_fail(ctx, "ernie_hca: missing raw KV batch or sequence bounds");
            return;
        }
        if (c.ratio > 0 && !caches.state) {
            rad_step_fail(ctx, "ernie_hca: missing compressor state cache");
            return;
        }
        const bool use_alias = T == 1 && head_alias;
        const int64_t nh = use_alias ? local_heads_1 : local_heads;
        const rad_buf q_raw_b = use_alias ? w.q_raw_1 : w.q_raw;
        const rad_buf q_b = use_alias ? w.q_1 : w.q;
        const rad_buf ao_b = use_alias ? w.attn_out_1 : w.attn_out;
        const rad_buf omix_b = use_alias ? w.o_mix_1 : w.o_mix;

        const auto* compb = c.ratio > 0 ? kv_batch(batch, caches.comp) : nullptr;
        const auto* st = c.ratio > 0 ? kv_batch(batch, caches.state) : nullptr;
        if (c.ratio > 0 && (!compb || !st || !compb->block_table || !st->state_index)) {
            rad_step_fail(ctx, "ernie_hca: missing comp or state KV batch");
            return;
        }
        const int64_t work =
            c.ratio > 0 ? std::max<int64_t>(1, std::min(max_work, T / c.ratio + S)) : 0;
        const int64_t s_pitch =
            (c.ratio > 0 && st->state_index_pitch > 0) ? st->state_index_pitch : 1;

        /* Interleave the independent KV-store and compressor stages behind the 3 ordered Query
         * stages (q_nq -> q_up -> op_q_norm_rope) over non-aliased buffers so Ctx::haz_mark emits
         * unordered AQL dispatches before op_attn drains everything; or use row-split
         * collectives across TP ranks on long prompts (split_proj). */
        const bool do_split = split_proj && T >= kSplitProjMin && !use_alias &&
                              !c.calib_skip_kv_store && batch->ckpt_cut <= 0;
        if (do_split) {
            const int64_t rp = split_part_rows(T, g.world);
            const int64_t r_lo = (int64_t)g.rank * rp;
            const int64_t my_n = std::max<int64_t>(0, std::min<int64_t>(rp, T - r_lo));
            const int64_t cq_sc = kQLora / w.c_q.cg();
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            if (my_n > 0) {
                q_down.step(ctx, w.in, w.q_a_raw, T, r_lo, my_n, 0);
                if (q_nq.fused) {
                    RAD_ISSUE_N(ctx, q_nq.op_norm, my_n, brows(w.q_a_raw, my_n), RAD_NONE,
                                RAD_W(w_q_norm), brows(w.cq_q_part, my_n),
                                brows(w.cq_s_part, my_n), brows(w.c_q.x, my_n));
                } else {
                    RAD_ISSUE_N(ctx, q_nq.op_norm, my_n, brows(w.q_a_raw, my_n), RAD_W(w_q_norm),
                                brows(w.c_q.x, my_n));
                    RAD_ISSUE(ctx, q_nq.q.op, brows(w.c_q.x, my_n), brows(w.cq_q_part, my_n),
                              brows(w.cq_s_part, my_n));
                }
            }
            RAD_ISSUE_N(ctx, op_gather_cq_q, rp * kQLora, brows(w.cq_q_part, rp),
                        brows(w.c_q.cq(), g.world * rp));
            RAD_ISSUE_N(ctx, op_gather_cq_s, rp * cq_sc, brows(w.cq_s_part, rp),
                        brows(w.c_q.cs(), g.world * rp));
            if (my_n > 0) {
                kv_proj.step(ctx, w.in, w.kv_tmp, T, r_lo, my_n, 0);
                RAD_ISSUE_N(ctx, op_kv_norm, my_n, brows(w.kv_tmp, my_n), RAD_W(w_kv_norm),
                            brows(w.k_raw_part, my_n));
                RAD_ISSUE_N(ctx, op_k_rope, my_n, brows(w.k_raw_part, my_n),
                            praw(pos_src + r_lo, RAD_I32, my_n));
                if (c.ratio > 0) comp_proj.step(ctx, w.in, w.comp_kg_part, T, r_lo, my_n, 0);
            }
            RAD_ISSUE_N(ctx, op_gather_k_raw, rp * kHeadDim, brows(w.k_raw_part, rp),
                        brows(w.k_raw, g.world * rp));
            if (c.ratio > 0)
                RAD_ISSUE_N(ctx, op_gather_comp_kg, rp * 2 * kHeadDim, brows(w.comp_kg_part, rp),
                            brows(w.comp_kg, g.world * rp));
            q_up.step(ctx, w.c_q, q_raw_b, T);
            if (const rad_op qnr = use_alias ? op_q_norm_rope_1 : op_q_norm_rope) {
                RAD_ISSUE_N(ctx, qnr, T, brows(q_raw_b, T), rope_pos1(batch, T), brows(q_b, T));
            } else {
                RAD_ISSUE_N(ctx, op_q_norm_p, T * nh, brows(q_raw_b, T), brows(q_b, T));
                RAD_ISSUE_N(ctx, op_q_rope, T, brows(q_b, T), rope_pos1(batch, T));
            }
            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_work, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch),
                            praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                            RAD_NONE,
                            brows(w.stage, work * c.ratio),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            brows(w.nc, S));
                RAD_ISSUE_N(ctx, op_comp, work,
                            brows(w.stage, work * c.ratio),
                            RAD_W(w_ape),
                            RAD_W(w_comp_norm),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            kv_cache(caches.comp, layer));
                RAD_ISSUE_N(ctx, op_tail, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch));
            }
            RAD_ISSUE_N(ctx, op_kv_store, T,
                        bcol(w.k_raw, 0, kHeadDim / 2, T),
                        bcol(w.k_raw, kHeadDim / 2, kHeadDim / 2, T),
                        praw(rawb->slot_mapping, RAD_I32, T),
                        kv_cache(caches.raw, layer));
        } else {
            const bool qkv_fused = !c.calib_skip_kv_store && op_qkv_multi && T <= multi_max_m();
            const bool qkv_comp = qkv_fused && qkv_multi_has_comp && c.ratio > 0;
            const bool do_kv = !c.calib_skip_kv_store;
            if (qkv_fused) {
                if (qkv_multi_has_comp) {
                    RAD_ISSUE_N(ctx, op_qkv_multi, T,
                                brows(w.in.q8, T), brows(w.in.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(q_down.w), RAD_W(q_down.ws),
                                RAD_W(kv_proj.w), RAD_W(kv_proj.ws),
                                RAD_W(comp_proj.w), RAD_W(comp_proj.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(w.q_a_raw, T), brows(w.kv_tmp, T),
                                brows(w.comp_kg, T), RAD_NONE, RAD_NONE);
                } else {
                    RAD_ISSUE_N(ctx, op_qkv_multi, T,
                                brows(w.in.q8, T), brows(w.in.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(q_down.w), RAD_W(q_down.ws),
                                RAD_W(kv_proj.w), RAD_W(kv_proj.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(w.q_a_raw, T), brows(w.kv_tmp, T),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                }
            } else {
                q_down.step(ctx, w.in, w.q_a_raw, T);
            }
            q_nq.step(ctx, T, w_q_norm, w.q_a_raw, w.c_q);
            if (do_kv) {
                if (qkv_fused) {
                    if (op_kv_norm_rope_store) {
                        RAD_ISSUE_N(ctx, op_kv_norm_rope_store, T,
                                    brows(w.kv_tmp, T), RAD_W(w_kv_norm), rope_pos1(batch, T),
                                    praw(rawb->slot_mapping, RAD_I32, T), kv_cache(caches.raw, layer));
                    } else {
                        RAD_ISSUE_N(ctx, op_kv_norm, T, brows(w.kv_tmp, T), RAD_W(w_kv_norm),
                                    brows(w.k_raw, T));
                    }
                } else {
                    kv_proj.step(ctx, w.in, w.kv_tmp, T);
                }
            }
            if (c.ratio > 0 && !qkv_comp) comp_proj.step(ctx, w.in, w.comp_kg, T);

            (use_alias ? q_up_1 : q_up).step(ctx, w.c_q, q_raw_b, T);
            if (do_kv) {
                if (qkv_fused) {
                    if (!op_kv_norm_rope_store)
                        RAD_ISSUE_N(ctx, op_k_rope, T, brows(w.k_raw, T), rope_pos1(batch, T));
                } else {
                    if (op_kv_norm_rope_store) {
                        RAD_ISSUE_N(ctx, op_kv_norm_rope_store, T,
                                    brows(w.kv_tmp, T), RAD_W(w_kv_norm), rope_pos1(batch, T),
                                    praw(rawb->slot_mapping, RAD_I32, T), kv_cache(caches.raw, layer));
                    } else {
                        RAD_ISSUE_N(ctx, op_kv_norm, T, brows(w.kv_tmp, T), RAD_W(w_kv_norm),
                                    brows(w.k_raw, T));
                    }
                }
            }
            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_work, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch),
                            praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                            RAD_NONE,
                            brows(w.stage, work * c.ratio),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            brows(w.nc, S));
            }

            if (const rad_op qnr = use_alias ? op_q_norm_rope_1 : op_q_norm_rope) {
                RAD_ISSUE_N(ctx, qnr, T, brows(q_raw_b, T), rope_pos1(batch, T), brows(q_b, T));
            } else {
                RAD_ISSUE_N(ctx, use_alias ? op_q_norm_p_1 : op_q_norm_p, T * nh,
                            brows(q_raw_b, T), brows(q_b, T));
                RAD_ISSUE_N(ctx, use_alias ? op_q_rope_1 : op_q_rope, T, brows(q_b, T),
                            rope_pos1(batch, T));
            }
            if (do_kv && !op_kv_norm_rope_store && !qkv_fused)
                RAD_ISSUE_N(ctx, op_k_rope, T, brows(w.k_raw, T), rope_pos1(batch, T));

            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_comp, work,
                            brows(w.stage, work * c.ratio),
                            RAD_W(w_ape),
                            RAD_W(w_comp_norm),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            kv_cache(caches.comp, layer));

                /* Store tail AFTER hca_compress so speculative rollback preserves state. */
                if (S == 1 && batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu) {
                    const int64_t ck = batch->ckpt_cut;
                    for (int p = 0; p < 2; ++p) {
                        RAD_ISSUE_N(ctx, op_tail, p == 0 ? ck : T - ck,
                                    brows(w.comp_kg, T),
                                    praw(batch->positions, RAD_I32, T),
                                    praw(batch->ckpt_cu + p, RAD_I32, 2),
                                    kv_cache(caches.state, layer),
                                    praw2(st->state_index, RAD_I32, S, s_pitch));
                        if (p == 0) rad_ckpt_snap(ctx, caches.state, layer);
                    }
                } else {
                    RAD_ISSUE_N(ctx, op_tail, T,
                                brows(w.comp_kg, T),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1),
                                kv_cache(caches.state, layer),
                                praw2(st->state_index, RAD_I32, S, s_pitch));
                }
            }
            if (do_kv && !op_kv_norm_rope_store) {
                RAD_ISSUE_N(ctx, op_kv_store, T,
                            bcol(w.k_raw, 0, kHeadDim / 2, T),
                            bcol(w.k_raw, kHeadDim / 2, kHeadDim / 2, T),
                            praw(rawb->slot_mapping, RAD_I32, T),
                            kv_cache(caches.raw, layer));
            }
        }

        if (c.ratio > 0) {
            RAD_ISSUE_N(ctx, use_alias ? op_attn_1 : op_attn, T,
                        brows(q_b, T),
                        kv_cache(caches.comp, layer),
                        praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(use_alias ? w_sink_1 : w_sink),
                        brows(ao_b, T));
        } else {
            if (c.block && !rawb->seqused) {
                rad_step_fail(ctx, "ernie_hca: a drafter block stage requires the window's seqused");
                return;
            }
            RAD_ISSUE_N(ctx, use_alias ? op_attn_1 : op_attn, T,
                        brows(q_b, T),
                        RAD_NONE, RAD_NONE,
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(use_alias ? w_sink_1 : w_sink),
                        brows(ao_b, T));
        }

        /* Inverse RoPE -> VHA postmix -> gate -> 8x wo_a * sigmoid -> o_proj */
        if (wo_bf16) {
            rad_step_fail(ctx, "ernie_hca: wo_a is stored bf16; this plugin serves it block fp8 or IQ8R");
            return;
        }
        bool wo_q_done = false;
        if (use_alias || op_vha_partial) {
            const rad_op ivp = use_alias ? op_irope_vha_partial_1 : op_irope_vha_partial;
            if (ivp) {
                RAD_ISSUE_N(ctx, ivp, T, brows(ao_b, T), rope_pos1(batch, T),
                            RAD_W(use_alias ? w_u_1 : w_u), brows(w.part, T));
            } else {
                RAD_ISSUE_N(ctx, use_alias ? op_o_rope_1 : op_o_rope, T, brows(ao_b, T), rope_pos1(batch, T));
                RAD_ISSUE_N(ctx, use_alias ? op_vha_partial_1 : op_vha_partial, T, brows(ao_b, T),
                            RAD_W(use_alias ? w_u_1 : w_u), brows(w.part, T));
            }
            RAD_ISSUE_N(ctx, use_alias ? op_part_ar_1 : op_part_ar,
                        T * kVhaRank * kHeadDim, brows(w.part, T), RAD_NONE);
            const rad_op vhq = use_alias ? op_vha_finish_hq_1 : op_vha_finish_hq;
            if (vhq) {
                RAD_ISSUE_N(ctx, vhq, T, brows(ao_b, T), RAD_W(use_alias ? w_v_1 : w_v),
                            brows(w.part, T), brows(w.o_mix_act.cq(), T), brows(w.o_mix_act.cs(), T));
                wo_q_done = true;
            } else {
                RAD_ISSUE_N(ctx, use_alias ? op_vha_finish_1 : op_vha_finish, T, brows(ao_b, T),
                            RAD_W(use_alias ? w_v_1 : w_v), brows(w.part, T), brows(omix_b, T));
            }
        } else {
            RAD_ISSUE_N(ctx, use_alias ? op_o_rope_1 : op_o_rope, T, brows(ao_b, T), rope_pos1(batch, T));
            RAD_ISSUE_N(ctx, op_vha, T, brows(ao_b, T), RAD_W(w_u), RAD_W(w_v), brows(omix_b, T));
        }
        gate_proj.step(ctx, w.c_q, w.gate, T);
        const int64_t wg = w.o_mix_act.cg();
        const int64_t o_g0 = (head_sharded || use_alias) ? 0 : og_base;
        if (!wo_q_done) {
            RAD_ISSUE_N(ctx, op_wo_q, T,
                        bcol(omix_b, (int64_t)o_g0 * kOGroupIn, local_qdim, T),
                        brows(w.o_mix_act.cq(), T),
                        brows(w.o_mix_act.cs(), T));
        }
        /* Group i's output slice starts at i * T: disjoint rows let haz_mark overlap all
         * og_count GEMMs without an extra copy. */
        const int64_t T0 = T;
        const int64_t ngs_in = kOGroupIn / wg;
        if (og_count >= 2 && (og_count % 2) == 0 && op_wo_multi[0] && T <= multi_max_m()) {
            for (int p = 0; p < og_count / 2; ++p) {
                const int i0 = 2 * p, i1 = 2 * p + 1;
                if (op_wo_multi[p]) {
                    RAD_ISSUE_N(ctx, op_wo_multi[p], T,
                                bcol(w.o_mix_act.cq(), (int64_t)i0 * kOGroupIn, kOGroupIn, T),
                                bcol(w.o_mix_act.cs(), (int64_t)i0 * ngs_in, ngs_in, T),
                                bcol(w.o_mix_act.cq(), (int64_t)i1 * kOGroupIn, kOGroupIn, T),
                                bcol(w.o_mix_act.cs(), (int64_t)i1 * ngs_in, ngs_in, T),
                                RAD_NONE, RAD_NONE,
                                RAD_W(wo_a[i0].w), RAD_W(wo_a[i0].ws),
                                RAD_W(wo_a[i1].w), RAD_W(wo_a[i1].ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(w.wo_tmp, i0 * T0, T, kOGroupOut),
                                brow_slice(w.wo_tmp, i1 * T0, T, kOGroupOut),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                } else {
                    for (int i = i0; i <= i1; ++i)
                        RAD_ISSUE_N(ctx, wo_a[i].op, T,
                                    bcol(w.o_mix_act.cq(), (int64_t)i * kOGroupIn, kOGroupIn, T),
                                    bcol(w.o_mix_act.cs(), (int64_t)i * ngs_in, ngs_in, T),
                                    RAD_W(wo_a[i].w), RAD_W(wo_a[i].ws),
                                    brow_slice(w.wo_tmp, i * T0, T, kOGroupOut), RAD_NONE, RAD_NONE);
                }
            }
        } else {
            for (int i = 0; i < og_count; ++i) {
                RAD_ISSUE_N(ctx, wo_a[i].op, T,
                            bcol(w.o_mix_act.cq(), (int64_t)i * kOGroupIn, kOGroupIn, T),
                            bcol(w.o_mix_act.cs(), (int64_t)i * ngs_in, ngs_in, T),
                            RAD_W(wo_a[i].w), RAD_W(wo_a[i].ws),
                            brow_slice(w.wo_tmp, i * T0, T, kOGroupOut), RAD_NONE, RAD_NONE);
            }
        }
        if (op_gate_hq_all) {
            if (c.calib_gated)
                RAD_ISSUE_N(ctx, op_gate_hq_all, T, brows(w.gate, T),
                            brows(w.wo_tmp, (int64_t)og_count * T), brows(w.gated.cq(), T),
                            brows(w.gated.cs(), T), brows(w.gated.x, T));
            else
                RAD_ISSUE_N(ctx, op_gate_hq_all, T, brows(w.gate, T),
                            brows(w.wo_tmp, (int64_t)og_count * T), brows(w.gated.cq(), T),
                            brows(w.gated.cs(), T));
        } else {
            for (int i = 0; i < og_count; ++i) {
                RAD_ISSUE_N(ctx, op_act_mul[i], T,
                            bcol(w.gate, (int64_t)i * kOGroupOut, kOGroupOut, T),
                            brow_slice(w.wo_tmp, i * T0, T, kOGroupOut),
                            bcol(w.gated.x, (int64_t)i * kOGroupOut, kOGroupOut, T));
            }
            gated_quant.step(ctx, T);
        }
        o_proj.step(ctx, w.gated, w.out, T);
    }

    /* Pipelined prefill stages (non-attn_zero, T >= 2): pre-VHA runs full-T (with lane-1
     * overlapped row-split q_down/kv_proj/comp_proj when split_proj is active, or interleaved
     * non-aliased KV-store + compressor stages behind Query when !split_proj), then VHA partial /
     * part all-reduce / gate_proj / post-VHA + o_proj split into row pieces so every collective
     * runs on lane 1 beside compute. */
    void step_pre_vha(RadCtx* ctx, const RadBatch* batch, bool lane1 = false) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        const auto* rawb = kv_batch(batch, caches.raw);
        if (!rawb || !rawb->slot_mapping || !batch->positions || !batch->cu_seqlens ||
            !rawb->block_table) {
            rad_step_fail(ctx, "ernie_hca: missing raw KV batch or sequence bounds");
            return;
        }
        if (c.ratio > 0 && !caches.state) {
            rad_step_fail(ctx, "ernie_hca: missing compressor state cache");
            return;
        }
        const auto* compb = c.ratio > 0 ? kv_batch(batch, caches.comp) : nullptr;
        const auto* st = c.ratio > 0 ? kv_batch(batch, caches.state) : nullptr;
        if (c.ratio > 0 && (!compb || !st || !compb->block_table || !st->state_index)) {
            rad_step_fail(ctx, "ernie_hca: missing comp or state KV batch");
            return;
        }
        const int64_t work =
            c.ratio > 0 ? std::max<int64_t>(1, std::min(max_work, T / c.ratio + S)) : 0;
        const int64_t s_pitch =
            (c.ratio > 0 && st->state_index_pitch > 0) ? st->state_index_pitch : 1;

        const bool do_split = split_proj && T >= kSplitProjMin && !c.calib_skip_kv_store;
        if (do_split) {
            const int64_t rp = split_part_rows(T, g.world);
            const int64_t r_lo = (int64_t)g.rank * rp;
            const int64_t my_n = std::max<int64_t>(0, std::min<int64_t>(rp, T - r_lo));
            const int64_t cq_sc = kQLora / w.c_q.cg();
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            if (my_n > 0) {
                q_down.step(ctx, w.in, w.q_a_raw, T, r_lo, my_n, 0);
                if (q_nq.fused) {
                    RAD_ISSUE_N(ctx, q_nq.op_norm, my_n, brows(w.q_a_raw, my_n), RAD_NONE,
                                RAD_W(w_q_norm), brows(w.cq_q_part, my_n),
                                brows(w.cq_s_part, my_n), brows(w.c_q.x, my_n));
                } else {
                    RAD_ISSUE_N(ctx, q_nq.op_norm, my_n, brows(w.q_a_raw, my_n), RAD_W(w_q_norm),
                                brows(w.c_q.x, my_n));
                    RAD_ISSUE(ctx, q_nq.q.op, brows(w.c_q.x, my_n), brows(w.cq_q_part, my_n),
                              brows(w.cq_s_part, my_n));
                }
            }
            if (lane1) {
                rad_lane(ctx, 1);
                rad_lane_join(ctx, 0, 1);
            }
            RAD_ISSUE_N(ctx, op_gather_cq_q, rp * kQLora, brows(w.cq_q_part, rp),
                        brows(w.c_q.cq(), g.world * rp));
            RAD_ISSUE_N(ctx, op_gather_cq_s, rp * cq_sc, brows(w.cq_s_part, rp),
                        brows(w.c_q.cs(), g.world * rp));
            if (lane1) rad_lane(ctx, 0);

            /* Overlaps Gather 1 (c_q) on lane 1. */
            if (my_n > 0) {
                kv_proj.step(ctx, w.in, w.kv_tmp, T, r_lo, my_n, 0);
                RAD_ISSUE_N(ctx, op_kv_norm, my_n, brows(w.kv_tmp, my_n), RAD_W(w_kv_norm),
                            brows(w.k_raw_part, my_n));
                RAD_ISSUE_N(ctx, op_k_rope, my_n, brows(w.k_raw_part, my_n),
                            praw(pos_src + r_lo, RAD_I32, my_n));
                if (c.ratio > 0) comp_proj.step(ctx, w.in, w.comp_kg_part, T, r_lo, my_n, 0);
            }
            if (lane1) {
                rad_lane_join(ctx, 1, 0);
                rad_lane(ctx, 1);
                rad_lane_join(ctx, 0, 1);
            }
            RAD_ISSUE_N(ctx, op_gather_k_raw, rp * kHeadDim, brows(w.k_raw_part, rp),
                        brows(w.k_raw, g.world * rp));
            if (c.ratio > 0)
                RAD_ISSUE_N(ctx, op_gather_comp_kg, rp * 2 * kHeadDim, brows(w.comp_kg_part, rp),
                            brows(w.comp_kg, g.world * rp));
            if (lane1) rad_lane(ctx, 0);

            /* Overlaps Gather 2 (k_raw + comp_kg) on lane 1. */
            q_up.step(ctx, w.c_q, w.q_raw, T);
            if (op_q_norm_rope) {
                RAD_ISSUE_N(ctx, op_q_norm_rope, T, brows(w.q_raw, T), rope_pos1(batch, T),
                            brows(w.q, T));
            } else {
                RAD_ISSUE_N(ctx, op_q_norm_p, T * local_heads, brows(w.q_raw, T), brows(w.q, T));
                RAD_ISSUE_N(ctx, op_q_rope, T, brows(w.q, T), rope_pos1(batch, T));
            }
            if (lane1) rad_lane_join(ctx, 1, 0);

            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_work, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch),
                            praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                            RAD_NONE,
                            brows(w.stage, work * c.ratio),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            brows(w.nc, S));
                RAD_ISSUE_N(ctx, op_comp, work,
                            brows(w.stage, work * c.ratio),
                            RAD_W(w_ape),
                            RAD_W(w_comp_norm),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            kv_cache(caches.comp, layer));
                RAD_ISSUE_N(ctx, op_tail, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch));
            }
            RAD_ISSUE_N(ctx, op_kv_store, T,
                        bcol(w.k_raw, 0, kHeadDim / 2, T),
                        bcol(w.k_raw, kHeadDim / 2, kHeadDim / 2, T),
                        praw(rawb->slot_mapping, RAD_I32, T),
                        kv_cache(caches.raw, layer));
        } else {
            const bool qkv_fused = !c.calib_skip_kv_store && op_qkv_multi && T <= multi_max_m();
            const bool qkv_comp = qkv_fused && qkv_multi_has_comp && c.ratio > 0;
            const bool do_kv = !c.calib_skip_kv_store;
            if (qkv_fused) {
                if (qkv_multi_has_comp) {
                    RAD_ISSUE_N(ctx, op_qkv_multi, T,
                                brows(w.in.q8, T), brows(w.in.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(q_down.w), RAD_W(q_down.ws),
                                RAD_W(kv_proj.w), RAD_W(kv_proj.ws),
                                RAD_W(comp_proj.w), RAD_W(comp_proj.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(w.q_a_raw, T), brows(w.kv_tmp, T),
                                brows(w.comp_kg, T), RAD_NONE, RAD_NONE);
                } else {
                    RAD_ISSUE_N(ctx, op_qkv_multi, T,
                                brows(w.in.q8, T), brows(w.in.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(q_down.w), RAD_W(q_down.ws),
                                RAD_W(kv_proj.w), RAD_W(kv_proj.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(w.q_a_raw, T), brows(w.kv_tmp, T),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                }
            } else {
                q_down.step(ctx, w.in, w.q_a_raw, T);
            }
            q_nq.step(ctx, T, w_q_norm, w.q_a_raw, w.c_q);
            if (do_kv) {
                if (qkv_fused) {
                    if (op_kv_norm_rope_store) {
                        RAD_ISSUE_N(ctx, op_kv_norm_rope_store, T,
                                    brows(w.kv_tmp, T), RAD_W(w_kv_norm), rope_pos1(batch, T),
                                    praw(rawb->slot_mapping, RAD_I32, T), kv_cache(caches.raw, layer));
                    } else {
                        RAD_ISSUE_N(ctx, op_kv_norm, T, brows(w.kv_tmp, T), RAD_W(w_kv_norm),
                                    brows(w.k_raw, T));
                    }
                } else {
                    kv_proj.step(ctx, w.in, w.kv_tmp, T);
                }
            }
            if (c.ratio > 0 && !qkv_comp) comp_proj.step(ctx, w.in, w.comp_kg, T);

            q_up.step(ctx, w.c_q, w.q_raw, T);
            if (do_kv) {
                if (qkv_fused) {
                    if (!op_kv_norm_rope_store)
                        RAD_ISSUE_N(ctx, op_k_rope, T, brows(w.k_raw, T), rope_pos1(batch, T));
                } else {
                    if (op_kv_norm_rope_store) {
                        RAD_ISSUE_N(ctx, op_kv_norm_rope_store, T,
                                    brows(w.kv_tmp, T), RAD_W(w_kv_norm), rope_pos1(batch, T),
                                    praw(rawb->slot_mapping, RAD_I32, T), kv_cache(caches.raw, layer));
                    } else {
                        RAD_ISSUE_N(ctx, op_kv_norm, T, brows(w.kv_tmp, T), RAD_W(w_kv_norm),
                                    brows(w.k_raw, T));
                    }
                }
            }
            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_work, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch),
                            praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                            RAD_NONE,
                            brows(w.stage, work * c.ratio),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            brows(w.nc, S));
            }

            if (op_q_norm_rope) {
                RAD_ISSUE_N(ctx, op_q_norm_rope, T, brows(w.q_raw, T), rope_pos1(batch, T),
                            brows(w.q, T));
            } else {
                RAD_ISSUE_N(ctx, op_q_norm_p, T * local_heads, brows(w.q_raw, T), brows(w.q, T));
                RAD_ISSUE_N(ctx, op_q_rope, T, brows(w.q, T), rope_pos1(batch, T));
            }
            if (do_kv && !op_kv_norm_rope_store && !qkv_fused)
                RAD_ISSUE_N(ctx, op_k_rope, T, brows(w.k_raw, T), rope_pos1(batch, T));

            if (c.ratio > 0) {
                RAD_ISSUE_N(ctx, op_comp, work,
                            brows(w.stage, work * c.ratio),
                            RAD_W(w_ape),
                            RAD_W(w_comp_norm),
                            brows(w.page, work),
                            brows(w.bpos, work),
                            kv_cache(caches.comp, layer));
                RAD_ISSUE_N(ctx, op_tail, T,
                            brows(w.comp_kg, T),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1),
                            kv_cache(caches.state, layer),
                            praw2(st->state_index, RAD_I32, S, s_pitch));
            }
            if (do_kv && !op_kv_norm_rope_store) {
                RAD_ISSUE_N(ctx, op_kv_store, T,
                            bcol(w.k_raw, 0, kHeadDim / 2, T),
                            bcol(w.k_raw, kHeadDim / 2, kHeadDim / 2, T),
                            praw(rawb->slot_mapping, RAD_I32, T),
                            kv_cache(caches.raw, layer));
            }
        }

        if (c.ratio > 0) {
            RAD_ISSUE_N(ctx, op_attn, T,
                        brows(w.q, T),
                        kv_cache(caches.comp, layer),
                        praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(w_sink),
                        brows(w.attn_out, T));
        } else {
            RAD_ISSUE_N(ctx, op_attn, T,
                        brows(w.q, T),
                        RAD_NONE, RAD_NONE,
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(w_sink),
                        brows(w.attn_out, T));
        }
        if (!(op_vha_partial && op_irope_vha_partial))
            RAD_ISSUE_N(ctx, op_o_rope, T, brows(w.attn_out, T), rope_pos1(batch, T));
    }

    void step_pre_proj(RadCtx* ctx, const RadBatch* batch, int64_t r0, int64_t rn,
                       bool skip_comp = false) const {
        if (attn_zero || !ctx || !batch || rn < 1) return;
        const int64_t T = batch->n_tok;
        const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
        q_down.step(ctx, w.in, w.q_a_raw, T, r0, rn, r0);
        q_nq.step(ctx, T, w_q_norm, w.q_a_raw, w.c_q, r0, rn);
        if (!c.calib_skip_kv_store) {
            const auto* rawb = kv_batch(batch, caches.raw);
            if (!rawb || !rawb->slot_mapping) {
                rad_step_fail(ctx, "ernie_hca: missing raw KV batch");
                return;
            }
            if (op_kv_norm_rope_store) {
                kv_proj.step(ctx, w.in, w.kv_tmp, T, r0, rn, r0);
                RAD_ISSUE_N(ctx, op_kv_norm_rope_store, rn,
                            brow_slice(w.kv_tmp, r0, rn, kHeadDim), RAD_W(w_kv_norm),
                            praw(pos_src + r0, RAD_I32, rn),
                            praw(rawb->slot_mapping + r0, RAD_I32, rn),
                            kv_cache(caches.raw, layer));
            } else {
                kv_proj.step(ctx, w.in, w.kv_tmp, T, r0, rn, r0);
                RAD_ISSUE_N(ctx, op_kv_norm, rn, brow_slice(w.kv_tmp, r0, rn, kHeadDim),
                            RAD_W(w_kv_norm), brow_slice(w.k_raw, r0, rn, kHeadDim));
                RAD_ISSUE_N(ctx, op_k_rope, rn, brow_slice(w.k_raw, r0, rn, kHeadDim),
                            praw(pos_src + r0, RAD_I32, rn));
                RAD_ISSUE_N(ctx, op_kv_store, rn,
                            bcol_at(w.k_raw, r0, kHeadDim, 0, kHeadDim / 2, rn),
                            bcol_at(w.k_raw, r0, kHeadDim, kHeadDim / 2, kHeadDim / 2, rn),
                            praw(rawb->slot_mapping + r0, RAD_I32, rn),
                            kv_cache(caches.raw, layer));
            }
        }
        if (c.ratio > 0 && !skip_comp) comp_proj.step(ctx, w.in, w.comp_kg, T, r0, rn, r0);
        q_up.step(ctx, w.c_q, w.q_raw, T, r0, rn, r0);
        if (op_q_norm_rope) {
            RAD_ISSUE_N(ctx, op_q_norm_rope, rn,
                        brow_slice(w.q_raw, r0, rn, local_qdim),
                        praw(pos_src + r0, RAD_I32, rn),
                        brow_slice(w.q, r0, rn, local_qdim));
        } else {
            RAD_ISSUE_N(ctx, op_q_norm_p, rn * local_heads, brow_slice(w.q_raw, r0, rn, local_qdim),
                        brow_slice(w.q, r0, rn, local_qdim));
            RAD_ISSUE_N(ctx, op_q_rope, rn, brow_slice(w.q, r0, rn, local_qdim),
                        praw(pos_src + r0, RAD_I32, rn));
        }
    }

    void step_pre_comp(RadCtx* ctx, const RadBatch* batch, int64_t comp_r0, int64_t comp_rn) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1 || c.ratio <= 0) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        if (!caches.state) {
            rad_step_fail(ctx, "ernie_hca: missing compressor state cache");
            return;
        }
        const auto* compb = kv_batch(batch, caches.comp);
        const auto* st = kv_batch(batch, caches.state);
        if (!compb || !st || !compb->block_table || !st->state_index) {
            rad_step_fail(ctx, "ernie_hca: missing comp or state KV batch");
            return;
        }
        if (comp_rn > 0) comp_proj.step(ctx, w.in, w.comp_kg, T, comp_r0, comp_rn, comp_r0);
        const int64_t work = std::max<int64_t>(1, std::min(max_work, T / c.ratio + S));
        const int64_t s_pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        RAD_ISSUE_N(ctx, op_work, T,
                    brows(w.comp_kg, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                    kv_cache(caches.state, layer),
                    praw2(st->state_index, RAD_I32, S, s_pitch),
                    praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                    RAD_NONE,
                    brows(w.stage, work * c.ratio),
                    brows(w.page, work),
                    brows(w.bpos, work),
                    brows(w.nc, S));
        RAD_ISSUE_N(ctx, op_comp, work,
                    brows(w.stage, work * c.ratio),
                    RAD_W(w_ape),
                    RAD_W(w_comp_norm),
                    brows(w.page, work),
                    brows(w.bpos, work),
                    kv_cache(caches.comp, layer));
        RAD_ISSUE_N(ctx, op_tail, T,
                    brows(w.comp_kg, T),
                    praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1),
                    kv_cache(caches.state, layer),
                    praw2(st->state_index, RAD_I32, S, s_pitch));
    }

    void step_attn_slice(RadCtx* ctx, const RadBatch* batch, int64_t r0, int64_t rn,
                         bool is_tail) const {
        if (attn_zero || !ctx || !batch || rn < 1) return;
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        const auto* rawb = kv_batch(batch, caches.raw);
        if (!rawb || !batch->positions || !batch->cu_seqlens || !rawb->block_table) {
            rad_step_fail(ctx, "ernie_hca: missing raw KV batch or sequence bounds");
            return;
        }
        const rad_op aop = (is_tail && op_attn_tail) ? op_attn_tail : op_attn;
        if (c.ratio > 0) {
            const auto* compb = kv_batch(batch, caches.comp);
            if (!compb || !compb->block_table) {
                rad_step_fail(ctx, "ernie_hca: missing comp KV batch");
                return;
            }
            RAD_ISSUE_N(ctx, aop, rn,
                        brow_slice(w.q, r0, rn, local_qdim),
                        kv_cache(caches.comp, layer),
                        praw2(compb->block_table, RAD_I32, S, compb->block_table_pitch),
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(w_sink),
                        brow_slice(w.attn_out, r0, rn, local_qdim));
        } else {
            RAD_ISSUE_N(ctx, aop, rn,
                        brow_slice(w.q, r0, rn, local_qdim),
                        RAD_NONE, RAD_NONE,
                        kv_cache(caches.raw, layer),
                        praw2(rawb->block_table, RAD_I32, S, rawb->block_table_pitch),
                        rawb->seqused ? praw(rawb->seqused, RAD_I32, S) : RAD_NONE,
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_W(w_sink),
                        brow_slice(w.attn_out, r0, rn, local_qdim));
        }
        if (!(op_vha_partial && op_irope_vha_partial)) {
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            RAD_ISSUE_N(ctx, op_o_rope, rn, brow_slice(w.attn_out, r0, rn, local_qdim),
                        praw(pos_src + r0, RAD_I32, rn));
        }
    }

    void step_pre_attn(RadCtx* ctx, const RadBatch* batch) const {
        if (attn_zero || !ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        if (c.ratio > 0) step_pre_comp(ctx, batch, 0, 0);
        step_attn_slice(ctx, batch, 0, T, false);
    }

    void step_vha_partial(RadCtx* ctx, const RadBatch* batch, int64_t r0, int64_t rn) const {
        if (!op_vha_partial) return;
        if (op_irope_vha_partial && batch) {
            const int32_t* pos_src = batch->rope_pos ? batch->rope_pos : batch->positions;
            RAD_ISSUE_N(ctx, op_irope_vha_partial, rn,
                        brow_slice(w.attn_out, r0, rn, local_heads * kHeadDim),
                        praw(pos_src + r0, RAD_I32, rn),
                        RAD_W(w_u),
                        brow_slice(w.part, r0, rn, kVhaRank * kHeadDim));
        } else {
            RAD_ISSUE_N(ctx, op_vha_partial, rn,
                        brow_slice(w.attn_out, r0, rn, local_heads * kHeadDim),
                        RAD_W(w_u),
                        brow_slice(w.part, r0, rn, kVhaRank * kHeadDim));
        }
    }

    void issue_part_ar(RadCtx* ctx, int64_t r0, int64_t rn, bool beside = true) const {
        if (!op_part_ar) return;
        RAD_ISSUE_N(ctx, beside && op_part_ar_ov ? op_part_ar_ov : op_part_ar,
                    rn * kVhaRank * kHeadDim,
                    brow_slice(w.part, r0, rn, kVhaRank * kHeadDim), RAD_NONE);
    }

    void step_gate(RadCtx* ctx, int64_t T) const {
        gate_proj.step(ctx, w.c_q, w.gate, T);
    }

    void step_post_vha(RadCtx* ctx, int64_t T, int64_t r0, int64_t rn) const {
        if (wo_bf16) {
            rad_step_fail(ctx, "ernie_hca: wo_a is stored bf16; this plugin serves it block fp8 or IQ8R");
            return;
        }
        bool wo_q_done = false;
        if (op_vha_partial) {
            if (op_vha_finish_hq) {
                RAD_ISSUE_N(ctx, op_vha_finish_hq, rn,
                            brow_slice(w.attn_out, r0, rn, local_heads * kHeadDim),
                            RAD_W(w_v),
                            brow_slice(w.part, r0, rn, kVhaRank * kHeadDim),
                            brows(w.o_mix_act.cq(), rn),
                            brows(w.o_mix_act.cs(), rn));
                wo_q_done = true;
            } else {
                RAD_ISSUE_N(ctx, op_vha_finish, rn,
                            brow_slice(w.attn_out, r0, rn, local_heads * kHeadDim),
                            RAD_W(w_v),
                            brow_slice(w.part, r0, rn, kVhaRank * kHeadDim),
                            brows(w.o_mix, rn));
            }
        } else {
            RAD_ISSUE_N(ctx, op_vha, rn,
                        brow_slice(w.attn_out, r0, rn, local_heads * kHeadDim),
                        RAD_W(w_u), RAD_W(w_v), brows(w.o_mix, rn));
        }
        const int64_t wg = w.o_mix_act.cg();
        const int64_t o_g0 = head_sharded ? 0 : og_base;
        if (!wo_q_done) {
            RAD_ISSUE_N(ctx, op_wo_q, rn,
                        bcol(w.o_mix, (int64_t)o_g0 * kOGroupIn, local_qdim, rn),
                        brows(w.o_mix_act.cq(), rn),
                        brows(w.o_mix_act.cs(), rn));
        }
        const int64_t ngs_in = kOGroupIn / wg;
        for (int i = 0; i < og_count; ++i) {
            RAD_ISSUE_N(ctx, wo_a[i].op, rn,
                        bcol(w.o_mix_act.cq(), (int64_t)i * kOGroupIn, kOGroupIn, rn),
                        bcol(w.o_mix_act.cs(), (int64_t)i * ngs_in, ngs_in, rn),
                        RAD_W(wo_a[i].w), RAD_W(wo_a[i].ws),
                        brow_slice(w.wo_tmp, (int64_t)i * rn, rn, kOGroupOut), RAD_NONE, RAD_NONE);
        }
        if (op_gate_hq_all) {
            if (c.calib_gated)
                RAD_ISSUE_N(ctx, op_gate_hq_all, rn,
                            brow_slice(w.gate, r0, rn, local_odim),
                            brows(w.wo_tmp, (int64_t)og_count * rn),
                            brows(w.gated.cq(), rn), brows(w.gated.cs(), rn),
                            brows(w.gated.x, rn));
            else
                RAD_ISSUE_N(ctx, op_gate_hq_all, rn,
                            brow_slice(w.gate, r0, rn, local_odim),
                            brows(w.wo_tmp, (int64_t)og_count * rn),
                            brows(w.gated.cq(), rn), brows(w.gated.cs(), rn));
        } else {
            for (int i = 0; i < og_count; ++i) {
                RAD_ISSUE_N(ctx, op_act_mul[i], rn,
                            bcol_at(w.gate, r0, local_odim, (int64_t)i * kOGroupOut, kOGroupOut, rn),
                            brow_slice(w.wo_tmp, (int64_t)i * rn, rn, kOGroupOut),
                            bcol(w.gated.x, (int64_t)i * kOGroupOut, kOGroupOut, rn));
            }
            gated_quant.step(ctx, rn);
        }
        o_proj.step(ctx, w.gated, w.out, T, 0, rn, r0);
    }
};

} // namespace arch
} // namespace rad
#endif
