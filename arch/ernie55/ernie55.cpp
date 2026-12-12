/* ernie55 -- ERNIE-5.5-Flash (`model_type: ernie5_5_moe`) served with an IQ8R trunk (rotated int8
 * codes at group 256) and byte-exact OCP MXFP4 routed experts (data/recipes/ernie55-iq8r.recipe):
 * four mHC residual streams over 37 HCA layers (heavily compressed attention: one entry per 128
 * tokens plus a 128-token window) and 6 DSA layers (absorbed MLA over a token-level indexer's top
 * 2048 plus the window), a dense SiTU layer 0 and 42 latent MoE layers (512 MXFP4 experts at top 10
 * in a 2048-wide latent, W4A8 as Baidu trained them), and a multimax logit head.
 * With --num-speculative-tokens 7 the bundled DSpark drafter (model.mtp.*) proposes a block of
 * seven: three more H+MoE layers over the outputs of trunk layers 40, 41 and 42.
 * docs/ARCHITECTURES.md describes the model, its drafter and their traps.
 *
 * The blocks live in arch/common (installed as <arch/...>), one a file:
 *
 *   rad_block_glm_mhc.h      ManifoldConn  the four-stream residual read and write (eps outside)
 *   rad_block_ernie_hca.h    ErnieHca      the 37 HCA layers, their window, entries and compressor
 *   rad_block_ernie_dsa.h    ErnieDsa      the 6 DSA layers, their latent and index caches
 *   rad_block_ernie_moe.h    ErnieDense    layer 0's SiTU feed-forward
 *                            ErnieMoe      the latent MoE of layers 1-42
 *   rad_block_ernie_dspark.h ErnieDspark   the bundled drafter: taps, context, stages, walk
 *
 * Tensor parallelism: the trunk is replicated on every rank and the routed experts are expert
 * parallel, whole even-pair slices of 512 a rank (equal at TP1/2/4/8; 172+170+170 at TP3). The
 * only collective of a layer is the
 * all-reduce of the routed experts' 2048-wide latent sum, before its norm; the vocabulary is
 * row-sharded with one all-reduce after the lookup. On cards without peer access every collective
 * goes through host memory, so this layout trades replicated attention reads for no attention
 * collective (docs/ARCHITECTURES.md).
 *
 * This file declares the buffers the blocks share, places the blocks and issues the step's order.
 * Declaration order is liveness, and the issue order is the recorded pass, so both are kept as they
 * read here. This plugin uses only the public ABI and the installed common headers. */
#include <arch/rad_block_glm_mhc.h>
#include "rad_block_ernie_hca.h"
#include "rad_block_ernie_dsa.h"
#include "rad_block_ernie_moe.h"
#include "rad_block_ernie_dspark.h"
#include "rad_calib_ernie_exp.h"
#include <arch/rad_calib_full.h>
#include <arch/rad_expert_split.h>
#include "chat.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>

namespace ernie55 {
using namespace rad::arch;

constexpr int64_t kLayers = 43, kEmbd = 4096, kStreams = 4, kVocab = 201216, kExperts = 512;
/* Layers 7, 14, 21, 28, 35 and 42 are DSA (`compress_ratios` -2); the rest HCA (128). */
inline bool is_dsa(int l) { return l > 0 && l % 7 == 0; }

/* 2-piece prefill pipelining (`RADIANCE_ERNIE_PIPE=1`), matching Hy4Flash's kPipeMinRows = 1024
 * so every piece stays inside the same bucket-table band as the full prefill chunk. */
constexpr int64_t kPipeMinRows = 1024;
inline bool pipe_env_on() {
    const char* e = std::getenv("RADIANCE_ERNIE_PIPE");
    return e && *e && std::strcmp(e, "0") != 0;
}
inline int64_t pipe_min_rows() {
    const char* e = std::getenv("RADIANCE_ERNIE_PIPE_MIN");
    const int64_t v = (e && *e) ? std::atoll(e) : 0;
    return v > 0 ? v : kPipeMinRows;
}
inline int64_t pipe_rows(int64_t T) {
    const char* e = std::getenv("RADIANCE_ERNIE_PIPE_ROWS");
    if (e && *e) {
        const int64_t v = std::atoll(e);
        if (v > 0 && v < T) return ((v + 63) / 64) * 64;
    }
    return ((T + 1) / 2 + 63) / 64 * 64;
}
inline bool pipe_cut_ok(int64_t n0, int64_t n1) {
    return n0 >= pipe_min_rows() && n1 >= pipe_min_rows();
}
inline bool pipe_lane() {
    const char* e = std::getenv("RADIANCE_ERNIE_PIPE_LANE");
    return !(e && *e && e[0] == '0');
}
inline void pipe_on1(RadCtx* c, const std::function<void()>& fn) {
    rad_lane(c, 1);
    rad_lane_join(c, 0, 1);
    fn();
    rad_lane(c, 0);
}
inline void pipe_wait1(RadCtx* c) { rad_lane_join(c, 1, 0); }
inline void pipe_issue(RadCtx* c, const std::function<void()>& fn) {
    if (pipe_lane()) pipe_on1(c, fn);
    else fn();
}
inline void pipe_join(RadCtx* c) {
    if (pipe_lane()) pipe_wait1(c);
}

inline void mhc_read_rows(RadCtx* c, const ManifoldConn& hc, int64_t r0, int64_t n) {
    RAD_ISSUE_N(c, hc.op_pre, n, brow_slice(hc.w.h, r0, n, hc.c.hc * hc.g.n_embd), RAD_W(hc.w_fn),
                RAD_W(hc.w_scale), RAD_W(hc.w_base), brow_slice(hc.w.x, r0, n, hc.g.n_embd),
                brow_slice(hc.w.post, r0, n, hc.c.hc),
                brow_slice(hc.w.comb, r0, n, hc.c.hc * hc.c.hc));
}
template <class ActT>
inline void mhc_read_nq_rows(RadCtx* c, const ManifoldConn& hc, int64_t r0, int64_t n,
                             rad_weight gain, const ActT& act) {
    if (act.x)
        RAD_ISSUE_N(c, hc.op_pre_nq, n, brow_slice(hc.w.h, r0, n, hc.c.hc * hc.g.n_embd),
                    RAD_W(hc.w_fn), RAD_W(hc.w_scale), RAD_W(hc.w_base), RAD_W(gain),
                    brow_slice(hc.w.x, r0, n, hc.g.n_embd), brow_slice(hc.w.post, r0, n, hc.c.hc),
                    brow_slice(hc.w.comb, r0, n, hc.c.hc * hc.c.hc),
                    brow_slice(act.cq(), r0, n, hc.g.n_embd),
                    brow_slice(act.cs(), r0, n, hc.g.n_embd / act.cg()),
                    brow_slice(act.x, r0, n, hc.g.n_embd));
    else
        RAD_ISSUE_N(c, hc.op_pre_nq, n, brow_slice(hc.w.h, r0, n, hc.c.hc * hc.g.n_embd),
                    RAD_W(hc.w_fn), RAD_W(hc.w_scale), RAD_W(hc.w_base), RAD_W(gain),
                    brow_slice(hc.w.x, r0, n, hc.g.n_embd), brow_slice(hc.w.post, r0, n, hc.c.hc),
                    brow_slice(hc.w.comb, r0, n, hc.c.hc * hc.c.hc),
                    brow_slice(act.cq(), r0, n, hc.g.n_embd),
                    brow_slice(act.cs(), r0, n, hc.g.n_embd / act.cg()));
}
inline void mhc_write_rows(RadCtx* c, const ManifoldConn& hc, int64_t r0, int64_t n) {
    RAD_ISSUE_N(c, hc.op_post, n, brow_slice(hc.w.y, r0, n, hc.g.n_embd),
                brow_slice(hc.w.h, r0, n, hc.c.hc * hc.g.n_embd),
                brow_slice(hc.w.post, r0, n, hc.c.hc),
                brow_slice(hc.w.comb, r0, n, hc.c.hc * hc.c.hc),
                brow_slice(hc.w.out, r0, n, hc.c.hc * hc.g.n_embd));
}

struct Layer {
    bool dsa = false;
    bool attn_skip_bf16 = false;
    bool ffn_skip_bf16 = false;
    ManifoldConn attn_hc{}, ffn_hc{};
    rad_weight    attn_gain = 0, ffn_gain = 0;
    NormQuantPair attn_nq{}, ffn_nq{};
    ErnieHca hca{};
    ErnieDsa sparse{};
    ErnieDense dense{};
    ErnieMoe moe{};
    /* The layer's calibration inputs (CalibFull sites), -1 where this run records none here: the
     * attention block's input, the query latent, wo_a's eight group inputs, the gated product
     * (o_proj's input), the feed-forward's input, the shared expert's and latent_out's inputs, and
     * layer 0's dense down input. */
    int cs_in = -1, cs_cq = -1, cs_wo[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }, cs_gated = -1,
        cs_ffn = -1, cs_sff = -1, cs_ln = -1, cs_dff = -1;
};
struct Model {
    Names nm{};
    Geom g{};
    /* The real declare's max_tok, also in a sizing declare, so DSA's multi-sequence chunking ops
     * match across arena-sizing probes. */
    int64_t score_tok = 0;
    std::vector<Layer> layers;
    /* The streams and the step's stream-wide buffers. */
    rad_buf h0 = 0, h1 = 0, x = 0, y = 0, post = 0, comb = 0, final_hidden = 0, logit_input = 0,
            logits = 0;
    /* The normalised layer input and its rotated int8 codes (group 256), read by every block. */
    ActQ act{};
    ErnieHca::Config hca_cfg{};
    ErnieHca::Wire hw{};
    ErnieHca::Caches hca_caches{};
    ErnieDsa::Wire dw{};
    ErnieDsa::Caches dsa_caches{};
    ErnieDense::Wire fw{};
    ErnieMoe::Config moe_cfg{};
    ErnieMoe::Wire mw{};
    /* The hot-first split's router labels (ErnieMoe::Config::order), [layer][label]; empty when
     * the experts keep their numbering. */
    std::vector<std::vector<int32_t>> ep_order;
    std::vector<uint8_t> layer_mod4;
    rad_weight token = 0, head = 0, final_gain = 0, hc_fn = 0, hc_scale = 0, hc_base = 0,
               mm_r = 0, mm_t = 0;
    /* IQ8R lm_head: gemm_nt_q over a self-quantised logit row, then cast to f32. Absent on a
     * bf16 head, which keeps logits_gemm. */
    bool head_iq8r = false;
    bool expand_hc = false;
    bool pipe_on = false;
    bool pipe_noted = false;
    bool moe_half_pass = false;
    LinearQ head_q{};
    ActQ head_act{};
    rad_buf head_bf16 = 0;
    rad_op embed = 0, embed_ar = 0, attn_ar = 0, attn_ar_ov = 0, ar_post_attn = 0, ar_post_l0 = 0,
           zero_y = 0, expand = 0, contract = 0, norm = 0, gather = 0, head_op = 0, head_cast = 0,
           multimax = 0;
    /* --calib-dir: trunk linear Hessians (`calib` when lo == 0) or routed-expert Hessians
     * (`exp_calib` when lo >= 1). */
    CalibFull     calib;
    ErnieExpCalib exp_calib;
    /* The attention-zero rank's stand-ins for the split inputs it joins the gathers of, by width. */
    std::map<int64_t, rad_buf> calib_dummy;
    /* wo_a's group inputs are columns of o_mix, which gram_accum reads whole rows of: each is
     * copied into this [max_tok, 4096] stage first. */
    rad_buf calib_stage = 0;
    rad_op  calib_copy = 0;
    /* The bundled DSpark drafter, declared when the serve drafts (or when calibrating layers
     * 43..45 via RAD_DRAFT_HISTORY): the trunk writes tapped layer means into `taps`. */
    bool draft = false;
    bool draft_calib = false;
    bool draft_coupling = false;
    bool calib_trunk = false;
    int tap_at[ErnieDspark::kTaps] = {};
    rad_buf taps = 0;
    rad_op op_tap[ErnieDspark::kTaps] = {};
    ErnieDspark ds{};
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    return rad_meta_geti(m, key, fallback);
}
static rad_op copy(RadBuilder* b, const Geom& g, rad_buf x, rad_buf y) {
    return rw(b,
              RAD_OP(b, "cast",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                     RAD_NOWEIGHTS),
              { x }, { y });
}
static rad_op rmsnorm(RadBuilder* b, const Geom& g, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b,
              RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(w)),
              { x }, { y });
}

/* ------------------------------------------------------------------ the shared activations */
static int stream_buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok;
    m.h0 = decl_b(b, nm.f("manifold"), RAD_BF16, { T, kStreams * kEmbd });
    m.h1 = decl_b(b, nm.f("manifold_mid"), RAD_BF16, { T, kStreams * kEmbd });
    m.x = decl_b(b, nm.f("collapsed"), RAD_BF16, { T, kEmbd });
    m.y = decl_b(b, nm.f("block_out"), RAD_BF16, { T, kEmbd });
    m.post = decl_b(b, nm.f("post"), RAD_F32, { T, kStreams });
    m.comb = decl_b(b, nm.f("mix"), RAD_F32, { T, kStreams * kStreams });
    m.act.x = decl_b(b, nm.f("normalized"), RAD_BF16, { T, kEmbd });
    RAD_ARCH_TRY(m.act.declare_trunk(b, nm, g, "normalized", kEmbd));
    /* final_hidden is consumed immediately by m.gather inside the same trunk step, and draft_taps
     * is consumed immediately by block_pass("context") on the exact same arena level before any
     * arena_step/set_level or lending can occur (keep PERSIST only under draft_calib). Moving both
     * to TRANSIENT lets them pack inside the transient arena and scale down to level-256 during
     * decode. */
    const bool shrink_persist = !m.draft_calib && [] {
        const char* s = std::getenv("RADIANCE_ERNIE_PERSIST_SHRINK");
        return !s || std::atoi(s) != 0;
    }();
    const int fh_kind = shrink_persist ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST;
    const int tap_kind = shrink_persist ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST;
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, kEmbd }, fh_kind);
    m.logit_input = decl_b(b, nm.f("logit_input"), RAD_BF16, { g.max_logit_rows, kEmbd });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    if (!m.h0 || !m.h1 || !m.x || !m.y || !m.post || !m.comb || !m.act.x || !m.final_hidden ||
        !m.logit_input || !m.logits)
        return RAD_E_INVAL;
    /* Written by the trunk step and read by the drafter's passes after it, row for row. */
    if ((m.draft || m.draft_calib) && !g.attn_zero) {
        m.taps = decl_b(b, nm.f("draft_taps"), RAD_BF16, { T, ErnieDspark::kTaps * kEmbd },
                        tap_kind);
        if (!m.taps) return RAD_E_INVAL;
    }
    return rad_declare_logits(b, m.logits);
}
static bool ernie_arena_pack_on() {
    static const bool on = [] {
        const char* s = std::getenv("RADIANCE_ERNIE_ARENA_PACK");
        return !s || std::atoi(s) != 0;
    }();
    return on;
}
static bool ernie_ffn_skip_bf16_on() {
    const char* s = std::getenv("RADIANCE_ERNIE_FFN_SKIP_BF16");
    return !s || std::atoi(s) != 0;
}

static int block_wires(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    m.hw.in = m.act;
    m.hw.out = m.y;
    m.dw.in = m.act;
    m.dw.out = m.y;
    m.fw.in = m.act;
    m.fw.out = m.y;
    m.mw.in = m.act;
    m.mw.out = m.y;
    const bool skip_bf16 = ernie_ffn_skip_bf16_on();
    const bool pack = ernie_arena_pack_on() && !m.calib_trunk && !g.attn_zero;
    if (pack) {
        RAD_ARCH_TRY(ErnieDense::declare_wire(b, nm, g, &m.fw, m.calib_trunk, skip_bf16));
        /* Shared lane-1 concurrent + persistent buffers: declared once and reused across layers
         * so rad_buf_concurrent keeps only what is touched across the lane-1 window while every
         * lane-0 per-layer transient (HCA/DSA/MoE/Dense/DSpark) packs into one peak layer. */
        const int64_t T = g.max_tok;
        const uint32_t part_dt = ErnieHca::part_is_bf16(g) ? RAD_BF16 : RAD_F32;
        const auto hsp = ErnieHca::split_of(g);
        const bool halias = ErnieHca::head_alias_ok(g);
        m.hw.part = hsp.heads ? decl_b(b, nm.f("hca.part"), part_dt,
                                       { T, ErnieHca::kVhaRank * ErnieHca::kHeadDim })
                  : halias    ? decl_b(b, nm.f("hca.part"), part_dt,
                                       { 1, ErnieHca::kVhaRank * ErnieHca::kHeadDim })
                              : 0;
        const auto dsp = ErnieDsa::split_of(g);
        const bool dalias = ErnieDsa::head_alias_ok(g);
        m.dw.part = dsp.heads ? decl_b(b, nm.f("dsa.part"), part_dt,
                                       { T, ErnieDsa::kVhaRank * ErnieDsa::kVHead })
                  : dalias    ? decl_b(b, nm.f("dsa.part"), part_dt,
                                       { 1, ErnieDsa::kVhaRank * ErnieDsa::kVHead })
                              : 0;
        const int64_t TP = g.world > 1 ? ErnieDsa::split_part_rows(T, g.world) * g.world : T;
        const int64_t part_r = g.world > 1 ? ErnieDsa::split_part_rows(T, g.world) : 0;
        m.dw.slots  = decl_b(b, nm.f("dsa.slots"), RAD_I32, { TP, ErnieDsa::kMaxSel });
        m.dw.length = decl_b(b, nm.f("dsa.length"), RAD_I32, { TP });
        if (g.world > 1) {
            m.dw.slots_part = decl_b(b, nm.f("dsa.slots_part"), RAD_I32,
                                     { part_r, ErnieDsa::kMaxSel });
            m.dw.len_part   = decl_b(b, nm.f("dsa.len_part"), RAD_I32, { part_r });
        }
        const bool hsp_proj = ErnieHca::split_proj_ok(g, m.hca_cfg);
        const int64_t h_P_sp = hsp_proj ? ErnieHca::split_part_rows(T, g.world) : 0;
        const int64_t h_T_cq = hsp_proj ? std::max<int64_t>(T, h_P_sp * g.world) : T;
        m.hw.kv_tmp = decl_b(b, nm.f("hca.kv_tmp"), RAD_BF16, { T, ErnieHca::kHeadDim });
        m.hw.k_raw  = decl_b(b, nm.f("hca.k_raw"), RAD_BF16, { h_T_cq, ErnieHca::kHeadDim });
        if (m.hca_cfg.ratio > 0) {
            const int64_t mw_b = T / m.hca_cfg.ratio + g.max_seqs;
            m.hw.comp_kg = decl_b(b, nm.f("hca.comp_kg"), RAD_BF16, { h_T_cq, 2 * ErnieHca::kHeadDim });
            m.hw.stage   = decl_b(b, nm.f("hca.stage"), RAD_BF16,
                                  { mw_b * m.hca_cfg.ratio, 2 * ErnieHca::kHeadDim });
            m.hw.page    = decl_b(b, nm.f("hca.page"), RAD_I32, { mw_b });
            m.hw.bpos    = decl_b(b, nm.f("hca.bpos"), RAD_I32, { mw_b });
            m.hw.nc      = decl_b(b, nm.f("hca.nc"), RAD_I32, { g.max_seqs });
            if (!m.hw.comp_kg || !m.hw.stage || !m.hw.page || !m.hw.bpos || !m.hw.nc)
                return RAD_E_INVAL;
        }
        const int64_t sn = ErnieMoe::shard_span(g, nullptr);
        const int64_t sff_w = sn ? sn : ErnieFfnShape::kSharedFF;
        const int64_t moe_slots = ErnieMoe::pass_rows(g, m.moe_cfg) * ErnieFfnShape::kTopK;
        m.mw.sgu  = decl_b(b, nm.f("ernie_moe.shared_gate_up"), RAD_BF16, { T, 2 * sff_w });
        m.mw.sout = decl_b(b, nm.f("ernie_moe.shared_out"), RAD_BF16, { T, ErnieFfnShape::kEmbd });
        m.mw.sff_x_name = nm.f("ernie_moe.shared_ff");
        RAD_ARCH_TRY(m.mw.sff.declare_trunk(b, nm, g, "ernie_moe.shared_ff", sff_w));
        const bool skip_sff_x = skip_bf16 && !m.moe_cfg.calib_sff && !g.w_bf16 &&
                                m.mw.sff.q8_fed && m.mw.sff.q8_rot &&
                                rad_op_declared(b, "gated_had_quant_i8g") != 0;
        m.mw.sff.x = skip_sff_x ? 0 : decl_b(b, nm.f("ernie_moe.shared_ff"), RAD_BF16, { T, sff_w });
        if (!skip_sff_x && !m.mw.sff.x) return RAD_E_INVAL;
        m.mw.sff_x_slot = std::make_shared<rad_buf>(m.mw.sff.x);
        m.mw.lat.x    = decl_b(b, nm.f("ernie_moe.latent"), RAD_BF16,
                               { T, ErnieFfnShape::kLatent });
        m.mw.moe.ecnt = decl_b(b, nm.f("ernie_moe.ecnt"), RAD_I32, { m.moe_cfg.n_expert },
                               RAD_BUF_PERSIST);
        m.mw.moe.edn  = decl_b(b, nm.f("ernie_moe.edn"), RAD_BF16,
                               { moe_slots, ErnieFfnShape::kLatent });
        if (((hsp.heads || halias) && !m.hw.part) || ((dsp.heads || dalias) && !m.dw.part) ||
            !m.hw.kv_tmp || !m.hw.k_raw || !m.dw.slots || !m.dw.length ||
            (g.world > 1 && (!m.dw.slots_part || !m.dw.len_part)) ||
            !m.mw.sgu || !m.mw.sout || !m.mw.lat.x || !m.mw.moe.ecnt || !m.mw.moe.edn)
            return RAD_E_INVAL;
        return RAD_OK;
    }
    RAD_ARCH_TRY(ErnieHca::declare_wire(b, nm, g, m.hca_cfg, &m.hw));
    RAD_ARCH_TRY(ErnieDsa::declare_wire(b, nm, g, &m.dw, m.score_tok));
    if (!g.attn_zero) {
        RAD_ARCH_TRY(ErnieDense::declare_wire(b, nm, g, &m.fw, m.calib_trunk, skip_bf16));
    }
    return ErnieMoe::declare_wire(b, nm, g, m.moe_cfg, &m.mw, "ernie_moe", 0, false, skip_bf16);
}

/* ------------------------------------------------------------------ calibration (--calib-dir)
 * The Hessian of each trunk linear's input over a --calib-corpus run, from the bf16 inputs the
 * served container's own GEMMs read. Every input but two is replicated on the attention ranks
 * (0 and 1 at TP3, one of which records a layer); the gated product (o_proj's input) and layer
 * 0's dense SiTU product are split across the attention ranks, so every rank joins their gather,
 * the attention-zero rank with a dummy buffer, and the Gram takes the whole row. */
static int calib_begin(RadBuilder* b, Model& m, const RadBuildCtx* ctx) {
    auto& g = m.g;
    if (!ctx->calib_dir || !*ctx->calib_dir) return RAD_OK;
    if (ctx->calib_layer_hi > 0 && ctx->calib_layer_lo >= 1) {
        m.exp_calib.init(ctx, g);
        if (m.exp_calib.on) {
            RAD_ARCH_TRY(m.exp_calib.declare_shared(ErnieMoe::pass_rows(g, m.moe_cfg)));
            m.moe_cfg.calib_exp_hook.fn  = ErnieExpCalib::hook;
            m.moe_cfg.calib_exp_hook.arg = &m.exp_calib;
        }
        return RAD_OK;
    }
    const int64_t lo = ctx->calib_layer_hi ? ctx->calib_layer_lo : 0;
    const int64_t hi = ctx->calib_layer_hi ? std::min<int64_t>(ctx->calib_layer_hi, kLayers) : kLayers;
    int64_t widest = 4096, split = 128;
    const bool sharded = g.attn_world < g.world;
    for (int64_t l = lo; l < hi; ++l) {
        const int64_t gated = is_dsa((int)l) ? 16384 : 8192;
        widest = std::max(widest, gated);
        if (sharded) split = std::max(split, gated / g.attn_world * g.world);
        if (l == 0) {
            widest = std::max<int64_t>(widest, 14336);
            if (sharded) split = std::max<int64_t>(split, 14336 / g.attn_world * g.world);
        }
    }
    m.calib.own_world = g.attn_world;
    RAD_ARCH_TRY(m.calib.begin(b, m.nm, g, ctx, kLayers, split, widest));
    if (m.calib.on && !g.attn_zero) {
        m.calib_stage = decl_b(b, m.nm.f("calib.stage"), RAD_BF16, { g.max_tok, kEmbd });
        if (!m.calib_stage) return RAD_E_INVAL;
        m.calib_copy = copy(b, g, m.hw.o_mix, m.calib_stage);
        if (!m.calib_copy) return RAD_E_INVAL;
    }
    if (m.calib.on && g.attn_zero && g.world > 1) {
        for (int64_t w : { (int64_t)4096, (int64_t)8192, (int64_t)7168 }) {
            rad_buf d = decl_b(b, m.nm.f("calib.dummy.%lld", (long long)w), RAD_BF16,
                               { g.max_tok, w });
            if (!d) return RAD_E_INVAL;
            m.calib_dummy[w] = d;
        }
    }
    return RAD_OK;
}
static int calib_sites(RadBuilder* b, Model& m, Layer& lay, int l) {
    auto& cf = m.calib;
    auto& g = m.g;
    if (!cf.records(l)) return RAD_OK;
    char stem[96], lins[256];
    auto add = [&](int* slot, const char* st, const char* li, rad_buf local, int64_t k_local,
                   int64_t K, int part = 0, int64_t col0 = 0) {
        *slot = (int)cf.sites.size();
        return cf.site(b, g, l, st, li, local, k_local, K, part, col0);
    };
    const bool sharded = g.attn_world < g.world;
    const int part = sharded ? g.attn_world : 0;
    const int64_t gated_k = is_dsa(l) ? 16384 : 8192;
    const ActQ& gated = lay.dsa ? m.dw.gated : m.hw.gated;
    if (!g.attn_zero) {
        std::snprintf(stem, sizeof stem, "blk.%d.attn_in.input", l);
        if (lay.dsa)
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_a,blk.%d.attn_kv_a_lat", l, l);
        else
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_a,blk.%d.attn_kv", l, l);
        RAD_ARCH_TRY(add(&lay.cs_in, stem, lins, m.act.x, kEmbd, kEmbd));
        std::snprintf(stem, sizeof stem, "blk.%d.attn_cq.input", l);
        if (lay.dsa)
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_b,blk.%d.attn_idx_wq_b,blk.%d.attn_gate",
                          l, l, l);
        else
            std::snprintf(lins, sizeof lins, "blk.%d.attn_q_up,blk.%d.attn_gate", l, l);
        RAD_ARCH_TRY(add(&lay.cs_cq, stem, lins, lay.dsa ? m.dw.c_q.x : m.hw.c_q.x, 1024, 1024));
        if (!lay.dsa)
            for (int gi = 0; gi < 8; ++gi) {
                std::snprintf(stem, sizeof stem, "blk.%d.attn_wo_a.%d.input", l, gi);
                std::snprintf(lins, sizeof lins, "blk.%d.attn_wo_a.%d", l, gi);
                RAD_ARCH_TRY(add(&lay.cs_wo[gi], stem, lins, m.calib_stage, 4096, 4096));
            }
    }
    std::snprintf(stem, sizeof stem, "blk.%d.attn_output.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.attn_output", l);
    if (!g.attn_zero)
        RAD_ARCH_TRY(add(&lay.cs_gated, stem, lins, gated.x,
                         sharded ? gated_k / g.attn_world : gated_k, gated_k, part));
    else if (sharded)
        RAD_ARCH_TRY(add(&lay.cs_gated, stem, lins, m.calib_dummy[gated_k / g.attn_world],
                         gated_k / g.attn_world, gated_k, part));
    if (l == 0) {
        std::snprintf(stem, sizeof stem, "blk.0.ffn_down.input");
        const int64_t F = sharded ? 14336 / g.attn_world : 14336;
        if (!g.attn_zero)
            RAD_ARCH_TRY(add(&lay.cs_dff, stem, "blk.0.ffn_down", m.fw.ff.x, F, 14336, part));
        else if (sharded)
            RAD_ARCH_TRY(add(&lay.cs_dff, stem, "blk.0.ffn_down", m.calib_dummy[14336 / g.attn_world],
                             14336 / g.attn_world, 14336, part));
        if (!g.attn_zero)
            RAD_ARCH_TRY(add(&lay.cs_ffn, "blk.0.ffn_in.input", "blk.0.ffn_gate_up", m.act.x, kEmbd,
                             kEmbd));
        return RAD_OK;
    }
    if (g.attn_zero) return RAD_OK;
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_in.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_gate_up_shexp,blk.%d.ffn_latent_in", l, l);
    RAD_ARCH_TRY(add(&lay.cs_ffn, stem, lins, m.act.x, kEmbd, kEmbd));
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_shexp.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_down_shexp", l);
    RAD_ARCH_TRY(add(&lay.cs_sff, stem, lins, m.mw.sff.x, 2048, 2048));
    std::snprintf(stem, sizeof stem, "blk.%d.ffn_latent_out.input", l);
    std::snprintf(lins, sizeof lins, "blk.%d.ffn_latent_out", l);
    return add(&lay.cs_ln, stem, lins, m.mw.ln.x, 2048, 2048);
}

/* ------------------------------------------------------------------ one layer */
static int connection(RadBuilder* b, Model& m, ManifoldConn& hc, const char* pre, const char* kind,
                      int l, const ManifoldConn::Wire& w) {
    ManifoldConn::Config c;
    c.hc = kStreams;
    c.iterations = 20;
    c.eps = m.g.eps;
    c.hc_eps = 1e-6;
    c.eps_outside = true;
    c.split = false;
    ManifoldConn::Src s;
    s.fn = m.nm.ckpt("%s.%s_hyper_connection.mapping_proj.weight", pre, kind);
    s.fn_transposed = true;
    s.scale_parts[0] = m.nm.ckpt("%s.%s_hyper_connection.alpha_pre", pre, kind);
    s.scale_parts[1] = m.nm.ckpt("%s.%s_hyper_connection.alpha_post", pre, kind);
    s.scale_parts[2] = m.nm.ckpt("%s.%s_hyper_connection.alpha_res", pre, kind);
    s.base = m.nm.ckpt("%s.%s_hyper_connection.bias", pre, kind);
    const char* name = m.nm.f("blk.%d.hc_%s", l, kind[0] == 's' ? "attn" : "ffn");
    return hc.declare(b, m.nm, m.g, l, name, c, w, s, true);
}
static int norm_quant(RadBuilder* b, Model& m, const char* declared, const char* src, int l,
                      rad_weight* gain, NormQuantPair* nq) {
    RAD_ARCH_TRY(map_copy(b, declared, src));
    *gain = decl_w(b, declared, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                   grp_layer(l));
    return *gain ? nq->declare(b, m.g, *gain, m.x, m.act, kEmbd) : RAD_E_INVAL;
}
static int layer(RadBuilder* b, Model& m, Layer& lay, int l) {
    auto& nm = m.nm;
    const auto& g = m.g;
    lay.dsa = is_dsa(l);
    const char* pre = nm.ckpt("model.layers.%d", l);
    RAD_ARCH_TRY(connection(b, m, lay.attn_hc, pre, "self_attention", l,
                            { m.h0, m.x, m.y, m.h1, m.post, m.comb }));
    const char* ap = nm.ckpt("%s.self_attn", pre);
    const bool skip_bf16 = ernie_ffn_skip_bf16_on();
    if (!g.attn_zero) {
        RAD_ARCH_TRY(norm_quant(b, m, nm.f("blk.%d.attn_norm.weight", l),
                                nm.ckpt("%s.input_layernorm.weight", pre), l, &lay.attn_gain,
                                &lay.attn_nq));
        if (skip_bf16 && !lay.dsa && g.i8_group == RAD_I8_GROUP_WIDE && !m.calib.records(l)) {
            if (m.hca_cfg.ratio == 0) {
                lay.attn_skip_bf16 = true;
            } else {
                const char* cproj_nm = nm.f("blk.%d.attn_comp_proj.weight", l);
                RAD_ARCH_TRY(map_concat(b, cproj_nm,
                                        { nm.ckpt("%s.core_attention.compressor.linear_wkv.weight",
                                                  ap),
                                          nm.ckpt("%s.core_attention.compressor.linear_wgate.weight",
                                                  ap) }));
                lay.hca.comp_proj.mapped = true;
                RadEncoding cenc{};
                lay.attn_skip_bf16 = weight_enc(b, cproj_nm, &cenc) && linear_is_iq8r(cenc);
            }
        }
        ActQ attn_act = m.act;
        if (lay.attn_skip_bf16) attn_act.x = 0;
        RAD_ARCH_TRY(lay.attn_hc.declare_pre_nq(b, lay.attn_gain, attn_act));
    }
    const int ov = m.pipe_on ? 1 : 0;
    const bool pack = ernie_arena_pack_on() && !m.calib_trunk && !g.attn_zero;
    if (lay.dsa) {
        ErnieDsa::Wire dw = m.dw;
        if (pack) {
            char pfx[32];
            std::snprintf(pfx, sizeof pfx, "blk.%d.dsa", l);
            dw = ErnieDsa::Wire{};
            dw.in = m.act;
            dw.out = m.y;
            dw.part = m.dw.part;
            dw.slots = m.dw.slots;
            dw.length = m.dw.length;
            dw.slots_part = m.dw.slots_part;
            dw.len_part = m.dw.len_part;
            RAD_ARCH_TRY(ErnieDsa::declare_wire(b, nm, g, &dw, m.score_tok, pfx,
                                                /*skip_dead_x=*/skip_bf16));
        }
        lay.sparse.ar_overlap = ov;
        RAD_ARCH_TRY(lay.sparse.declare(b, nm, g, l, dw, ap, &m.dsa_caches, m.calib.records(l),
                                        m.score_tok));
    } else {
        ErnieHca::Config hcfg = m.hca_cfg;
        hcfg.calib_gated = m.calib.records(l);
        ErnieHca::Wire hw = m.hw;
        if (pack) {
            char pfx[32];
            std::snprintf(pfx, sizeof pfx, "blk.%d.hca", l);
            hw = ErnieHca::Wire{};
            hw.in = m.act;
            hw.out = m.y;
            hw.part = m.hw.part;
            hw.kv_tmp = m.hw.kv_tmp;
            hw.k_raw = m.hw.k_raw;
            hw.comp_kg = m.hw.comp_kg;
            hw.stage = m.hw.stage;
            hw.page = m.hw.page;
            hw.bpos = m.hw.bpos;
            hw.nc = m.hw.nc;
            RAD_ARCH_TRY(ErnieHca::declare_wire(b, nm, g, hcfg, &hw, pfx,
                                                /*skip_dead_x=*/skip_bf16));
        }
        lay.hca.ar_overlap = ov;
        RAD_ARCH_TRY(lay.hca.declare(b, nm, g, l, hcfg, hw, ap, &m.hca_caches));
    }
    // The ffn connection is declared after the attention's post: declaration order is liveness.
    RAD_ARCH_TRY(lay.attn_hc.declare_post(b));
    RAD_ARCH_TRY(connection(b, m, lay.ffn_hc, pre, "mlp", l,
                            { m.h1, m.x, m.y, m.h0, m.post, m.comb }));
    if (!(l == 0 && g.attn_zero)) {
        RAD_ARCH_TRY(norm_quant(b, m, nm.f("blk.%d.ffn_norm.weight", l),
                                nm.ckpt("%s.post_attention_layernorm.weight", pre), l, &lay.ffn_gain,
                                &lay.ffn_nq));
        if (skip_bf16 && g.i8_group == RAD_I8_GROUP_WIDE && !m.calib.records(l)) {
            if (l == 0) {
                lay.ffn_skip_bf16 = true;
            } else {
                const char* rn = nm.f("blk.%d.ernie_router.weight", l);
                RAD_ARCH_TRY(map_concat(
                    b, rn, { nm.ckpt("%s.block_sparse_moe.gate.weight", pre),
                             nm.ckpt("%s.block_sparse_moe.gate.weight_1", pre) }));
                lay.moe.router_mapped = true;
                RadEncoding renc{};
                lay.ffn_skip_bf16 = weight_enc(b, rn, &renc) && linear_is_iq8r(renc);
            }
        }
        ActQ ffn_act = m.act;
        if (lay.ffn_skip_bf16) ffn_act.x = 0;
        RAD_ARCH_TRY(lay.ffn_hc.declare_pre_nq(b, lay.ffn_gain, ffn_act));
    }
    if (l == 0)
        RAD_ARCH_TRY(lay.dense.declare(b, nm, g, l, m.fw, nm.ckpt("%s.mlp", pre), m.calib_trunk));
    else {
        ErnieMoe::Wire mw = m.mw;
        if (pack) {
            char pfx[32];
            std::snprintf(pfx, sizeof pfx, "blk.%d.moe", l);
            mw = ErnieMoe::Wire{};
            mw.in = m.act;
            mw.out = m.y;
            mw.sgu = m.mw.sgu;
            mw.sout = m.mw.sout;
            mw.sff = m.mw.sff;
            mw.sff_x_name = m.mw.sff_x_name;
            mw.sff_x_slot = m.mw.sff_x_slot;
            mw.lat.x = m.mw.lat.x;
            mw.moe.edn = m.mw.moe.edn;
            RAD_ARCH_TRY(ErnieMoe::declare_wire(b, nm, g, m.moe_cfg, &mw, pfx, m.mw.moe.ecnt,
                                                /*skip_dead_x=*/skip_bf16,
                                                /*allow_skip_sff_x=*/skip_bf16));
        }
        lay.moe.ar_overlap = ov;
        RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, m.moe_cfg, mw,
                                     nm.ckpt("%s.block_sparse_moe", pre)));
    }
    RAD_ARCH_TRY(lay.ffn_hc.declare_post(b));
    /* A drafter tap reads the layer's output: the mean of the streams after its ffn write. */
    for (int t = 0; (m.draft || m.draft_calib) && !g.attn_zero && t < ErnieDspark::kTaps; ++t)
        if (m.tap_at[t] == l) {
            m.op_tap[t] = ErnieDspark::decl_tap(b, g, m.h0, m.taps);
            if (!m.op_tap[t]) return RAD_E_INVAL;
        }
    return calib_sites(b, m, lay, l);
}

/* ------------------------------------------------------------------ the head */
/* The learned contraction of the four streams (mhc_head, eps outside the root), the final norm,
 * the logits in f32 and multimax over them in place. */
static int head(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    RAD_ARCH_TRY(map_transpose(b, nm.f("output_hc.fn"), nm.ckpt("model.mhc_contract.hc_head_fn")));
    const char* hc_sc = nm.ckpt("model.mhc_contract.hc_head_scale");
    RAD_ARCH_TRY(map_concat(b, nm.f("output_hc.scale"), { hc_sc, hc_sc, hc_sc, hc_sc }));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_hc.base"), nm.ckpt("model.mhc_contract.hc_head_base")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.multimax_r"), nm.ckpt("model.lm_head.multimax_ranges")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.multimax_t"), nm.ckpt("model.lm_head.multimax_ts")));
    m.hc_fn = decl_w(b, nm.f("output_hc.fn"), RAD_F32, { kStreams, kStreams * kEmbd },
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.hc_scale = decl_w(b, nm.f("output_hc.scale"), RAD_F32, { kStreams }, RAD_ACCESS_PER_TOKEN,
                        RAD_SHARD_NONE, grp_model());
    m.hc_base = decl_w(b, nm.f("output_hc.base"), RAD_F32, { kStreams }, RAD_ACCESS_PER_TOKEN,
                       RAD_SHARD_NONE, grp_model());
    m.mm_r = decl_w(b, nm.f("output.multimax_r"), RAD_F32, { 4 }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    m.mm_t = decl_w(b, nm.f("output.multimax_t"), RAD_F32, { 4 }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_model());
    if (!m.hc_fn || !m.hc_scale || !m.hc_base || !m.mm_r || !m.mm_t) return RAD_E_INVAL;
    m.contract = rw(b,
                    RAD_OP(b, "mhc_head",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                      RAD_INT("hc", kStreams), RAD_F64("eps", g.eps),
                                      RAD_F64("hc_eps", 1e-6), RAD_INT("eps_outside", 1),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(m.hc_fn, m.hc_scale, m.hc_base)),
                    { m.h0 }, { m.x });
    m.norm = rmsnorm(b, g, m.final_gain, m.x, m.final_hidden);
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", kEmbd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    if (m.head_iq8r) {
        m.head_act.x = m.logit_input;
        RAD_ARCH_TRY(m.head_act.declare_trunk_self(b, nm, g, "logit_q", kEmbd, g.max_logit_rows));
        m.head_bf16 = decl_b(b, nm.f("logit_bf16"), RAD_BF16, { g.max_logit_rows, g.n_vocab });
        if (!m.head_bf16) return RAD_E_INVAL;
        m.head_q.access = RAD_ACCESS_VOCAB;
        m.head_q.mapped = true;
        RAD_ARCH_TRY(m.head_q.declare(b, nm, g, nm.f("output"), g.n_vocab, kEmbd, RAD_SHARD_ROW,
                                      grp_model(), { nm.ckpt("lm_head.weight") }, m.head_act,
                                      m.head_bf16, g.max_logit_rows));
        m.head = m.head_q.w;
        m.head_op = m.head_q.op;
        m.head_cast = cast_op(b, g.max_logit_rows, g.n_vocab, "bf16", "f32", m.head_bf16, m.logits);
        if (!m.head || !m.head_op || !m.head_q.op_q || !m.head_cast) return RAD_E_INVAL;
    } else {
        m.head_op =
            rw(b,
               RAD_OP(b, "logits_gemm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                 RAD_INT("n_embd", kEmbd), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(m.head)),
               { m.logit_input }, { m.logits });
        if (!m.head_op) return RAD_E_INVAL;
    }
    m.multimax = rw(b,
                    RAD_OP(b, "multimax",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_vocab),
                                      RAD_STR("dtype", "f32")),
                           RAD_WEIGHTS(m.mm_r, m.mm_t)),
                    { m.logits }, { m.logits });
    return m.contract && m.norm && m.gather && m.head_op && m.multimax &&
                   (!m.head_iq8r || m.head_cast)
               ? RAD_OK
               : RAD_E_INVAL;
}

/* ------------------------------------------------------------------ the drafter */
/* Whether the model has the bundled drafter's planes. A container converted with --max-spec 0
 * holds the trunk's tensors and none of model.mtp.*, while its config.json still names the
 * drafter (dspark_block_size), so the metadata cannot tell; the container's own names can. Asked
 * before any name map is declared: a container answers by its logical names, while a checkpoint
 * served as it stands, or a builder with no model behind it, answers neither and is taken to have
 * the drafter (the release ships model.mtp.*, and drafter() refuses a checkpoint without it). */
static bool drafter_planes(RadBuilder* b, const char* scope) {
    Names nm(scope);
    RadEncoding e{};
    return !weight_enc(b, nm.f("token_embd.weight"), &e) ||
           weight_enc(b, nm.f("dspark.feature_proj.weight"), &e);
}

/* The bundled drafter's config.json keys, each refused by name where the graph assumes the
 * release's value; `tap_at` gets the tapped trunk layers. */
static int draft_config(const RadModelMeta* meta, const RadBuildCtx* ctx, int* tap_at,
                        bool check_spec = true) {
    const long long block = cfg(meta, "dspark_block_size", 0);
    if (block <= 0) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; this checkpoint's config "
                        "names no bundled DSpark drafter (dspark_block_size), so it serves without "
                        "speculation\n", ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (check_spec && ctx->max_spec != ErnieDspark::kBlock) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; the bundled DSpark drafter "
                        "proposes a block of exactly %lld tokens (dspark_block_size); run it at "
                        "%lld\n", ctx->max_spec, (long long)ErnieDspark::kBlock,
                (long long)ErnieDspark::kBlock);
        return RAD_E_UNSUPPORTED;
    }
    if (check_spec && ctx->max_tok < ErnieDspark::kBlock) {
        fprintf(stderr, "radiance: ernie55: a step here carries %lld tokens and one DSpark block is "
                        "%lld rows; raise --max-num-batched-tokens to draft\n",
                (long long)ctx->max_tok, (long long)ErnieDspark::kBlock);
        return RAD_E_UNSUPPORTED;
    }
    const struct {
        const char* what;
        long long   got, want;
    } keys[] = { { "dspark_block_size", block, ErnieDspark::kBlock },
                 { "dspark_markov_rank", cfg(meta, "dspark_markov_rank", 0), ErnieDspark::kRank },
                 { "dspark_noise_token_id", cfg(meta, "dspark_noise_token_id", -1),
                   ErnieDspark::kNoise } };
    for (const auto& k : keys)
        if (k.got != k.want) {
            fprintf(stderr, "radiance: ernie55: the drafter's %s is %lld; this plugin's DSpark graph "
                            "is the release's, where it is %lld\n", k.what, k.got, k.want);
            return RAD_E_UNSUPPORTED;
        }
    int ids[ErnieDspark::kTaps + 1] = {};
    const int n = parse_layer_ids(rad_meta_gets(meta, "dspark_target_layer_ids", nullptr), kLayers,
                                  ids, ErnieDspark::kTaps + 1);
    for (int t = 0; t < ErnieDspark::kTaps; ++t) tap_at[t] = ids[t];
    if (n != ErnieDspark::kTaps || ids[0] != 40 || ids[1] != 41 || ids[2] != 42) {
        fprintf(stderr, "radiance: ernie55: the drafter's dspark_target_layer_ids are not [40, 41, "
                        "42]; its feature projection reads the outputs of those three layers\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* The drafter's graph over the trunk's wires, and its declaration to the core: a block of seven
 * rows, every one predicting (block = depth), the noise id in every row after the anchor, and its
 * attention's 128-key window behind the anchor. */
static int drafter(RadBuilder* b, Model& m) {
    auto& nm = m.nm;
    ErnieDspark::Trunk t{};
    t.h0 = m.h0; t.h1 = m.h1; t.x = m.x; t.y = m.y; t.post = m.post; t.comb = m.comb;
    t.act = m.act;
    t.hw = m.hw;
    t.mw = m.mw;
    const bool pack = ernie_arena_pack_on() && !m.calib.on && !m.g.attn_zero;
    if (pack) t.per_stage_pack = true;
    t.moe_cfg = m.moe_cfg;
    t.token = m.token; t.head = m.head; t.mm_r = m.mm_r; t.mm_t = m.mm_t;
    t.head_q = m.head_iq8r ? &m.head_q : nullptr;
    t.taps = m.taps;
    ErnieDspark::Config c{};
    c.base_layer = (int)kLayers;
    c.calib_history = m.draft_calib;
    c.coupled = !m.draft_calib && m.draft_coupling;
    if (const char* qt = std::getenv("RADIANCE_ERNIE_DSPARK_QTEMP"); qt && *qt) {
        char* end = nullptr;
        const double v = std::strtod(qt, &end);
        if (end == qt || *end != 0 || !std::isfinite(v) || v <= 0.0) {
            fprintf(stderr, "radiance: ernie55: RADIANCE_ERNIE_DSPARK_QTEMP='%s' must be a "
                            "positive finite number\n", qt);
            return RAD_E_INVAL;
        }
        c.q_temp = v;
    }
    if (c.coupled && !rad_op_declared(b, "mtp_couple_propose")) {
        fprintf(stderr, "radiance: ernie55: --draft-coupling on requires spechub "
                        "(mtp_couple_propose) in --kernels\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(m.ds.declare(b, nm, m.g, c, t));
    /* A checkpoint without model.mtp.* (a container without it was refused in declare, before
     * anything was declared). */
    RadEncoding e{};
    const char* mtp_probe = m.g.attn_zero
        ? (m.draft_calib ? nm.f("blk.43.ffn_norm.weight") : nm.f("dspark.norm.weight"))
        : nm.f("dspark.feature_proj.weight");
    if (weight_enc(b, nm.f("token_embd.weight"), &e) && !weight_enc(b, mtp_probe, &e)) {
        fprintf(stderr, "radiance: ernie55: the model holds no model.mtp.feature_projection; "
                        "serve it with --num-speculative-tokens 0, or convert the checkpoint with "
                        "its bundled drafter to speculate\n");
        return RAD_E_UNSUPPORTED;
    }
    RadDrafterDecl d{};
    d.name = "dspark-ernie55";
    if (m.draft_calib) {
        d.kind = RAD_DRAFT_HISTORY;
        d.depth = 0;
        d.mask_token = -1;
        return rad_declare_drafter(b, &d);
    }
    d.kind = RAD_DRAFT_BLOCK;
    d.depth = (int)ErnieDspark::kBlock;
    d.block = ErnieDspark::kBlock;
    d.proposal = m.ds.proposal();
    d.proposal_pitch = ErnieDspark::kBlock;
    d.window = ErnieDspark::kWindow;
    d.mask_token = ErnieDspark::kNoise;
    return rad_declare_drafter(b, &d);
}

/* Hot-first expert parallelism (with --expert-profile, under an attention-free rank).
 *
 * The attention-free rank (rank 2 at TP3) holds its experts in VRAM, while the attention ranks keep
 * about half of theirs in the pinned host pool and read every miss across PCIe on the step's
 * critical path. An index range hands the attention-free rank arbitrary experts. Instead, each
 * layer's experts are ranked by the profile's share of selections (ties to the lower expert) and
 * the attention-free ranks take the hottest, as many as their counts; the attention ranks are
 * dealt the rest in heat order, each next expert to the rank least full for its count, so their
 * colder sets need fewer host reads and split them evenly. The extra routings on the
 * attention-free rank read VRAM, and that rank runs no attention.
 *
 * Experts are labels: label j of a layer is model expert order[j], and rank r keeps the label
 * window ep_split gives it. ErnieMoe loads the router rows, bias and scale in label order, so every
 * label scores exactly as its expert does; the routing differs from the model's numbering only in
 * an exact tie of two scores, which the selection breaks to the lower label. Each layer with no
 * profile entries keeps its numbering. Returns with `order` empty when nothing is relabelled.
 *
 * A layer whose experts are stored at two rates (IQ3R-V4 beside IQ4R-V4) needs each rate in one
 * run of labels -- the MoeQ block serves one rate per grouped GEMM and proves the runs contiguous
 * (rad_block_moe_q.h). So the dealt stream is rate-first, the hottest rate group (by summed share)
 * first: every rank holds its experts of one rate before its experts of the next, and the
 * attention-free ranks -- which take the head of the stream -- get the hot rate's experts. A layer
 * at one rate, every model shipped, deals exactly as the heat order alone describes it. On a world
 * where no rank is free of attention (TP1, or one that attends everywhere) a two-rate layer is
 * still dealt rate-first -- the runs belong to the grouped GEMMs, not to the split -- while its
 * one-rate layers keep the checkpoint's numbering, exactly as they always did. */
static bool experts_split_by_width(RadBuilder* b, Names nm, int n_layer,
                                   std::vector<uint8_t>* layer_mod4,
                                   std::vector<std::vector<int>>* rate_out = nullptr) {
    layer_mod4->assign((size_t)n_layer, 0);
    if (rate_out) rate_out->assign((size_t)n_layer, {});
    for (int l = 1; l < n_layer; ++l) {
        std::vector<MoeQ::Serve> ex_gu, ex_dn;
        std::vector<int64_t> cnt;
        std::vector<int> layer_rates;
        if (rate_out) layer_rates.assign((size_t)kExperts, 0);
        bool has_mx = false;
        for (int64_t e = 0; e < kExperts; ++e) {
            MoeQ::Serve s[2]{};
            for (int i = 0; i < 2; ++i) {
                RadEncoding enc{};
                const char* fmt = i ? "blk.%d.ffn_down_exps.%lld.weight"
                                    : "blk.%d.ffn_gate_up_exps.%lld.weight";
                if (!weight_enc(b, nm.f(fmt, l, (long long)e), &enc)) return false;
                const int f = MoeQ::format_of(enc);
                if (f != 8 && f != 10 && f != 11) return false;
                if (f == 8) has_mx = true;
                s[i].f = f;
                s[i].ef = MoeQ::efmt_of(f, enc);
                s[i].enc = enc;
            }
            const size_t g = MoeQ::cohort_of(ex_gu, ex_dn, s[0], s[1]);
            if (g >= cnt.size()) cnt.resize(g + 1, 0);
            ++cnt[g];
            if (rate_out) layer_rates[(size_t)e] = (int)g;
        }
        bool any_odd = false;
        int64_t min_cnt = kExperts;
        for (int64_t c : cnt) {
            if (c <= 0) continue;
            if (c & 1) any_odd = true;
            if (c < min_cnt) min_cnt = c;
        }
        if (any_odd) {
            if (has_mx || min_cnt < 4) return false;
            (*layer_mod4)[(size_t)l] = 1;
        }
        if (rate_out) (*rate_out)[(size_t)l] = std::move(layer_rates);
    }
    return true;
}

static int ep_split(int rank, int world, const char* spec, int64_t* base, int64_t* count);
static int ep_order(RadBuilder* b, const Model& m, int world, const char* split_spec,
                    std::vector<std::vector<int32_t>>* order, bool width_split = false,
                    const std::vector<std::vector<int>>* cached_rates = nullptr) {
    order->clear();
    const Geom& g = m.g;
    Names nm = m.nm;   /* rate_groups formats names through it; the copy shares no state */
    std::vector<int64_t> base, count;
    if (!width_split) {
        base.resize((size_t)world);
        count.resize((size_t)world);
        for (int r = 0; r < world; ++r)
            RAD_ARCH_TRY(ep_split(r, world, split_spec, &base[(size_t)r], &count[(size_t)r]));
    }
    const int n_layer = (int)kLayers + (m.draft ? (int)ErnieDspark::kStages : 0);
    std::vector<float> share((size_t)kExperts);
    bool any = false;
    for (int l = 1; l < n_layer; ++l) {
        std::vector<int> rate;
        if (cached_rates && (size_t)l < cached_rates->size() &&
            (*cached_rates)[(size_t)l].size() == (size_t)kExperts) {
            rate = (*cached_rates)[(size_t)l];
        } else {
            rate.assign((size_t)kExperts, 0);
            RAD_ARCH_TRY(MoeQ::rate_groups(b, nm, l, (int64_t)kExperts, &rate));
        }
        size_t n_rate = 0;
        for (int t : rate) n_rate = std::max(n_rate, (size_t)t + 1);
        /* One rate and no attention-free ranks to feed: today's identity numbering, exactly as
         * every shipped model deals it. Two rates need the runs wherever they are served -- the
         * grouped GEMMs read them -- so those layers are ordered at any world. */
        if (n_rate < 2 && (width_split || world < 2 || g.attn_world >= world)) continue;
        const int st = rad_expert_profile(b, l, share.data(), kExperts);
        if (st == RAD_E_NOTFOUND && n_rate < 2) continue;   /* nothing to relabel, as before */
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
        if (st == RAD_E_NOTFOUND) std::fill(share.begin(), share.end(), 0.0f);
        /* The stream: rate groups by summed share, hottest first -- the attention-free ranks take
         * the head, and the hot rate's experts belong to them -- and within a group, heat. One
         * group is the old `hot` list, byte for byte. */
        std::vector<double> tsum(n_rate, 0.0);
        for (int32_t e = 0; e < (int32_t)kExperts; ++e) tsum[(size_t)rate[(size_t)e]] += share[(size_t)e];
        std::vector<size_t> tord(n_rate);
        for (size_t t = 0; t < n_rate; ++t) tord[t] = t;
        std::stable_sort(tord.begin(), tord.end(),
                         [&](size_t x, size_t y) { return tsum[x] > tsum[y]; });
        std::vector<int32_t> hot;
        hot.reserve((size_t)kExperts);
        for (size_t t : tord) {
            size_t begin = hot.size();
            for (int32_t e = 0; e < (int32_t)kExperts; ++e)
                if ((size_t)rate[(size_t)e] == t) hot.push_back(e);
            std::stable_sort(hot.begin() + (long)begin, hot.end(), [&](int32_t a, int32_t c) {
                return share[(size_t)a] > share[(size_t)c];
            });
        }
        if (width_split) {
            if (order->empty()) order->assign((size_t)n_layer, {});
            (*order)[(size_t)l] = std::move(hot);
            any = true;
            continue;
        }
        std::vector<std::vector<int32_t>> held((size_t)world);
        size_t next = 0;
        for (int r = g.attn_world; r < world; ++r)
            while ((int64_t)held[(size_t)r].size() < count[(size_t)r])
                held[(size_t)r].push_back(hot[next++]);
        /* Deal the attention ranks the stream in pairs of one rate whenever the layer has more
         * than one rate to keep (n_rate == 1 stays the byte-for-byte deal of the shipped
         * heat order). MoeQ::declare() refuses a parity class whose cohort is odd, and the
         * one-at-a-time deal lands an even rate total on odd per-rank counts (38 hot at TP2
         * reads 19,19) -- a pair is the unit a cohort can be cut from, and both ranks' cohort
         * counts stay even when the rate totals and the rank counts are. */
        auto pick_rank = [&](int64_t need) {
            int pick = -1;
            for (int r = 0; r < g.attn_world; ++r) {
                const int64_t have = (int64_t)held[(size_t)r].size();
                if (have + need > count[(size_t)r]) continue;
                /* least full for its count: have/count below the pick's, ties to the lower rank */
                if (pick < 0 || have * count[(size_t)pick] <
                                    (int64_t)held[(size_t)pick].size() * count[(size_t)r])
                    pick = r;
            }
            return pick;
        };
        for (; next < hot.size();) {
            const bool pair = n_rate >= 2 && next + 1 < hot.size() &&
                              rate[(size_t)hot[next]] == rate[(size_t)hot[next + 1]];
            int64_t take = pair ? 2 : 1;
            int pick = pick_rank(take);
            if (pick < 0 && take == 2) { take = 1; pick = pick_rank(1); }
            if (pick < 0) return RAD_E_INVAL;
            for (int64_t k = 0; k < take; ++k) held[(size_t)pick].push_back(hot[next++]);
        }
        if (order->empty()) order->assign((size_t)n_layer, {});
        std::vector<int32_t>& o = (*order)[(size_t)l];
        o.assign((size_t)kExperts, -1);
        for (int r = 0; r < world; ++r)
            for (size_t i = 0; i < held[(size_t)r].size(); ++i)
                o[(size_t)(base[(size_t)r] + (int64_t)i)] = held[(size_t)r][i];
        any = true;
    }
    if (!any) order->clear();
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static bool world_ok(int world) {
    return world == 1 || world == 2 || world == 3 || world == 4 || world == 8;
}
/* Partition 512 routed experts into `world` contiguous even-sized slices (ErnieMoe requires
 * even counts per rank): `--expert-split` (`ctx->expert_split`, e.g. `204,204,104` at TP3)
 * overrides per-rank counts via `rad_expert_split`; otherwise 256 pairs split remainder-first ->
 * TP3 gives 172, 170, 170; TP1/2/4/8 stay exact 512 / 256 / 128 / 64. */
static int ep_split(int rank, int world, const char* spec, int64_t* base, int64_t* count) {
    bool given = false;
    if (rad_expert_split(kExperts, world, rank, 2, spec, count, base, &given)) return RAD_OK;
    if (given) {
        fprintf(stderr, "radiance: ernie55: --expert-split '%s' must be %d comma-separated "
                        "even counts >= 2 summing to %lld\n",
                spec ? spec : "", world, (long long)kExperts);
        return RAD_E_INVAL;
    }
    const int64_t pairs = kExperts / 2;
    const int64_t q = pairs / world, rem = pairs % world;
    const int64_t before = rank * q + (rank < rem ? rank : rem);
    const int64_t mine = q + (rank < rem ? 1 : 0);
    *base = 2 * before;
    *count = 2 * mine;
    return RAD_OK;
}
static int geometry(Geom& g, const RadModelMeta* meta, const RadBuildCtx* ctx, int world) {
    g.n_layer = kLayers;
    g.n_embd = kEmbd;
    g.head_dim = 512;
    g.n_head_all = g.n_head = 64;
    g.n_head_kv_all = g.n_head_kv = 1;
    g.n_ff_all = g.n_ff = 14336;
    g.n_vocab_all = kVocab;
    g.n_vocab = shard_extent(kVocab, world, ctx->rank);
    g.vocab_off = shard_begin(kVocab, world, ctx->rank);
    g.rank = ctx->rank;
    g.world = world;
    /* The attention world (Geom::attn_world): the largest world that divides the 8 output groups
     * (wo_a), at most `world`. At TP3 that is ranks 0 and 1, which split the output path; rank 2
     * is attention-zero (no attention weights, no KV, a zero into the reduce) and spends its card
     * on experts. A third attention rank would only replicate the heads: neither 64 heads nor 8
     * groups divide by 3. */
    g.attn_world = world;
    while (8 % g.attn_world) --g.attn_world;
    g.attn_zero = ctx->rank >= g.attn_world;
    g.attn_rank = g.attn_zero ? g.attn_world - 1 : ctx->rank;
    if (g.attn_world < world && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: ernie55: world_size = %d: attention on %d rank(s), rank(s) "
                        "%d..%d carry no attention and hold experts only\n",
                world, g.attn_world, g.attn_world, world - 1);
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.kv_resident = ctx->kv_resident_blocks;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = meta->rms_eps;
    g.kv_dtype = ctx->kv_dtype == RAD_I8 ? "i8" : "bf16";
    g.wire_exact = !ctx->tp_wire_lossy;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    g.trunk_shard = (ctx->calib_dir && *ctx->calib_dir) ? 0 : ctx->trunk_shard;
    g.attn_shard  = (ctx->calib_dir && *ctx->calib_dir) ? 0 : ctx->attn_shard;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 || g.eps <= 0 ? RAD_E_INVAL : RAD_OK;
}
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (!world_ok(world)) {
        fprintf(stderr, "radiance: ernie55: --tp %d; the expert split of this plugin is built for "
                        "1, 2, 3, 4 or 8 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    /* The graph is written for the released ERNIE-5.5-Flash and reads none of these from the
     * checkpoint, so a checkpoint that differs in any of them is refused by name. */
    const struct {
        const char* what;
        int64_t     got, want;
    } shape[] = { { "hidden_size", meta->n_embd, kEmbd },
                  { "num_hidden_layers", meta->n_layers, kLayers },
                  { "vocab_size", meta->n_vocab, kVocab },
                  { "hc_mult", cfg(meta, "hc_mult", 0), kStreams },
                  { "n_routed_experts", cfg(meta, "n_routed_experts", 0), kExperts },
                  { "num_experts_per_tok", cfg(meta, "num_experts_per_tok", 0), 10 },
                  { "moe_latent_size", cfg(meta, "moe_latent_size", 0), 2048 },
                  { "first_k_dense_replace", cfg(meta, "first_k_dense_replace", 0), 1 },
                  { "index_topk", cfg(meta, "index_topk", 0), 2048 },
                  { "sliding_window", cfg(meta, "sliding_window", 0), 128 } };
    for (const auto& s : shape)
        if (s.got != s.want) {
            fprintf(stderr, "radiance: ernie55: the checkpoint's %s is %lld; this plugin serves the "
                            "ERNIE-5.5-Flash geometry, where it is %lld\n",
                    s.what, (long long)s.got, (long long)s.want);
            return RAD_E_UNSUPPORTED;
        }
    int tap_at[ErnieDspark::kTaps] = {};
    /* Speculation off declares nothing of the drafter: none of its ~9.6 GiB is placed or loaded.
     * On, the container must carry it; that is checked before its depth, since a container
     * without it serves no depth but 0. */
    const bool exp_calib_on = ctx->calib_dir && *ctx->calib_dir &&
        ctx->calib_layer_hi > 0 && ctx->calib_layer_lo >= 1 &&
        std::max<int64_t>(1, ctx->calib_layer_lo) <
            std::min<int64_t>(ctx->calib_layer_hi, ErnieExpCalib::kTotalLayers);
    const bool draft_calib_on = exp_calib_on && ctx->max_spec == 0 &&
        std::min<int64_t>(ctx->calib_layer_hi, ErnieExpCalib::kTotalLayers) > kLayers;
    if ((ctx->max_spec > 0 || draft_calib_on) && !drafter_planes(b, ctx->scope)) {
        fprintf(stderr, "radiance: ernie55: --num-speculative-tokens %d; this container was "
                        "converted without the bundled DSpark drafter (it holds no dspark.* "
                        "weights: rad-convert --max-spec 0), so it serves with speculation off only "
                        "-- --num-speculative-tokens 0. Convert the checkpoint with its drafter to "
                        "speculate\n", ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 0)       RAD_ARCH_TRY(draft_config(meta, ctx, tap_at, true));
    else if (draft_calib_on)     RAD_ARCH_TRY(draft_config(meta, ctx, tap_at, false));
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: ernie55: --kv-cache-dtype %s; this plugin serves its latent "
                        "attention cache in bf16 or i8 only\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    m.draft = ctx->max_spec > 0;
    m.draft_calib = draft_calib_on;
    m.draft_coupling = !draft_calib_on && ctx->draft_coupling != 0;
    for (int t = 0; t < ErnieDspark::kTaps; ++t) m.tap_at[t] = tap_at[t];
    RAD_ARCH_TRY(geometry(g, meta, ctx, world));
    {
        const auto& real = models[rad_build_slot(ctx)];
        m.score_tok = ctx->shape_probe && real ? real->g.max_tok : g.max_tok;
    }
    /* A shape probe may pass rank >= world; it then declares rank 0's window. */
    const int ep_rank = g.rank < g.world ? g.rank : 0;
    const int n_moe_layers = (int)kLayers + (m.draft ? (int)ErnieDspark::kStages : 0);
    const bool width_split_elig =
        world > 1 && g.attn_world == world &&
        ErnieFfnShape::kExpertFF % world == 0 &&
        (ErnieFfnShape::kExpertFF / world) % RAD_SCALE_GROUP == 0 &&
        !ctx->expert_file_tier &&
        !(ctx->expert_split && *ctx->expert_split) &&
        !(ctx->calib_dir && *ctx->calib_dir);
    std::vector<std::vector<int>> cached_rates;
    const bool width_split =
        width_split_elig && experts_split_by_width(b, nm, n_moe_layers, &m.layer_mod4, &cached_rates);
    if (width_split) {
        const int64_t fe = ErnieFfnShape::kExpertFF / world;
        m.moe_cfg.expert_base = 0;
        m.moe_cfg.n_expert = kExperts;
        m.moe_cfg.ff_lo = (int64_t)ep_rank * fe;
        m.moe_cfg.ff_hi = m.moe_cfg.ff_lo + fe;
        m.moe_cfg.layer_mod4 = &m.layer_mod4;
    } else {
        RAD_ARCH_TRY(ep_split(ep_rank, world, ctx->expert_split, &m.moe_cfg.expert_base,
                              &m.moe_cfg.n_expert));
    }
    RAD_ARCH_TRY(ep_order(b, m, world, ctx->expert_split, &m.ep_order, width_split,
                          width_split ? &cached_rates : nullptr));
    m.moe_cfg.order = m.ep_order.empty() ? nullptr : &m.ep_order;
    if (width_split && ctx->rank == 0 && !ctx->shape_probe)
        fprintf(stderr, "radiance: ernie55: routed experts split by width across TP%d "
                        "(%lld experts x %lld cols/rank; pass --expert-split to use whole-expert EP)\n",
                world, (long long)kExperts, (long long)(m.moe_cfg.ff_hi - m.moe_cfg.ff_lo));
    if (!m.ep_order.empty() && ctx->rank == 0 && !ctx->shape_probe) {
        if (g.attn_world < world)
            fprintf(stderr, "radiance: ernie55: experts split hot-first by --expert-profile: rank(s) "
                            "%d..%d hold each layer's hottest, ranks 0..%d share the rest by heat\n",
                    g.attn_world, world - 1, g.attn_world - 1);
        else
            fprintf(stderr, "radiance: ernie55: experts ordered by rate and heat for the grouped "
                            "GEMMs by --expert-profile: every rank serves its experts as one "
                            "cohort a rate\n");
    }
    const bool calib_dir = ctx->calib_dir && *ctx->calib_dir;
    const bool calib_exp_only = calib_dir && ctx->calib_layer_hi > 0 && ctx->calib_layer_lo >= 1;
    m.calib_trunk = calib_dir && !calib_exp_only;
    if (m.calib_trunk) m.moe_cfg.calib_sff = true;
    const bool span_step = ctx->span_pass_step != 0 && !calib_dir;
    const char* pipe_e = std::getenv("RADIANCE_ERNIE_PIPE");
    const bool pipe_off = pipe_e && pipe_e[0] == '0';
    m.pipe_on = !pipe_off && world > 1 && !calib_dir && !m.draft_calib &&
                ((g.attn_world == g.world && g.max_tok >= 128) ||
                 (g.attn_world < g.world && pipe_env_on()));
    m.moe_half_pass = m.pipe_on && g.attn_world == g.world && span_step && [] {
        const char* s = std::getenv("RADIANCE_ERNIE_MOE_HALF_PASS");
        return s && std::atoi(s) != 0;
    }();
    const int64_t half_rows = g.max_tok <= 1024
        ? g.max_tok
        : std::min<int64_t>(g.max_tok, ((g.max_tok + 1) / 2 + 15) & ~int64_t(15));
    m.moe_cfg.rows = span_step ? (m.moe_half_pass ? half_rows : g.max_tok)
                               : std::min<int64_t>(g.max_tok, 1024);
    m.moe_cfg.reduce = world > 1;
    /* Probe the trunk (IQ8R vs block-FP8) and routed experts (MXFP4 vs IQR-V4/IQ3R-S) on layer 1. */
    m.layers.resize(kLayers);
    {
        const char* pn = nm.f("blk.1.ffn_latent_in.weight");
        RAD_ARCH_TRY(map_linear(
            b, pn, { nm.ckpt("model.layers.1.block_sparse_moe.fc1_latent_proj.weight") }));
        m.layers[1].moe.fc1.mapped = true;
        RadEncoding enc{};
        const bool known = weight_enc(b, pn, &enc);
        const char* retired = known ? linear_retired(enc) : nullptr;
        if (!known || linear_is_iq8r(enc)) {
            g.i8_group = RAD_I8_GROUP_WIDE;
            g.native_fp = false;
        } else if (retired && std::strcmp(retired, "block fp8") == 0) {
            g.i8_group = 0;
            g.native_fp = true;
        } else {
            char en[256];
            rad_enc_format(&enc, en, sizeof en);
            fprintf(stderr, "radiance: ernie55: '%s' is stored as %s (%s); this build serves "
                            "ERNIE-5.5 with an IQ8R trunk (data/recipes/ernie55-iq8r.recipe, "
                            "ernie55-iqr-v4.recipe, ernie55-iq3r-s.recipe) or a block-FP8 trunk "
                            "(data/recipes/ernie55-native.recipe)\n",
                    pn, retired ? retired : "an unsupported format", en);
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(ErnieMoe::probe_format(b, nm, g, 1, "model.layers.1.block_sparse_moe",
                                            &m.moe_cfg));
    }
    RAD_ARCH_TRY(stream_buffers(b, m));
    RAD_ARCH_TRY(block_wires(b, m));
    RAD_ARCH_TRY(calib_begin(b, m, ctx));
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                     RAD_SHARD_ROW, grp_model());
    {
        RadEncoding henc{};
        m.head_iq8r = weight_enc(b, nm.f("output.weight"), &henc) && linear_is_iq8r(henc);
    }
    if (!m.head_iq8r) {
        m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, kEmbd }, RAD_ACCESS_VOCAB,
                        RAD_SHARD_ROW, grp_model());
        if (!m.head) return RAD_E_INVAL;
    }
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.token || !m.final_gain) return RAD_E_INVAL;
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", kEmbd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    m.embed_ar = GlmTp::reduce(b, g, m.x, true);
    if (ErnieHca::split_of(g).out) {
        m.attn_ar = GlmTp::reduce(b, g, m.y, g.wire_exact);
        if (!m.attn_ar) return RAD_E_INVAL;
        if ((g.world == 3 || g.world == 4) && rad_op_declared(b, "ar_mhc_post") != 0) {
            const int64_t ar_cap = g.world == 4 ? 64 : 32;
            const int64_t fuse_max = g.max_tok < ar_cap ? g.max_tok : ar_cap;
            /* ar_mhc_post runs for M <= 64 (TP4) / M <= 32 (TP3) decode & concurrency steps,
             * where the exact chained 4-rank path is faster and bit-exact unless min_bytes == 0. */
            const int ar_wire = (g.world == 4 && !g.wire_exact && g.wire_min_bytes == 0) ? 6 : 0;
            auto decl_ar_post = [&](rad_buf h, rad_buf out) {
                rad_op op = RAD_OP_OPT(b, "ar_mhc_post",
                                       RAD_PARAMS(RAD_RANGE("M", 1, fuse_max), RAD_INT("n", kEmbd),
                                                  RAD_INT("hc", kStreams), RAD_INT("world_size", g.world),
                                                  RAD_STR("dtype", g.dtype), RAD_INT("wire", ar_wire)),
                                       RAD_NOWEIGHTS);
                return op ? rw(b, op, { m.y, h, m.post, m.comb }, { m.y, out }) : 0;
            };
            m.ar_post_attn = decl_ar_post(m.h0, m.h1);
            m.ar_post_l0 = decl_ar_post(m.h1, m.h0);
            if (!m.ar_post_attn || !m.ar_post_l0) m.ar_post_attn = m.ar_post_l0 = 0;
        }
        if (g.attn_zero) {
            m.zero_y = rw(b, RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          {}, { m.y });
            if (!m.zero_y) return RAD_E_INVAL;
        }
    }
    m.expand_hc = rad_op_declared(b, "hc_enter") != 0;
    m.expand = m.expand_hc
        ? rw(b,
             RAD_OP(b, "hc_enter",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                               RAD_INT("hc", kStreams), RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
             { m.x }, { m.h0 })
        : copy(b, g, m.x, m.h0);
    if (!m.expand) return RAD_E_INVAL;
    if (m.pipe_on) {
        /* Buffers touched on lane 1 inside rad_lane1_window_begin..end:
         * - When attn_world == world, step_pipelined only issues collectives (m.y, m.mw.moe.edn,
         *   and *_part when vha_sharded / split_proj) on lane 1, keeping per-layer lane-0
         *   transients (moe.egu, moe.eff.*, sgu, sff.*, lat.*, ln.*, act.*) packable!
         * - When attn_world < world, pipe_issue also runs mhc/ffn_tail on lane 1. */
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.y));
        if (m.mw.moe.edn) RAD_ARCH_TRY(rad_buf_concurrent(b, m.mw.moe.edn));
        /* moe.issue_ar reduces w.lat.x on lane 1 while lane 0 runs shared.step / step_finish. */
        if (m.mw.lat.x) RAD_ARCH_TRY(rad_buf_concurrent(b, m.mw.lat.x));
        if (m.act.x)    RAD_ARCH_TRY(rad_buf_concurrent(b, m.act.x));
        if (m.act.cq()) RAD_ARCH_TRY(rad_buf_concurrent(b, m.act.cq()));
        if (m.act.cs()) RAD_ARCH_TRY(rad_buf_concurrent(b, m.act.cs()));
        if (m.hw.part) RAD_ARCH_TRY(rad_buf_concurrent(b, m.hw.part));
        if (m.dw.part) RAD_ARCH_TRY(rad_buf_concurrent(b, m.dw.part));
        for (rad_buf v : { m.mw.sgu, m.mw.sff.x,
                           m.mw.sff_x_slot ? *m.mw.sff_x_slot : (rad_buf)0,
                           m.mw.sff.q, m.mw.sff.s, m.mw.sff.q8, m.mw.sff.s8, m.mw.sout,
                           m.dw.slots_part, m.dw.len_part, m.dw.slots, m.dw.length })
            if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        const char* sp_env = std::getenv("RADIANCE_ERNIE_SPLIT_PROJ");
        const bool split_proj_env = sp_env && std::atoi(sp_env) != 0;
        if (split_proj_env || g.attn_world < g.world) {
            for (rad_buf v : { m.mw.ids_part, m.mw.ew_part, m.mw.lat_q_part, m.mw.lat_s_part,
                               m.mw.moe.ids, m.mw.moe.ew, m.mw.lat.cq(), m.mw.lat.cs() })
                if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
            if (m.hw.cq_q_part) {
                for (rad_buf v : { m.hw.cq_q_part, m.hw.cq_s_part, m.hw.c_q.cq(), m.hw.c_q.cs(),
                                   m.hw.k_raw_part, m.hw.k_raw, m.hw.comp_kg_part, m.hw.comp_kg })
                    if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
            }
        }
        if (g.attn_world < g.world) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.h0));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.h1));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.x));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.post));
            RAD_ARCH_TRY(rad_buf_concurrent(b, m.comb));
            for (rad_buf v : { m.mw.logits, m.mw.router_y, m.mw.sgu,
                               m.mw.sff.x, m.mw.sff_x_slot ? *m.mw.sff_x_slot : (rad_buf)0,
                               m.mw.sff.q, m.mw.sff.s, m.mw.sff.q8, m.mw.sff.s8,
                               m.mw.sout,
                               m.mw.lat.x, m.mw.lat.q, m.mw.lat.s, m.mw.lat.q8, m.mw.lat.s8,
                               m.mw.ln.x, m.mw.ln.q, m.mw.ln.s, m.mw.ln.q8, m.mw.ln.s8,
                               m.mw.moe.sorted, m.mw.moe.eoff,
                               m.mw.moe.egu, m.mw.moe.eff.x, m.mw.moe.eff.q, m.mw.moe.eff.s,
                               m.mw.moe.eff.q8, m.mw.moe.eff.s8 })
                if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        }
        RAD_ARCH_TRY(rad_lane1_window_begin(b));
        if (ErnieHca::split_of(g).out) {
            m.attn_ar_ov = GlmTp::reduce(b, g, m.y, g.wire_exact, 1);
            if (!m.attn_ar_ov) return RAD_E_INVAL;
        }
    }
    for (int l = 0; l < kLayers; ++l) RAD_ARCH_TRY(layer(b, m, m.layers[l], l));
    if (m.pipe_on) RAD_ARCH_TRY(rad_lane1_window_end(b));
    const char* xp_env = std::getenv("RADIANCE_ERNIE_XP");
    const bool xp_on = xp_env && std::atoi(xp_env) > 0;
    if (xp_on) {
        for (int l = 1; l + 1 < kLayers; ++l)
            m.layers[l].moe.xp_next = &m.layers[l + 1].moe;
    }
    /* Every rank keeps every paged cache whole when all ranks run attention (the trunk is
     * replicated); under attn_world < world (expert-only rank 2) mark all 5 paged groups zero on
     * rank 2 and skip replicated so TierExec lays out per-rank windows cleanly. */
    for (rad_kvgroup k : { m.hca_caches.raw, m.hca_caches.comp,
                           m.dsa_caches.latent, m.dsa_caches.index })
        if (k) {
            if (g.attn_world == g.world)
                RAD_ARCH_TRY(rad_kv_group_replicated(b, k));
            else if (g.attn_zero)
                RAD_ARCH_TRY(rad_kv_group_zero(b, k));
        }
    RAD_ARCH_TRY(head(b, m));
    if (m.draft || m.draft_calib) RAD_ARCH_TRY(drafter(b, m));
    rad_note(b, "ERNIE-5.5-Flash: TP%d, 43 mHC layers, 37 HCA + 6 DSA, %s experts (%lld a rank%s) "
                "under %s, %s",
             world,
             !m.moe_cfg.expert_iqr ? "MXFP4" : m.moe_cfg.probed_iqr ? "IQR trellis" : "int8-grid",
             (long long)m.moe_cfg.n_expert,
             width_split ? ", width-split" : "",
             g.i8_group ? "an IQ8R trunk" : "a block-FP8 trunk",
             m.draft ? (m.draft_coupling ? "the bundled DSpark drafter (block 7, coupled)"
                                         : "the bundled DSpark drafter (block 7)")
                     : "no drafter");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static int64_t pipe_min_tok() {
    static const int64_t v = []() -> int64_t {
        const char* s = std::getenv("RADIANCE_ERNIE_PIPE_MIN_TOK");
        if (!s || !*s) return 128;
        const long long n = std::strtoll(s, nullptr, 10);
        return n < 128 ? 128 : (n > 65536 ? 65536 : (int64_t)n);
    }();
    return v;
}

static bool pipelined(const Model& m, const RadBatch* batch) {
    if (!m.pipe_on || m.g.attn_world != m.g.world || !batch || batch->n_tok < pipe_min_tok() ||
        batch->ckpt_cut > 0)
        return false;
    if (m.calib.on || m.exp_calib.on) return false;
    /* Under --deterministic, keep both halves above the 1024 bucket-table boundary so every piece
     * selects the same GEMM band as the full step. */
    if (rad_deterministic_on() && batch->n_tok <= 2048) return false;
    return true;
}

static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m) {
    const int64_t T = batch->n_tok;
    const int64_t half = ((T + 1) / 2 + 15) & ~int64_t(15);
    const int64_t R = std::max<int64_t>(1, std::min<int64_t>({ m.moe_cfg.rows, half, T - 1 }));
    const int64_t K = (T + R - 1) / R;
    auto r0 = [&](int64_t p) { return p * R; };
    auto rn = [&](int64_t p) { return T - p * R < R ? T - p * R : R; };
    auto on1 = [&](bool behind0, auto&& issue) {
        rad_lane(c, 1);
        if (behind0) rad_lane_join(c, 0, 1);
        issue();
        rad_lane(c, 0);
    };
    auto wait1 = [&] { rad_lane_join(c, 1, 0); };
    auto read_attn_hc = [&](const Layer& lay, int64_t off, int64_t n) {
        if (lay.attn_hc.op_pre_nq) {
            ActQ attn_act = m.act;
            if (lay.attn_skip_bf16) attn_act.x = 0;
            mhc_read_nq_rows(c, lay.attn_hc, off, n, lay.attn_gain, attn_act);
        } else {
            mhc_read_rows(c, lay.attn_hc, off, n);
            lay.attn_nq.step(c, T, lay.attn_gain, m.x, m.act, off, n);
        }
    };
    auto read_ffn_hc = [&](const Layer& lay, int64_t off, int64_t n) {
        if (lay.ffn_hc.op_pre_nq) {
            ActQ ffn_act = m.act;
            if (lay.ffn_skip_bf16) ffn_act.x = 0;
            mhc_read_nq_rows(c, lay.ffn_hc, off, n, lay.ffn_gain, ffn_act);
        } else {
            mhc_read_rows(c, lay.ffn_hc, off, n);
            lay.ffn_nq.step(c, T, lay.ffn_gain, m.x, m.act, off, n);
        }
    };
    auto issue_attn_ar = [&](int64_t off, int64_t n, bool beside) {
        if (!m.attn_ar) return;
        RAD_ISSUE_N(c, beside && m.attn_ar_ov ? m.attn_ar_ov : m.attn_ar, n * kEmbd,
                    brow_slice(m.y, off, n, kEmbd), RAD_NONE);
    };

    if (!m.pipe_noted) {
        m.pipe_noted = true;
        if (m.g.rank == 0)
            fprintf(stderr, "radiance: ernie55: prefill steps pipelined: %lld rows in %lld pieces "
                            "of %lld, all collectives on lane 1\n",
                    (long long)T, (long long)K, (long long)R);
    }

    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * kEmbd, brows(m.x, T), RAD_NONE);
    if (m.expand_hc) {
        RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), brows(m.h0, T));
    } else {
        for (int s = 0; s < kStreams; ++s)
            RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), bcol(m.h0, s * kEmbd, kEmbd, T));
    }
    for (int64_t p = 0; p < K; ++p) read_attn_hc(m.layers[0], r0(p), rn(p));

    const bool deep_pipe = []() {
        const char* s = std::getenv("RADIANCE_ERNIE_DEEP_PIPE");
        return !(s && s[0] == '0');
    }() && !m.g.attn_zero && K == 2;
    /* Infinity Cache strip-mining for mhc_post -> mhc_pre_nq pairs: keeping each strip's
     * 4-stream residual inside Infinity Cache avoids round-tripping h_out through VRAM. */
    const int64_t mhc_strip = []() -> int64_t {
        const char* s = std::getenv("RADIANCE_MHC_STRIP");
        if (!s || !*s) return 1024;
        const long long v = std::strtoll(s, nullptr, 10);
        return v >= 64 ? (int64_t)v : 0;
    }();
    auto strip_attn_to_ffn = [&](Layer& ly, int64_t off, int64_t len) {
        auto do_pair = [&](int64_t s0, int64_t sn) {
            mhc_write_rows(c, ly.attn_hc, s0, sn);
            read_ffn_hc(ly, s0, sn);
        };
        if (mhc_strip > 0 && len > mhc_strip) {
            for (int64_t s0 = off; s0 < off + len; s0 += mhc_strip)
                do_pair(s0, std::min(mhc_strip, off + len - s0));
        } else {
            do_pair(off, len);
        }
    };
    auto strip_ffn_to_attn = [&](Layer& ly, const Layer* next, int64_t off, int64_t len) {
        auto do_pair = [&](int64_t s0, int64_t sn) {
            mhc_write_rows(c, ly.ffn_hc, s0, sn);
            if (next) read_attn_hc(*next, s0, sn);
        };
        if (next && mhc_strip > 0 && len > mhc_strip) {
            for (int64_t s0 = off; s0 < off + len; s0 += mhc_strip)
                do_pair(s0, std::min(mhc_strip, off + len - s0));
        } else {
            do_pair(off, len);
        }
    };
    bool pre_head_done = false;
    for (int i = 0; i < kLayers; ++i) {
        auto& l = m.layers[i];
        const bool vha_sharded = l.dsa ? (l.sparse.op_vha_partial != 0)
                                       : (l.hca.op_vha_partial != 0);

        /* ---- Attention pre-VHA + pipelined VHA/output tail ---- */
        if (l.dsa && deep_pipe && vha_sharded) {
            if (!pre_head_done) l.sparse.step_pre_proj(c, batch, r0(0), rn(0));
            l.sparse.step_pre_proj(c, batch, r0(1), rn(1));
            l.sparse.step_pre_index(c, batch, true);
            l.sparse.step_mla_slice(c, r0(0), rn(0));
            l.sparse.step_vha_partial(c, r0(0), rn(0));
            on1(true, [&] { l.sparse.issue_part_ar(c, r0(0), rn(0), true); });
            l.sparse.step_mla_slice(c, r0(1), rn(1));
            l.sparse.step_vha_partial(c, r0(1), rn(1));
            l.sparse.step_gate(c, T);
            for (int64_t p = 0; p < K; ++p) {
                wait1();
                if ((p > 0 && m.attn_ar) || (p + 1 < K)) {
                    on1(true, [&] {
                        if (p > 0 && m.attn_ar) issue_attn_ar(r0(p - 1), rn(p - 1), true);
                        if (p + 1 < K) l.sparse.issue_part_ar(c, r0(p + 1), rn(p + 1), true);
                    });
                }
                l.sparse.step_post_vha(c, T, r0(p), rn(p));
            }
            if (m.attn_ar) {
                wait1();
                on1(true, [&] { issue_attn_ar(r0(K - 1), rn(K - 1), true); });
            }
        } else if (!l.dsa && deep_pipe && vha_sharded && !l.hca.split_proj && l.hca.op_attn_tail) {
            if (!pre_head_done) l.hca.step_pre_proj(c, batch, r0(0), rn(0));
            l.hca.step_pre_comp(c, batch, r0(1), rn(1));
            l.hca.step_attn_slice(c, batch, r0(0), rn(0), false);
            l.hca.step_vha_partial(c, batch, r0(0), rn(0));
            on1(true, [&] { l.hca.issue_part_ar(c, r0(0), rn(0), true); });
            l.hca.step_pre_proj(c, batch, r0(1), rn(1), /*skip_comp=*/l.hca.c.ratio > 0);
            l.hca.step_attn_slice(c, batch, r0(1), rn(1), true);
            l.hca.step_vha_partial(c, batch, r0(1), rn(1));
            l.hca.step_gate(c, T);
            for (int64_t p = 0; p < K; ++p) {
                wait1();
                if ((p > 0 && m.attn_ar) || (p + 1 < K)) {
                    on1(true, [&] {
                        if (p > 0 && m.attn_ar) issue_attn_ar(r0(p - 1), rn(p - 1), true);
                        if (p + 1 < K) l.hca.issue_part_ar(c, r0(p + 1), rn(p + 1), true);
                    });
                }
                l.hca.step_post_vha(c, T, r0(p), rn(p));
            }
            if (m.attn_ar) {
                wait1();
                on1(true, [&] { issue_attn_ar(r0(K - 1), rn(K - 1), true); });
            }
        } else {
            if (l.dsa) {
                if (deep_pipe && pre_head_done) {
                    l.sparse.step_pre_proj(c, batch, r0(1), rn(1));
                    l.sparse.step_pre_index(c, batch, true);
                    l.sparse.step_mla_slice(c, 0, T);
                } else {
                    l.sparse.step_pre_vha(c, batch, true);
                }
            } else if (deep_pipe && !l.hca.split_proj) {
                if (!pre_head_done) l.hca.step_pre_proj(c, batch, r0(0), rn(0));
                l.hca.step_pre_proj(c, batch, r0(1), rn(1));
                l.hca.step_pre_attn(c, batch);
            } else {
                l.hca.step_pre_vha(c, batch, true);
            }

            if (vha_sharded) {
                if (l.dsa) l.sparse.step_vha_partial(c, r0(0), rn(0));
                else       l.hca.step_vha_partial(c, batch, r0(0), rn(0));
                on1(true, [&] {
                    if (l.dsa) l.sparse.issue_part_ar(c, r0(0), rn(0), true);
                    else       l.hca.issue_part_ar(c, r0(0), rn(0), true);
                });
                for (int64_t p = 1; p < K; ++p) {
                    if (l.dsa) l.sparse.step_vha_partial(c, r0(p), rn(p));
                    else       l.hca.step_vha_partial(c, batch, r0(p), rn(p));
                }
                if (l.dsa) l.sparse.step_gate(c, T);
                else       l.hca.step_gate(c, T);
                for (int64_t p = 0; p < K; ++p) {
                    wait1();
                    if ((p > 0 && m.attn_ar) || (p + 1 < K)) {
                        on1(true, [&] {
                            if (p > 0 && m.attn_ar) issue_attn_ar(r0(p - 1), rn(p - 1), true);
                            if (p + 1 < K) {
                                if (l.dsa) l.sparse.issue_part_ar(c, r0(p + 1), rn(p + 1), true);
                                else       l.hca.issue_part_ar(c, r0(p + 1), rn(p + 1), true);
                            }
                        });
                    }
                    if (l.dsa) l.sparse.step_post_vha(c, T, r0(p), rn(p));
                    else       l.hca.step_post_vha(c, T, r0(p), rn(p));
                }
                if (m.attn_ar) {
                    wait1();
                    on1(true, [&] { issue_attn_ar(r0(K - 1), rn(K - 1), true); });
                }
            } else {
                if (l.dsa) l.sparse.step_gate(c, T);
                else       l.hca.step_gate(c, T);
                for (int64_t p = 0; p < K; ++p) {
                    if (p > 0 && m.attn_ar) {
                        if (p > 1) wait1();
                        on1(true, [&] { issue_attn_ar(r0(p - 1), rn(p - 1), true); });
                    }
                    if (l.dsa) l.sparse.step_post_vha(c, T, r0(p), rn(p));
                    else       l.hca.step_post_vha(c, T, r0(p), rn(p));
                }
                if (m.attn_ar) {
                    if (K > 1) wait1();
                    on1(true, [&] { issue_attn_ar(r0(K - 1), rn(K - 1), true); });
                }
            }
        }
        pre_head_done = false;

        /* ---- FFN (layer 0 dense, layers 1..42 latent MoE) ---- */
        const Layer* nx = (i + 1 < kLayers) ? &m.layers[i + 1] : nullptr;
        if (i == 0) {
            for (int64_t p = 0; p < K; ++p) {
                if (p == K - 1 && m.attn_ar) wait1();
                if (p > 0 && m.attn_ar)
                    on1(true, [&] { issue_attn_ar(r0(p - 1), rn(p - 1), true); });
                strip_attn_to_ffn(l, r0(p), rn(p));
                l.dense.step_slice(c, T, r0(p), rn(p));
            }
            if (m.attn_ar) {
                wait1();
                on1(true, [&] { issue_attn_ar(r0(K - 1), rn(K - 1), true); });
            }
            for (int64_t p = 0; p < K - 1; ++p)
                strip_ffn_to_attn(l, nx, r0(p), rn(p));
            if (deep_pipe && nx && (nx->dsa || !nx->hca.split_proj)) {
                if (nx->dsa) nx->sparse.step_pre_proj(c, batch, r0(0), rn(0));
                else         nx->hca.step_pre_proj(c, batch, r0(0), rn(0));
                pre_head_done = true;
            }
            if (m.attn_ar) wait1();
            strip_ffn_to_attn(l, nx, r0(K - 1), rn(K - 1));
        } else {
            const bool one_moe_pass = m.moe_half_pass ? (T <= 1024) : (m.moe_cfg.rows >= T);
            const bool has_moe_ar = l.moe.moe.issues_ar(T, one_moe_pass ? T : R);
            const bool has_trunk_ar = l.moe.op_trunk_ar != 0;
            const int64_t head_n = r0(K - 1);
            const int64_t tail_n = rn(K - 1);
            if (one_moe_pass) {
                for (int64_t p = 0; p < K - 1; ++p)
                    strip_attn_to_ffn(l, r0(p), rn(p));
                if (deep_pipe && !l.moe.split_proj) {
                    l.moe.shared.step(c, T, 0, head_n);
                    l.moe.step_pre_moe(c, T, 0, head_n);
                    if (m.attn_ar) wait1();
                    strip_attn_to_ffn(l, head_n, tail_n);
                    l.moe.step_pre_moe(c, T, head_n, tail_n);
                    l.moe.issue_xp(c, 0, T);
                    l.moe.moe.pass(c, T, 0, T, /*own_ar=*/false);
                    l.moe.moe.route_report(c);
                    if (has_moe_ar)
                        on1(true, [&] { l.moe.moe.issue_ar(c, 0, head_n, true); });
                    l.moe.shared.step(c, T, head_n, tail_n);
                } else {
                    if (m.attn_ar) wait1();
                    strip_attn_to_ffn(l, head_n, tail_n);
                    bool did_shared_head = false;
                    l.moe.step_routed(c, T, 0, T, true, &did_shared_head, head_n);
                    l.moe.moe.route_report(c);
                    if (has_moe_ar)
                        on1(true, [&] { l.moe.moe.issue_ar(c, 0, head_n, true); });
                    if (did_shared_head)
                        l.moe.shared.step(c, T, head_n, tail_n);
                    else
                        l.moe.shared.step(c, T);
                }
                if (has_moe_ar) {
                    wait1();
                    on1(true, [&] { l.moe.moe.issue_ar(c, head_n, tail_n, true); });
                }
                l.moe.step_finish(c, T, 0, head_n);
            } else {
                uint64_t shared_done = 0;
                for (int64_t p = 0; p < K; ++p) {
                    if (p == K - 1 && m.attn_ar) wait1();
                    if (p > 0 && has_moe_ar)
                        on1(true, [&] { l.moe.moe.issue_ar(c, r0(p - 1), rn(p - 1), true); });
                    strip_attn_to_ffn(l, r0(p), rn(p));
                    bool did_shared = false;
                    l.moe.step_routed(c, T, r0(p), rn(p), true, &did_shared);
                    if (did_shared && p < 64) shared_done |= (uint64_t(1) << p);
                }
                l.moe.moe.route_report(c);
                if (has_moe_ar) {
                    wait1();
                    on1(true, [&] { l.moe.moe.issue_ar(c, head_n, tail_n, true); });
                }
                for (int64_t p = 0; p < K; ++p)
                    if (p >= 64 || !(shared_done & (uint64_t(1) << p)))
                        l.moe.shared.step(c, T, r0(p), rn(p));
                l.moe.step_finish(c, T, 0, head_n);
            }
            if (has_moe_ar) wait1();
            if (has_trunk_ar)
                on1(true, [&] { l.moe.issue_trunk_ar(c, 0, head_n, true); });
            l.moe.step_finish(c, T, head_n, tail_n);
            if (has_trunk_ar) {
                wait1();
                on1(true, [&] { l.moe.issue_trunk_ar(c, head_n, tail_n, true); });
            }
            for (int64_t p = 0; p < K - 1; ++p)
                strip_ffn_to_attn(l, nx, r0(p), rn(p));
            if (deep_pipe && nx && (nx->dsa || !nx->hca.split_proj)) {
                if (nx->dsa) nx->sparse.step_pre_proj(c, batch, r0(0), rn(0));
                else         nx->hca.step_pre_proj(c, batch, r0(0), rn(0));
                pre_head_done = true;
            }
            if (has_trunk_ar) wait1();
            strip_ffn_to_attn(l, nx, head_n, tail_n);
        }
        int64_t tap_r0 = 0, tap_rn = T;
        if (m.draft && !m.draft_calib) ErnieDspark::context_span(batch, &tap_r0, &tap_rn);
        for (int t = 0; (m.draft || m.draft_calib) && !m.g.attn_zero && t < ErnieDspark::kTaps;
             ++t)
            if (m.tap_at[t] == i)
                ErnieDspark::issue_tap(c, m.op_tap[t], m.h0, m.taps, t, T, tap_r0, tap_rn);
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    /* A drafter pass: negative is the context pass over the rows the trunk step just ran,
     * positive the query pass over [anchor, noise x 6]. */
    if (batch->draft_pass != 0) {
        if (!m.draft && !m.draft_calib) {
            rad_step_fail(c, "ernie55: a draft pass, and this program declares no drafter");
            return;
        }
        if (m.draft_calib)             m.ds.calib_step(c, batch);
        else if (batch->draft_pass < 0) m.ds.context(c, batch);
        else                           m.ds.step(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    if (pipelined(m, batch)) {
        step_pipelined(c, batch, m);
    } else {
        RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
        if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * kEmbd, brows(m.x, T), RAD_NONE);
        if (m.expand_hc) {
            RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), brows(m.h0, T));
        } else {
            for (int i = 0; i < kStreams; ++i)
                RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), bcol(m.h0, i * kEmbd, kEmbd, T));
        }
        const int64_t n0 = m.pipe_on ? pipe_rows(T) : 0;
        const int64_t n1 = m.pipe_on ? (T - n0) : 0;
        const bool pipe = m.pipe_on && m.g.attn_world < m.g.world &&
                          batch->phase == RAD_PHASE_PREFILL && !batch->ckpt_cut &&
                          pipe_cut_ok(n0, n1);
        const int64_t ar_post_max = m.g.world == 4 ? 64 : 32;
        for (int i = 0; i < kLayers; ++i) {
            auto& l = m.layers[i];
            if (m.zero_y) {
                l.attn_hc.read(c, T);
                RAD_ISSUE_N(c, m.zero_y, T, brows(m.y, T));
                if (l.dsa)
                    l.sparse.step(c, batch);
                else
                    l.hca.step(c, batch);
            } else {
                if (l.attn_hc.split_rows && T >= l.attn_hc.split_rows) {
                    l.attn_hc.read(c, T);
                    l.attn_nq.step(c, T, l.attn_gain, m.x, m.act);
                } else if (l.attn_hc.op_pre_nq) {
                    ActQ attn_act = m.act;
                    if (l.attn_skip_bf16) attn_act.x = 0;
                    l.attn_hc.read_nq(c, T, l.attn_gain, attn_act);
                } else {
                    l.attn_hc.read(c, T);
                    l.attn_nq.step(c, T, l.attn_gain, m.x, m.act);
                }
                if (l.dsa)
                    l.sparse.step(c, batch);
                else
                    l.hca.step(c, batch);
                if (l.cs_in >= 0) m.calib.tap(c, (size_t)l.cs_in, T);
                if (l.cs_cq >= 0) m.calib.tap(c, (size_t)l.cs_cq, T);
                for (int gi = 0; gi < 8; ++gi)
                    if (l.cs_wo[gi] >= 0) {
                        RAD_ISSUE_N(c, m.calib_copy, T, bcol(m.hw.o_mix, (int64_t)gi * 4096, 4096, T),
                                    brows(m.calib_stage, T));
                        m.calib.tap(c, (size_t)l.cs_wo[gi], T);
                    }
            }
            /* The split inputs join their gather on every rank, before the attention all_reduce. */
            if (l.cs_gated >= 0) m.calib.tap(c, (size_t)l.cs_gated, T);
            if (pipe && i > 0) {
                auto j_mid = [&](int64_t r0, int64_t n) {
                    if (m.attn_ar)
                        RAD_ISSUE_N(c, m.attn_ar, n * kEmbd, brow_slice(m.y, r0, n, kEmbd), RAD_NONE);
                    mhc_write_rows(c, l.attn_hc, r0, n);
                    if (l.ffn_hc.op_pre_nq) {
                        ActQ ffn_act = m.act;
                        if (l.ffn_skip_bf16) ffn_act.x = 0;
                        mhc_read_nq_rows(c, l.ffn_hc, r0, n, l.ffn_gain, ffn_act);
                    } else {
                        mhc_read_rows(c, l.ffn_hc, r0, n);
                        l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act, r0, n);
                    }
                };
                auto j_end = [&](int64_t r0, int64_t n) {
                    l.moe.step_piece_tail(c, T, r0, n);
                    mhc_write_rows(c, l.ffn_hc, r0, n);
                };
                pipe_issue(c, [&] { j_mid(0, n0); });
                pipe_join(c);
                pipe_issue(c, [&] { j_mid(n0, n1); });
                l.moe.step_piece_body(c, batch, 0, n0, false);
                pipe_join(c);
                pipe_issue(c, [&] { j_end(0, n0); });
                l.moe.step_piece_body(c, batch, n0, n1, true);
                pipe_join(c);
                pipe_issue(c, [&] { j_end(n0, n1); });
                pipe_join(c);
                int64_t tap_r0 = 0, tap_rn = T;
                if (m.draft && !m.draft_calib) ErnieDspark::context_span(batch, &tap_r0, &tap_rn);
                for (int t = 0; (m.draft || m.draft_calib) && !m.g.attn_zero && t < ErnieDspark::kTaps;
                     ++t)
                    if (m.tap_at[t] == i)
                        ErnieDspark::issue_tap(c, m.op_tap[t], m.h0, m.taps, t, T, tap_r0, tap_rn);
                continue;
            }
            if (m.ar_post_attn && T <= ar_post_max) {
                RAD_ISSUE_N(c, m.ar_post_attn, T, brows(m.y, T), brows(m.h0, T), brows(m.post, T),
                            brows(m.comb, T), brows(m.h1, T));
            } else {
                if (m.attn_ar) {
                    if (pipe) {
                        pipe_issue(c, [&] { RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE); });
                        pipe_join(c);
                    } else {
                        RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE);
                    }
                }
                l.attn_hc.write(c, T);
            }
            if (i == 0) {
                if (m.zero_y) {
                    l.ffn_hc.read(c, T);
                    RAD_ISSUE_N(c, m.zero_y, T, brows(m.y, T));
                } else {
                    if (l.ffn_hc.split_rows && T >= l.ffn_hc.split_rows) {
                        l.ffn_hc.read(c, T);
                        l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
                    } else if (l.ffn_hc.op_pre_nq) {
                        ActQ ffn_act = m.act;
                        if (l.ffn_skip_bf16) ffn_act.x = 0;
                        l.ffn_hc.read_nq(c, T, l.ffn_gain, ffn_act);
                    } else {
                        l.ffn_hc.read(c, T);
                        l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
                    }
                    l.dense.step(c, batch);
                    if (l.cs_ffn >= 0) m.calib.tap(c, (size_t)l.cs_ffn, T);
                }
                if (l.cs_dff >= 0) m.calib.tap(c, (size_t)l.cs_dff, T);
                if (m.ar_post_l0 && T <= ar_post_max) {
                    RAD_ISSUE_N(c, m.ar_post_l0, T, brows(m.y, T), brows(m.h1, T), brows(m.post, T),
                                brows(m.comb, T), brows(m.h0, T));
                } else {
                    if (m.attn_ar) {
                        if (pipe) {
                            pipe_issue(c, [&] { RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE); });
                            pipe_join(c);
                        } else {
                            RAD_ISSUE_N(c, m.attn_ar, T * kEmbd, brows(m.y, T), RAD_NONE);
                        }
                    }
                    l.ffn_hc.write(c, T);
                }
            } else {
                const bool take_ar = m.ar_post_l0 && l.moe.op_trunk_ar && T <= ar_post_max;
                if (l.ffn_hc.split_rows && T >= l.ffn_hc.split_rows) {
                    l.ffn_hc.read(c, T);
                    l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
                } else if (l.ffn_hc.op_pre_nq) {
                    ActQ ffn_act = m.act;
                    if (l.ffn_skip_bf16) ffn_act.x = 0;
                    l.ffn_hc.read_nq(c, T, l.ffn_gain, ffn_act);
                } else {
                    l.ffn_hc.read(c, T);
                    l.ffn_nq.step(c, T, l.ffn_gain, m.x, m.act);
                }
                if (m.moe_half_pass && T > 1024) {
                    const int64_t hr = ((T + 1) / 2 + 15) & ~int64_t(15);
                    for (int64_t p0 = 0; p0 < T; p0 += hr) {
                        const int64_t pn = std::min<int64_t>(hr, T - p0);
                        l.moe.step_routed(c, T, p0, pn, false);
                    }
                    l.moe.moe.route_report(c);
                    l.moe.shared.step(c, T);
                    l.moe.step_finish(c, T, 0, T);
                    if (l.moe.op_trunk_ar && !take_ar) l.moe.issue_trunk_ar(c, 0, T, false);
                } else {
                    l.moe.step(c, batch, take_ar);
                }
                if (l.cs_ffn >= 0) m.calib.tap(c, (size_t)l.cs_ffn, T);
                if (l.cs_sff >= 0) m.calib.tap(c, (size_t)l.cs_sff, T);
                if (l.cs_ln >= 0) m.calib.tap(c, (size_t)l.cs_ln, T);
                if (take_ar)
                    RAD_ISSUE_N(c, m.ar_post_l0, T, brows(m.y, T), brows(m.h1, T), brows(m.post, T),
                                brows(m.comb, T), brows(m.h0, T));
                else
                    l.ffn_hc.write(c, T);
            }
            int64_t tap_r0 = 0, tap_rn = T;
            if (m.draft && !m.draft_calib) ErnieDspark::context_span(batch, &tap_r0, &tap_rn);
            for (int t = 0; (m.draft || m.draft_calib) && !m.g.attn_zero && t < ErnieDspark::kTaps;
                 ++t)
                if (m.tap_at[t] == i)
                    ErnieDspark::issue_tap(c, m.op_tap[t], m.h0, m.taps, t, T, tap_r0, tap_rn);
        }
    }
    /* Final mHC contraction and RMSNorm are row-independent and nothing reads final_hidden when
     * no logits are sampled (all non-final prefill chunks). */
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.contract, T, brows(m.h0, T), RAD_W(m.hc_fn), RAD_W(m.hc_scale),
                    RAD_W(m.hc_base), brows(m.x, T));
        RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
        const int64_t R = batch->n_out;
        RAD_ISSUE_N(c, m.gather, R, brows(m.final_hidden, T), praw(batch->out_ids, RAD_I32, R),
                    brows(m.logit_input, R));
        if (m.head_iq8r)
            m.head_q.step(c, m.head_act, m.head_bf16, R);
        else
            RAD_ISSUE_N(c, m.head_op, R, brows(m.logit_input, R), RAD_W(m.head), brows(m.logits, R));
        if (m.head_cast)
            RAD_ISSUE_N(c, m.head_cast, R, brows(m.head_bf16, R), brows(m.logits, R));
        RAD_ISSUE_N(c, m.multimax, R, brows(m.logits, R), RAD_W(m.mm_r), RAD_W(m.mm_t),
                    brows(m.logits, R));
    }
    m.calib.after_step(c, T);
}
/* The bundled drafter's depth: its block, and only that (it denoises exactly seven rows). */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* The trunk this plugin can shard: layers 1..n split their shared expert's intermediate AND
     * fc2 (`ffn_latent_out`) on identical 256-wide latent column slices (IQ8R: a code a weight and
     * a u8 scale per 256 of K), fold the local partials together and pay one exact 4096-wide bf16
     * all-reduce per MoE layer. Layer 0's dense MLP is already split over the attention ranks with
     * its sum riding the collective the attention branch pays, so it does not enter the trade. */
    using F = ErnieFfnShape;
    const int64_t moe_layers = meta->n_layers > 1 ? meta->n_layers - 1 : 0;
    const int64_t weights = moe_layers * (2 * F::kSharedFF * F::kEmbd +   /* shared gate_up */
                                          F::kEmbd * F::kSharedFF +       /* shared down */
                                          F::kEmbd * F::kLatent);         /* fc2_latent_proj */
    out->trunk_shard_ok = moe_layers > 0 ? 1 : 0;
    out->shard_bytes = weights + weights / F::kTrunkGroup;
    out->shard_ar_hops = (int32_t)moe_layers;
    out->shard_ar_bytes = moe_layers * F::kEmbd * (int64_t)sizeof(uint16_t);
    int64_t dsa_layers = 0;
    for (int l = 0; l < meta->n_layers; ++l)
        if (is_dsa(l)) ++dsa_layers;
    const int64_t hca_layers = meta->n_layers > dsa_layers ? meta->n_layers - dsa_layers : 0;
    const int64_t q_up_w = hca_layers * ErnieHca::kQDim * ErnieHca::kQLora;
    const int64_t qb_w   = dsa_layers * (ErnieDsa::kHeads * ErnieDsa::kQHead) * ErnieDsa::kQLora;
    const int64_t kvb_w  = dsa_layers * (ErnieDsa::kHeads * ErnieDsa::kKvBStride) * ErnieDsa::kLatent;
    out->attn_shard_ok = meta->n_layers > 0 ? 1 : 0;
    out->attn_shard_bytes = (q_up_w + q_up_w / F::kTrunkGroup) +
                            (qb_w + qb_w / F::kTrunkGroup) +
                            kvb_w * (int64_t)sizeof(uint16_t);
    out->attn_shard_ar_hops = (int32_t)meta->n_layers;
    out->attn_shard_ar_bytes =
        (hca_layers * ErnieHca::kVhaRank * ErnieHca::kHeadDim +
         dsa_layers * ErnieDsa::kVhaRank * ErnieDsa::kVHead) * (int64_t)sizeof(float);
    out->attn_shard_groups = (int32_t)ErnieHca::kOGroups;
    /* Every all-reduce row this block builds carries its message through the slot in windows, and
     * this model's pool is the largest consumer of peer scratch on the cards it runs on: at batch
     * 2816 across four ranks it is 1364 MiB a card, sized by the widest message the tuples could
     * carry and not by any message that arrives. Bounded, that VRAM goes back to expert residency
     * (+369 units resident at boot, hit +2.4 pp, decode +10% as served, +13.6% with copyless
     * residents, prefill unchanged). A model that leaves this zero is served the slots it has
     * always been served. */
    out->ar_slots_bounded = 1;
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    const long long block = cfg(meta, "dspark_block_size", 0);
    if (block > 0) {
        out->draft_depth = (int)block;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}
inline const RadChatFormat* chat_format(const RadModelMeta*) { return ernie55_chat_format(); }
} // namespace ernie55
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(ernie55)
RAD_ARCH_CHAT_FORMAT(ernie55)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(ernie55, "ernie55", "", "0.1.0",
                "ERNIE-5.5-Flash IQ8R trunk + MXFP4 or IQR experts, mHC/HCA/DSA, latent MoE")
#endif
