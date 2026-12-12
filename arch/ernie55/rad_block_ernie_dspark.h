/* rad_block_ernie_dspark.h -- the DSpark drafter ERNIE-5.5-Flash bundles under `model.mtp.*`
 * (SPEC §8): three full ERNIE H+MoE decoder layers that denoise a block of seven rows in one pass
 * over K and V derived from three trunk taps, then the target's head and a rank-256 Markov walk.
 *
 * ============================== WHY ITS OWN BLOCK ==============================
 *
 * rad_block_dspark.h (MiniCPM / Qwen) and rad_block_dspark_inkling.h share the drive with this one
 * (RAD_DRAFT_BLOCK: a context pass per trunk step, a query pass per proposal) and nothing else:
 * ERNIE's stages are the trunk's own layers (four mHC streams, HCA attention without its
 * compressor, the latent MoE with 512 MXFP4 or IQR experts), so this block is built from ErnieHca,
 * ErnieMoe and ManifoldConn over the trunk's own wires, and its walk adds the target's multimax.
 *
 * ============================== THE FORWARD PASS ==============================
 *
 * vLLM-ERNIE `nvidia/dspark.py` and SGLang `ernie55_dspark.py` (the lead's contract, P2-DSPARK.md,
 * settles the points they disagree on):
 *
 *   taps, written by the trunk step: the mean of the four streams after layers 40, 41 and 42
 *       (mhc_contract of the stream row after the layer's ffn write), [T, 3 * 4096] PERSIST
 *   context, one row per trunk row:
 *       main_x = feature_norm(feature_projection(taps))         IQ8R [4096, 12288]
 *       per stage i: k = rope(kv_layernorm_i(linear_kv_proj_i(main_x)))  into stage i's window
 *   query, [anchor, 1024 x 6] at positions p .. p + 6 (sample_from_anchor: every row predicts):
 *       x = embed_tokens(ids) as four identical streams
 *       per stage: the trunk's H+MoE layer, its attention hca_attn's anchor form (every row sees
 *                  the window behind the anchor and the whole block, non-causal)
 *       h = norm(mhc_head(streams))                             model.mtp.mhc_contract, mtp.norm
 *       logits = lm_head(h)                                     f32, the target's, vocab-sharded
 *   walk, per step i = 0..6 over every sequence:
 *       l = logits[i] + markov_w2 . markov_w1[prev]             prev = the anchor, then step i-1's
 *       l = multimax(l)                                         the target's r, t (not monotonic)
 *       proposal[i] = prev = argmax l                           ties to the lower id, gathered
 *
 * Every stage's K for a block row is the trunk HCA path (kv proj -> kv_layernorm -> rope), stored
 * past the context's end, where the next context pass overwrites it (rad_block_dspark.h).
 *
 * ============================== THE DRAFT ROPE ==============================
 *
 * Plain RoPE at rope_theta 8e6, GPT-J pairs over [448, 512) as the trunk's: vLLM-ERNIE's form
 * ("trained with plain RoPE at rope_theta, like SWA layers"). SGLang rotates the stages with the
 * HCA layers' YaRN rope instead (theta 160000, factor 16: "trained on the compressed YaRN rope").
 * Measured on two R9700 (TP2, the 8 golden prompts, 128 greedy tokens each, ~196 blocks a form):
 * both are lossless and accept alike, 3.79 tokens a verify step plain against 3.78 YaRN; over a
 * 128-token window the two agree in the high-frequency pairs that carry the short distances.
 * Plain did better at the two deepest positions (0.69 / 0.81 against 0.61 / 0.52, on 52 and 36
 * blocks), the only difference the run showed.
 *
 * ============================== THE WALK, COMPOSED ==============================
 *
 * Seven serial steps, each from existing ops: embed_lookup (markov_w1 transposed to [V, 256]),
 * logits_gemm at K 256 for the bias over this rank's vocabulary rows of markov_w2, add, multimax,
 * cast to bf16, row_topk, and under TP all_gather + pair_argmax. Two roundings the reference does
 * not make: the bias is f32 (the GEMM's accumulator), and the argmax reads the f32 score rounded to
 * bf16, because libr4d's row_topk is bf16 only: two ids whose scores round together resolve to the
 * lower id. Either costs acceptance only; P3 fuses the walk into one op with an f32 argmax.
 *
 * The confidence head (model.mtp.confidence_head) is not declared: it gates the verify width (P3).
 *
 * ============================== PARALLELISM ==============================
 *
 * As the trunk: the stages are replicated with expert-parallel routed experts and the 2048-wide
 * latent all-reduce; the embedding, lm_head and markov_w2 are vocabulary-sharded (markov_w1 is
 * read by id and replicated). Each rank scores its slice, its top-R pairs are gathered and
 * pair_argmax picks the same global winner everywhere.
 */
#ifndef RAD_BLOCK_ERNIE_DSPARK_H
#define RAD_BLOCK_ERNIE_DSPARK_H

#include <arch/rad_arch.h>
#include <arch/rad_draft_head.h>
#include <arch/rad_linear.h>
#include <arch/rad_block_glm_mhc.h>
#include "rad_block_ernie_hca.h"
#include "rad_block_ernie_moe.h"
#include "rad_spechub.h"

#include <cstdio>

namespace rad {
namespace arch {

struct ErnieDspark {
    static constexpr int     kStages = 3, kTaps = 3, kStreams = 4;
    static constexpr int64_t kEmbd = 4096, kBlock = 7, kRank = 256, kWindow = 128, kCoupleR = 8;
    static constexpr int32_t kNoise = 1024;   /* dspark_noise_token_id */

    struct Config {
        /* The first absolute layer index of the stages (the trunk's layer count): their weight
         * groups, name prefixes and KV bindings. */
        int     base_layer = 43;
        /* History-only calibration pass (RAD_DRAFT_HISTORY, max_spec == 0). */
        bool    calib_history = false;
        /* --draft-coupling on: sample each chain step from its merged top-8 shortlist via
         * mtp_couple_propose and populate mtp_couple_state for coupled / traversal verify. */
        bool    coupled = false;
        double  q_temp = 1.0;
    };

    /* The trunk's buffers, wires and weights the drafter runs over. The stages are the trunk's own
     * layers, so they share the trunk's scratch; the passes run after the trunk step. */
    struct Trunk {
        rad_buf h0 = 0, h1 = 0, x = 0, y = 0, post = 0, comb = 0;
        ActQ    act{};               /* the normalised layer input, rotated int8 group 256 */
        ErnieHca::Wire hw{};         /* the HCA scratch (a ratio-0 stage reads its base part) */
        ErnieMoe::Wire mw{};
        ErnieMoe::Config moe_cfg{};
        rad_weight token = 0, head = 0, mm_r = 0, mm_t = 0;
        /* Non-null when the shared lm_head is IQ8R: the drafter reuses its views and declares
         * its own quant, GEMM and f32 cast. Null keeps logits_gemm over `head`. */
        const LinearQ* head_q = nullptr;
        rad_buf taps = 0;            /* [max_tok, 3 * 4096] bf16 written by the trunk */
        bool    per_stage_pack = false; /* declare per-stage non-overlapping wires & qrows MoE */
    };

    /* One draft stage: model.mtp.i, the trunk's H+MoE layer without the compressor. */
    struct Stage {
        ManifoldConn  attn_hc{}, ffn_hc{};
        rad_weight    attn_gain = 0, ffn_gain = 0;
        NormQuantPair attn_nq{}, ffn_nq{};
        ErnieHca      hca{};
        ErnieMoe      moe{};
    };

    Geom    g{};
    Config  cfg{};
    Trunk   t{};
    int64_t smax = 0, qrows = 0, walk_r = 1;
    ErnieHca::Caches kv{};           /* .raw: the drafter's window group, layers base..base+2 */
    Stage   st[kStages]{};

    /* ---- the context pass */
    ActQ       feat{};               /* the taps' rotated int8 codes (x = Trunk::taps) */
    QuantAct   feat_q{}, act_q{};
    LinearQ    feat_proj{};
    rad_weight w_fnorm = 0;
    rad_op     op_tap_gather = 0, op_fnorm = 0;

    /* ---- the query pass and the head */
    rad_buf    dh = 0, hs = 0, dlog = 0, head_bf = 0;
    ActQ       head_act{};
    rad_weight w_hc_fn = 0, w_hc_scale = 0, w_hc_base = 0, w_norm = 0;
    rad_op     op_embed = 0, op_embed_ar = 0, op_expand = 0, op_contract = 0, op_norm = 0;
    bool       expand_hc = false;
    rad_op     op_gather = 0, op_logits = 0, op_head_q = 0, op_head_cast = 0, op_attn_ar = 0,
               op_attn_ar_post = 0, op_ffn_ar_post = 0, op_zero_y = 0;

    /* ---- the walk */
    rad_buf    memb = 0, e = 0, bias = 0, lg = 0, lgb = 0, tidx = 0, tval = 0, pairs = 0,
               gath = 0, prev = 0, wkeys = 0, wgath = 0, tokens = 0,
               couple_draws = 0, couple_state = 0;
    rad_weight w_mk1 = 0, w_mk2 = 0;
    rad_op     op_mk_all = 0, op_mk_anc = 0, op_mk = 0, op_bias = 0, op_add = 0, op_mm = 0,
               op_cast = 0, op_prev = 0, op_wfill = 0, op_wag = 0, op_wstep[kBlock + 1]{},
               op_wtopk[kBlock]{}, op_wgather[kBlock]{}, op_wmerge[kBlock]{}, op_couple[kBlock]{};
    DraftTopK  topk{};

    /* The tap op the trunk issues after layer 40, 41 or 42: the mean of the stream row `h0`
     * (rows [T, 4 * 4096]) into a [T, 4096] column slice of the taps. */
    static rad_op decl_tap(RadBuilder* b, const Geom& g, rad_buf h0, rad_buf taps) {
        return rw(b,
                  RAD_OP(b, "mhc_contract",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                    RAD_INT("hc", kStreams), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { h0 }, { taps });
    }
    /* DSpark attends only over its 128-token sliding window; on single-sequence long prefill
     * chunks without a mid-step checkpoint cut, rows before the final (kWindow + kRawBlock)
     * suffix are immediately evicted from the window and never read. Stateless on `batch` so
     * PassTape replay stays invariant. */
    static constexpr int64_t kContextKeep = kWindow + ErnieHca::kRawBlock;
    static void context_span(const RadBatch* batch, int64_t* r0_out, int64_t* rn_out) {
        const int64_t T = batch ? batch->n_tok : 0;
        if (batch && batch->n_seq == 1 && T > kContextKeep &&
            batch->ckpt_cut <= 0 && batch->n_checkpoints <= 0) {
            *r0_out = T - kContextKeep;
            *rn_out = kContextKeep;
        } else {
            *r0_out = 0;
            *rn_out = T;
        }
    }

    static void issue_tap(RadCtx* c, rad_op op, rad_buf h0, rad_buf taps, int tap, int64_t T,
                          int64_t r0 = 0, int64_t rn = 0) {
        if (rn <= 0) rn = T - r0;
        if (r0 == 0 && rn == T) {
            RAD_ISSUE_N(c, op, T, brows(h0, T), bcol(taps, (int64_t)tap * kEmbd, kEmbd, T));
            return;
        }
        RAD_ISSUE_N(c, op, rn, brow_slice(h0, r0, rn, kStreams * kEmbd),
                    bcol_at(taps, r0, kTaps * kEmbd, (int64_t)tap * kEmbd, kEmbd, rn));
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, const Trunk& trunk);
    /* The context pass, one row per trunk row (RadBatch::draft_pass < 0). */
    void context(RadCtx* c, const RadBatch* batch) const;
    /* The query pass, the head and the walk, `kBlock` rows a sequence (draft_pass > 0). */
    void step(RadCtx* c, const RadBatch* batch) const;
    /* History-only calibration pass (RAD_DRAFT_HISTORY, draft_pass < 0). */
    void calib_step(RadCtx* c, const RadBatch* batch) const;
    void run_stages(RadCtx* c, const RadBatch* batch, int64_t T) const;
    /* The proposal, [max_seqs, kBlock] i32 (RadDrafterDecl::proposal, pitch kBlock). */
    rad_buf proposal() const { return tokens; }

private:
    int declare_stage(RadBuilder* b, Names& nm, int i);
    int connection(RadBuilder* b, Names& nm, ManifoldConn& hc, const char* pre, const char* kind,
                   int l, const ManifoldConn::Wire& w) const;
    int norm_quant(RadBuilder* b, Names& nm, const char* declared, const char* src, int l,
                   rad_weight* gain, NormQuantPair* nq) const;
    rad_op rmsnorm(RadBuilder* b, int64_t rows, rad_weight w, rad_buf x, rad_buf y) const {
        return rw(b,
                  RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kEmbd),
                                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w)),
                  { x }, { y });
    }
};

/* ------------------------------------------------------------------------------ a stage */

inline int ErnieDspark::connection(RadBuilder* b, Names& nm, ManifoldConn& hc, const char* pre,
                                   const char* kind, int l, const ManifoldConn::Wire& w) const {
    ManifoldConn::Config c;
    c.hc = kStreams;
    c.iterations = 20;
    c.eps = g.eps;
    c.hc_eps = 1e-6;
    c.eps_outside = true;
    c.split = false;
    ManifoldConn::Src s;
    s.fn = nm.ckpt("%s.%s_hyper_connection.mapping_proj.weight", pre, kind);
    s.fn_transposed = true;
    s.scale_parts[0] = nm.ckpt("%s.%s_hyper_connection.alpha_pre", pre, kind);
    s.scale_parts[1] = nm.ckpt("%s.%s_hyper_connection.alpha_post", pre, kind);
    s.scale_parts[2] = nm.ckpt("%s.%s_hyper_connection.alpha_res", pre, kind);
    s.base = nm.ckpt("%s.%s_hyper_connection.bias", pre, kind);
    const char* name = nm.f("blk.%d.hc_%s", l, kind[0] == 's' ? "attn" : "ffn");
    return hc.declare(b, nm, g, l, name, c, w, s, true);
}

inline int ErnieDspark::norm_quant(RadBuilder* b, Names& nm, const char* declared, const char* src,
                                   int l, rad_weight* gain, NormQuantPair* nq) const {
    RAD_ARCH_TRY(map_copy(b, declared, src));
    *gain = decl_w(b, declared, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                   grp_layer(l));
    return *gain ? nq->declare(b, g, *gain, t.x, t.act, kEmbd) : RAD_E_INVAL;
}

/* model.mtp.i at absolute layer base + i, in the trunk layer's order (declaration is liveness). */
inline int ErnieDspark::declare_stage(RadBuilder* b, Names& nm, int i) {
    Stage& s = st[i];
    const int l = cfg.base_layer + i;
    const char* pre = nm.ckpt("model.mtp.%d", i);
    RAD_ARCH_TRY(connection(b, nm, s.attn_hc, pre, "self_attention", l,
                            { t.h0, t.x, t.y, t.h1, t.post, t.comb }));
    if (!g.attn_zero) {
        RAD_ARCH_TRY(norm_quant(b, nm, nm.f("blk.%d.attn_norm.weight", l),
                                nm.ckpt("%s.input_layernorm.weight", pre), l, &s.attn_gain,
                                &s.attn_nq));
        RAD_ARCH_TRY(s.attn_hc.declare_pre_nq(b, s.attn_gain, t.act));
    }
    ErnieHca::Config hc{};
    hc.ratio = 0;
    hc.window = kWindow;
    hc.block = !cfg.calib_history;
    hc.calib_skip_kv_store = cfg.calib_history;
    // Plain RoPE at rope_theta (THE DRAFT ROPE).
    hc.theta = 8000000.0;
    hc.yarn = false;
    ErnieHca::Wire hw = t.hw;
    if (t.per_stage_pack && !g.attn_zero) {
        char pfx[32];
        std::snprintf(pfx, sizeof pfx, "dspark.%d.hca", i);
        hw = ErnieHca::Wire{};
        hw.in = t.act;
        hw.out = t.y;
        hw.part = t.hw.part;
        RAD_ARCH_TRY(ErnieHca::declare_wire(b, nm, g, hc, &hw, pfx, /*skip_dead_x=*/true));
    } else {
        hw.in = t.act;
        hw.out = t.y;
    }
    RAD_ARCH_TRY(s.hca.declare(b, nm, g, l, hc, hw, nm.ckpt("%s.self_attn", pre), &kv));
    RAD_ARCH_TRY(s.attn_hc.declare_post(b));
    RAD_ARCH_TRY(connection(b, nm, s.ffn_hc, pre, "mlp", l,
                            { t.h1, t.x, t.y, t.h0, t.post, t.comb }));
    RAD_ARCH_TRY(norm_quant(b, nm, nm.f("blk.%d.ffn_norm.weight", l),
                            nm.ckpt("%s.post_attention_layernorm.weight", pre), l, &s.ffn_gain,
                            &s.ffn_nq));
    RAD_ARCH_TRY(s.ffn_hc.declare_pre_nq(b, s.ffn_gain, t.act));
    ErnieMoe::Wire mw = t.mw;
    Geom mg_moe = g;
    ErnieMoe::Config mcfg_moe = t.moe_cfg;
    if (t.per_stage_pack && !g.attn_zero) {
        char pfx[32];
        std::snprintf(pfx, sizeof pfx, "dspark.%d.moe", i);
        if (!cfg.calib_history) {
            mg_moe.max_tok = qrows;
            mcfg_moe.rows = std::min<int64_t>(t.moe_cfg.rows, qrows);
        }
        mw = ErnieMoe::Wire{};
        mw.in = t.act;
        mw.out = t.y;
        RAD_ARCH_TRY(ErnieMoe::declare_wire(b, nm, mg_moe, mcfg_moe, &mw, pfx,
                                            t.mw.moe.ecnt, /*skip_dead_x=*/true));
    } else {
        mw.in = t.act;
        mw.out = t.y;
    }
    RAD_ARCH_TRY(s.moe.declare(b, nm, mg_moe, l, mcfg_moe, mw,
                               nm.ckpt("%s.block_sparse_moe", pre)));
    return s.ffn_hc.declare_post(b);
}

/* ------------------------------------------------------------------------------ declare */

inline int ErnieDspark::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                                const Trunk& trunk) {
    g = geom; cfg = c; t = trunk;
    if (!b || !t.h0 || !t.h1 || !t.x || !t.y || !t.post || !t.comb || !t.act.x || !t.act.cq() ||
        !t.act.cs() || !t.token || !t.head || !t.mm_r || !t.mm_t ||
        (!g.attn_zero && !t.taps) || g.n_embd != kEmbd)
        return RAD_E_INVAL;
    /* A step carries at most max_tok rows, so at most max_tok / 7 sequences draft at once (the
     * scheduler's block_begin caps them the same way). */
    smax = cfg.calib_history ? g.max_seqs : std::min<int64_t>(g.max_seqs, g.max_tok / kBlock);
    if (smax < 1) {
        fprintf(stderr, "radiance: ernie55: the DSpark block is %lld rows a sequence and a step "
                        "here carries %lld tokens; raise --max-num-batched-tokens to draft\n",
                (long long)kBlock, (long long)g.max_tok);
        return RAD_E_UNSUPPORTED;
    }
    qrows = cfg.calib_history ? g.max_tok : smax * kBlock;
    const bool coupled = !c.calib_history && c.coupled;
    if (coupled && !rad_op_declared(b, "mtp_couple_propose")) {
        fprintf(stderr, "radiance: ernie55: --draft-coupling on requires spechub "
                        "(mtp_couple_propose) in --kernels\n");
        return RAD_E_UNSUPPORTED;
    }
    walk_r = coupled ? kCoupleR : (g.world > 1 ? 2 : 1);   /* paired rows stay 16-byte aligned */
    const int64_t T = g.max_tok, Vs = g.n_vocab, S = smax;
    const auto mg = grp_model();
    const bool rep_kv = !(g.attn_world > 0 && g.attn_world < g.world);

    /* ---------------------------------------------------------------- the drafter's window
     * One RAD_KV_WINDOW group for the three stages, the trunk HCA window's layout (a 512-wide
     * latent as K | V halves of 256, block 16). */
    {
        const bool i8_kv = g.kv_dtype && !std::strcmp(g.kv_dtype, "i8");
        RadKVGroupDecl d{};
        d.kind = RAD_KV_WINDOW;
        d.dtype = i8_kv ? RAD_I8 : RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = ErnieHca::kHeadDim / 2;
        d.window = kWindow;
        kv.raw = rad_decl_kv_group(b, nm.f("kv_dspark"), &d);
        if (!kv.raw) return RAD_E_INVAL;
        if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, kv.raw));
        if (g.attn_zero) {
            RAD_ARCH_TRY(rad_kv_group_zero(b, kv.raw));
            if (!rw(b, RAD_OP(b, "kv_store",
                              RAD_PARAMS(RAD_RANGE("M", 1, T),
                                         RAD_INT("head_dim", ErnieHca::kHeadDim / 2),
                                         RAD_INT("n_head_kv", 1),
                                         RAD_INT("block_size", ErnieHca::kRawBlock),
                                         RAD_STR("kv_dtype", i8_kv ? "i8" : "bf16")),
                              RAD_NOWEIGHTS),
                    {}, {}))
                return RAD_E_INVAL;
        }
    }

    /* ---------------------------------------------------------------- model-scope weights */
    if (!g.attn_zero) {
        const char* fn_nm = nm.f("dspark.feature_norm.weight");
        RAD_ARCH_TRY(map_copy(b, fn_nm, nm.ckpt("model.mtp.feature_norm.weight")));
        w_fnorm = decl_w(b, fn_nm, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
        if (!w_fnorm) return RAD_E_INVAL;
    }
    if (!c.calib_history) {
        RAD_ARCH_TRY(map_transpose(b, nm.f("dspark.output_hc.fn"),
                                   nm.ckpt("model.mtp.mhc_contract.hc_head_fn")));
        const char* hc_sc = nm.ckpt("model.mtp.mhc_contract.hc_head_scale");
        RAD_ARCH_TRY(map_concat(b, nm.f("dspark.output_hc.scale"),
                                { hc_sc, hc_sc, hc_sc, hc_sc }));
        RAD_ARCH_TRY(map_copy(b, nm.f("dspark.output_hc.base"),
                              nm.ckpt("model.mtp.mhc_contract.hc_head_base")));
        RAD_ARCH_TRY(map_copy(b, nm.f("dspark.norm.weight"), nm.ckpt("model.mtp.norm.weight")));
        w_hc_fn = decl_w(b, nm.f("dspark.output_hc.fn"), RAD_F32, { kStreams, kStreams * kEmbd },
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
        w_hc_scale = decl_w(b, nm.f("dspark.output_hc.scale"), RAD_F32, { kStreams },
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
        w_hc_base = decl_w(b, nm.f("dspark.output_hc.base"), RAD_F32, { kStreams },
                           RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
        w_norm = decl_w(b, nm.f("dspark.norm.weight"), RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN,
                        RAD_SHARD_NONE, mg);
        /* markov_w1 is stored [256, V] (SPEC §11.2): transposed to [V, 256] and read by id, whole
         * on every rank. markov_w2 [V, 256] is row-sharded with the vocabulary. */
        RAD_ARCH_TRY(map_transpose(b, nm.f("dspark.markov_w1"),
                                   nm.ckpt("model.mtp.markov_head.markov_w1.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("dspark.markov_w2"),
                              nm.ckpt("model.mtp.markov_head.markov_w2.weight")));
        w_mk1 = decl_w(b, nm.f("dspark.markov_w1"), RAD_BF16, { g.n_vocab_all, kRank },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mg);
        w_mk2 = decl_w(b, nm.f("dspark.markov_w2"), RAD_BF16, { Vs, kRank }, RAD_ACCESS_VOCAB,
                       RAD_SHARD_ROW, mg);
        if (!w_hc_fn || !w_hc_scale || !w_hc_base || !w_norm || !w_mk1 || !w_mk2)
            return RAD_E_INVAL;
    }

    /* ---------------------------------------------------------------- buffers */
    if (!g.attn_zero) {
        feat.x = c.calib_history ? decl_b(b, nm.f("dspark.feat_in"), RAD_BF16, { T, kTaps * kEmbd })
                                 : t.taps;
        if (!feat.x) return RAD_E_INVAL;
        RAD_ARCH_TRY(feat.declare_trunk(b, nm, g, "dspark.feat", kTaps * kEmbd));
        if (!feat.cq() || !feat.cs()) return RAD_E_INVAL;
    }
    const bool use_walk_topk = coupled && rad_op_declared(b, "dspark_walk_topk") != 0 &&
                               kRank % 32 == 0 && kRank <= 512;
    const bool use_walk = !c.calib_history && !coupled &&
                          rad_op_declared(b, "dspark_walk_step") != 0 &&
                          kRank % 32 == 0 && kRank <= 512;
    if (!c.calib_history) {
        dh     = decl_b(b, nm.f("dspark.hidden"), RAD_BF16, { qrows, kEmbd });
        hs     = decl_b(b, nm.f("dspark.head_in"), RAD_BF16, { qrows, kEmbd });
        dlog   = decl_b(b, nm.f("dspark.logits"), RAD_F32,
                        (use_walk || use_walk_topk) ? std::initializer_list<int64_t>{ qrows, Vs }
                                                    : std::initializer_list<int64_t>{ S, kBlock * Vs });
        tokens = decl_b(b, nm.f("dspark.tokens"), RAD_I32, { S, kBlock });
        if (!dh || !hs || !dlog || !tokens) return RAD_E_INVAL;
        if (coupled) {
            couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                  { S, (int64_t)RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
            couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                  { kBlock, S, (int64_t)RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
            if (!couple_draws || !couple_state) return RAD_E_INVAL;
        }
        if (use_walk) {
            wkeys = decl_b(b, nm.f("dspark.walk_keys"), RAD_F32, { kBlock * S, 4 });
            if (!wkeys) return RAD_E_INVAL;
            if (g.world > 1) {
                wgath = decl_b(b, nm.f("dspark.walk_gath"), RAD_F32, { kBlock * S, 4 * g.world });
                if (!wgath) return RAD_E_INVAL;
            }
        } else if (use_walk_topk) {
            tidx = decl_b(b, nm.f("dspark.top_idx"), RAD_I32, { S, walk_r });
            tval = decl_b(b, nm.f("dspark.top_val"), RAD_F32, { S, walk_r });
            prev = decl_b(b, nm.f("dspark.prev"), RAD_I32, { S });
            if (!tidx || !tval || !prev) return RAD_E_INVAL;
            if (g.world > 1) {
                pairs = decl_b(b, nm.f("dspark.top_pairs"), RAD_F32, { S, walk_r, 2 });
                gath  = decl_b(b, nm.f("dspark.top_gathered"), RAD_F32,
                               { S, g.world * walk_r, 2 });
                if (!pairs || !gath) return RAD_E_INVAL;
            }
        } else {
            memb   = decl_b(b, nm.f("dspark.markov_rows"), RAD_BF16, { qrows, kRank });
            e      = decl_b(b, nm.f("dspark.markov_prev"), RAD_BF16, { S, kRank });
            bias   = decl_b(b, nm.f("dspark.markov_bias"), RAD_F32, { S, Vs });
            lg     = decl_b(b, nm.f("dspark.score"), RAD_F32, { S, Vs });
            if (!coupled)
                lgb = decl_b(b, nm.f("dspark.score_bf16"), RAD_BF16, { S, Vs });
            tidx   = decl_b(b, nm.f("dspark.top_idx"), RAD_I32, { S, walk_r });
            tval   = decl_b(b, nm.f("dspark.top_val"), RAD_F32, { S, walk_r });
            if (coupled) {
                prev = decl_b(b, nm.f("dspark.prev"), RAD_I32, { S });
                if (g.world > 1) {
                    pairs = decl_b(b, nm.f("dspark.top_pairs"), RAD_F32, { S, walk_r, 2 });
                    gath  = decl_b(b, nm.f("dspark.top_gathered"), RAD_F32,
                                   { S, g.world * walk_r, 2 });
                    if (!pairs || !gath) return RAD_E_INVAL;
                }
                if (!prev) return RAD_E_INVAL;
            } else {
                pairs = decl_b(b, nm.f("dspark.top_pairs"), RAD_F32, { S, walk_r * 2 });
                if (g.world > 1) {
                    gath = decl_b(b, nm.f("dspark.top_gathered"), RAD_F32,
                                  { S, g.world * walk_r * 2 });
                    prev = decl_b(b, nm.f("dspark.prev"), RAD_I32, { S, 1 });
                    if (!gath || !prev) return RAD_E_INVAL;
                } else {
                    prev = tidx;   /* R = 1: row_topk's id is the winner */
                }
                if (!lgb || !pairs) return RAD_E_INVAL;
            }
            if (!memb || !e || !bias || !lg || !tidx || !tval) return RAD_E_INVAL;
        }
    }

    /* ---------------------------------------------------------------- the context pass
     * taps -> IQ8R rotated int8 codes -> feature_projection -> feature_norm -> the layer input's
     * codes; each stage's raw KV path then reads them (ErnieHca::store_kv). */
    if (!g.attn_zero) {
        if (c.calib_history) {
            op_tap_gather = rw(b,
                               RAD_OP(b, "gather_rows",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kTaps * kEmbd),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                               { t.taps }, { feat.x });
            if (!op_tap_gather) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(feat_q.declare(b, g, feat, kTaps * kEmbd));
        RAD_ARCH_TRY(feat_proj.declare(b, nm, g, nm.f("dspark.feature_proj"), kEmbd, kTaps * kEmbd,
                                       RAD_SHARD_NONE, mg,
                                       { nm.ckpt("model.mtp.feature_projection.weight") }, feat,
                                       t.x));
        op_fnorm = rmsnorm(b, T, w_fnorm, t.x, t.act.x);
        RAD_ARCH_TRY(act_q.declare(b, g, t.act, kEmbd));
        if (!op_fnorm || !feat_q.op || !act_q.op) return RAD_E_INVAL;
    }

    /* ---------------------------------------------------------------- the query pass */
    op_embed = rw(b,
                  RAD_OP(b, "embed_lookup",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", kEmbd),
                                    RAD_INT("n_vocab", Vs), RAD_STR("dtype", "bf16"),
                                    RAD_INT("vocab_offset", g.vocab_off)),
                         RAD_WEIGHTS(t.token)),
                  {}, { t.x });
    op_embed_ar = GlmTp::reduce(b, g, t.x, true);
    expand_hc = rad_op_declared(b, "hc_enter") != 0;
    op_expand = expand_hc
        ? rw(b,
             RAD_OP(b, "hc_enter",
                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                               RAD_INT("hc", kStreams), RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
             { t.x }, { t.h0 })
        : rw(b,
             RAD_OP(b, "cast",
                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                               RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                    RAD_NOWEIGHTS),
             { t.x }, { t.h0 });
    if (!op_embed || (g.world > 1 && !op_embed_ar) || !op_expand) return RAD_E_INVAL;
    if (ErnieHca::split_of(g).out) {
        op_attn_ar = GlmTp::reduce(b, g, t.y, g.wire_exact);
        if (!op_attn_ar) return RAD_E_INVAL;
        if ((g.world == 3 || g.world == 4) && rad_op_declared(b, "ar_mhc_post") != 0) {
            const int64_t ar_cap = g.world == 4 ? 64 : 32;
            const int64_t fuse_max = g.max_tok < ar_cap ? g.max_tok : ar_cap;
            const int ar_wire = (g.world == 4 && !g.wire_exact && g.wire_min_bytes == 0) ? 6 : 0;
            auto decl_ar_post = [&](rad_buf h, rad_buf out) {
                rad_op op = RAD_OP_OPT(b, "ar_mhc_post",
                                       RAD_PARAMS(RAD_RANGE("M", 1, fuse_max), RAD_INT("n", kEmbd),
                                                  RAD_INT("hc", kStreams), RAD_INT("world_size", g.world),
                                                  RAD_STR("dtype", g.dtype), RAD_INT("wire", ar_wire)),
                                       RAD_NOWEIGHTS);
                return op ? rw(b, op, { t.y, h, t.post, t.comb }, { t.y, out }) : 0;
            };
            op_attn_ar_post = decl_ar_post(t.h0, t.h1);
            op_ffn_ar_post = decl_ar_post(t.h1, t.h0);
            if (!op_attn_ar_post || !op_ffn_ar_post) op_attn_ar_post = op_ffn_ar_post = 0;
        }
        if (g.attn_zero) {
            op_zero_y = rw(b, RAD_OP(b, "fill",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           {}, { t.y });
            if (!op_zero_y) return RAD_E_INVAL;
        }
    }
    for (int i = 0; i < kStages; ++i) RAD_ARCH_TRY(declare_stage(b, nm, i));
    const char* xp_env = std::getenv("RADIANCE_ERNIE_XP");
    const bool xp_on = xp_env && std::atoi(xp_env) > 0;
    if (!c.calib_history && xp_on)
        for (int i = 0; i + 1 < kStages; ++i) st[i].moe.xp_next = &st[i + 1].moe;
    /* The kv_stores read the window group's block size back once its first op resolved it. */
    if (!g.attn_zero && rad_kv_block_size(b, kv.raw) != ErnieHca::kRawBlock) return RAD_E_INVAL;
    if (c.calib_history) return RAD_OK;

    /* ---------------------------------------------------------------- the head */
    op_contract = rw(b,
                     RAD_OP(b, "mhc_head",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                       RAD_INT("hc", kStreams), RAD_F64("eps", g.eps),
                                       RAD_F64("hc_eps", 1e-6), RAD_INT("eps_outside", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w_hc_fn, w_hc_scale, w_hc_base)),
                     { t.h0 }, { t.x });
    op_norm = rmsnorm(b, qrows, w_norm, t.x, dh);
    op_gather = rw(b,
                   RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", kEmbd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   { dh }, { hs });
    if (t.head_q) {
        head_act.x = hs;
        RAD_ARCH_TRY(head_act.declare_trunk_self(b, nm, g, "dspark.logit_q", kEmbd, qrows));
        head_bf = decl_b(b, nm.f("dspark.logit_bf16"), RAD_BF16, { qrows, Vs });
        if (!head_bf || !head_act.q8 || !head_act.s8) return RAD_E_INVAL;
        op_head_q = decl_quant_act(b, "had_quant_act_i8g", qrows, kEmbd,
                                   (int)RAD_I8_GROUP_WIDE, hs, head_act.q8, head_act.s8);
        op_logits = decl_gemm_q(b, qrows, Vs, kEmbd, (int)RAD_I8_GROUP_WIDE, "i8a8h",
                                t.head_q->w, t.head_q->ws, { head_act.q8, head_act.s8 }, head_bf);
        op_head_cast = cast_op(b, qrows, Vs, "bf16", "f32", head_bf, dlog);
        if (!op_head_q || !op_logits || !op_head_cast) return RAD_E_INVAL;
    } else {
        op_logits = rw(b,
                       RAD_OP(b, "logits_gemm",
                              RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n_vocab", Vs),
                                         RAD_INT("n_embd", kEmbd), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(t.head)),
                       { hs }, { dlog });
    }
    if (!op_contract || !op_norm || !op_gather || !op_logits) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the walk
     * When dspark_walk_step is available, fuse markov_w1 lookup + markov_w2 matmul + residual add +
     * multimax + full-vocab f32 argmax into one kernel per step (plus a 16-byte all_gather under
     * TP). Otherwise run the unfused chain once per step. */
    if (use_walk) {
        op_wfill = rw(b,
                      RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, kBlock * S), RAD_INT("n", 4),
                                        RAD_STR("dtype", "f32"), RAD_F64("value", 0.0)),
                             RAD_NOWEIGHTS),
                      {}, { wkeys });
        if (!op_wfill) return RAD_E_INVAL;
        if (g.world > 1) {
            op_wag = rw(b,
                        RAD_OP(b, "all_gather",
                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                          RAD_INT("numel", S * 4), RAD_STR("dtype", "f32"),
                                          RAD_INT("row", 4)),
                               RAD_NOWEIGHTS),
                        { wkeys }, { wgath });
            if (!op_wag) return RAD_E_INVAL;
        }
        const int64_t walk_step_form = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_DSPARK_WALK_FORM");
            if (!s || !*s) return 1;
            const long long v = std::strtoll(s, nullptr, 10);
            return v == 0 ? 0 : 1;
        }();
        for (int64_t l = 0; l <= kBlock; ++l) {
            const rad_op wop = RAD_OP(
                b, "dspark_walk_step",
                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("step", l), RAD_INT("steps", kBlock),
                           RAD_INT("rank", kRank), RAD_INT("n_vocab", g.n_vocab_all),
                           RAD_INT("N", Vs), RAD_INT("vocab_off", g.vocab_off),
                           RAD_INT("world", g.world), RAD_INT("anchor_stride", kBlock),
                           RAD_STR("dtype", "f32"), RAD_INT("form", walk_step_form),
                           RAD_INT("succ_sharded", 1)),
                RAD_WEIGHTS(w_mk1, w_mk2, t.mm_r, t.mm_t));
            op_wstep[l] = g.world > 1 ? rw(b, wop, { dlog, wgath, wkeys }, { wkeys, tokens })
                                      : rw(b, wop, { dlog, wkeys }, { wkeys, tokens });
            if (!op_wstep[l]) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    auto decl_couple = [&](int64_t l) -> rad_op {
        const rad_op cop = RAD_OP(
            b, "mtp_couple_propose",
            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_vocab", g.n_vocab_all),
                       RAD_INT("round", l + 1), RAD_INT("max_rounds", kBlock),
                       RAD_F64("q_temp", c.q_temp)),
            RAD_NOWEIGHTS);
        return (l + 1 < kBlock)
            ? rw(b, cop, { tidx, tval, couple_draws }, { tidx, couple_state, tokens, prev })
            : rw(b, cop, { tidx, tval, couple_draws }, { tidx, couple_state, tokens });
    };
    if (use_walk_topk) {
        const int64_t walk_topk_form = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_DSPARK_WALK_FORM");
            if (!s || !*s) return 2;
            const long long v = std::strtoll(s, nullptr, 10);
            return (v >= 0 && v <= 2) ? (int64_t)v : 2;
        }();
        for (int64_t l = 0; l < kBlock; ++l) {
            const rad_op wop = RAD_OP(
                b, "dspark_walk_topk",
                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("step", l), RAD_INT("steps", kBlock),
                           RAD_INT("top_k", walk_r), RAD_INT("rank", kRank),
                           RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("N", Vs),
                           RAD_INT("vocab_off", g.vocab_off), RAD_INT("anchor_stride", kBlock),
                           RAD_STR("dtype", "f32"), RAD_INT("form", walk_topk_form),
                           RAD_INT("succ_sharded", 1)),
                RAD_WEIGHTS(w_mk1, w_mk2, t.mm_r, t.mm_t));
            op_wtopk[l] = (l == 0)
                ? (g.world > 1 ? rw(b, wop, { dlog }, { tidx, tval, pairs })
                               : rw(b, wop, { dlog }, { tidx, tval }))
                : (g.world > 1 ? rw(b, wop, { dlog, prev }, { tidx, tval, pairs })
                               : rw(b, wop, { dlog, prev }, { tidx, tval }));
            if (!op_wtopk[l]) return RAD_E_INVAL;
            if (g.world > 1) {
                op_wgather[l] = rw(
                    b,
                    RAD_OP(b, "all_gather",
                           RAD_PARAMS(RAD_INT("world_size", g.world),
                                      RAD_INT("numel", S * walk_r * 2), RAD_STR("dtype", "f32"),
                                      RAD_INT("row", walk_r * 2)),
                           RAD_NOWEIGHTS),
                    { pairs }, { gath });
                op_wmerge[l] = rw(
                    b,
                    RAD_OP(b, "row_topk_merge",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("R", walk_r),
                                      RAD_INT("world_size", g.world), RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                    { gath }, { tidx, tval });
                if (!op_wgather[l] || !op_wmerge[l]) return RAD_E_INVAL;
            }
            op_couple[l] = decl_couple(l);
            if (!op_couple[l]) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    auto embed_mk = [&](int64_t rows, rad_buf out) {
        return rw(b,
                  RAD_OP(b, "embed_lookup",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", kRank),
                                    RAD_INT("n_vocab", g.n_vocab_all), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w_mk1)),
                  {}, { out });
    };
    op_mk_all = embed_mk(qrows, memb);   /* step 0: every block row, the anchors gathered */
    op_mk_anc = rw(b,
                   RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", kRank),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   { memb }, { e });
    op_mk = rw(b,
               RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_embd", kRank),
                                 RAD_INT("n_vocab", g.n_vocab_all), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w_mk1)),
               { prev }, { e });
    op_bias = rw(b,
                 RAD_OP(b, "logits_gemm",
                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_vocab", Vs),
                                   RAD_INT("n_embd", kRank), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w_mk2)),
                 { e }, { bias });
    op_add = rw(b,
                RAD_OP(b, "add",
                       RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("dtype", "f32")),
                       RAD_NOWEIGHTS),
                { dlog, bias }, { lg });
    /* Before the argmax at every step: multimax is not monotonic for this checkpoint. */
    op_mm = rw(b,
               RAD_OP(b, "multimax",
                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("dtype", "f32")),
                      RAD_WEIGHTS(t.mm_r, t.mm_t)),
               { lg }, { lg });
    if (coupled) {
        RAD_ARCH_TRY(topk.declare_merge(b, g, S, Vs, walk_r, "f32", "f32", g.world > 1,
                                        lg, tidx, tval, pairs, gath));
        for (int64_t l = 0; l < kBlock; ++l) {
            op_couple[l] = decl_couple(l);
            if (!op_couple[l]) return RAD_E_INVAL;
        }
        if (!op_mk_all || !op_mk_anc || !op_mk || !op_bias || !op_add || !op_mm) return RAD_E_INVAL;
        const rad_buf live[] = { dlog, memb, e, bias, lg, tidx, tval, prev,
                                 g.world > 1 ? pairs : dlog, g.world > 1 ? gath : dlog };
        return rad_op_reads(b, op_couple[kBlock - 1], live,
                            (int)(sizeof live / sizeof live[0]));
    }
    op_cast = rw(b,
                 RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("from", "f32"),
                                   RAD_STR("to", "bf16")),
                        RAD_NOWEIGHTS),
                 { lg }, { lgb });
    RAD_ARCH_TRY(topk.declare_argmax(b, g, S, Vs, walk_r, "bf16", g.world > 1, true,
                                     lgb, tidx, tval, pairs, gath, tokens));
    const int64_t n_pairs = g.world * walk_r;
    if (g.world > 1)
        op_prev = rw(b,
                     RAD_OP(b, "pair_argmax",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", n_pairs),
                                       RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                     { gath }, { prev });
    if (!op_mk_all || !op_mk_anc || !op_mk || !op_bias || !op_add || !op_mm || !op_cast ||
        (g.world > 1 && !op_prev))
        return RAD_E_INVAL;
    /* The walk's ops are declared once and issued seven times, so every buffer they touch is live
     * to the last of them: step i + 1 reads the block's logits, and writes every plane, after
     * step i's last op. Declared as reads of that op (liveness only; `prev`, op_prev's own
     * output under TP, is already live from op_mk to it). */
    const rad_buf live[] = { dlog, memb, e, bias, lg, lgb, tidx, tval, pairs,
                             g.world > 1 ? gath : pairs };
    return rad_op_reads(b, op_prev ? op_prev : topk.op_merge, live,
                        (int)(sizeof live / sizeof live[0]));
}

/* ------------------------------------------------------------------------------ the context pass */

inline void ErnieDspark::context(RadCtx* c, const RadBatch* batch) const {
    if (g.attn_zero) return;
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    int64_t r0 = 0, rn = T;
    context_span(batch, &r0, &rn);
    feat_q.step_n(c, T, r0, rn);
    feat_proj.step(c, feat, t.x, T, r0, rn, 0);
    RAD_ISSUE_N(c, op_fnorm, rn, brows(t.x, rn), RAD_W(w_fnorm), brows(t.act.x, rn));
    act_q.step(c, rn);
    for (int i = 0; i < kStages; ++i) st[i].hca.store_kv(c, batch, r0, rn, 0);
}

inline void ErnieDspark::run_stages(RadCtx* c, const RadBatch* batch, int64_t T) const {
    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(t.token),
                brows(t.x, T));
    if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * kEmbd, brows(t.x, T), RAD_NONE);
    if (expand_hc) {
        RAD_ISSUE_N(c, op_expand, T, brows(t.x, T), brows(t.h0, T));
    } else {
        for (int i = 0; i < kStreams; ++i)
            RAD_ISSUE_N(c, op_expand, T, brows(t.x, T), bcol(t.h0, i * kEmbd, kEmbd, T));
    }
    for (int i = 0; i < kStages; ++i) {
        const Stage& s = st[i];
        if (op_zero_y) {
            s.attn_hc.read(c, T);
            RAD_ISSUE_N(c, op_zero_y, T, brows(t.y, T));
            s.hca.step(c, batch);
        } else {
            if (s.attn_hc.op_pre_nq) {
                s.attn_hc.read_nq(c, T, s.attn_gain, t.act);
            } else {
                s.attn_hc.read(c, T);
                s.attn_nq.step(c, T, s.attn_gain, t.x, t.act);
            }
            s.hca.step(c, batch);
        }
        const int64_t ar_post_max = g.world == 4 ? 64 : 32;
        if (op_attn_ar_post && T <= ar_post_max) {
            RAD_ISSUE_N(c, op_attn_ar_post, T, brows(t.y, T), brows(t.h0, T), brows(t.post, T),
                        brows(t.comb, T), brows(t.h1, T));
        } else {
            if (op_attn_ar) RAD_ISSUE_N(c, op_attn_ar, T * kEmbd, brows(t.y, T), RAD_NONE);
            s.attn_hc.write(c, T);
        }
        if (s.ffn_hc.op_pre_nq) {
            s.ffn_hc.read_nq(c, T, s.ffn_gain, t.act);
        } else {
            s.ffn_hc.read(c, T);
            s.ffn_nq.step(c, T, s.ffn_gain, t.x, t.act);
        }
        const bool ffn_take_ar = op_ffn_ar_post && s.moe.op_trunk_ar && T <= ar_post_max;
        s.moe.step(c, batch, ffn_take_ar);
        if (ffn_take_ar)
            RAD_ISSUE_N(c, op_ffn_ar_post, T, brows(t.y, T), brows(t.h1, T), brows(t.post, T),
                        brows(t.comb, T), brows(t.h0, T));
        else
            s.ffn_hc.write(c, T);
    }
}

/* ------------------------------------------------------------------------------ the query pass */

inline void ErnieDspark::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok, S = batch->n_seq;
    if (T <= 0 || S <= 0) return;
    if (T != S * kBlock || S > smax || batch->max_q_len != kBlock) {
        rad_step_fail(c, "ernie55 dspark: a query pass is 7 rows a sequence, at most "
                         "max_tok / 7 sequences");
        return;
    }
    run_stages(c, batch, T);
    RAD_ISSUE_N(c, op_contract, T, brows(t.h0, T), RAD_W(w_hc_fn), RAD_W(w_hc_scale),
                RAD_W(w_hc_base), brows(t.x, T));
    RAD_ISSUE_N(c, op_norm, T, brows(t.x, T), RAD_W(w_norm), brows(dh, T));

    /* Every row predicts (block = depth), so the scheduler names all of them, sequence-major. */
    const int64_t R = batch->n_out;
    if (R <= 0) return;
    if (R != T || !batch->out_ids) {
        rad_step_fail(c, "ernie55 dspark: the query pass samples every block row");
        return;
    }
    const int64_t Vs = g.n_vocab;
    RAD_ISSUE_N(c, op_gather, R, brows(dh, T), praw(batch->out_ids, RAD_I32, R), brows(hs, R));
    /* [S, 7 * Vs] read as the head's [S * 7, Vs] rows. An IQ8R head quantises, projects to
     * bf16, then widens into that view; a bf16 head writes the view directly. */
    const RadOperand logit_out =
        (op_wstep[0] || op_wtopk[0]) ? brows(dlog, R)
                                    : RAD_P_T2(rad_buf_ptr(c, dlog), RAD_F32, R, Vs);
    if (t.head_q) {
        RAD_ISSUE_N(c, op_head_q, R, brow_slice(hs, 0, R, kEmbd),
                    brow_slice(head_act.q8, 0, R, kEmbd),
                    brow_slice(head_act.s8, 0, R, kEmbd / RAD_I8_GROUP_WIDE));
        RAD_ISSUE_N(c, op_logits, R, brow_slice(head_act.q8, 0, R, kEmbd),
                    brow_slice(head_act.s8, 0, R, kEmbd / RAD_I8_GROUP_WIDE), RAD_W(t.head_q->w),
                    RAD_W(t.head_q->ws), brow_slice(head_bf, 0, R, Vs), RAD_NONE, RAD_NONE);
        RAD_ISSUE_N(c, op_head_cast, R, brows(head_bf, R), logit_out);
    } else {
        RAD_ISSUE_N(c, op_logits, R, brows(hs, R), RAD_W(t.head), logit_out);
    }

    if (op_wstep[0]) {
        const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
        RAD_ISSUE_N(c, op_wfill, kBlock * smax, brows(wkeys, kBlock * smax));
        const int64_t GW = 4 * g.world;
        for (int64_t l = 0; l < kBlock; ++l) {
            const int64_t r0 = l * smax;
            const RadOperand prev_opd = l == 0 ? RAD_NONE
                : (op_wag ? brow_slice(wgath, (l - 1) * smax, S, GW)
                          : brow_slice(wkeys, (l - 1) * smax, S, 4));
            RAD_ISSUE_N(c, op_wstep[l], S, brows(dlog, R), anchor, prev_opd, RAD_W(w_mk1),
                        RAD_W(w_mk2), brow_slice(wkeys, r0, S, 4), brows(tokens, S),
                        RAD_W(t.mm_r), RAD_W(t.mm_t));
            if (op_wag)
                RAD_ISSUE(c, op_wag, brow_slice(wkeys, r0, S, 4),
                          brow_slice(wgath, r0, S, GW));
        }
        const RadOperand last_prev = op_wag
            ? brow_slice(wgath, (kBlock - 1) * smax, S, GW)
            : brow_slice(wkeys, (kBlock - 1) * smax, S, 4);
        RAD_ISSUE_N(c, op_wstep[kBlock], S, brows(dlog, R), anchor, last_prev, RAD_W(w_mk1),
                    RAD_W(w_mk2), RAD_NONE, brows(tokens, S), RAD_W(t.mm_r), RAD_W(t.mm_t));
        return;
    }

    if (op_wtopk[0]) {
        const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
        for (int64_t l = 0; l < kBlock; ++l) {
            RAD_ISSUE_N(c, op_wtopk[l], S, brows(dlog, R), anchor,
                        l == 0 ? RAD_NONE : brows(prev, S), RAD_W(w_mk1), RAD_W(w_mk2),
                        RAD_W(t.mm_r), RAD_W(t.mm_t), brows(tidx, S), brows(tval, S),
                        g.world > 1 ? brows(pairs, S) : RAD_NONE);
            if (op_wgather[l]) {
                RAD_ISSUE(c, op_wgather[l], brows(pairs, S), brows(gath, S));
                RAD_ISSUE_N(c, op_wmerge[l], S, brows(gath, S), brows(tidx, S), brows(tval, S));
            }
            RAD_ISSUE_N(c, op_couple[l], S, brows(tidx, S), brows(tval, S),
                        praw(batch->seq_ids, RAD_I32, S), brows(couple_draws, S),
                        RAD_B(couple_state), bcol(tokens, l, 1, S),
                        (l + 1 < kBlock) ? brows(prev, S) : RAD_NONE);
        }
        return;
    }

    for (int64_t i = 0; i < kBlock; ++i) {
        if (i == 0) {
            /* The anchors are each sequence's first row (cu_seqlens). */
            RAD_ISSUE_N(c, op_mk_all, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_mk1),
                        brows(memb, T));
            RAD_ISSUE_N(c, op_mk_anc, S, brows(memb, T), praw(batch->cu_seqlens, RAD_I32, S),
                        brows(e, S));
        } else {
            RAD_ISSUE_N(c, op_mk, S, brows(prev, S), RAD_W(w_mk1), brows(e, S));
        }
        RAD_ISSUE_N(c, op_bias, S, brows(e, S), RAD_W(w_mk2), brows(bias, S));
        RAD_ISSUE_N(c, op_add, S, bcol(dlog, i * Vs, Vs, S), brows(bias, S), brows(lg, S));
        RAD_ISSUE_N(c, op_mm, S, brows(lg, S), RAD_W(t.mm_r), RAD_W(t.mm_t), brows(lg, S));
        if (op_cast) {
            RAD_ISSUE_N(c, op_cast, S, brows(lg, S), brows(lgb, S));
            topk.step_topk(c, S, lgb, tidx, tval, pairs);
        } else {
            topk.step_topk(c, S, lg, tidx, tval, pairs);
        }
        if (op_couple[i]) {
            topk.step_merge(c, S, pairs, gath, tidx, tval);
            RAD_ISSUE_N(c, op_couple[i], S, brows(tidx, S), brows(tval, S),
                        praw(batch->seq_ids, RAD_I32, S), brows(couple_draws, S),
                        RAD_B(couple_state), bcol(tokens, i, 1, S),
                        (i + 1 < kBlock) ? brows(prev, S) : RAD_NONE);
        } else {
            if (topk.op_gather) RAD_ISSUE(c, topk.op_gather, brows(pairs, S), brows(gath, S));
            const RadOperand src = topk.op_gather ? brows(gath, S) : brows(pairs, S);
            RAD_ISSUE_N(c, topk.op_merge, S, src, bcol(tokens, i, 1, S), RAD_NONE);
            if (op_prev && i + 1 < kBlock) RAD_ISSUE_N(c, op_prev, S, src, brows(prev, S), RAD_NONE);
        }
    }
}

/* History-only calibration pass (RAD_DRAFT_HISTORY): gathers tapped trunk hidden states into
 * `feat.x`, populates all three stages' raw window KV caches, and runs stages causally. */
inline void ErnieDspark::calib_step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    if (!g.attn_zero) {
        if (!op_tap_gather || !batch->out_ids || batch->n_out <= 0) {
            rad_step_fail(c, "ernie55 dspark: history calibration requires trunk out_ids");
            return;
        }
        const int64_t R = std::min<int64_t>(T, batch->n_out);
        RAD_ISSUE_N(c, op_tap_gather, R, brows(t.taps, g.max_tok),
                    praw(batch->out_ids, RAD_I32, R), brows(feat.x, R));
        feat_q.step(c, T);
        feat_proj.step(c, feat, t.x, T);
        RAD_ISSUE_N(c, op_fnorm, T, brows(t.x, T), RAD_W(w_fnorm), brows(t.act.x, T));
        act_q.step(c, T);
        for (int i = 0; i < kStages; ++i) st[i].hca.store_kv(c, batch);
    }
    run_stages(c, batch, T);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ERNIE_DSPARK_H */
