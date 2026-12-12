/* rad_block_ernie_moe.h -- ERNIE-5.5-Flash's feed-forward blocks: layer 0's dense SiTU MLP and the
 * latent MoE of layers 1..42.
 *
 *   ErnieDense   act -> gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g (256) -> down (IQ8R) -> out
 *
 *   ErnieMoe     act.x -> gemm_nt_f32 [gate | gate_1] -> router_ernie_topk          -> ids, ew
 *                (IQ8R router: gemm_nt_q i8a8h over act's rotated codes, then cast to f32)
 *                act   -> shared gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g -> down -> sout
 *                act   -> fc1_latent (IQ8R) -> z -> quant 32/ue8m0 (MXFP8)
 *                      -> MoeQ (scatter, MXFP4 gate_up a_group 32, situ_mul, quant 32/ue8m0,
 *                               MXFP4 down a_group 32, gather; all_reduce when Config::reduce)
 *                      -> latent_norm rmsnorm -> had_quant_act_i8g (256) -> fc2_latent (IQ8R) -> out
 *                out += sout
 *
 * ============================== FORMATS ==============================
 *
 * Every trunk linear is IQ8R (rotated int8 codes with a u8 scale per 256 of K under a bf16 row
 * scale, read by `gemm_nt_q` at `i8a8h`, group 256 against `had_quant_act_i8g` codes); the routed
 * experts stay byte-exact OCP MXFP4 (E2M1 codes, one E8M0 per 32 of K) read by `moe_gemm_q` at
 * `mxfp4a8` against per-32 E4M3 activations under E8M0 scales (`a_group` 32 on both GEMMs).
 *
 * ============================== PARALLELISM ==============================
 *
 * The trunk (dense MLP, shared expert, router, fc1, latent_norm, fc2) is replicated: every rank
 * holds every weight whole and computes every token. The routed experts are expert parallel, whole
 * experts [expert_base, expert_base + n_expert) a rank: the replicated router picks from all 512,
 * the scatter drops the slots outside the window, and each rank's gather is the partial latent sum
 * of its experts. With Config::reduce that 2048-wide partial is all-reduced over the world before
 * latent_norm, the layer's only collective.
 *
 * The window is in router labels. With Config::order a layer's labels are a permutation of the
 * model's experts: the router's rows, bias and scale are loaded in label order, so a rank's window
 * of labels may hold any experts (the plugin's hot-first split puts each layer's hottest on the
 * attention-free rank). The selection breaks exact ties to the lower label, which under a
 * permutation is not always the lower model expert.
 *
 * ============================== NAMES ==============================
 *
 *   blk.L.ffn_gate_up / ffn_down                 the dense MLP (layer 0), gate rows first
 *   blk.L.ernie_router.{weight,correction,scale} [gate.weight | gate.weight_1], bias, scale
 *   blk.L.ffn_gate_up_shexp / ffn_down_shexp     the shared expert (w1 | w3, w2)
 *   blk.L.ffn_latent_in / ffn_latent_out         fc1_latent_proj / fc2_latent_proj
 *   blk.L.ffn_latent_norm.weight                 latent_norm
 *   blk.L.ffn_{gate_up,down}_exps.E.{weight,scale}  routed expert E (w1 | w3, w2) in model numbering
 */
#ifndef RAD_BLOCK_ERNIE_MOE_H
#define RAD_BLOCK_ERNIE_MOE_H

#include <arch/rad_linear.h>
#include <arch/rad_block_moe_q.h>
#include <arch/rad_glm_tp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace rad {
namespace arch {

/* The released geometry; the plugin refuses any other checkpoint by name. */
struct ErnieFfnShape {
    static constexpr int64_t kEmbd = 4096, kDenseFF = 14336, kSharedFF = 2048, kLatent = 2048,
                             kExpertFF = 2048, kExperts = 512, kTopK = 10;
    static constexpr double  kSituBeta = 4.0, kSituLinearBeta = 25.0;
    /* The routed experts' activation group (MXFP8) and the trunk's IQ8R group. */
    static constexpr int64_t kExpertGroup = RAD_MX_GROUP, kTrunkGroup = RAD_I8_GROUP_WIDE;
};

/* One SiTU-GLU over an IQ8R trunk activation: gate_up (gate rows first) into `gu`, situ_mul into
 * `ff.x`, down quantises `ff.x` with had_quant_act_i8g at g.i8_group into `ff.{q8,s8}` and writes
 * `out`. The dense MLP and the shared expert. */
struct ErnieGlu {
    LinearQ   gate_up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   gu = 0, out = 0;
    int64_t   n_ff = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* gate_up_base,
                const char* down_base, const char* src_gate, const char* src_up,
                const char* src_down, int64_t width, const ActQ& input, rad_buf gate_up_out,
                const ActQ& inter, rad_buf output, int shard_row = RAD_SHARD_NONE,
                int shard_col = RAD_SHARD_NONE, int64_t span_off = 0, int64_t full_width = 0,
                bool want_bf16 = false, const char* ff_x_name = nullptr,
                rad_buf* ff_x_slot = nullptr) {
        in = input;
        ff = inter;
        gu = gate_up_out;
        out = output;
        n_ff = width;
        if (!in.x || !in.cq() || !in.cs() || !gu ||
            (g.i8_group ? !(ff.q8 && ff.s8) : !(ff.q && ff.s)) || !out || n_ff <= 0)
            return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        if (shard_row != RAD_SHARD_NONE) {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, shard_row,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
            const int64_t lo[2] = { span_off, span_off };
            const int64_t hi[2] = { span_off + n_ff, span_off + n_ff };
            const int64_t tot[2] = { full_width, full_width };
            RAD_ARCH_TRY(gate_up.span_parts(b, lo, hi, tot, 2));
        } else {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, RAD_SHARD_NONE,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
        }
        act.silu_only = g.i8_group != 0 && !ff.q8_fed;
        act.situ_beta = ErnieFfnShape::kSituBeta;
        act.situ_linear_beta = ErnieFfnShape::kSituLinearBeta;
        const bool need_bf16 = act.silu_only || want_bf16;
        auto ensure_ff_x = [&]() {
            if (ff.x) return true;
            if (!ff_x_name) return false;
            if (ff_x_slot && *ff_x_slot) {
                ff.x = *ff_x_slot;
                return true;
            }
            ff.x = decl_b(b, nm.f("%s", ff_x_name), RAD_BF16, { g.max_tok, n_ff });
            if (ff.x && ff_x_slot) *ff_x_slot = ff.x;
            return ff.x != 0;
        };
        if (!ff.x && need_bf16 && !ensure_ff_x()) return RAD_E_INVAL;
        int rc = act.declare(b, g, gu, ff, n_ff, "situ", 0, need_bf16);
        if (rc != RAD_OK && !ff.x && !need_bf16 && ensure_ff_x())
            rc = act.declare(b, g, gu, ff, n_ff, "situ", 0, need_bf16);
        RAD_ARCH_TRY(rc);
        const int64_t d_hi = shard_col != RAD_SHARD_NONE ? span_off + n_ff : 0;
        return down.declare(b, nm, g, down_base, g.n_embd, n_ff, shard_col, grp, { src_down },
                            ff, out, 0, {}, span_off, d_hi);
    }
    void step(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        const int64_t rn = rows > 0 ? rows : T - r0;
        gate_up.step(c, in, gu, T, r0, rn);
        act.step(c, gu, T, r0, rn);
        down.step(c, ff, out, T, r0, rn);
    }
    void step_after_gu(RadCtx* c, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        const int64_t rn = rows > 0 ? rows : T - r0;
        act.step(c, gu, T, r0, rn);
        down.step(c, ff, out, T, r0, rn);
    }
    void step_after_gu_rows(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
        step_after_gu(c, T, r0, rows);
    }
    void step_act_stage(RadCtx* c, int64_t T, int64_t r0, int64_t rows, int k) const {
        if (rows <= 0) rows = T - r0;
        if (k == 0) {
            if (act.op_q) {
                RAD_ISSUE_N(c, act.op, rows, brow_slice(gu, r0, rows, 2 * n_ff),
                            brow_slice(act.a.x, r0, rows, n_ff));
            } else {
                act.step(c, gu, T, r0, rows);
            }
        } else if (k == 1) {
            if (act.op_q) {
                RAD_ISSUE_N(c, act.op_q, rows, brow_slice(act.a.x, r0, rows, n_ff),
                            brow_slice(act.a.cq(), r0, rows, n_ff),
                            brow_slice(act.a.cs(), r0, rows, n_ff / act.a.cg()));
            }
        } else {
            down.step(c, ff, out, T, r0, rows);
        }
    }
    bool writes_own_only() const {
        return !gate_up.op_q && !gate_up.op2 && !down.op_q && !down.op2;
    }
    int mark_concurrent(RadBuilder* b, rad_buf y) const {
        for (rad_buf v : { gu, y, ff.x, ff.q, ff.s, ff.q8, ff.s8, act.a.x, act.a.q, act.a.s,
                           act.a.q8, act.a.s8 })
            if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
        return RAD_OK;
    }
};

struct ErnieSharedSide {
    RadCtx*         c = nullptr;
    const ErnieGlu* m = nullptr;
    int64_t         T = 0, r0 = 0, rows = 0;
    int             next = 0;
    void upto(int k) {
        while (next <= k && next < 3) m->step_act_stage(c, T, r0, rows, next++);
    }
    void flush() { upto(2); }
    static void at(void* u, int k) { static_cast<ErnieSharedSide*>(u)->upto(k); }
};

/* The block input every ERNIE feed-forward reads: the post-attention norm's bf16 row and its
 * rotated int8 codes at group 256, written by the plugin. */
inline int ernie_check_input(const Geom& g, const ActQ& in, rad_buf out, const char* what) {
    const bool iq8r_ok = g.i8_group == ErnieFfnShape::kTrunkGroup;
    const bool fp8_ok = !g.i8_group && g.native_fp;
    if (g.n_embd != ErnieFfnShape::kEmbd || g.w_bf16 || (!iq8r_ok && !fp8_ok)) {
        fprintf(stderr, "radiance: %s is ERNIE-5.5-Flash's (n_embd %lld, IQ8R group-%lld or "
                        "block-FP8 linears); this geometry has n_embd %lld, i8_group %lld%s\n",
                what, (long long)ErnieFfnShape::kEmbd, (long long)ErnieFfnShape::kTrunkGroup,
                (long long)g.n_embd, (long long)g.i8_group,
                g.w_bf16 ? " and bf16 linears" : "");
        return RAD_E_UNSUPPORTED;
    }
    const bool pair_ok = iq8r_ok
        ? (in.q8 && in.s8 && in.q8_fed && in.q8_rot && in.g8 == ErnieFfnShape::kTrunkGroup)
        : (in.q && in.s && !in.q8_fed && in.group == RAD_SCALE_GROUP);
    if (!in.x || !pair_ok || !out) {
        fprintf(stderr, "radiance: %s reads the normed input's bf16 row and its %s codes (Wire::in), "
                        "and writes Wire::out; the wire lacks them\n",
                what, iq8r_ok ? "rotated int8 group-256" : "ue8m0 E4M3 group-128");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== layer 0: the dense MLP */
struct ErnieDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, 4096]   bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;   /* [max_tok, 4096]   bf16, set by caller */
        rad_buf gu  = 0;   /* [max_tok, 28672]  bf16, gate | up */
        ActQ    ff{};      /* [max_tok, 14336]  bf16 SiTU product + i8 group-256 scratch for down */
    };

    Geom     g{};
    Wire     w{};
    int      layer = 0;
    ErnieGlu glu{};

    static bool sharded_world(const Geom& g, int* aw_out = nullptr) {
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        if (aw_out) *aw_out = aw;
        return (aw > 1 && aw < g.world) ||
               (g.attn_shard != 0 && aw > 1 && 64 % aw == 0 && 8 % aw == 0 &&
                ErnieFfnShape::kDenseFF % aw == 0 &&
                (ErnieFfnShape::kDenseFF / aw) % ErnieFfnShape::kTrunkGroup == 0);
    }

    /* Declares the scratch (gu, ff) once; `in` and `out` are the caller's and left as they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w,
                            bool calib_ff = false, bool allow_skip_ff_x = true) {
        if (!b || !w) return RAD_E_INVAL;
        int aw = 1;
        const bool sharded = !g.attn_zero && sharded_world(g, &aw);
        const int64_t T = g.max_tok;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        w->gu = decl_b(b, nm.f("ernie_dense.gate_up"), RAD_BF16, { T, 2 * F });
        RAD_ARCH_TRY(w->ff.declare_trunk(b, nm, g, "ernie_dense.ff", F));
        const bool skip_fx = allow_skip_ff_x && !calib_ff && !g.w_bf16 &&
                             w->ff.q8_fed && w->ff.q8_rot &&
                             rad_op_declared(b, "gated_had_quant_i8g") != 0;
        w->ff.x = skip_fx ? 0 : decl_b(b, nm.f("ernie_dense.ff"), RAD_BF16, { T, F });
        if (!w->gu || (!skip_fx && !w->ff.x)) return RAD_E_INVAL;
        return RAD_OK;
    }

    /* `ckpt_mlp`: "model.layers.0.mlp". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt_mlp, bool calib_ff = false) {
        g = geom;
        w = wire;
        layer = l;
        if (!b || !ckpt_mlp) return RAD_E_INVAL;
        if (g.attn_zero) return RAD_OK;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the dense SiTU MLP"));
        int aw = 1;
        const bool sharded = sharded_world(g, &aw);
        if (sharded && ErnieFfnShape::kDenseFF % aw != 0) return RAD_E_UNSUPPORTED;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        const int64_t off = sharded ? (int64_t)g.attn_rank * F : 0;
        const int rc = glu.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up", l),
                                   nm.f("blk.%d.ffn_down", l),
                                   nm.ckpt("%s.gate_proj.weight", ckpt_mlp),
                                   nm.ckpt("%s.up_proj.weight", ckpt_mlp),
                                   nm.ckpt("%s.down_proj.weight", ckpt_mlp), F,
                                   w.in, w.gu, w.ff, w.out,
                                   sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                   sharded ? RAD_SHARD_COL : RAD_SHARD_NONE,
                                   off, ErnieFfnShape::kDenseFF,
                                   calib_ff, "ernie_dense.ff", &w.ff.x);
        return rc;
    }

    /* act.in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const {
        if (!g.attn_zero) glu.step(c, batch->n_tok);
    }
    void step_slice(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        if (!g.attn_zero) glu.step(c, T, r0, rn);
    }
};

/* ================================================================== layers 1..42: the latent MoE */
struct ErnieMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's 512, or
         * all 512 width-split along intermediate columns [ff_lo, ff_hi) when ff_hi > ff_lo. */
        int64_t n_expert = 512, expert_base = 0;
        int64_t ff_lo = 0, ff_hi = 0;
        /* Per-layer 4-class table flag (moe_gemm_q_mod4) for width-split layers with an odd-sized
         * mixed-rate cohort (>= 4). */
        const std::vector<uint8_t>* layer_mod4 = nullptr;
        /* All-reduce the routed experts' latent partial sum over the world before latent_norm. */
        bool    reduce = false;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. The expert planes
         * are rows * 10 tall. */
        int64_t rows = 0;
        /* Relabelled experts, per layer: (*order)[layer][j] is the model's expert behind router
         * label j, a permutation of the 512. The router's rows (both halves), its correction
         * bias and its scale are read in that order (rad_weight_row_order), so label j scores
         * exactly as model expert order[j] does, and this rank's window
         * [expert_base, expert_base + n_expert) of labels holds the experts named there. That lets
         * an expert-parallel split give a rank any set of experts, not only an index range.
         * Null, or an empty row for a layer: labels are the model's numbering. */
        const std::vector<std::vector<int32_t>>* order = nullptr;
        MoeQ::Config::CalibExpHook calib_exp_hook{};
        /* True for experts on the int8 grid (IQR-V4 / IQ3R-S / IQ8R / rotated 4-bit, rotated i8
         * group-128 activations); false for MXFP4. */
        bool    expert_iqr = false;
        /* Keep `ernie_moe.shared_ff` bf16 plane materialized (needed when `--calib-dir` taps sff.x). */
        bool    calib_sff = false;
        /* Cached expert-format probe state (avoids re-mapping the probed expert on layer `probed_layer`). */
        int64_t probed_layer = -1, probed_expert = 0, probed_count = 0;
        bool    probed_i8 = false, probed_iqr = false, probed_w4 = false, probed_nl = false,
                probed_g64 = false, probed_known = false;
    };
    struct Wire {
        ActQ    in{};          /* [max_tok, 4096]  bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;       /* [max_tok, 4096]  bf16, set by caller */
        rad_buf logits = 0;    /* [max_tok, 1024]  f32, the two routers' logits side by side */
        rad_buf router_y = 0;  /* [max_tok, 1024]  bf16, IQ8R router GEMM before the f32 cast */
        rad_buf sgu = 0;       /* [max_tok, 4096]  bf16, the shared expert's w1 | w3 */
        ActQ    sff{};         /* [max_tok, 2048]  its SiTU product + i8 group-256 scratch for down */
        rad_buf sout = 0;      /* [max_tok, 4096]  bf16, the shared expert's output */
        /* fc1's output z with its per-32 E8M0-scaled E4M3 codes (MXFP8); then (MoeQ's gather) the
         * routed latent sum, all-reduced in place with Config::reduce. */
        ActQ    lat{};         /* [max_tok, 2048] */
        ActQ    ln{};          /* [max_tok, 2048]  latent_norm's output, rotated i8 group-256 */
        /* The routed arm's planes (ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32, edn);
         * its `h` is `lat`, set at declare. */
        MoeQ::Wire moe{};
        /* Row-split scratch for replicated router/topk/fc1/lat_q projections under TP. */
        rad_buf ids_part = 0, ew_part = 0, lat_q_part = 0, lat_s_part = 0;
        std::shared_ptr<rad_buf> sff_x_slot{};
        const char* sff_x_name = nullptr;
    };

    Geom   g{};
    Config cfg{};
    Wire   w{};
    int    layer = 0;
    rad_weight w_router = 0, w_router_s = 0, w_bias = 0, w_scale = 0, w_lnorm = 0;
    rad_op op_router = 0, op_router_cast = 0, op_topk = 0, op_topk_scatter = 0, op_add = 0;
    rad_op op_gather_ids = 0, op_gather_ew = 0, op_gather_lat_q = 0, op_gather_lat_s = 0;
    static int64_t multi_max_m() {
        static const int64_t v = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_ERNIE_MULTI_MAX_M");
            if (!s || !*s) return 32;
            const int64_t n = std::strtoll(s, nullptr, 10);
            return n >= 1 && n <= 64 ? n : 32;
        }();
        return v;
    }
    rad_op op_ffn_multi = 0;
    bool   split_proj = false;
    int64_t split_t_cap = 0;
    int64_t topk_scatter_rows = 0;
    bool   router_iq8r = false;
    bool   router_direct_bf16 = false;
    bool   router_mapped = false;
    bool   shared_side_ok = false;
    ErnieGlu      shared{};
    LinearQ       fc1{}, fc2{};
    QuantAct      lat_q{};
    NormQuantPair ln_nq{};
    rad_op        op_ar_ln = 0;
    int64_t       ar_ln_max = 0;
    MoeQ          moe{};
    int64_t       shard_n = 0, shard_off = 0;
    int           ar_overlap = 0;
    rad_op        op_trunk_ar = 0, op_trunk_ar_ov = 0;
    RadPrefetchNext        xp{};
    std::vector<rad_weight> xp_parts{};
    std::vector<int32_t>    xp_count_at{};
    const ErnieMoe*         xp_next = nullptr;

    static constexpr int64_t kSplitProjMin = 128;
    static int64_t split_part_rows(int64_t n, int world) {
        const int64_t q = (n + world - 1) / world;
        return (q + 3) & ~int64_t(3);
    }
    static int64_t split_cap(int64_t n, int world) {
        return (int64_t)world * split_part_rows(n, world);
    }
    static bool split_proj_ok(const Geom& g, const Config& c) {
        const char* e = std::getenv("RADIANCE_ERNIE_SPLIT_PROJ");
        if (!e || !*e || e[0] == '0') return false;
        return g.world > 1 && g.max_tok >= kSplitProjMin && !c.calib_exp_hook.fn;
    }

    static int64_t shard_span(const Geom& g, int64_t* off) {
        using S = ErnieFfnShape;
        if (off) *off = 0;
        if (!g.trunk_shard || g.world < 2 || S::kSharedFF != S::kLatent) return 0;
        const int64_t ng = S::kSharedFF / S::kTrunkGroup;
        if (g.world > ng) return 0;
        const int64_t base = ng / g.world, extra = ng % g.world;
        const int64_t mine = base + (g.rank < extra ? 1 : 0);
        if (mine <= 0) return 0;
        int64_t o = 0;
        for (int r = 0; r < g.rank; ++r) o += (base + (r < extra ? 1 : 0)) * S::kTrunkGroup;
        if (off) *off = o;
        return mine * S::kTrunkGroup;
    }

    static int64_t exp_ff(const Config& c) {
        return c.ff_hi > c.ff_lo ? (c.ff_hi - c.ff_lo) : ErnieFfnShape::kExpertFF;
    }

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }

    static int check_config(const Config& c) {
        if (c.ff_hi > c.ff_lo) {
            const int64_t fe = c.ff_hi - c.ff_lo;
            if (c.n_expert != ErnieFfnShape::kExperts || c.expert_base != 0 ||
                c.ff_lo < 0 || c.ff_hi > ErnieFfnShape::kExpertFF ||
                c.ff_lo % RAD_SCALE_GROUP != 0 || fe % RAD_SCALE_GROUP != 0 || c.rows < 0) {
                fprintf(stderr, "radiance: ERNIE's width-split experts take all %lld experts "
                                "sliced on %d-column groups inside %lld; asked for [%lld, %lld)\n",
                        (long long)ErnieFfnShape::kExperts, (int)RAD_SCALE_GROUP,
                        (long long)ErnieFfnShape::kExpertFF, (long long)c.ff_lo,
                        (long long)c.ff_hi);
                return RAD_E_INVAL;
            }
            return RAD_OK;
        }
        const int64_t ne = c.n_expert;
        if (ne < 2 || ne % 2 || c.expert_base < 0 || c.expert_base + ne > ErnieFfnShape::kExperts ||
            c.rows < 0) {
            fprintf(stderr, "radiance: ERNIE's routed experts are taken as whole experts, an even "
                            "count a rank inside the model's %lld; asked for [%lld, %lld)\n",
                    (long long)ErnieFfnShape::kExperts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* Declares the scratch once, for every MoE layer (or per-layer when `pfx` is scoped);
     * `in` and `out` are the caller's and left as they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const Config& c, Wire* w,
                            const char* pfx = "ernie_moe", rad_buf shared_ecnt = 0,
                            bool skip_dead_x = false, bool allow_skip_sff_x = true) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_config(c));
        using S = ErnieFfnShape;
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * S::kTopK, ne = c.n_expert;
        const bool sp_proj = split_proj_ok(g, c);
        const int64_t T_sp = sp_proj ? split_cap(T, g.world) : T;
        const int64_t P_sp = sp_proj ? split_part_rows(T, g.world) : 0;
        /* With the trunk sharded, the shared expert's gate_up and SiTU buffers hold this rank's
         * slice; its output is the full 4096 wide partial the layer's all-reduce sums. */
        const int64_t sn = shard_span(g, nullptr);
        const int64_t sff_w = sn ? sn : S::kSharedFF;
        char stem[96];
        const bool skip_log = skip_dead_x && g.i8_group == S::kTrunkGroup &&
                              rad_op_declared(b, "router_ernie_topk") != 0;
        w->logits = skip_log ? 0 : decl_b(b, nm.f("%s.logits", pfx), RAD_F32, { T, 2 * S::kExperts });
        w->router_y = decl_b(b, nm.f("%s.router_y", pfx), RAD_BF16, { T, 2 * S::kExperts });
        const bool shared_sarm = (w->sgu != 0 && w->sout != 0);
        if (!shared_sarm) {
            w->sgu = decl_b(b, nm.f("%s.shared_gate_up", pfx), RAD_BF16, { T, 2 * sff_w });
            w->sout = decl_b(b, nm.f("%s.shared_out", pfx), RAD_BF16, { T, S::kEmbd });
        }
        if (!w->lat.x) w->lat.x = decl_b(b, nm.f("%s.latent", pfx), RAD_BF16, { T, S::kLatent });
        w->ln.x = decl_b(b, nm.f("%s.latent_norm", pfx), RAD_BF16, { T, S::kLatent });
        if ((!skip_log && !w->logits) || !w->router_y || !w->sgu || !w->sout || !w->lat.x ||
            !w->ln.x)
            return RAD_E_INVAL;
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            if (c.expert_iqr)
                return a.declare_pair(b, nm, g, name, width, rows, true, RAD_SCALE_GROUP,
                                      "had_quant_act_i8g");
            a.group = S::kExpertGroup;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, g, name, width, rows);
        };
        std::snprintf(stem, sizeof stem, "%s.latent", pfx);
        RAD_ARCH_TRY(decl_exp_act(w->lat, stem, S::kLatent, T_sp));
        if (!shared_sarm) {
            std::snprintf(stem, sizeof stem, "%s.shared_ff", pfx);
            w->sff_x_name = nm.f("%s", stem);
            RAD_ARCH_TRY(w->sff.declare_trunk(b, nm, g, stem, sff_w));
            const bool skip_sff_x = allow_skip_sff_x && !c.calib_sff && !g.w_bf16 &&
                                    w->sff.q8_fed && w->sff.q8_rot &&
                                    rad_op_declared(b, "gated_had_quant_i8g") != 0;
            w->sff.x = skip_sff_x ? 0 : decl_b(b, nm.f("%s.shared_ff", pfx), RAD_BF16, { T, sff_w });
            if (!skip_sff_x && !w->sff.x) return RAD_E_INVAL;
            w->sff_x_slot = std::make_shared<rad_buf>(w->sff.x);
        }
        std::snprintf(stem, sizeof stem, "%s.latent_norm", pfx);
        RAD_ARCH_TRY(w->ln.declare_trunk(b, nm, g, stem, S::kLatent));

        const int64_t fe = exp_ff(c);
        const rad_buf shared_edn = w->moe.edn;
        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.ids = decl_b(b, nm.f("%s.ids", pfx), RAD_I32, { T_sp, S::kTopK });
        m.ew = decl_b(b, nm.f("%s.ew", pfx), RAD_F32, { T_sp, S::kTopK });
        m.eoff = decl_b(b, nm.f("%s.eoff", pfx), RAD_I32, { ne + 1 });
        m.ecnt = shared_ecnt ? shared_ecnt
                             : decl_b(b, nm.f("%s.ecnt", pfx), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("%s.sorted", pfx), RAD_I32, { slots });
        const bool want_inv = []() {
            const char* s = std::getenv("RADIANCE_ERNIE_MOE_INV");
            return s && std::atoi(s) != 0;
        }();
        m.inv = want_inv ? decl_b(b, nm.f("%s.inv", pfx), RAD_I32, { slots }) : 0;
        m.egu = decl_b(b, nm.f("%s.egu", pfx), RAD_BF16, { slots, 2 * fe });
        m.edn = shared_edn ? shared_edn : decl_b(b, nm.f("%s.edn", pfx), RAD_BF16, { slots, S::kLatent });
        std::snprintf(stem, sizeof stem, "%s.eff", pfx);
        RAD_ARCH_TRY(decl_exp_act(m.eff, stem, fe, slots));
        const bool skip_eff_x = skip_dead_x && !g.w_bf16 && m.eff.q8_fed && m.eff.q8_rot &&
                                rad_op_declared(b, "gated_had_quant_i8g") != 0;
        m.eff.x = skip_eff_x ? 0 : decl_b(b, nm.f("%s.eff", pfx), RAD_BF16, { slots, fe });
        if (!m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || (want_inv && !m.inv) || !m.egu ||
            (!skip_eff_x && !m.eff.x) || !m.edn)
            return RAD_E_INVAL;
        if (sp_proj) {
            const uint32_t lq_dt = w->lat.q8_fed ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3;
            w->ids_part = decl_b(b, nm.f("%s.ids_part", pfx), RAD_I32, { P_sp, S::kTopK });
            w->ew_part = decl_b(b, nm.f("%s.ew_part", pfx), RAD_F32, { P_sp, S::kTopK });
            w->lat_q_part = decl_b(b, nm.f("%s.lat_q_part", pfx), lq_dt, { P_sp, S::kLatent });
            w->lat_s_part = decl_b(b, nm.f("%s.lat_s_part", pfx), RAD_F32,
                                   { P_sp, S::kLatent / w->lat.cg() });
            if (!w->ids_part || !w->ew_part || !w->lat_q_part || !w->lat_s_part)
                return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    static const int32_t* layer_order(const Config& c, int l) {
        if (!c.order || l < 0 || (size_t)l >= c.order->size() || (*c.order)[(size_t)l].empty())
            return nullptr;
        return (*c.order)[(size_t)l].data();
    }

    static void fill_moe_src(Names& nm, int l, const Geom& g, const Config& c,
                             const char* ckpt_moe, const int32_t* ord, MoeQ::Src* ms) {
        *ms = MoeQ::Src{};
        ms->experts = nm.ckpt("%s.experts", ckpt_moe);
        ms->expert_gate = "w1";
        ms->expert_up = "w3";
        ms->expert_down = "w2";
        MoeQ::Config& mc = ms->cfg;
        mc.n_expert = c.n_expert;
        mc.n_expert_all = ErnieFfnShape::kExperts;
        mc.expert_base = c.expert_base;
        mc.top_k = ErnieFfnShape::kTopK;
        mc.n_ff_exp = exp_ff(c);
        if (c.ff_hi > c.ff_lo) {
            const bool use_mod4 = c.layer_mod4 && l >= 0 && (size_t)l < c.layer_mod4->size() &&
                                  (*c.layer_mod4)[(size_t)l] != 0;
            if (use_mod4) {
                for (int q = 0; q < 4; ++q) { mc.ff_lo4[q] = c.ff_lo; mc.ff_hi4[q] = c.ff_hi; }
            } else {
                for (int q = 0; q < 2; ++q) { mc.ff_lo[q] = c.ff_lo; mc.ff_hi[q] = c.ff_hi; }
            }
        }
        mc.ext_router = 1;
        mc.situ = 1;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = c.reduce ? 0 : 1;
        mc.rows = pass_rows(g, c);
        mc.expert_ids = ord ? ord + c.expert_base : nullptr;
        mc.probed_expert = ord ? ord[c.expert_base] : c.expert_base;
        mc.calib_exp_hook = c.calib_exp_hook;
    }

    /* Whether a probed expert format is read on the int8 arm: IQR's trellis, rotated int8, or
     * rotated 4-bit (grid or E4M3 codebook at group 64/32). */
    static bool int8_arm(const MoeQ::Config& mc) {
        if (mc.expert_iqr || mc.expert_i8) return true;
        return mc.expert_rot && mc.expert_w4 && !mc.expert_w5 && !mc.expert_w6 &&
               (!mc.expert_nl || mc.expert_g64);
    }

    /* Probes layer `l`'s routed expert format once before declare_wire() so wire buffers match. */
    static int probe_format(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt_moe,
                            Config* c) {
        if (!b || !ckpt_moe || !c) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_config(*c));
        const int32_t* ord = layer_order(*c, l);
        if (ord && (int64_t)(*c->order)[(size_t)l].size() != ErnieFfnShape::kExperts)
            return RAD_E_INVAL;
        MoeQ::Src ms{};
        fill_moe_src(nm, l, g, *c, ckpt_moe, ord, &ms);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &ms.cfg));
        c->probed_layer = ms.cfg.probed_layer;
        c->probed_expert = ms.cfg.probed_expert;
        c->probed_count = ms.cfg.probed_count;
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(c->probed_expert + c->probed_count - 1));
        c->probed_known = weight_enc(b, pn, &e);
        if (c->probed_known) {
            c->expert_iqr = int8_arm(ms.cfg);
            c->probed_iqr = ms.cfg.expert_iqr != 0;
            c->probed_i8  = ms.cfg.expert_i8 != 0;
            c->probed_w4  = ms.cfg.expert_w4 != 0;
            c->probed_nl  = ms.cfg.expert_nl != 0;
            c->probed_g64 = ms.cfg.expert_g64 != 0;
        }
        return RAD_OK;
    }

    /* `ckpt_moe`: "model.layers.L.block_sparse_moe". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& config,
                const Wire& wire, const char* ckpt_moe) {
        using S = ErnieFfnShape;
        g = geom;
        cfg = config;
        w = wire;
        layer = l;
        shard_off = 0;
        shard_n = shard_span(g, &shard_off);
        if (!b || !ckpt_moe) return RAD_E_INVAL;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the latent MoE"));
        RAD_ARCH_TRY(check_config(cfg));
        const bool lat_ok = cfg.expert_iqr
            ? (w.lat.q8 && w.lat.s8 && w.lat.q8_fed && w.lat.q8_rot &&
               w.lat.g8 == RAD_SCALE_GROUP && w.moe.eff.q8_fed)
            : (w.lat.q && w.lat.s && w.lat.group == S::kExpertGroup && !w.moe.eff.q8_fed);
        if (!w.sgu || !w.sout || !w.lat.x || !lat_ok || !w.ln.x || !w.ln.cq() ||
            !w.ln.cs() || w.ln.cg() != (g.i8_group ? S::kTrunkGroup : (int64_t)RAD_SCALE_GROUP) ||
            !w.moe.ids || !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE's scratch is ErnieMoe::declare_wire's; "
                            "declare it before the layers\n", l);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);
        const char* pre = ckpt_moe;
        const int32_t* ord = layer_order(cfg, l);
        if (cfg.order && l >= 0 && (size_t)l < cfg.order->size() &&
            !(*cfg.order)[(size_t)l].empty() &&
            (int64_t)(*cfg.order)[(size_t)l].size() != S::kExperts)
            return RAD_E_INVAL;

        /* ---- The split-feature router: both [512, 4096] projections as one [1024, 4096]
         * weight, f32 logits (a sigmoid each, summed, inside the selection), top 10 of
         * sum + correction bias, the unbiased sums renormalised then times the per-expert scale.
         * Replicated, so every rank routes alike and only the scatter knows the window.
         * BF16 stays gemm_nt_f32 (bit-identical). IQ8R reads the ffn norm's rotated codes and
         * casts the bf16 GEMM to f32; the scale view is `.wscale` so it does not collide with
         * the per-expert correction scale at `.scale`. */
        {
            const char* rn = nm.f("blk.%d.ernie_router.weight", l);
            const char* cn = nm.f("blk.%d.ernie_router.correction", l);
            const char* sn = nm.f("blk.%d.ernie_router.scale", l);
            if (!router_mapped)
                RAD_ARCH_TRY(map_concat(b, rn, { nm.ckpt("%s.gate.weight", pre),
                                                 nm.ckpt("%s.gate.weight_1", pre) }));
            RAD_ARCH_TRY(map_copy(b, cn, nm.ckpt("%s.e_score_correction_bias", pre)));
            RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.gate.routed_scaling_factor_param", pre)));
            w_bias = decl_w(b, cn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp);
            w_scale = decl_w(b, sn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_bias || !w_scale) return RAD_E_INVAL;
            RadEncoding renc{};
            router_iq8r = weight_enc(b, rn, &renc) && linear_is_iq8r(renc);
            if (router_iq8r) {
                if (!w.in.q8 || !w.in.s8 || w.in.g8 != S::kTrunkGroup || !w.router_y)
                    return RAD_E_DTYPE;
                w_router = decl_view(b, rn, nullptr, "codes", RAD_I8,
                                     { 2 * S::kExperts, S::kEmbd }, RAD_ACCESS_PER_TOKEN,
                                     RAD_SHARD_NONE, grp);
                w_router_s = decl_view(b, nm.f("blk.%d.ernie_router.wscale", l), rn,
                                       "scale,scale.1", RAD_U8, { 2 * S::kExperts, S::kEmbd },
                                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
                if (!w_router || !w_router_s) return RAD_E_INVAL;
                op_router = decl_gemm_q(b, g.max_tok, 2 * S::kExperts, S::kEmbd,
                                        (int)S::kTrunkGroup, "i8a8h", w_router, w_router_s,
                                        { w.in.q8, w.in.s8 }, w.router_y);
                if (!op_router) return RAD_E_INVAL;
                op_router_cast = 0;
            } else {
                op_router_cast = 0;
                if (!w.logits) {
                    w.logits = decl_b(b, nm.f("blk.%d.moe.logits", l), RAD_F32,
                                      { g.max_tok, 2 * S::kExperts });
                    if (!w.logits) return RAD_E_INVAL;
                }
                w_router = decl_w(b, rn, RAD_BF16, { 2 * S::kExperts, S::kEmbd },
                                  RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
                if (!w_router) return RAD_E_INVAL;
                op_router = rw(b,
                               RAD_OP(b, "gemm_nt_f32",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                 RAD_INT("N", 2 * S::kExperts),
                                                 RAD_INT("K", S::kEmbd), RAD_STR("dtype", "bf16"),
                                                 RAD_STR("w_dtype", "bf16")),
                                      RAD_WEIGHTS(w_router)),
                               { w.in.x }, { w.logits });
                if (!op_router) return RAD_E_INVAL;
            }
            if (ord) {
                /* Label j is model expert ord[j] in both halves of the split-feature router. */
                std::vector<int32_t> rows((size_t)(2 * S::kExperts));
                for (int64_t j = 0; j < S::kExperts; ++j) {
                    rows[(size_t)j] = ord[j];
                    rows[(size_t)(S::kExperts + j)] = (int32_t)S::kExperts + ord[j];
                }
                RAD_ARCH_TRY(rad_weight_row_order(b, w_router, rows.data(), 2 * S::kExperts));
                if (router_iq8r)
                    RAD_ARCH_TRY(rad_weight_row_order(b, w_router_s, rows.data(),
                                                      2 * S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_bias, ord, S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_scale, ord, S::kExperts));
            }
            router_direct_bf16 = false;
            op_topk = 0;
            if (router_iq8r) {
                const rad_op o = RAD_OP_OPT(b, "router_ernie_topk",
                                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                       RAD_INT("n_expert", S::kExperts),
                                                       RAD_INT("top_k", S::kTopK), RAD_INT("norm", 1),
                                                       RAD_STR("dtype", "bf16")),
                                            RAD_WEIGHTS(w_bias, w_scale));
                if (o && rad_op_resolved(b, o)) {
                    op_topk = rw(b, o, { w.router_y }, { w.moe.ids, w.moe.ew });
                    router_direct_bf16 = (op_topk != 0);
                }
            }
            if (!router_direct_bf16) {
                if (!w.logits) {
                    w.logits = decl_b(b, nm.f("blk.%d.moe.logits", l), RAD_F32,
                                      { g.max_tok, 2 * S::kExperts });
                    if (!w.logits) return RAD_E_INVAL;
                }
                if (router_iq8r) {
                    op_router_cast = cast_op(b, g.max_tok, 2 * S::kExperts, "bf16", "f32",
                                             w.router_y, w.logits);
                    if (!op_router_cast) return RAD_E_INVAL;
                }
                op_topk = rw(b, RAD_OP(b, "router_ernie_topk",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                  RAD_INT("n_expert", S::kExperts),
                                                  RAD_INT("top_k", S::kTopK), RAD_INT("norm", 1),
                                                  RAD_STR("dtype", "f32")),
                                       RAD_WEIGHTS(w_bias, w_scale)),
                             { w.logits }, { w.moe.ids, w.moe.ew });
            }
            if (!op_router || !op_topk) return RAD_E_INVAL;
        }

        auto decl_shared = [&]() -> int {
            /* ---- The shared expert, ungated, on the unprojected 4096-wide input. Sharded, this
             * rank takes columns [shard_off, shard_off + shard_n) of its intermediate: rows of
             * gate_up in both of its halves, and the same columns of `down`'s K, so `sout` is this
             * rank's partial over the columns it holds and the SiTU it feeds stays element-wise on
             * the slice it owns. */
            const char* sff_nm = w.sff_x_name ? w.sff_x_name : nm.f("blk.%d.moe.shared_ff", l);
            RAD_ARCH_TRY(shared.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                        nm.f("blk.%d.ffn_down_shexp", l),
                                        nm.ckpt("%s.shared_experts.w1.weight", pre),
                                        nm.ckpt("%s.shared_experts.w3.weight", pre),
                                        nm.ckpt("%s.shared_experts.w2.weight", pre),
                                        shard_n ? shard_n : S::kSharedFF,
                                        w.in, w.sgu, w.sff, w.sout,
                                        shard_n ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                                        shard_n ? RAD_SHARD_COL : RAD_SHARD_NONE, shard_off,
                                        S::kSharedFF, cfg.calib_sff, sff_nm,
                                        w.sff_x_slot ? w.sff_x_slot.get() : nullptr));
            w.sff.x = shared.ff.x;
            return RAD_OK;
        };

        auto decl_fc1 = [&]() -> int {
            /* ---- fc1 into the latent, and its codes for the routed gate_up (rotated i8/128 or MXFP8). */
            RAD_ARCH_TRY(fc1.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), S::kLatent, S::kEmbd,
                                     RAD_SHARD_NONE, grp,
                                     { nm.ckpt("%s.fc1_latent_proj.weight", pre) }, w.in, w.lat.x));
            RAD_ARCH_TRY(lat_q.declare(b, g, w.lat, S::kLatent));

            /* Row-split replicated router + topk + fc1 + lat_q across TP ranks on prefill steps: each
             * rank computes 1/world of the rows and gathers only compact ids, ew and 1-byte quantised
             * latent codes + scales (Probed via RAD_OP_OPT so backends without 1-byte all_gather stay
             * replicated). */
            split_proj = false;
            split_t_cap = 0;
            if (split_proj_ok(g, cfg) && w.ids_part && w.ew_part && w.lat_q_part && w.lat_s_part &&
                lat_q.op) {
                const int64_t P_sp = split_part_rows(g.max_tok, g.world);
                const int64_t lat_sc = S::kLatent / w.lat.cg();
                const char* lq_dt = w.lat.q8_fed ? "i8" : "fp8_e4m3";
                op_gather_lat_q = rw(b, RAD_OP_OPT(b, "all_gather",
                                                   RAD_PARAMS(RAD_INT("world_size", g.world),
                                                              RAD_RANGE("numel", 4 * S::kLatent,
                                                                        P_sp * S::kLatent),
                                                              RAD_STR("dtype", lq_dt)),
                                                   RAD_NOWEIGHTS),
                                     { w.lat_q_part }, { w.lat.cq() });
                if (op_gather_lat_q) {
                    op_gather_ids = rw(b, RAD_OP_OPT(b, "all_gather",
                                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                                RAD_RANGE("numel", 4 * S::kTopK,
                                                                          P_sp * S::kTopK),
                                                                RAD_STR("dtype", "f32")),
                                                     RAD_NOWEIGHTS),
                                       { w.ids_part }, { w.moe.ids });
                    op_gather_ew = rw(b, RAD_OP_OPT(b, "all_gather",
                                                    RAD_PARAMS(RAD_INT("world_size", g.world),
                                                               RAD_RANGE("numel", 4 * S::kTopK,
                                                                         P_sp * S::kTopK),
                                                               RAD_STR("dtype", "f32")),
                                                    RAD_NOWEIGHTS),
                                      { w.ew_part }, { w.moe.ew });
                    op_gather_lat_s = rw(b, RAD_OP_OPT(b, "all_gather",
                                                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                                                  RAD_RANGE("numel", 4 * lat_sc,
                                                                            P_sp * lat_sc),
                                                                  RAD_STR("dtype", "f32")),
                                                       RAD_NOWEIGHTS),
                                         { w.lat_s_part }, { w.lat.cs() });
                }
                if (op_gather_ids && op_gather_ew && op_gather_lat_q && op_gather_lat_s) {
                    split_proj = true;
                    split_t_cap = split_cap(g.max_tok, g.world);
                    const rad_buf wr_tk[2] = { w.ids_part, w.ew_part };
                    const rad_buf wr_lq[2] = { w.lat_q_part, w.lat_s_part };
                    RAD_ARCH_TRY(rad_op_writes(b, op_topk, wr_tk, 2));
                    RAD_ARCH_TRY(rad_op_writes(b, lat_q.op, wr_lq, 2));
                }
            }
            return RAD_OK;
        };

        /* Declare in runtime order: when split_proj_ok, fc1 + lat_q + gathers run before shared
         * so w.in stays live across fc1 and ids/ew/lat stay live across shared. */
        if (split_proj_ok(g, cfg)) {
            RAD_ARCH_TRY(decl_fc1());
            RAD_ARCH_TRY(decl_shared());
        } else {
            RAD_ARCH_TRY(decl_shared());
            RAD_ARCH_TRY(decl_fc1());
        }

        /* Fuse IQ8R ernie_router + shared.gate_up + fc1 into one 3-way multi-GEMM at M <= multi_max_m(). */
        {
            const bool multi_ok = []() {
                const char* e = std::getenv("RADIANCE_ERNIE_MULTI_GEMM");
                return !(e && e[0] == '0');
            }();
            const LinearQ& sgu = shared.gate_up;
            if (multi_ok && router_iq8r && w.in.q8_fed && w.in.q8_rot &&
                w.in.g8 == S::kTrunkGroup &&
                sgu.i8_rot && !sgu.iqr && !sgu.op_q && !sgu.viewed &&
                fc1.i8_rot && !fc1.iqr && !fc1.op_q && !fc1.viewed &&
                rad_op_declared(b, "gemm_nt_q_multi")) {
                const int64_t m_hi = std::min<int64_t>(g.max_tok, multi_max_m());
                const rad_op o = RAD_OP_OPT(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", S::kEmbd),
                               RAD_INT("group", S::kTrunkGroup), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", 2 * S::kExperts),
                               RAD_INT("N1", 2 * shared.n_ff),
                               RAD_INT("N2", S::kLatent),
                               RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0)),
                    RAD_WEIGHTS(w_router, w_router_s, sgu.w, sgu.ws, fc1.w, fc1.ws));
                if (o && rad_op_resolved(b, o))
                    op_ffn_multi = rw(b, o, { w.in.q8, w.in.s8 }, { w.router_y, w.sgu, w.lat.x });
            }
        }

        /* ---- The routed experts over the latent. */
        MoeQ::Src ms{};
        fill_moe_src(nm, l, g, cfg, pre, ord, &ms);
        MoeQ::Config& mc = ms.cfg;
        bool known = false;
        if (l == cfg.probed_layer && cfg.probed_count > 0) {
            mc.probed_layer = cfg.probed_layer;
            mc.probed_expert = cfg.probed_expert;
            mc.probed_count = cfg.probed_count;
            known = cfg.probed_known;
            if (known) {
                mc.expert_rot = cfg.expert_iqr ? 1 : 0;
                mc.expert_iqr = cfg.expert_iqr && cfg.probed_iqr ? 1 : 0;
                mc.expert_i8  = cfg.expert_iqr && cfg.probed_i8 ? 1 : 0;
                mc.expert_w4  = cfg.expert_iqr && cfg.probed_w4 ? 1 : 0;
                mc.expert_nl  = cfg.expert_iqr && cfg.probed_nl ? 1 : 0;
                mc.expert_g64 = cfg.expert_iqr && cfg.probed_g64 ? 1 : 0;
                mc.expert_mx  = cfg.expert_iqr ? 0 : 1;
            }
        } else {
            RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &mc));
            RadEncoding e{};
            const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                  (long long)(mc.probed_expert + mc.probed_count - 1));
            known = weight_enc(b, pn, &e);
        }
        if (known) {
            const bool want_iqr = cfg.expert_iqr;
            const bool ok = want_iqr ? int8_arm(mc) : (mc.expert_mx != 0);
            if (!ok) {
                RadEncoding e{};
                char en[256] = {};
                const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                      (long long)(mc.probed_expert + mc.probed_count - 1));
                if (weight_enc(b, pn, &e)) rad_enc_format(&e, en, sizeof en);
                fprintf(stderr, "radiance: '%s' is %s; ERNIE-5.5 routed experts require "
                                "IQR-V4/IQ3R-S (trellis/fwht128), rotated int8, or OCP MXFP4\n",
                        pn, en);
                return RAD_E_DTYPE;
            }
        } else {
            if (cfg.expert_iqr) { mc.expert_rot = 1; mc.expert_iqr = 1; }
            else                { mc.expert_mx = 1; }
        }
        Geom ge = g;
        ge.n_embd = S::kLatent;
        ge.n_ff_all = S::kExpertFF;
        MoeQ::Wire mw = w.moe;
        mw.h = w.lat;
        moe.ar_overlap = ar_overlap;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));

        /* Fused router_ernie_topk_scatter for small decode/verify batches (bit-identical to
         * separate topk + moe_scatter; eliminates 42 launches/step when enabled). */
        topk_scatter_rows = 0;
        op_topk_scatter = 0;
        const int64_t rsm_cap = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_ERNIE_ROUTER_SCATTER_MAX");
            if (!s || !*s) return 1;
            const long long v = std::strtoll(s, nullptr, 10);
            return v < 0 ? 0 : (v > 64 ? 64 : (int64_t)v);
        }();
        const int64_t srows = std::min<int64_t>(moe.c.rows,
                                                std::min<int64_t>(rsm_cap, 1024 / S::kTopK));
        if (srows > 0 && rad_op_declared(b, "router_ernie_topk_scatter")) {
            const int n_prot = moe.prot_list ? 1 : 0;
            const RadParam ps[] = { RAD_RANGE("M", 1, srows),
                                    RAD_INT("n_expert", S::kExperts),
                                    RAD_INT("n_local", cfg.n_expert),
                                    RAD_INT("top_k", S::kTopK),
                                    RAD_INT("norm", 1),
                                    RAD_STR("dtype", router_direct_bf16 ? "bf16" : "f32"),
                                    RAD_INT("expert_base", cfg.expert_base),
                                    RAD_STR("protect", moe.prot_list) };
            const rad_op rop = rad_decl_op(b, "router_ernie_topk_scatter", ps, 7 + n_prot,
                                           RAD_WEIGHTS(w_bias, w_scale));
            op_topk_scatter = moe.scatter_inv
                ? rw(b, rop, { router_direct_bf16 ? w.router_y : w.logits },
                     { w.moe.ids, w.moe.ew, w.moe.sorted, w.moe.eoff, w.moe.ecnt, w.moe.inv })
                : rw(b, rop, { router_direct_bf16 ? w.router_y : w.logits },
                     { w.moe.ids, w.moe.ew, w.moe.sorted, w.moe.eoff, w.moe.ecnt });
            if (op_topk_scatter) topk_scatter_rows = srows;
        }

        /* ---- latent_norm, its rotated int8 codes, fc2 back to 4096, plus the shared expert.
         * Sharded, fc2 and the shared expert both split the 2048-wide dim on identical column
         * slices [shard_off, shard_off + shard_n), sum their local partials into w.out first, and
         * finish with one all-reduce of w.out. */
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.latent_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { S::kLatent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            RAD_ARCH_TRY(ln_nq.declare(b, g, w_lnorm, w.lat.x, w.ln, S::kLatent));
            /* Fused 4-rank exact all_reduce + rmsnorm_had_quant_iq8r on the MoE latent [M, 2048]:
             * declared alongside ln_nq BEFORE fc2 so buffer liveness of w.lat.x / w.ln is
             * unchanged in the arena planner. Eliminates 45 launches + 45 VRAM round-trips/step. */
            op_ar_ln = 0;
            ar_ln_max = 0;
            const int64_t cap = []() -> int64_t {
                const char* e = std::getenv("RADIANCE_ERNIE_AR_LN_MAX");
                if (!e || !*e) return 64;
                const long long v = std::strtoll(e, nullptr, 10);
                return v < 0 ? 0 : (v > 64 ? 64 : (int64_t)v);
            }();
            const int64_t lim = std::min<int64_t>(cap, std::min<int64_t>(moe.c.rows, g.max_tok));
            if (lim > 0 && g.world == 4 && moe.op_ar && ln_nq.fused &&
                w.ln.cq() && w.ln.cs() && w.ln.cg() == 256 &&
                rad_op_declared(b, "ar_rmsnorm_had_quant_i8g") != 0) {
                op_ar_ln = rw(
                    b,
                    RAD_OP(b, "ar_rmsnorm_had_quant_i8g",
                           RAD_PARAMS(RAD_RANGE("M", 1, lim), RAD_INT("n", S::kLatent),
                                      RAD_F64("eps", g.eps), RAD_INT("group", w.ln.cg()),
                                      RAD_INT("world_size", g.world), RAD_STR("dtype", "bf16"),
                                      RAD_F64("wadd", 0.0), RAD_INT("wire", 0)),
                           RAD_WEIGHTS(w_lnorm)),
                    { w.lat.x }, { w.ln.cq(), w.ln.cs(), w.lat.x });
                if (op_ar_ln) ar_ln_max = lim;
            }
        }
        if (shard_n) {
            fc2.a_full_k = S::kLatent;
            fc2.a_col_off = shard_off;
        }
        RAD_ARCH_TRY(fc2.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), S::kEmbd,
                                 shard_n ? shard_n : S::kLatent,
                                 shard_n ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.fc2_latent_proj.weight", pre) }, w.ln, w.out, 0, {},
                                 shard_off, shard_n ? shard_off + shard_n : 0));
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", S::kEmbd),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.out, w.sout }, { w.out });
        if (!op_add) return RAD_E_INVAL;
        /* Keep deep_pipe tail reorders (step_pre_moe(tail) router_y/logits + shared.step sgu/sff)
         * non-aliasing in per-layer buffer plans, even when decl_fc1() precedes decl_shared(). */
        {
            rad_buf rkeep[2];
            int nr = 0;
            if (router_iq8r && w.router_y) rkeep[nr++] = w.router_y;
            if (w.logits) rkeep[nr++] = w.logits;
            if (nr > 0) {
                if (lat_q.op) RAD_ARCH_TRY(rad_op_reads(b, lat_q.op, rkeep, nr));
                if (!split_proj && shared.down.op)
                    RAD_ARCH_TRY(rad_op_reads(b, shared.down.op, rkeep, nr));
            }
        }
        {
            rad_buf sh_keep[4];
            int n_sh = 0;
            if (w.sgu) sh_keep[n_sh++] = w.sgu;
            if (w.sff.x) sh_keep[n_sh++] = w.sff.x;
            if (w.sff.cq()) sh_keep[n_sh++] = w.sff.cq();
            if (w.sff.cs()) sh_keep[n_sh++] = w.sff.cs();
            if (n_sh > 0) RAD_ARCH_TRY(rad_op_reads(b, op_add, sh_keep, n_sh));
        }
        /* Sharded, w.out holds this rank's fc2 partial and w.sout holds its shared-expert partial;
         * op_add folds them locally before one collective reduces w.out (or callers fuse that
         * collective with ffn_hc.write via ar_mhc_post at world == 3). Exact across every rank. */
        if (shard_n) {
            op_trunk_ar = GlmTp::reduce(b, g, w.out, g.wire_exact);
            if (!op_trunk_ar) return RAD_E_INVAL;
            if (ar_overlap > 0) {
                op_trunk_ar_ov = GlmTp::reduce(b, g, w.out, g.wire_exact, ar_overlap);
                if (!op_trunk_ar_ov) return RAD_E_INVAL;
            }
        }

        /* SharedSide runs shared.act and shared.down unordered inside MoeQ::pass over
         * non-aliased buffers when shared writes only its own planes and calibration isn't active. */
        shared_side_ok = shared.writes_own_only() && !cfg.calib_sff;
        if (shared_side_ok || ar_overlap > 0) RAD_ARCH_TRY(shared.mark_concurrent(b, w.sout));
        if (ar_overlap > 0) {
            if (w.moe.edn) RAD_ARCH_TRY(rad_buf_concurrent(b, w.moe.edn));
            if (split_proj) {
                for (rad_buf v : { w.ids_part, w.ew_part, w.lat_q_part, w.lat_s_part,
                                   w.moe.ids, w.moe.ew, w.lat.cq(), w.lat.cs(), w.lat.x })
                    if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
            } else if (g.attn_world < g.world) {
                for (rad_buf v : { w.lat.x, w.ln.x, w.ln.cq(), w.ln.cs() })
                    if (v) RAD_ARCH_TRY(rad_buf_concurrent(b, v));
            }
        }

        /* Cross-layer expert prefetch view (`xp`) over ERNIE's dual router [gate | gate_1] in
         * `ep_order` label order (matching MoeQ's label_ids / reg mapping). */
        if (!moe.act_bf16() && moe.c.n_expert_all > 0 && moe.n_reg > 0 && moe.prot.empty()) {
            const int64_t na = moe.c.n_expert_all;
            xp_parts.assign((size_t)(na * 4), 0);
            xp_count_at.assign((size_t)na, -1);
            for (int64_t s = 0; s < moe.n_reg; ++s) {
                const int64_t e = moe.c.expert_base + s;
                if (e < 0 || e >= na) continue;
                xp_parts[(size_t)(e * 4 + 0)] = moe.w_gu[(size_t)s];
                xp_parts[(size_t)(e * 4 + 1)] = moe.w_gus[(size_t)s];
                xp_parts[(size_t)(e * 4 + 2)] = moe.w_dn[(size_t)s];
                xp_parts[(size_t)(e * 4 + 3)] = moe.w_dns[(size_t)s];
                xp_count_at[(size_t)e] = (int32_t)s;
            }
            xp.layer = l;
            xp.router = w_router;
            xp.n_expert = na;
            xp.top_k = moe.c.top_k;
            xp.n_parts = 4;
            xp.parts = xp_parts.data();
            xp.count_at = xp_count_at.data();
#ifdef RAD_XP_DUAL_ROUTER
            xp.router_s = router_iq8r ? w_router_s : 0;
            xp.bias = w_bias;
            xp.g8 = router_iq8r ? w.in.g8 : 0;
            xp.dual = 1;
#endif
        }
        return RAD_OK;
    }

    void issue_xp(RadCtx* c, int64_t r0, int64_t rows) const {
#ifdef RAD_XP_DUAL_ROUTER
        if (!xp_next || xp_next->xp.n_parts <= 0 || rows <= 0) return;
        const int64_t n = (moe.c.rows > 0 && rows > moe.c.rows) ? moe.c.rows : rows;
        if (xp_next->xp.g8 > 0 && w.in.q8 && w.in.s8)
            (void)rad_expert_prefetch_q8(c, &xp_next->xp, w.in.q8, w.in.s8, r0, n,
                                         ErnieFfnShape::kEmbd);
        else if (xp_next->xp.g8 == 0 && w.in.x)
            (void)rad_expert_prefetch(c, &xp_next->xp, w.in.x, r0, n, ErnieFfnShape::kEmbd);
#else
        (void)c;
        (void)r0;
        (void)rows;
#endif
    }

    /* act.in -> out, overwriting out. With `ar_taken`, skips op_trunk_ar so the caller can fuse
     * the reduction into ar_mhc_post. */
    void step(RadCtx* c, const RadBatch* batch, bool ar_taken = false) const {
        using S = ErnieFfnShape;
        const int64_t T = batch->n_tok;
        const rad_buf topk_in = router_direct_bf16 ? w.router_y : w.logits;
        const bool topk_fused = op_topk_scatter && T <= topk_scatter_rows;
        bool use_shared_side = shared_side_ok && T <= moe.c.rows;
        issue_xp(c, 0, T);
        if (split_proj && T >= kSplitProjMin && !topk_fused) {
            const int64_t rp = split_part_rows(T, g.world);
            const int64_t my_lo = (int64_t)g.rank * rp;
            const int64_t my_n = std::max<int64_t>(0, std::min<int64_t>(rp, T - my_lo));
            const int64_t lat_sc = S::kLatent / w.lat.cg();
            if (my_n > 0) {
                if (router_iq8r) {
                    RAD_ISSUE_N(c, op_router, my_n, brow_slice(w.in.q8, my_lo, my_n, S::kEmbd),
                                brow_slice(w.in.s8, my_lo, my_n, S::kEmbd / w.in.g8),
                                RAD_W(w_router), RAD_W(w_router_s),
                                brow_slice(w.router_y, 0, my_n, 2 * S::kExperts),
                                RAD_NONE, RAD_NONE);
                    if (!router_direct_bf16)
                        RAD_ISSUE_N(c, op_router_cast, my_n, brows(w.router_y, my_n),
                                    brows(w.logits, my_n));
                } else {
                    RAD_ISSUE_N(c, op_router, my_n, brow_slice(w.in.x, my_lo, my_n, S::kEmbd),
                                RAD_W(w_router), brows(w.logits, my_n));
                }
                RAD_ISSUE_N(c, op_topk, my_n, brows(topk_in, my_n), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.ids_part, my_n), brows(w.ew_part, my_n));
                fc1.step(c, w.in, w.lat.x, T, my_lo, my_n, my_lo);
                RAD_ISSUE(c, lat_q.op, brow_slice(w.lat.x, my_lo, my_n, S::kLatent),
                          brows(w.lat_q_part, my_n), brows(w.lat_s_part, my_n));
            }
            RAD_ISSUE_N(c, op_gather_ids, rp * S::kTopK, brows(w.ids_part, rp),
                        brows(w.moe.ids, g.world * rp));
            RAD_ISSUE_N(c, op_gather_ew, rp * S::kTopK, brows(w.ew_part, rp),
                        brows(w.moe.ew, g.world * rp));
            RAD_ISSUE_N(c, op_gather_lat_q, rp * S::kLatent, brows(w.lat_q_part, rp),
                        brows(w.lat.cq(), g.world * rp));
            RAD_ISSUE_N(c, op_gather_lat_s, rp * lat_sc, brows(w.lat_s_part, rp),
                        brows(w.lat.cs(), g.world * rp));
            if (use_shared_side)
                shared.gate_up.step(c, w.in, w.sgu, T);
            else
                shared.step(c, T);
        } else if (op_ffn_multi && T <= multi_max_m()) {
            RAD_ISSUE_N(c, op_ffn_multi, T,
                        brow_slice(w.in.q8, 0, T, S::kEmbd),
                        brow_slice(w.in.s8, 0, T, S::kEmbd / w.in.g8),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(w_router), RAD_W(w_router_s),
                        RAD_W(shared.gate_up.w), RAD_W(shared.gate_up.ws),
                        RAD_W(fc1.w), RAD_W(fc1.ws),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.router_y, 0, T, 2 * S::kExperts),
                        brow_slice(w.sgu, 0, T, 2 * shared.n_ff),
                        brow_slice(w.lat.x, 0, T, S::kLatent),
                        RAD_NONE, RAD_NONE);
            if (!router_direct_bf16)
                RAD_ISSUE_N(c, op_router_cast, T, brows(w.router_y, T), brows(w.logits, T));
            if (!topk_fused)
                RAD_ISSUE_N(c, op_topk, T, brows(topk_in, T), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.moe.ids, T), brows(w.moe.ew, T));
            if (split_proj) {
                lat_q.step(c, T);
                if (!use_shared_side) shared.step_after_gu(c, T);
            } else {
                if (!use_shared_side) shared.step_after_gu(c, T);
                lat_q.step(c, T);
            }
            if (topk_fused) {
                const RadOperand ecnt = w.moe.ecnt_pitch > 0
                    ? brow_slice(w.moe.ecnt, layer, 1, w.moe.ecnt_pitch)
                    : brows(w.moe.ecnt, cfg.n_expert);
                if (moe.scatter_inv)
                    RAD_ISSUE_N(c, op_topk_scatter, T, brows(topk_in, T), RAD_W(w_bias),
                                RAD_W(w_scale), brows(w.moe.ids, T), brows(w.moe.ew, T),
                                brows(w.moe.sorted, T * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt,
                                brows(w.moe.inv, T * S::kTopK));
                else
                    RAD_ISSUE_N(c, op_topk_scatter, T, brows(topk_in, T), RAD_W(w_bias),
                                RAD_W(w_scale), brows(w.moe.ids, T), brows(w.moe.ew, T),
                                brows(w.moe.sorted, T * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt);
            }
        } else {
            if (router_iq8r) {
                RAD_ISSUE_N(c, op_router, T, brow_slice(w.in.q8, 0, T, S::kEmbd),
                            brow_slice(w.in.s8, 0, T, S::kEmbd / w.in.g8), RAD_W(w_router),
                            RAD_W(w_router_s), brow_slice(w.router_y, 0, T, 2 * S::kExperts),
                            RAD_NONE, RAD_NONE);
                if (!router_direct_bf16)
                    RAD_ISSUE_N(c, op_router_cast, T, brows(w.router_y, T), brows(w.logits, T));
            } else {
                RAD_ISSUE_N(c, op_router, T, brows(w.in.x, T), RAD_W(w_router), brows(w.logits, T));
            }
            if (!topk_fused)
                RAD_ISSUE_N(c, op_topk, T, brows(topk_in, T), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.moe.ids, T), brows(w.moe.ew, T));
            if (split_proj) {
                fc1.step(c, w.in, w.lat.x, T);
                lat_q.step(c, T);
                if (use_shared_side)
                    shared.gate_up.step(c, w.in, w.sgu, T);
                else
                    shared.step(c, T);
            } else {
                if (use_shared_side)
                    shared.gate_up.step(c, w.in, w.sgu, T);
                else
                    shared.step(c, T);
                fc1.step(c, w.in, w.lat.x, T);
                lat_q.step(c, T);
            }
            if (topk_fused) {
                const RadOperand ecnt = w.moe.ecnt_pitch > 0
                    ? brow_slice(w.moe.ecnt, layer, 1, w.moe.ecnt_pitch)
                    : brows(w.moe.ecnt, cfg.n_expert);
                if (moe.scatter_inv)
                    RAD_ISSUE_N(c, op_topk_scatter, T, brows(topk_in, T), RAD_W(w_bias),
                                RAD_W(w_scale), brows(w.moe.ids, T), brows(w.moe.ew, T),
                                brows(w.moe.sorted, T * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt,
                                brows(w.moe.inv, T * S::kTopK));
                else
                    RAD_ISSUE_N(c, op_topk_scatter, T, brows(topk_in, T), RAD_W(w_bias),
                                RAD_W(w_scale), brows(w.moe.ids, T), brows(w.moe.ew, T),
                                brows(w.moe.sorted, T * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt);
            }
        }
        const bool fuse_ar_ln =
            op_ar_ln && fc2.i8_rot && !fc2.reads_x && T <= ar_ln_max && T <= moe.c.rows &&
            moe.issues_ar(T, T) && !batch->vl_mask &&
            !(batch->ckpt_cut > 0 && batch->ckpt_cut < T && batch->ckpt_cu);
        if (fuse_ar_ln) {
            if (use_shared_side) {
                ErnieSharedSide ss{ c, &shared, T, 0, T, 0 };
                SideOps side{ &ErnieSharedSide::at, &ss };
                moe.pass(c, T, 0, T, false, nullptr, topk_fused, &side);
                ss.flush();
            } else {
                moe.pass(c, T, 0, T, false, nullptr, topk_fused, nullptr);
            }
            moe.route_report(c);
            RAD_ISSUE_N(c, op_ar_ln, T, brows(w.lat.x, T), RAD_NONE, RAD_W(w_lnorm),
                        brows(w.ln.cq(), T), brows(w.ln.cs(), T), RAD_NONE);
        } else {
            if (use_shared_side) {
                ErnieSharedSide ss{ c, &shared, T, 0, T, 0 };
                SideOps side{ &ErnieSharedSide::at, &ss };
                moe.step(c, batch, topk_fused, &side);
                ss.flush();
            } else {
                moe.step(c, batch, topk_fused);
            }
            ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln);
        }
        fc2.step(c, w.ln, w.out, T);
        RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, S::kEmbd),
                    brow_slice(w.sout, 0, T, S::kEmbd), brow_slice(w.out, 0, T, S::kEmbd));
        /* The shard's one collective, and as late as the layer allows: everything from the router
         * down is independent of its answer, so the ranks meet here instead of waiting on each
         * other earlier. */
        if (op_trunk_ar && !ar_taken)
            RAD_ISSUE_N(c, op_trunk_ar, T * S::kEmbd, brows(w.out, T), RAD_NONE);
    }

    /* Pipelined prefill piece body over rows [r0, r0 + n): router, topk/scatter, fc1, shared arm,
     * and routed MoeQ::pass (with own_ar=false) in moe.c.rows chunks. Reads only w.in[r0, r0+n). */
    void step_piece_body(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t n,
                         bool report) const {
        using S = ErnieFfnShape;
        const int64_t T = batch->n_tok;
        const rad_buf r_logits = router_direct_bf16 ? w.router_y : w.logits;
        const int64_t step_c = moe.c.rows > 0 ? moe.c.rows : n;
        for (int64_t off = 0; off < n; off += step_c) {
            const int64_t rr = r0 + off;
            const int64_t ck = (n - off < step_c) ? (n - off) : step_c;
            const bool topk_fused = op_topk_scatter && ck <= topk_scatter_rows;
            if (off == 0 && r0 == 0) issue_xp(c, rr, ck);
            if (router_iq8r) {
                RAD_ISSUE_N(c, op_router, ck, brow_slice(w.in.q8, rr, ck, S::kEmbd),
                            brow_slice(w.in.s8, rr, ck, S::kEmbd / w.in.g8), RAD_W(w_router),
                            RAD_W(w_router_s), brow_slice(w.router_y, rr, ck, 2 * S::kExperts),
                            RAD_NONE, RAD_NONE);
                if (!router_direct_bf16)
                    RAD_ISSUE_N(c, op_router_cast, ck,
                                brow_slice(w.router_y, rr, ck, 2 * S::kExperts),
                                brow_slice(w.logits, rr, ck, 2 * S::kExperts));
            } else {
                RAD_ISSUE_N(c, op_router, ck, brow_slice(w.in.x, rr, ck, S::kEmbd),
                            RAD_W(w_router), brow_slice(w.logits, rr, ck, 2 * S::kExperts));
            }
            if (!topk_fused)
                RAD_ISSUE_N(c, op_topk, ck, brow_slice(r_logits, rr, ck, 2 * S::kExperts),
                            RAD_W(w_bias), RAD_W(w_scale),
                            brow_slice(w.moe.ids, rr, ck, S::kTopK),
                            brow_slice(w.moe.ew, rr, ck, S::kTopK));
            fc1.step(c, w.in, w.lat.x, T, rr, ck);
            lat_q.step_n(c, T, rr, ck);
            if (topk_fused) {
                const RadOperand ecnt = w.moe.ecnt_pitch > 0
                    ? brow_slice(w.moe.ecnt, layer, 1, w.moe.ecnt_pitch)
                    : brows(w.moe.ecnt, cfg.n_expert);
                if (moe.scatter_inv)
                    RAD_ISSUE_N(c, op_topk_scatter, ck,
                                brow_slice(r_logits, rr, ck, 2 * S::kExperts), RAD_W(w_bias),
                                RAD_W(w_scale), brow_slice(w.moe.ids, rr, ck, S::kTopK),
                                brow_slice(w.moe.ew, rr, ck, S::kTopK),
                                brows(w.moe.sorted, ck * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt,
                                brows(w.moe.inv, ck * S::kTopK));
                else
                    RAD_ISSUE_N(c, op_topk_scatter, ck,
                                brow_slice(r_logits, rr, ck, 2 * S::kExperts), RAD_W(w_bias),
                                RAD_W(w_scale), brow_slice(w.moe.ids, rr, ck, S::kTopK),
                                brow_slice(w.moe.ew, rr, ck, S::kTopK),
                                brows(w.moe.sorted, ck * S::kTopK),
                                brows(w.moe.eoff, cfg.n_expert + 1), ecnt);
            }
            shared.gate_up.step(c, w.in, w.sgu, T, rr, ck);
            if (shared_side_ok && ck <= moe.c.rows) {
                ErnieSharedSide ss{ c, &shared, T, rr, ck, 0 };
                SideOps side{ &ErnieSharedSide::at, &ss };
                moe.pass(c, T, rr, ck, false, nullptr, topk_fused, &side);
                ss.flush();
            } else {
                moe.pass(c, T, rr, ck, false, nullptr, topk_fused, nullptr);
                shared.step_after_gu_rows(c, T, rr, ck);
            }
        }
        if (report) moe.route_report(c);
    }

    /* Pipelined prefill piece tail over rows [r0, r0 + n): routed MoE latent all-reduce, latent_norm,
     * fc2, add, trunk_ar. */
    void step_piece_tail(RadCtx* c, int64_t T, int64_t r0, int64_t n) const {
        using S = ErnieFfnShape;
        if (moe.issues_ar(T, n)) moe.issue_ar(c, r0, n, false);
        ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln, r0, n);
        fc2.step(c, w.ln, w.out, T, r0, n);
        RAD_ISSUE_N(c, op_add, n, brow_slice(w.out, r0, n, S::kEmbd),
                    brow_slice(w.sout, r0, n, S::kEmbd), brow_slice(w.out, r0, n, S::kEmbd));
        if (op_trunk_ar)
            RAD_ISSUE_N(c, op_trunk_ar, n * S::kEmbd, brow_slice(w.out, r0, n, S::kEmbd),
                        RAD_NONE);
    }

    /* Pipelined prefill stages: routed arm for slice [r0, r0+rn) (leaves moe.issue_ar to lane 1).
     * When split_proj is active, each rank runs router/topk/fc1/lat_q on 1/world of the slice,
     * launches the 4 compact all_gathers on lane 1, and overlaps shared.step(r0, sh_n) on lane 0
     * behind those gathers (where sh_n defaults to rn; passing head_n lets a single full-T MoE
     * pass overlap the first half of shared.step behind the gathers and the second half behind
     * piece-0 moe_ar). */
    void step_routed(RadCtx* c, int64_t T, int64_t r0, int64_t rn, bool lane1 = false,
                     bool* shared_done = nullptr, int64_t sh_rows = 0) const {
        using S = ErnieFfnShape;
        if (shared_done) *shared_done = false;
        if (r0 == 0) issue_xp(c, r0, rn);
        const int64_t rp = split_proj ? split_part_rows(rn, g.world) : 0;
        const bool fits_slice = split_proj &&
            ((r0 + rn == T) ? (r0 + (int64_t)g.world * rp <= split_t_cap)
                            : ((int64_t)g.world * rp == rn));
        const bool do_split = split_proj && rn >= kSplitProjMin && (r0 % 4 == 0) && fits_slice;
        const rad_buf topk_in = router_direct_bf16 ? w.router_y : w.logits;
        if (do_split) {
            const int64_t my_lo = r0 + (int64_t)g.rank * rp;
            const int64_t my_n = std::max<int64_t>(0, std::min<int64_t>(rp, r0 + rn - my_lo));
            const int64_t lat_sc = S::kLatent / w.lat.cg();
            const int64_t out_rows = (int64_t)g.world * rp;
            const int64_t sh_n = sh_rows > 0 ? sh_rows : rn;
            if (my_n > 0) {
                if (router_iq8r) {
                    RAD_ISSUE_N(c, op_router, my_n, brow_slice(w.in.q8, my_lo, my_n, S::kEmbd),
                                brow_slice(w.in.s8, my_lo, my_n, S::kEmbd / w.in.g8),
                                RAD_W(w_router), RAD_W(w_router_s),
                                brow_slice(w.router_y, 0, my_n, 2 * S::kExperts),
                                RAD_NONE, RAD_NONE);
                    if (!router_direct_bf16)
                        RAD_ISSUE_N(c, op_router_cast, my_n, brows(w.router_y, my_n),
                                    brows(w.logits, my_n));
                } else {
                    RAD_ISSUE_N(c, op_router, my_n, brow_slice(w.in.x, my_lo, my_n, S::kEmbd),
                                RAD_W(w_router), brows(w.logits, my_n));
                }
                RAD_ISSUE_N(c, op_topk, my_n, brows(topk_in, my_n), RAD_W(w_bias), RAD_W(w_scale),
                            brows(w.ids_part, my_n), brows(w.ew_part, my_n));
                fc1.step(c, w.in, w.lat.x, T, my_lo, my_n, my_lo);
                RAD_ISSUE(c, lat_q.op, brow_slice(w.lat.x, my_lo, my_n, S::kLatent),
                          brows(w.lat_q_part, my_n), brows(w.lat_s_part, my_n));
            }
            auto issue_gathers = [&] {
                RAD_ISSUE_N(c, op_gather_ids, rp * S::kTopK, brows(w.ids_part, rp),
                            brow_slice(w.moe.ids, r0, out_rows, S::kTopK));
                RAD_ISSUE_N(c, op_gather_ew, rp * S::kTopK, brows(w.ew_part, rp),
                            brow_slice(w.moe.ew, r0, out_rows, S::kTopK));
                RAD_ISSUE_N(c, op_gather_lat_q, rp * S::kLatent, brows(w.lat_q_part, rp),
                            brow_slice(w.lat.cq(), r0, out_rows, S::kLatent));
                RAD_ISSUE_N(c, op_gather_lat_s, rp * lat_sc, brows(w.lat_s_part, rp),
                            brow_slice(w.lat.cs(), r0, out_rows, lat_sc));
            };
            if (lane1) {
                rad_lane(c, 1);
                rad_lane_join(c, 0, 1);
                issue_gathers();
                rad_lane(c, 0);
                shared.step(c, T, r0, sh_n);
                if (shared_done) *shared_done = true;
                rad_lane_join(c, 1, 0);
            } else {
                issue_gathers();
            }
            moe.pass(c, T, r0, rn, /*own_ar=*/false);
            return;
        }
        if (router_iq8r) {
            RAD_ISSUE_N(c, op_router, rn, brow_slice(w.in.q8, r0, rn, S::kEmbd),
                        brow_slice(w.in.s8, r0, rn, S::kEmbd / w.in.g8), RAD_W(w_router),
                        RAD_W(w_router_s), brow_slice(w.router_y, r0, rn, 2 * S::kExperts),
                        RAD_NONE, RAD_NONE);
            if (!router_direct_bf16)
                RAD_ISSUE_N(c, op_router_cast, rn,
                            brow_slice(w.router_y, r0, rn, 2 * S::kExperts),
                            brow_slice(w.logits, r0, rn, 2 * S::kExperts));
        } else {
            RAD_ISSUE_N(c, op_router, rn, brow_slice(w.in.x, r0, rn, S::kEmbd), RAD_W(w_router),
                        brow_slice(w.logits, r0, rn, 2 * S::kExperts));
        }
        RAD_ISSUE_N(c, op_topk, rn, brow_slice(topk_in, r0, rn, 2 * S::kExperts),
                    RAD_W(w_bias), RAD_W(w_scale),
                    brow_slice(w.moe.ids, r0, rn, S::kTopK),
                    brow_slice(w.moe.ew, r0, rn, S::kTopK));
        fc1.step(c, w.in, w.lat.x, T, r0, rn);
        lat_q.step(c, T, r0, rn);
        moe.pass(c, T, r0, rn, /*own_ar=*/false);
    }

    void step_pre_moe(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        using S = ErnieFfnShape;
        const rad_buf topk_in = router_direct_bf16 ? w.router_y : w.logits;
        if (router_iq8r) {
            RAD_ISSUE_N(c, op_router, rn, brow_slice(w.in.q8, r0, rn, S::kEmbd),
                        brow_slice(w.in.s8, r0, rn, S::kEmbd / w.in.g8), RAD_W(w_router),
                        RAD_W(w_router_s), brow_slice(w.router_y, r0, rn, 2 * S::kExperts),
                        RAD_NONE, RAD_NONE);
            if (!router_direct_bf16)
                RAD_ISSUE_N(c, op_router_cast, rn,
                            brow_slice(w.router_y, r0, rn, 2 * S::kExperts),
                            brow_slice(w.logits, r0, rn, 2 * S::kExperts));
        } else {
            RAD_ISSUE_N(c, op_router, rn, brow_slice(w.in.x, r0, rn, S::kEmbd), RAD_W(w_router),
                        brow_slice(w.logits, r0, rn, 2 * S::kExperts));
        }
        RAD_ISSUE_N(c, op_topk, rn, brow_slice(topk_in, r0, rn, 2 * S::kExperts),
                    RAD_W(w_bias), RAD_W(w_scale),
                    brow_slice(w.moe.ids, r0, rn, S::kTopK),
                    brow_slice(w.moe.ew, r0, rn, S::kTopK));
        fc1.step(c, w.in, w.lat.x, T, r0, rn);
        lat_q.step(c, T, r0, rn);
    }

    void step_finish(RadCtx* c, int64_t T, int64_t r0, int64_t rn) const {
        using S = ErnieFfnShape;
        ln_nq.step(c, T, w_lnorm, w.lat.x, w.ln, r0, rn);
        fc2.step(c, w.ln, w.out, T, r0, rn);
        RAD_ISSUE_N(c, op_add, rn, brow_slice(w.out, r0, rn, S::kEmbd),
                    brow_slice(w.sout, r0, rn, S::kEmbd), brow_slice(w.out, r0, rn, S::kEmbd));
    }

    void issue_trunk_ar(RadCtx* c, int64_t r0, int64_t rn, bool beside = true) const {
        using S = ErnieFfnShape;
        if (op_trunk_ar)
            RAD_ISSUE_N(c, beside && op_trunk_ar_ov ? op_trunk_ar_ov : op_trunk_ar,
                        rn * S::kEmbd, brow_slice(w.out, r0, rn, S::kEmbd), RAD_NONE);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ERNIE_MOE_H */
