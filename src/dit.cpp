#include "dit.h"
#include "trellis_model.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace trellis {

using T = ggml_tensor;

static bool g_cast_f32 = false;   // set per build_dit_dense call

// Budget for one query chunk's [Lk, nq, nh] score tile in the exact (non-FA) SDPA path.
// Bounds the peak regardless of Lq, which is what made FA necessary in the first place.
static constexpr int64_t kAttnChunkBytes = 1024ll * 1024 * 1024;
bool g_no_fa = false;             // --no-fa; set by trellis_run
int  g_fa_fast = -1;              // auto backend/env; CLI/server may resolve to 0 or 1

static std::string ne_str(const T* t) {
    std::string s = "[";
    for (int i = 0; i < 4 && t->ne[i] > 1; ++i) s += (i ? ", " : "") + std::to_string(t->ne[i]);
    return s + "]";
}

static T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* w = m.get(p + ".weight");
    // A GGUF whose layout does not match what this graph assumes reaches ggml as a bare
    // GGML_ASSERT(ggml_can_mul_mat) and a core dump, naming neither the tensor nor the shapes.
    // Since third-party conversions are a normal way to obtain these weights, say what broke.
    if (w->ne[0] != x->ne[0])
        throw std::runtime_error("dit: " + p + ".weight expects an input width of " +
                                 std::to_string(w->ne[0]) + " but the activation is " +
                                 std::to_string(x->ne[0]) + " wide (weight ne=" + ne_str(w) +
                                 ", input ne=" + ne_str(x) + ")");
    if (g_cast_f32 && w->type == GGML_TYPE_F16) w = ggml_cast(c, w, GGML_TYPE_F32);
    T* y = ggml_mul_mat(c, w, x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}

// LayerNorm over ne0. weight/bias optional (affine).
static T* layernorm(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

// MultiHeadRMSNorm: ggml_rms_norm(x) already == F.normalize(x)*sqrt(head_dim); then * gamma.
static T* rms_gamma(ggml_context* c, T* x, T* gamma, float eps) {
    x = ggml_rms_norm(c, x, eps);
    return ggml_mul(c, x, gamma);   // gamma cast to f32 by caller
}

// x: [head_dim, n_heads, L]; cos/sin: [1, head_dim/2, 1, L]. Interleaved-pair rotation.
// The rotated pair [x_even*cos - x_odd*sin, x_odd*cos + x_even*sin] is scattered back into the
// output with two ggml_set_rows (single flat-grid dispatch each) rather than ggml_concat: ggml's
// concat launches one kernel per ne[3] slice, so the old concat over the [2,half,nh,L] pair tensor
// fired L (token-count) dispatches per call -> ~30M concat launches over a flow. q/k are F32 here
// (mul_mat output), which ggml_set_rows requires. Even/odd row indices come from ggml_arange.
static T* apply_rope(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t hd = x->ne[0], nh = x->ne[1], L = x->ne[2];
    const int64_t half = hd / 2;
    T* x5 = ggml_reshape_4d(c, x, 2, half, nh, L);              // [2, half, nh, L]
    T* x0 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], 0));         // even
    T* x1 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], x5->nb[0])); // odd
    T* ev = ggml_sub(c, ggml_mul(c, x0, cos), ggml_mul(c, x1, sin));   // [1,half,nh,L] rotated even
    T* od = ggml_add(c, ggml_mul(c, x1, cos), ggml_mul(c, x0, sin));   // [1,half,nh,L] rotated odd
    T* ce = ggml_cast(c, ggml_arange(c, 0.0f, (float)hd, 2.0f), GGML_TYPE_I32);  // [0,2,..,hd-2]
    T* co = ggml_cast(c, ggml_arange(c, 1.0f, (float)hd, 2.0f), GGML_TYPE_I32);  // [1,3,..,hd-1]
    T* out = ggml_scale(c, ggml_reshape_4d(c, x, 1, hd, nh, L), 0.0f);  // allocated [1,hd,nh,L] scratch
    out = ggml_set_rows(c, out, ev, ce);
    out = ggml_set_rows(c, out, od, co);
    return ggml_reshape_3d(c, out, hd, nh, L);
}

// An FA padding mask [Lk_pad, Lq] (F16): 0 for real keys (< Lk_real), a large negative for the
// zero-padded tail. WITHOUT it, ggml's CUDA FlashAttention folds the (zero) padded keys into the
// softmax; on the >=1024-token HR flow that path NaNs a subset of queries (props, <1024 tokens, dodge
// it). WITH it the kernel masks/skips the padded KV tiles -> correct softmax, no NaN. Large flows build
// this per QUERY CHUNK (not full Lq) so the mask stays bounded; -30000 (not -inf) so 0*mask can't NaN.
static T* build_pad_mask(ggml_context* c, int64_t Lk_real, int64_t Lq) {
    const int64_t KQ = 256;
    const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
    T* sh = ggml_arange(c, 0.5f - (float)Lk_real, (float)Lk_pad - (float)Lk_real + 0.5f, 1.0f); // [Lk_pad]
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);            // 0 (keep) | -30000 (mask) per key
    T* colh = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    // The QUERY dim must be padded to GGML_KQ_MASK_PAD too, not just the key dim: CUDA's
    // flash_attn_mask_to_KV_max walks the mask in query tiles (mask += jt*ncols1*s31) to find
    // which KV tiles a tile can skip, so an unpadded Lq makes the last tile read past the end.
    // The garbage it finds there corrupts that tile's KV_max -> wrong keys survive the softmax.
    // Every row here is identical (the mask depends only on key index), so the extra rows are free.
    constexpr int64_t KQ_MASK_PAD = 64;   // llama.cpp's GGML_KQ_MASK_PAD; not exported by ggml
    const int64_t Lq_pad = ((Lq + KQ_MASK_PAD - 1) / KQ_MASK_PAD) * KQ_MASK_PAD;
    return ggml_repeat(c, colh, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad)); // [Lk_pad,Lq_pad] F16
}

// SDPA over heads. q:[hd,nh,Lq]  k,v:[hd,nh,Lk] -> [d_model, Lq].  `mask`: optional [Lk_pad,Lq] F16.
static bool model_backend_is_htp(const Model& m) {
    const char* name = m.backend ? ggml_backend_name(m.backend) : nullptr;
    const std::string backend = name ? name : "";
    return backend.size() >= 3 &&
           std::tolower((unsigned char)backend[0]) == 'h' &&
           std::tolower((unsigned char)backend[1]) == 't' &&
           std::tolower((unsigned char)backend[2]) == 'p';
}

static T* sdpa(ggml_context* c, const Model& m, T* q, T* k, T* v,
               int d_model, T* mask = nullptr) {
    const float scale = 1.0f / std::sqrt((float)q->ne[0]);
    // FlashAttention: a fused, tiled SDPA that never materialises the [Lk,Lq,nh] score
    // matrix — O(N) memory instead of O(N^2). That score buffer is exactly what OOMs the
    // 1024 cascade (~18 GB single alloc); FA keeps it small so 1024 fits the 16 GB card.
    // ggml_flash_attn_ext wants [head_dim, n_tok, n_head, n_batch] with low-prec K/V.
    // Two HR-scale gotchas, both fatal to the 1024 cascade (NaN SLAT -> decoder collapse):
    //  (1) KV-length padding. ggml's CUDA FA reads keys in tiles of FATTN_KQ_STRIDE=256.
    //      With a null mask and an unpadded last tile (Lk % 256 != 0), the tail positions
    //      are uninitialised garbage that poison the softmax -> ~NaN. The LR flow (8.5k tok)
    //      happened to dodge it; the HR flow (52.7k tok) hits it ~70%. Fix: **zero-pad K/V's
    //      key dim up to a 256 multiple** — zero keys add exp(0-rowmax)~0 (numerically exact),
    //      remove the garbage tile, AND unlock the aligned (Lk%256==0) kernel path.
    //  (2) Use **BF16** (not F16) for K/V. CUDA's tensor-core FA kernels still convert BF16
    //      K/V to F16 internally, so V is power-of-two scaled before the cast and the output is
    //      scaled back afterward. Attention is linear in V, and this keeps large HR activations
    //      inside F16's +-65504 range without changing the softmax.
    // set_prec(GGML_PREC_F32) below is LOAD-BEARING, and only became so in ggml 2d6d0b0c.
    // Before it, only fattn-wmma-f16.cu read ggml_flash_attn_ext_get_prec; TILE (what this
    // shape gets on gfx1151), VEC and MMA silently ignored it and accumulated VKQ in half2.
    // Summing ~15k weighted V terms in F16 stagnates -- small addends round away once the
    // running sum is large -- biasing low, growing with KV tile count, and it wrecked the
    // latent: mean -0.8048 vs the reference's -0.0353+-0.0064 (~120 sigma out, n=5 a side).
    // With the fix TILE honours prec and the bias drops to -0.00235, matching the exact path.
    // Do NOT assume a stock ggml has this. To check: GGML_FA_DEBUG=1 prints the kernel and
    // prec, then run trellis-test-shape-flow twice and compare its `output` mean-delta with
    // FA against TRELLIS_NOFA=1 (the exact-SDPA oracle). The canary is "FA tracks the oracle
    // ON THIS BOX", not any fixed number -- the absolute values are backend-specific because
    // the severity is: gfx1151/TILE reads -0.0174 broken vs -0.0024 fixed, while NVIDIA/MMA
    // reads only -0.0019 vs -0.00014 (its oracle is -0.00010). MMA already accumulated KQ in
    // FP32, so only the VKQ sum stagnated there -- same bug, ~9x milder.
    // --no-fa falls back to the exact chunked path (correct on any backend, ~2.7x slower).
    // FlashAttention exists here to avoid materialising the [Lk, Lq, nh] score matrix, which is
    // terabytes at the HR flow. When Lk is shorter than one FA key tile that matrix is trivially
    // small and FA buys nothing — while costing a great deal of risk. Pixal3D's proj mode
    // cross-attends over 5 global tokens, so the key dim gets zero-padded 5 -> 256: 98% padding,
    // a regime TRELLIS.2 (1029 or 4101 keys) never reaches, and precisely the shape whose mask
    // handling the comments below record as fragile and token-count dependent. Take the exact
    // path instead; at Lk = 5 it is cheaper than FA anyway.
    const bool no_fa = g_no_fa || k->ne[2] < 256;
    if (!no_fa) {
        // Fast mode uses F16 K/V + the backend's default accumulation. It is the HTP
        // default after the 12-step res512 gate showed a 3.53x end-to-end speedup with
        // identical sparse voxels and 1.5% decoded-voxel drift. Other backends retain
        // BF16 K/V + F32 accumulation unless explicitly forced. Test binaries that do
        // not enter trellis_run keep the historical TRELLIS_FA_FAST environment switch.
        const bool fa_fast = g_fa_fast >= 0 ? g_fa_fast != 0
                           : std::getenv("TRELLIS_FA_F32") ? false
                           : std::getenv("TRELLIS_FA_FAST") ? true
                           : model_backend_is_htp(m);
        const int64_t KQ_STRIDE = 256;
        auto prep_kv = [&](T* x) {                              // -> [hd, Lk_pad, nh] BF16
            T* p = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));   // [hd, Lk, nh] F32
            const int64_t pad = (KQ_STRIDE - (p->ne[1] % KQ_STRIDE)) % KQ_STRIDE;
            if (pad) p = ggml_pad(c, p, 0, (int)pad, 0, 0);        // zero-pad key dim
            return ggml_cast(c, p, fa_fast ? GGML_TYPE_F16 : GGML_TYPE_BF16);
        };
        T* qf = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));  // [hd, Lq, nh]
        if (qf->type != GGML_TYPE_F32) qf = ggml_cast(c, qf, GGML_TYPE_F32);
        T* kf = prep_kv(k);
        constexpr float V_SCALE = 1.0f / 256.0f;
        T* vf = prep_kv(ggml_scale(c, v, V_SCALE));
        // TRELLIS_FA_NOMASK=1: drop the mask. If the output is UNCHANGED, the mask is being
        // ignored and the zero-padded keys are diluting the softmax (exp(0-rowmax) is only
        // negligible when rowmax >> 0), which shrinks every output toward zero.
        static const bool fa_nomask = std::getenv("TRELLIS_FA_NOMASK") != nullptr;

        // IMPORTANT: the padding mask depends only on KEY index, but ggml FlashAttention
        // requires it expanded to [Lk_pad, Lq_pad]. At 37,017 self-attention tokens that one
        // F16 tensor is exactly 2,751,037,440 bytes -- the allocation seen in the real failure
        // log. FlashAttention itself is tiled, so do the same for the mask: attention is
        // independent per query, therefore query chunks are mathematically identical while
        // reducing the mask from O(Lq*Lk) residency to O(nq*Lk).
        const int64_t hd = qf->ne[0], Lq = qf->ne[1], nh = qf->ne[2];
        const int64_t Lk_real = k->ne[2];
        const int64_t Lk_pad = ((Lk_real + KQ_STRIDE - 1) / KQ_STRIDE) * KQ_STRIDE;
        static constexpr int64_t kDefaultFaMaskChunkBytes = 256ll * 1024 * 1024;
        int64_t mask_budget = kDefaultFaMaskChunkBytes;
        if (const char* e = getenv("TRELLIS_FA_MASK_CHUNK_MB")) {
            const int64_t mb = atoll(e);
            if (mb > 0) mask_budget = mb * 1024 * 1024;
        }
        int64_t nq = Lq;
        if (!fa_nomask) {
            const int64_t bytes_per_q = std::max<int64_t>(1, Lk_pad * (int64_t)sizeof(uint16_t));
            nq = std::max<int64_t>(1, mask_budget / bytes_per_q);
            // FA's mask reader works in 64-query tiles. Round ordinary chunks down to a
            // multiple of 64 so only the final chunk needs padding.
            if (nq >= 64 && nq < Lq) nq = (nq / 64) * 64;
            if (nq > Lq) nq = Lq;
        }

        T* out_all = nullptr;
        for (int64_t q0 = 0; q0 < Lq; q0 += nq) {
            const int64_t n = std::min<int64_t>(nq, Lq - q0);
            T* qc = (n == Lq)
                ? qf
                : ggml_cont(c, ggml_view_3d(c, qf, hd, n, nh,
                                             qf->nb[1], qf->nb[2], (size_t)q0 * qf->nb[1]));
            T* cmask = nullptr;
            if (!fa_nomask) {
                // A caller-supplied mask is only safe to reuse when this attention was not
                // query-chunked. build_dit_dense no longer creates the giant full mask.
                cmask = (mask && n == Lq) ? mask : build_pad_mask(c, Lk_real, n);
            }
            T* o = ggml_flash_attn_ext(c, qc, kf, vf, cmask, scale, 0.0f, 0.0f); // [hd,nh,n]
            if (!fa_fast) ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);
            o = ggml_scale(c, o, 1.0f / V_SCALE);
            o = ggml_reshape_2d(c, o, d_model, o->ne[2]);          // [d_model,n]
            out_all = out_all ? ggml_concat(c, out_all, o, 1) : o;
        }
        return out_all;                                           // [d_model,Lq]
    }
    // Exact SDPA, chunked over QUERIES. The whole reason FA exists here is the [Lk, Lq, nh]
    // score matrix -- at the HR flow that is 15104*15006*12*4 = 10.9 TB, so it cannot be
    // materialised whole. But attention is independent per query: a query range needs no halo
    // (it reads all of K/V, which stay whole), so the scores can be built a slice at a time and
    // the peak is [Lk, nq, nh] instead. K/V are the UNPADDED originals, so no pad mask is
    // needed and none of FA's tile machinery is involved -- this is the path the golden-tensor
    // test matches to 8e-5 on the output mean.
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));       // [hd, Lq, nh]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));       // [hd, Lk, nh]
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));       // [Lk, hd, nh]
    const int64_t hd = q2->ne[0], Lq = q2->ne[1], nh = q2->ne[2], Lk = k2->ne[1];

    int64_t budget = kAttnChunkBytes;
    if (const char* e = getenv("TRELLIS_ATTN_CHUNK_MB")) budget = atoll(e) * 1024 * 1024;
    const int64_t per_q = Lk * nh * 4;                          // one query's score column
    int64_t nq = std::max<int64_t>(1, budget / std::max<int64_t>(per_q, 1));
    // Floor on the chunk size: each chunk adds ~8 nodes and a whole 30-block DiT with two
    // attentions per block is built as ONE graph, so an unbounded chunk count exhausts the
    // ggml context (ggml_new_object: not enough space). Hitting this cap costs memory, not
    // correctness -- query chunking is bit-exact either way (no reduction crosses queries).
    constexpr int64_t kMaxAttnChunks = 32;
    if (nq * kMaxAttnChunks < Lq) nq = (Lq + kMaxAttnChunks - 1) / kMaxAttnChunks;
    if (nq >= Lq) nq = Lq;                                      // small attn: single chunk, no concat

    T* out = nullptr;
    for (int64_t q0 = 0; q0 < Lq; q0 += nq) {
        const int64_t n = std::min(nq, Lq - q0);
        T* qc = (n == Lq) ? q2 : ggml_cont(c, ggml_view_3d(c, q2, hd, n, nh,
                                q2->nb[1], q2->nb[2], (size_t)q0 * q2->nb[1]));   // [hd, n, nh]
        T* kq = ggml_mul_mat(c, k2, qc);                        // [Lk, n, nh]
        kq = ggml_soft_max_ext(c, kq, nullptr, scale, 0.0f);
        T* kqv = ggml_mul_mat(c, v2, kq);                       // [hd, n, nh]
        kqv = ggml_cont(c, ggml_permute(c, kqv, 0, 2, 1, 3));   // [hd, nh, n]
        T* o = ggml_reshape_2d(c, kqv, d_model, n);             // [d_model, n]
        out = out ? ggml_concat(c, out, o, 1) : o;
    }
    return out;                                                 // [d_model, Lq]
}

static T* gamma32(ggml_context* c, const Model& m, const std::string& key) {
    T* g = m.get(key);
    return g->type == GGML_TYPE_F32 ? g : ggml_cast(c, g, GGML_TYPE_F32);
}

struct LayerKV { T *k, *v; };

// Gather after rotary embedding. Only identical coordinates share keys.
// Unmatched rows point to row zero with zero weight.
T* reuse_attention_rows(ggml_context* c, T* live, T* src, const DiTReference& ref) {
    const auto hd = live->ne[0], nh = live->ne[1], n = live->ne[2];
    T* saved = ggml_reshape_2d(c, src, hd*nh, src->ne[2]);
    if (ref.rows) saved = ggml_get_rows(c, saved, ref.rows);
    T* live_weight = ref.live_weight ? ref.live_weight : ggml_scale_bias(c, ref.weight, -1, 1);
    T* cur = ggml_reshape_2d(c, live, hd*nh, n);
    T* mix = ggml_add(c, ggml_mul(c, cur, live_weight),
                         ggml_mul(c, saved, ref.weight));
    return ggml_reshape_3d(c, mix, hd, nh, n);
}

static T* self_attn(ggml_context* c, const Model& m, const std::string& pre, T* h,
                    T* cos, T* sin, const DiTParams& p, T* mask, LayerKV* kv, const DiTReference* ref) {
    const int hd = p.head_dim, nh = p.n_heads;
    const int64_t L = h->ne[1];
    T* qkv = lin(c, m, pre + ".to_qkv", h);                     // [3*d_model, L]
    qkv = ggml_reshape_4d(c, qkv, hd, nh, 3, L);
    auto pick = [&](int s) {
        T* t = ggml_view_4d(c, qkv, hd, nh, 1, L, qkv->nb[1], qkv->nb[2], qkv->nb[3], s * qkv->nb[2]);
        return ggml_reshape_3d(c, ggml_cont(c, t), hd, nh, L);
    };
    T* q = pick(0); T* k = pick(1); T* v = pick(2);
    q = rms_gamma(c, q, gamma32(c, m, pre + ".q_rms_norm.gamma"), p.rms_eps);
    k = rms_gamma(c, k, gamma32(c, m, pre + ".k_rms_norm.gamma"), p.rms_eps);
    q = apply_rope(c, q, cos, sin);
    k = apply_rope(c, k, cos, sin);
    if (ref) {
        k = reuse_attention_rows(c, k, kv->k, *ref);
        v = reuse_attention_rows(c, v, kv->v, *ref);
    } else if (kv) {
        *kv = {k, v};
    }
    return lin(c, m, pre + ".to_out", sdpa(c, m, q, k, v, p.d_model, mask));
}

static T* cross_attn(ggml_context* c, const Model& m, const std::string& pre, T* h, T* cond,
                     const DiTParams& p, T* mask = nullptr) {
    const int hd = p.head_dim, nh = p.n_heads;
    const int64_t L = h->ne[1], Lc = cond->ne[1];
    T* q = lin(c, m, pre + ".to_q", h);
    q = ggml_reshape_3d(c, q, hd, nh, L);
    T* kv = lin(c, m, pre + ".to_kv", cond);                    // [2*d_model, Lc]
    kv = ggml_reshape_4d(c, kv, hd, nh, 2, Lc);
    auto pick = [&](int s) {
        T* t = ggml_view_4d(c, kv, hd, nh, 1, Lc, kv->nb[1], kv->nb[2], kv->nb[3], s * kv->nb[2]);
        return ggml_reshape_3d(c, ggml_cont(c, t), hd, nh, Lc);
    };
    T* k = pick(0); T* v = pick(1);
    q = rms_gamma(c, q, gamma32(c, m, pre + ".q_rms_norm.gamma"), p.rms_eps);
    k = rms_gamma(c, k, gamma32(c, m, pre + ".k_rms_norm.gamma"), p.rms_eps);
    return lin(c, m, pre + ".to_out", sdpa(c, m, q, k, v, p.d_model, mask));
}

// x*(1+scale)+shift, scale/shift: [d_model] broadcast over L
static T* modulate(ggml_context* c, T* x, T* scale, T* shift) {
    return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
}

static T* block(ggml_context* c, const Model& m, int i, T* h, T* mod, T* cond, T* proj,
                T* cos, T* sin, const DiTParams& p, std::map<std::string, T*>* inter = nullptr,
                T* self_mask = nullptr, T* cross_mask = nullptr,
                LayerKV* kv = nullptr, const DiTReference* ref = nullptr) {
    const std::string b = "blocks." + std::to_string(i);
    const int dm = p.d_model;
    auto dbg = [&](const char* n, T* t) { if (inter && i == 0) { (*inter)[n] = t; ggml_set_name(t, n); } return t; };
    T* mb = ggml_add(c, m.get(b + ".modulation"), mod);        // [6*d_model]
    auto ch = [&](int j) { return ggml_view_1d(c, mb, dm, (size_t)j * dm * ggml_element_size(mb)); };
    T* shift_msa = ch(0), *scale_msa = ch(1), *gate_msa = ch(2);
    T* shift_mlp = ch(3), *scale_mlp = ch(4), *gate_mlp = ch(5);

    T* hh = layernorm(c, h, p.ln_eps);
    hh = modulate(c, hh, scale_msa, shift_msa);
    hh = self_attn(c, m, b + ".self_attn", hh, cos, sin, p, self_mask, kv, ref);
    dbg("blk0_msa", hh);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_msa));

    hh = layernorm(c, h, p.ln_eps, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
    if (p.proj_mode) {
        // ProjectAttention: cross_attn_block(h, global_tokens) + proj_linear(view_aligned).
        // The sum REPLACES the cross-attention output as the residual branch (both the dense
        // and the sparse Pixal3D modules do exactly this), so the add below is unchanged.
        hh = cross_attn(c, m, b + ".cross_attn.cross_attn_block", hh, cond, p, cross_mask);
        hh = ggml_add(c, hh, lin(c, m, b + ".cross_attn.proj_linear", proj));
    } else {
        hh = cross_attn(c, m, b + ".cross_attn", hh, cond, p, cross_mask);
    }
    dbg("blk0_cross", hh);
    h = ggml_add(c, h, hh);

    hh = layernorm(c, h, p.ln_eps);
    hh = modulate(c, hh, scale_mlp, shift_mlp);
    hh = lin(c, m, b + ".mlp.mlp.0", hh);
    hh = ggml_gelu(c, hh);                                      // GELU(approximate=tanh)
    hh = lin(c, m, b + ".mlp.mlp.2", hh);
    dbg("blk0_mlp", hh);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_mlp));
    return h;
}

ggml_tensor* build_dit_dense(ggml_context* c, const Model& m, const DiTParams& p,
                             T* h0, T* tfreq, T* cond, T* proj, T* cos, T* sin,
                             std::map<std::string, T*>* inter, const DiTReference* ref) {
    g_cast_f32 = p.cast_f32;
    if (p.proj_mode && !proj) throw std::runtime_error("build_dit_dense: proj mode needs a proj input");
    auto keep = [&](const char* n, T* t) { if (inter) (*inter)[n] = t; ggml_set_name(t, n); return t; };

    T* h = lin(c, m, "input_layer", h0);                       // [d_model, L]
    keep("after_input_layer", h);

    T* te = lin(c, m, "t_embedder.mlp.0", tfreq);
    te = ggml_silu(c, te);
    te = lin(c, m, "t_embedder.mlp.2", te);                    // [d_model]
    T* mod = lin(c, m, "adaLN_modulation.1", ggml_silu(c, te));// [6*d_model]
    keep("t_emb_mod", mod);

    // FlashAttention padding masks used to be built once at full [Lk_pad,Lq_pad] size.
    // That becomes a 2.75 GB single tensor at 37,017 tokens. sdpa() now creates an identical
    // mask per QUERY CHUNK, so there is deliberately no full-flow mask tensor here.
    T* src = ref ? lin(c, m, "input_layer", ref->latent) : nullptr;
    for (int i = 0; i < p.n_blocks; ++i) {
        LayerKV kv{};
        if (ref) src = block(c, m, i, src, mod, ref->cond, nullptr, ref->cos, ref->sin,
                             p, nullptr, nullptr, nullptr, &kv);
        h = block(c, m, i, h, mod, cond, proj, cos, sin, p, inter, nullptr, nullptr,
                  ref ? &kv : nullptr, ref);
        if (i == 0) keep("after_block0", h);
        if (i == 1) keep("after_block1", h);
        if (i == p.n_blocks - 1) keep("after_block29", h);
    }
    h = layernorm(c, h, p.final_ln_eps);
    keep("prefinal", h);
    h = lin(c, m, "out_layer", h);                             // [out_ch, L]
    keep("output", h);
    return h;
}

} // namespace trellis
