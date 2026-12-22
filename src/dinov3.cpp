#include "dinov3.h"
#include "trellis_args.h"
#include "trellis_model.h"
#include "trellis_debug.h"
#include "trellis_sched.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cmath>
#include <string>
#include <stdexcept>
#include <vector>

namespace trellis {
using T = ggml_tensor;

static T* lin(ggml_context* c, const Model& m, const std::string& p, T* x) {
    T* y = ggml_mul_mat(c, m.get(p + ".weight"), x);
    if (T* b = m.try_get(p + ".bias")) y = ggml_add(c, y, b);
    return y;
}
static T* ln(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}
// half-split (NeoX) rope: x[HD,NH,N], cos/sin[HD,1,N]
static T* rope_half(ggml_context* c, T* x, T* cos, T* sin, int HD) {
    const int64_t H = x->ne[1], N = x->ne[2];
    T* x1 = ggml_cont(c, ggml_view_3d(c, x, HD/2, H, N, x->nb[1], x->nb[2], 0));
    T* x2 = ggml_cont(c, ggml_view_3d(c, x, HD/2, H, N, x->nb[1], x->nb[2], (size_t)(HD/2)*x->nb[0]));
    T* rh = ggml_concat(c, ggml_scale(c, x2, -1.0f), x1, 0);   // [-x2, x1]
    return ggml_add(c, ggml_mul(c, x, cos), ggml_mul(c, rh, sin));
}
static T* build_fa_pad_mask(ggml_context* c, int64_t Lk_real, int64_t Lq) {
    const int64_t KQ = 256;
    const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
    T* sh = ggml_arange(c, 0.5f - (float)Lk_real, (float)Lk_pad - (float)Lk_real + 0.5f, 1.0f);
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);
    T* colh = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    constexpr int64_t KQ_MASK_PAD = 64;
    const int64_t Lq_pad = ((Lq + KQ_MASK_PAD - 1) / KQ_MASK_PAD) * KQ_MASK_PAD;
    return ggml_repeat(c, colh, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad));
}
static T* sdpa_dense(ggml_context* c, T* q, T* k, T* v, int D, int HD) {   // q,k,v [HD,NH,N]
    const float scale = 1.0f / std::sqrt((float)HD);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [HD,N,NH]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
    T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, q2), nullptr, scale, 0.0f);
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));   // [N,HD,NH]
    T* o = ggml_mul_mat(c, v2, kq);                         // [HD,N,NH]
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));       // [HD,NH,N]
    return ggml_reshape_2d(c, o, D, o->ne[2]);
}
static T* sdpa_fa(ggml_context* c, T* q, T* k, T* v, int D, int HD, T* mask) {
    const float scale = 1.0f / std::sqrt((float)HD);
    const int64_t KQ = 256;
    auto prep_kv = [&](T* x) {
        T* p = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));   // [HD, N, NH]
        const int64_t pad = (KQ - (p->ne[1] % KQ)) % KQ;
        if (pad) p = ggml_pad(c, p, 0, (int)pad, 0, 0);
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };
    T* qf = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
    if (qf->type != GGML_TYPE_F32) qf = ggml_cast(c, qf, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    constexpr float V_SCALE = 1.0f / 256.0f;
    T* vf = prep_kv(ggml_scale(c, v, V_SCALE));
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, mask, scale, 0.0f, 0.0f);   // [HD, NH, N]
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / V_SCALE);
    return ggml_reshape_2d(c, out, D, out->ne[2]);
}
static T* attn_block(ggml_context* c, const Model& m, const std::string& p, T* x,
                     T* cos, T* sin, int D, int NH, int HD, T* fa_mask) {
    const int64_t N = x->ne[1];
    T* qkv = lin(c, m, p + ".qkv", x);                     // [3*D, N]
    qkv = ggml_reshape_4d(c, qkv, HD, NH, 3, N);
    auto pick = [&](int s){
        return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, qkv, HD, NH, 1, N,
                               qkv->nb[1], qkv->nb[2], qkv->nb[3], (size_t)s*qkv->nb[2])), HD, NH, N);
    };
    T* q = rope_half(c, pick(0), cos, sin, HD);
    T* k = rope_half(c, pick(1), cos, sin, HD);
    T* v = pick(2);
    T* o = fa_mask ? sdpa_fa(c, q, k, v, D, HD, fa_mask) : sdpa_dense(c, q, k, v, D, HD);
    return lin(c, m, p + ".proj", o);
}

static void build_dinov3_rope(int S, int NPREFIX, int HD, std::vector<float>& rcos, std::vector<float>& rsin) {
    const int Hp = S / 16, NP = Hp * Hp, Ntok = NP + NPREFIX;
    rcos.assign((size_t)Ntok * HD, 1.0f);
    rsin.assign((size_t)Ntok * HD, 0.0f);
    const int quarter = HD / 4;   // 16 for HD=64
    std::vector<float> inv(quarter);
    for (int j = 0; j < quarter; ++j) inv[j] = 1.0f / std::pow(100.0f, (float)j / (float)quarter);
    const float TWO_PI = 6.283185307179586f;
    std::vector<float> ang(HD / 2);
    for (int p = 0; p < NP; ++p) {
        int h = p / Hp, w = p % Hp;
        float ch = ((h + 0.5f) / Hp) * 2.0f - 1.0f;
        float cw = ((w + 0.5f) / Hp) * 2.0f - 1.0f;
        for (int j = 0; j < quarter; ++j) {
            ang[j]           = TWO_PI * ch * inv[j];
            ang[quarter + j] = TWO_PI * cw * inv[j];
        }
        size_t base = (size_t)(p + NPREFIX) * HD;
        for (int d = 0; d < HD; ++d) {
            float a = ang[d % (HD / 2)];
            rcos[base + d] = std::cos(a);
            rsin[base + d] = std::sin(a);
        }
    }
}

std::vector<float> dinov3_encode(const Model& m, const std::vector<float>& chw, int S) {
    static constexpr int D = 1024, NH = 16, HD = 64, NPREFIX = 5, NLAYERS = 24;
    const int Hp = S / 16, NP = Hp * Hp, Ntok = NP + NPREFIX;
    std::vector<float> rcos, rsin;
    build_dinov3_rope(S, NPREFIX, HD, rcos, rsin);

    size_t meta = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(16384, false) + (1 << 20);
    ggml_context* c = ggml_init({ meta, nullptr, true });
    T* img  = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1);       ggml_set_input(img);
    T* gcos = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);      ggml_set_input(gcos);
    T* gsin = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);      ggml_set_input(gsin);

    T* pe = ggml_conv_2d(c, m.get("patch_embed.proj.weight"), img, 16, 16, 0, 0, 1, 1);
    pe = ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3));
    pe = ggml_reshape_2d(c, pe, D, NP);
    pe = ggml_add(c, pe, m.get("patch_embed.proj.bias"));
    T* cls = ggml_cast(c, ggml_reshape_2d(c, m.get("cls_token"), D, 1), GGML_TYPE_F32);
    T* reg = ggml_cast(c, ggml_reshape_2d(c, m.get("reg_token"), D, 4), GGML_TYPE_F32);
    T* x = ggml_concat(c, ggml_concat(c, cls, reg, 1), pe, 1);        // [1024, Ntok]

    for (int i = 0; i < NLAYERS; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        T* y = ln(c, x, 1e-5f, m.get(b + ".norm1.weight"), m.get(b + ".norm1.bias"));
        y = attn_block(c, m, b + ".attn", y, gcos, gsin, D, NH, HD, nullptr);
        y = ggml_mul(c, y, m.get(b + ".gamma_1"));
        x = ggml_add(c, x, y);
        y = ln(c, x, 1e-5f, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
        y = lin(c, m, b + ".mlp.fc1", y);
        y = ggml_gelu_erf(c, y);
        y = lin(c, m, b + ".mlp.fc2", y);
        y = ggml_mul(c, y, m.get(b + ".gamma_2"));
        x = ggml_add(c, x, y);
    }
    x = ln(c, x, 1e-5f);                                              // final non-affine LN
    ggml_set_output(x);

    ggml_cgraph* g = ggml_new_graph_custom(c, 16384, false);
    ggml_build_forward_expand(g, x);
    trellis::GraphExec ex(m);
    if (!ex.alloc(g)) throw std::runtime_error("dinov3: alloc failed");
    ggml_backend_tensor_set(img,  chw.data(), 0, chw.size() * 4);
    ggml_backend_tensor_set(gcos, rcos.data(), 0, rcos.size() * 4);
    ggml_backend_tensor_set(gsin, rsin.data(), 0, rsin.size() * 4);
    if (ex.compute(g, "dinov3") != GGML_STATUS_SUCCESS) throw std::runtime_error("dinov3: compute failed");
    std::vector<float> out = tensor_to_f32(x);   // [D, Ntok] ggml -> flat d + D*tok
    ggml_free(c);
    return out;
}

std::vector<float> dinov3_vithplus_encode(const Model& m, const std::vector<float>& chw, int S) {
    static constexpr int D = 1280, NH = 20, HD = 64, NPREFIX = 5, NLAYERS = 32;
    const int Hp = S / 16, NP = Hp * Hp, Ntok = NP + NPREFIX;
    std::vector<float> rcos, rsin;
    build_dinov3_rope(S, NPREFIX, HD, rcos, rsin);

    size_t meta = ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(32768, false) + (1 << 20);
    ggml_context* c = ggml_init({ meta, nullptr, true });
    T* img  = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1);       ggml_set_input(img);
    T* gcos = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);      ggml_set_input(gcos);
    T* gsin = ggml_new_tensor_3d(c, GGML_TYPE_F32, HD, 1, Ntok);      ggml_set_input(gsin);

    // Use FlashAttention for large token counts (1024/1536) unless --no-fa is set.
    T* fa_mask = (!g_no_fa && Ntok > 1029) ? build_fa_pad_mask(c, Ntok, Ntok) : nullptr;

    T* pe = ggml_conv_2d(c, m.get("patch_embed.proj.weight"), img, 16, 16, 0, 0, 1, 1);
    pe = ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3));
    pe = ggml_reshape_2d(c, pe, D, NP);
    pe = ggml_add(c, pe, m.get("patch_embed.proj.bias"));
    T* cls = ggml_cast(c, ggml_reshape_2d(c, m.get("cls_token"), D, 1), GGML_TYPE_F32);
    T* reg = ggml_cast(c, ggml_reshape_2d(c, m.get("reg_token"), D, 4), GGML_TYPE_F32);
    T* x = ggml_concat(c, ggml_concat(c, cls, reg, 1), pe, 1);        // [1280, Ntok]

    T* nw = m.get("norm.weight");
    T* nb = m.get("norm.bias");
    std::vector<T*> taps;
    taps.reserve(4);
    for (int i = 0; i < NLAYERS; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        T* y = ln(c, x, 1e-5f, m.get(b + ".norm1.weight"), m.get(b + ".norm1.bias"));
        y = attn_block(c, m, b + ".attn", y, gcos, gsin, D, NH, HD, fa_mask);
        y = ggml_mul(c, y, m.get(b + ".gamma_1"));
        x = ggml_add(c, x, y);

        y = ln(c, x, 1e-5f, m.get(b + ".norm2.weight"), m.get(b + ".norm2.bias"));
        // SwiGLU MLP: silu(fc1_g(y)) * fc1_x(y) -> fc2
        T* g = ggml_silu(c, lin(c, m, b + ".mlp.fc1_g", y));
        T* v = lin(c, m, b + ".mlp.fc1_x", y);
        y = lin(c, m, b + ".mlp.fc2", ggml_mul(c, g, v));
        y = ggml_mul(c, y, m.get(b + ".gamma_2"));
        x = ggml_add(c, x, y);

        const int depth = i + 1;   // 1-indexed: tap layers 4, 8, 16, 32
        if (depth == 4 || depth == 8 || depth == 16 || depth == 32) {
            taps.push_back(ln(c, x, 1e-5f, nw, nb));
        }
    }
    // Concatenate the 4 [1280, Ntok] feature maps along channel dim ne[0] -> [5120, Ntok].
    T* out_t = ggml_concat(c, ggml_concat(c, taps[0], taps[1], 0),
                              ggml_concat(c, taps[2], taps[3], 0), 0);
    ggml_set_output(out_t);

    ggml_cgraph* g = ggml_new_graph_custom(c, 32768, false);
    ggml_build_forward_expand(g, out_t);
    trellis::GraphExec ex(m);
    if (!ex.alloc(g)) throw std::runtime_error("dinov3_vithplus: alloc failed");
    ggml_backend_tensor_set(img,  chw.data(), 0, chw.size() * 4);
    ggml_backend_tensor_set(gcos, rcos.data(), 0, rcos.size() * 4);
    ggml_backend_tensor_set(gsin, rsin.data(), 0, rsin.size() * 4);
    if (ex.compute(g, "dinov3_vithplus") != GGML_STATUS_SUCCESS)
        throw std::runtime_error("dinov3_vithplus: compute failed");
    std::vector<float> out = tensor_to_f32(out_t);   // [5120, Ntok]
    ggml_free(c);
    return out;
}

} // namespace trellis
