#include "direct3d_dit.h"
#include "trellis_args.h"
#include "trellis_model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis {

using T = ggml_tensor;

namespace {

static bool find_json_number(const std::string& s, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    char* endp = nullptr;
    double v = std::strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) return false;
    out = v;
    return true;
}

static bool find_json_pair(const std::string& s, const std::string& key, float& a, float& b) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    char* endp = nullptr;
    double v0 = std::strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) return false;
    size_t comma = s.find(',', (size_t)(endp - s.c_str()));
    if (comma == std::string::npos) return false;
    double v1 = std::strtod(s.c_str() + comma + 1, &endp);
    if (endp == s.c_str() + comma + 1) return false;
    a = (float)v0; b = (float)v1;
    return true;
}

static T* lin(ggml_context* c, const Model& m, const std::string& pre, T* x, bool cast_f32) {
    T* w = m.get(pre + ".weight");
    if (cast_f32 && w->type == GGML_TYPE_F16) w = ggml_cast(c, w, GGML_TYPE_F32);
    T* y = ggml_mul_mat(c, w, x);
    if (T* b = m.try_get(pre + ".bias")) y = ggml_add(c, y, b);
    return y;
}

static T* layernorm(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

static T* rms_norm_w(ggml_context* c, T* x, T* w, float eps) {
    x = ggml_rms_norm(c, x, eps);
    if (w) {
        if (w->type != GGML_TYPE_F32) w = ggml_cast(c, w, GGML_TYPE_F32);
        x = ggml_mul(c, x, w);
    }
    return x;
}

static T* modulate(ggml_context* c, T* x, T* scale, T* shift) {
    return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
}

// Interleaved-pair 3D RoPE: x [hd, nh, L], cos/sin [1, hd/2, 1, L].
static T* apply_rope_3d(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t hd = x->ne[0], nh = x->ne[1], L = x->ne[2];
    const int64_t half = hd / 2;
    T* x5 = ggml_reshape_4d(c, x, 2, half, nh, L);
    T* x0 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], 0));
    T* x1 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], x5->nb[0]));
    T* ev = ggml_sub(c, ggml_mul(c, x0, cos), ggml_mul(c, x1, sin));
    T* od = ggml_add(c, ggml_mul(c, x1, cos), ggml_mul(c, x0, sin));
    T* ce = ggml_cast(c, ggml_arange(c, 0.0f, (float)hd, 2.0f), GGML_TYPE_I32);
    T* co = ggml_cast(c, ggml_arange(c, 1.0f, (float)hd, 2.0f), GGML_TYPE_I32);
    T* out = ggml_scale(c, ggml_reshape_4d(c, x, 1, hd, nh, L), 0.0f);
    out = ggml_set_rows(c, out, ev, ce);
    out = ggml_set_rows(c, out, od, co);
    return ggml_reshape_3d(c, out, hd, nh, L);
}

static T* build_pad_mask(ggml_context* c, int64_t Lk_real, int64_t Lq) {
    const int64_t KQ = 256;
    const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
    if (Lk_pad == Lk_real) return nullptr;
    T* sh = ggml_arange(c, 0.5f - (float)Lk_real, (float)Lk_pad - (float)Lk_real + 0.5f, 1.0f);
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);
    T* colh = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    constexpr int64_t KQ_MASK_PAD = 64;
    const int64_t Lq_pad = ((Lq + KQ_MASK_PAD - 1) / KQ_MASK_PAD) * KQ_MASK_PAD;
    return ggml_repeat(c, colh, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad));
}

// SDPA for q:[hd, Lq, nh], k:[hd, Lk, nh], v:[hd, Lk, nh] -> [hd * nh, Lq].
static T* sdpa_permuted(ggml_context* c, T* q, T* k, T* v) {
    const int64_t hd = q->ne[0], Lq = q->ne[1], nh = q->ne[2], Lk = k->ne[1];
    const float scale = 1.0f / std::sqrt((float)hd);

    // For tiny windows (< 256 keys) or when --no-fa is set, exact SDPA avoids FA padding issues.
    if (g_no_fa || Lk < 256) {
        T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));   // [Lk, hd, nh]
        const int64_t per_q = Lk * nh * 4;
        constexpr int64_t kBudget = 512ll * 1024 * 1024;
        int64_t nq = std::max<int64_t>(1, kBudget / std::max<int64_t>(per_q, 1));
        if (nq * 32 < Lq) nq = (Lq + 31) / 32;
        if (nq >= Lq) nq = Lq;
        T* out = nullptr;
        for (int64_t q0 = 0; q0 < Lq; q0 += nq) {
            const int64_t n = std::min(nq, Lq - q0);
            T* qc = (n == Lq) ? q : ggml_cont(c, ggml_view_3d(c, q, hd, n, nh,
                                    q->nb[1], q->nb[2], (size_t)q0 * q->nb[1]));
            T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, qc), nullptr, scale, 0.0f);
            T* kqv = ggml_mul_mat(c, v2, kq);                       // [hd, n, nh]
            kqv = ggml_cont(c, ggml_permute(c, kqv, 0, 2, 1, 3));   // [hd, nh, n]
            T* o = ggml_reshape_2d(c, kqv, hd * nh, n);
            out = out ? ggml_concat(c, out, o, 1) : o;
        }
        return out;
    }

    const int64_t KQ = 256;
    auto prep_kv = [&](T* x) {
        const int64_t pad = (KQ - (x->ne[1] % KQ)) % KQ;
        T* p = pad ? ggml_pad(c, x, 0, (int)pad, 0, 0) : x;
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };
    T* qf = q->type == GGML_TYPE_F32 ? q : ggml_cast(c, q, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    constexpr float V_SCALE = 1.0f / 256.0f;
    T* vf = prep_kv(ggml_scale(c, v, V_SCALE));
    T* mask = build_pad_mask(c, Lk, Lq);
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, mask, scale, 0.0f, 0.0f);   // [hd, nh, Lq]
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / V_SCALE);
    return ggml_reshape_2d(c, out, hd * nh, Lq);
}

// Run windowed self-attention on half-head slice q,k,v [hd, nh_half, N] using partition `win`.
// Returns [hd * nh_half, N] in original token order.
static T* windowed_half_attn(ggml_context* c, T* q_h, T* k_h, T* v_h,
                             T* g_fwd, T* g_bwd, const D3DWindowPartition& win,
                             std::vector<T*>& roots) {
    const int64_t hd = q_h->ne[0], nh = q_h->ne[1], N = q_h->ne[2];
    const int64_t D = hd * nh;

    // Gather tokens into window-sorted order via [D, N] get_rows, then permute to [hd, N, nh].
    auto sort_perm = [&](T* x) {
        T* s = ggml_get_rows(c, ggml_reshape_2d(c, x, D, N), g_fwd);   // [D, N]
        T* r = ggml_reshape_3d(c, s, hd, nh, N);
        return ggml_cont(c, ggml_permute(c, r, 0, 2, 1, 3));           // [hd, N, nh]
    };
    T* qs = sort_perm(q_h);
    T* ks = sort_perm(k_h);
    T* vs = sort_perm(v_h);

    const size_t nwin = win.lens.size();
    T* out_sorted = nullptr;
    if (nwin == 1) {
        out_sorted = sdpa_permuted(c, qs, ks, vs);
    } else {
        for (size_t w = 0; w < nwin; ++w) {
            const int64_t st = win.starts[w];
            const int64_t ln = win.lens[w];
            T* qw = ggml_cont(c, ggml_view_3d(c, qs, hd, ln, nh, qs->nb[1], qs->nb[2], (size_t)st * qs->nb[1]));
            T* kw = ggml_cont(c, ggml_view_3d(c, ks, hd, ln, nh, ks->nb[1], ks->nb[2], (size_t)st * ks->nb[1]));
            T* vw = ggml_cont(c, ggml_view_3d(c, vs, hd, ln, nh, vs->nb[1], vs->nb[2], (size_t)st * vs->nb[1]));
            T* ow = sdpa_permuted(c, qw, kw, vw);   // [D, ln]
            if (!out_sorted) {
                out_sorted = ggml_pad(c, ow, 0, (int)(N - ln), 0, 0);   // [D, N]
            } else {
                roots.push_back(ggml_cpy(c, ow, ggml_view_2d(c, out_sorted, D, ln,
                                                             out_sorted->nb[1], (size_t)st * out_sorted->nb[1])));
            }
        }
    }
    return ggml_get_rows(c, out_sorted, g_bwd);   // [D, N] in original token order
}

// Split-window self-attention (Direct3D-V3 Attention): RoPE -> QK RMSNorm -> 2 window halves -> out_proj.
static T* d3d_self_attn(ggml_context* c, const Model& m, const std::string& pre, T* h,
                        T* gcos, T* gsin, T* gfwd0, T* gbwd0, const D3DWindowPartition& win0,
                        T* gfwd1, T* gbwd1, const D3DWindowPartition& win1,
                        const D3DParams& p, std::vector<T*>& roots) {
    const int nh = p.num_heads;
    const int hd = p.hidden_size / nh;
    const int half_nh = nh / 2;
    const int64_t N = h->ne[1];

    T* q = ggml_reshape_3d(c, lin(c, m, pre + ".to_q", h, p.cast_f32), hd, nh, N);
    T* k = ggml_reshape_3d(c, lin(c, m, pre + ".to_k", h, p.cast_f32), hd, nh, N);
    T* v = ggml_reshape_3d(c, lin(c, m, pre + ".to_v", h, p.cast_f32), hd, nh, N);

    // Direct3D-V3 applies 3D RoPE BEFORE QK RMSNorm.
    q = apply_rope_3d(c, q, gcos, gsin);
    k = apply_rope_3d(c, k, gcos, gsin);
    q = rms_norm_w(c, q, m.try_get(pre + ".q_norm.weight"), 1e-6f);
    k = rms_norm_w(c, k, m.try_get(pre + ".k_norm.weight"), 1e-6f);

    auto slice_heads = [&](T* x, int h0) {
        return ggml_cont(c, ggml_view_3d(c, x, hd, half_nh, N,
                                         x->nb[1], x->nb[2], (size_t)h0 * x->nb[1]));
    };
    T* o0 = windowed_half_attn(c, slice_heads(q, 0), slice_heads(k, 0), slice_heads(v, 0),
                               gfwd0, gbwd0, win0, roots);
    T* o1 = windowed_half_attn(c, slice_heads(q, half_nh), slice_heads(k, half_nh), slice_heads(v, half_nh),
                               gfwd1, gbwd1, win1, roots);
    T* o = ggml_concat(c, o0, o1, 0);   // [hidden_size, N]
    return lin(c, m, pre + ".out_proj", o, p.cast_f32);
}

static T* d3d_cross_attn(ggml_context* c, const Model& m, const std::string& pre,
                         T* h, T* cond, const D3DParams& p) {
    const int nh = p.num_heads;
    const int hd = p.hidden_size / nh;
    const int64_t N = h->ne[1], Lc = cond->ne[1];
    T* q = ggml_reshape_3d(c, lin(c, m, pre + ".to_q", h, p.cast_f32), hd, nh, N);
    T* k = ggml_reshape_3d(c, lin(c, m, pre + ".to_k", cond, p.cast_f32), hd, nh, Lc);
    T* v = ggml_reshape_3d(c, lin(c, m, pre + ".to_v", cond, p.cast_f32), hd, nh, Lc);
    q = rms_norm_w(c, q, m.try_get(pre + ".q_norm.weight"), 1e-6f);
    k = rms_norm_w(c, k, m.try_get(pre + ".k_norm.weight"), 1e-6f);
    T* qp = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
    T* kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
    T* vp = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
    T* o = sdpa_permuted(c, qp, kp, vp);   // [hidden_size, N]
    return lin(c, m, pre + ".out_proj", o, p.cast_f32);
}

static std::vector<float> run_graph(const Model& m, ggml_context* c, T* out,
                                    const std::vector<std::pair<T*, const void*>>& inputs,
                                    const std::vector<T*>& roots = {},
                                    size_t max_nodes = 16384) {
    ggml_set_output(out);
    ggml_cgraph* g = ggml_new_graph_custom(c, max_nodes, false);
    for (T* r : roots) ggml_build_forward_expand(g, r);
    ggml_build_forward_expand(g, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    if (!ggml_gallocr_alloc_graph(alloc, g)) {
        ggml_gallocr_free(alloc);
        throw std::runtime_error("d3d: graph alloc failed");
    }
    for (const auto& kv : inputs) {
        ggml_backend_tensor_set(kv.first, kv.second, 0, ggml_nbytes(kv.first));
    }
    // This path calls the backend directly instead of compute_graph(), so run the
    // --cpu-repack guard here too.
    if (!check_repacked_weight_uses(g) ||
        ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(alloc);
        throw std::runtime_error("d3d: graph compute failed");
    }
    std::vector<float> res = tensor_to_f32(out);
    ggml_gallocr_free(alloc);
    return res;
}

static ggml_context* make_ctx(size_t max_nodes = 16384) {
    size_t meta = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (1 << 20);
    return ggml_init({ meta, nullptr, true });
}

// IEEE-754 F32 <-> F16 host compression for skip-connection stack (cuts host RAM in half).
static std::vector<ggml_fp16_t> f32_to_f16_vec(const std::vector<float>& v) {
    std::vector<ggml_fp16_t> out(v.size());
    ggml_fp32_to_fp16_row(v.data(), out.data(), (int64_t)v.size());
    return out;
}
static std::vector<float> f16_to_f32_vec(const std::vector<ggml_fp16_t>& v) {
    std::vector<float> out(v.size());
    ggml_fp16_to_fp32_row(v.data(), out.data(), (int64_t)v.size());
    return out;
}

} // namespace

D3DParams parse_d3d_config(const Model& m) {
    D3DParams p;
    const std::string& s = m.config_json;
    double v = 0;
    if (find_json_number(s, "resolution", v)) p.resolution = (int)v;
    if (find_json_number(s, "mc_threshold", v)) p.mc_threshold = (float)v;
    if (find_json_number(s, "image_size", v)) p.image_size = (int)v;
    if (find_json_number(s, "in_channels", v)) p.in_channels = (int)v;
    if (find_json_number(s, "hidden_size", v)) p.hidden_size = (int)v;
    if (find_json_number(s, "context_dim", v)) p.context_dim = (int)v;
    if (find_json_number(s, "depth", v)) p.depth = (int)v;
    if (find_json_number(s, "num_heads", v)) p.num_heads = (int)v;
    if (find_json_number(s, "patch_size", v)) p.patch_size = (int)v;
    if (find_json_number(s, "decoder_hidden_size", v)) p.decoder_hidden_size = (int)v;
    if (find_json_number(s, "num_decoder_blocks", v)) p.num_decoder_blocks = (int)v;
    if (find_json_number(s, "window_size", v)) p.window_size = (int)v;
    if (find_json_number(s, "shift_window", v)) p.shift_window = (int)v;
    if (find_json_number(s, "time_factor", v)) p.time_factor = (float)v;
    if (find_json_number(s, "steps", v)) p.steps = (int)v;
    if (find_json_number(s, "guidance_scale", v)) p.guidance_scale = (float)v;
    find_json_pair(s, "cfg_interval", p.cfg_low, p.cfg_high);
    find_json_pair(s, "clamp_range", p.clamp_min, p.clamp_max);

    // Infer depth / decoder_hidden_size from tensors if config_json was missing.
    if (s.empty()) {
        int d = 0;
        while (m.has("blocks." + std::to_string(d) + ".norm1.weight")) ++d;
        if (d > 0) p.depth = d;
        if (T* ip = m.try_get("decoder.input_proj.weight")) p.decoder_hidden_size = (int)ip->ne[1];
    }
    return p;
}

D3DWindowPartition d3d_window_partition(const std::vector<std::array<int, 3>>& coords,
                                        int window_size, int shift_window) {
    const int N = (int)coords.size();
    D3DWindowPartition wp;
    wp.fwd.resize(N);
    wp.bwd.resize(N);
    if (N == 0) return wp;

    int max_c[3] = { 0, 0, 0 };
    for (int i = 0; i < N; ++i)
        for (int a = 0; a < 3; ++a)
            max_c[a] = std::max(max_c[a], coords[i][a] + shift_window);

    int nw[3];
    for (int a = 0; a < 3; ++a) nw[a] = (max_c[a] + window_size) / window_size;
    const int64_t off0 = (int64_t)nw[1] * nw[2];
    const int64_t off1 = (int64_t)nw[2];

    std::vector<std::pair<int64_t, int32_t>> keys(N);
    for (int i = 0; i < N; ++i) {
        int wx = (coords[i][0] + shift_window) / window_size;
        int wy = (coords[i][1] + shift_window) / window_size;
        int wz = (coords[i][2] + shift_window) / window_size;
        keys[i] = { wx * off0 + wy * off1 + wz, (int32_t)i };
    }
    std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    for (int i = 0; i < N; ++i) {
        wp.fwd[i] = keys[i].second;
        wp.bwd[keys[i].second] = (int32_t)i;
    }
    for (int i = 0; i < N; ) {
        int j = i + 1;
        while (j < N && keys[j].first == keys[i].first) ++j;
        wp.starts.push_back(i);
        wp.lens.push_back(j - i);
        i = j;
    }
    return wp;
}

D3DRunner::D3DRunner(const Model& m, const D3DParams& p,
                     const std::vector<std::array<int, 3>>& coords, int n_cond)
    : m_(m), p_(p), N_((int)coords.size()), Lc_(n_cond) {
    win0_ = d3d_window_partition(coords, p_.window_size, 0);
    win1_ = d3d_window_partition(coords, p_.window_size, p_.shift_window);

    // Precompute 3D interleaved-pair RoPE tables [N * (head_dim / 2)].
    const int hd = p_.hidden_size / p_.num_heads;
    const int half = hd / 2;
    const int fd = half / 3;
    std::vector<float> freqs(fd);
    for (int j = 0; j < fd; ++j) freqs[j] = 1.0f / std::pow(10000.0f, (float)j / (float)fd);
    rcos_.assign((size_t)N_ * half, 1.0f);
    rsin_.assign((size_t)N_ * half, 0.0f);
    for (int i = 0; i < N_; ++i) {
        int cx = coords[i][0], cy = coords[i][1], cz = coords[i][2];
        for (int pp = 0; pp < 3 * fd; ++pp) {
            float ang = (pp < fd) ? (cx * freqs[pp])
                      : (pp < 2 * fd) ? (cy * freqs[pp - fd])
                      : (cz * freqs[pp - 2 * fd]);
            rcos_[(size_t)i * half + pp] = std::cos(ang);
            rsin_[(size_t)i * half + pp] = std::sin(ang);
        }
    }
}

D3DRunner::~D3DRunner() = default;

std::vector<float> D3DRunner::run_t_embed(float t_scaled) {
    const int D = p_.hidden_size;
    const int half = D / 2;
    std::vector<float> tf(D);
    // Direct3D-V3 Timesteps: [sin, cos] order (opposite of TRELLIS.2's [cos, sin]).
    for (int j = 0; j < half; ++j) {
        float freq = std::exp(-std::log(10000.0f) * (float)j / (float)half);
        float a = t_scaled * freq;
        tf[j]        = std::sin(a);
        tf[half + j] = std::cos(a);
    }
    ggml_context* c = make_ctx(512);
    T* gt = ggml_new_tensor_1d(c, GGML_TYPE_F32, D); ggml_set_input(gt);
    T* y = lin(c, m_, "t_embedder.mlp.0", gt, p_.cast_f32);
    y = ggml_gelu_erf(c, y);
    y = lin(c, m_, "t_embedder.mlp.2", y, p_.cast_f32);
    auto out = run_graph(m_, c, y, { { gt, tf.data() } }, {}, 512);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_x_embed(const std::vector<float>& x_in) {
    const int P3 = p_.patch_size * p_.patch_size * p_.patch_size * p_.in_channels;
    ggml_context* c = make_ctx(512);
    T* gx = ggml_new_tensor_2d(c, GGML_TYPE_F32, P3, N_); ggml_set_input(gx);
    T* y = lin(c, m_, "x_embedder", gx, p_.cast_f32);
    auto out = run_graph(m_, c, y, { { gx, x_in.data() } }, {}, 512);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_block(int layer, const std::vector<float>& s_in,
                                        const std::vector<float>* skip_in,
                                        const std::vector<float>& t_emb, const float* cond) {
    const std::string b = "blocks." + std::to_string(layer);
    const int D = p_.hidden_size;
    const int hd = D / p_.num_heads;
    const int half = hd / 2;

    ggml_context* c = make_ctx(8192);
    T* gh    = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_);               ggml_set_input(gh);
    T* gt    = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);                   ggml_set_input(gt);
    T* gcond = ggml_new_tensor_2d(c, GGML_TYPE_F32, p_.context_dim, Lc_); ggml_set_input(gcond);
    T* gcos  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_);      ggml_set_input(gcos);
    T* gsin  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_);      ggml_set_input(gsin);
    T* gfwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gfwd0);
    T* gbwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gbwd0);
    T* gfwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gfwd1);
    T* gbwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gbwd1);

    std::vector<std::pair<T*, const void*>> ins = {
        { gh, s_in.data() }, { gt, t_emb.data() }, { gcond, cond },
        { gcos, rcos_.data() }, { gsin, rsin_.data() },
        { gfwd0, win0_.fwd.data() }, { gbwd0, win0_.bwd.data() },
        { gfwd1, win1_.fwd.data() }, { gbwd1, win1_.bwd.data() },
    };

    T* h = gh;
    if (skip_in) {
        T* gsk = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_); ggml_set_input(gsk);
        ins.push_back({ gsk, skip_in->data() });
        // torch.cat([skip_value, x], dim=-1) -> skip first, current second.
        h = ggml_concat(c, gsk, h, 0);   // [2*D, N]
        h = lin(c, m_, b + ".skip_linear", h, p_.cast_f32);
        h = layernorm(c, h, 1e-6f, m_.get(b + ".skip_norm.weight"), m_.get(b + ".skip_norm.bias"));
    }

    T* mb = lin(c, m_, b + ".adaLN_modulation.1", ggml_silu(c, gt), p_.cast_f32);   // [6*D]
    auto ch = [&](int j) { return ggml_view_1d(c, mb, D, (size_t)j * D * ggml_element_size(mb)); };
    T* shift_msa = ch(0), *scale_msa = ch(1), *gate_msa = ch(2);
    T* shift_mlp = ch(3), *scale_mlp = ch(4), *gate_mlp = ch(5);

    std::vector<T*> roots;
    T* hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm1.weight"), m_.get(b + ".norm1.bias"));
    hh = modulate(c, hh, scale_msa, shift_msa);
    hh = d3d_self_attn(c, m_, b + ".attn1", hh, gcos, gsin, gfwd0, gbwd0, win0_, gfwd1, gbwd1, win1_, p_, roots);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_msa));

    hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm2.weight"), m_.get(b + ".norm2.bias"));
    hh = d3d_cross_attn(c, m_, b + ".attn2", hh, gcond, p_);
    h = ggml_add(c, h, hh);

    hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm3.weight"), m_.get(b + ".norm3.bias"));
    hh = modulate(c, hh, scale_mlp, shift_mlp);
    hh = lin(c, m_, b + ".mlp.fc1", hh, p_.cast_f32);
    hh = ggml_gelu_erf(c, hh);
    hh = lin(c, m_, b + ".mlp.fc2", hh, p_.cast_f32);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_mlp));

    auto out = run_graph(m_, c, h, ins, roots, 8192);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_windowed_attn_only(const std::string& pre, const std::vector<float>& compact) {
    const int D = p_.hidden_size;
    const int hd = D / p_.num_heads;
    const int half = hd / 2;

    ggml_context* c = make_ctx(8192);
    T* gx    = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_);          ggml_set_input(gx);
    T* gcos  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gcos);
    T* gsin  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gsin);
    T* gfwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gfwd0);
    T* gbwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gbwd0);
    T* gfwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gfwd1);
    T* gbwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gbwd1);

    std::vector<T*> roots;
    T* y = d3d_self_attn(c, m_, pre, gx, gcos, gsin, gfwd0, gbwd0, win0_, gfwd1, gbwd1, win1_, p_, roots);
    auto out = run_graph(m_, c, y, {
        { gx, compact.data() }, { gcos, rcos_.data() }, { gsin, rsin_.data() },
        { gfwd0, win0_.fwd.data() }, { gbwd0, win0_.bwd.data() },
        { gfwd1, win1_.fwd.data() }, { gbwd1, win1_.bwd.data() },
    }, roots, 8192);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_decoder(const std::vector<float>& x_raw, const std::vector<float>& s) {
    const int P3 = p_.patch_size * p_.patch_size * p_.patch_size;
    const int C  = p_.decoder_hidden_size;
    const int D  = p_.hidden_size;

    // 1. decoder.input_proj (Linear(1 -> C)) on host: tiny and exact.
    std::vector<float> ip_w = tensor_to_f32(m_.get("decoder.input_proj.weight"));   // [C]
    std::vector<float> ip_b = tensor_to_f32(m_.get("decoder.input_proj.bias"));     // [C]
    std::vector<float> x((size_t)N_ * P3 * C);
    for (size_t i = 0; i < (size_t)N_ * P3; ++i) {
        const float xv = x_raw[i];
        for (int c = 0; c < C; ++c) x[i * C + c] = xv * ip_w[c] + ip_b[c];
    }

    // 2. num_decoder_blocks PixelAttentionBlocks, chunked over tokens.
    constexpr int kChunk = 4096;
    for (int bi = 0; bi < p_.num_decoder_blocks; ++bi) {
        const std::string bp = "decoder.res_blocks." + std::to_string(bi);
        std::vector<float> compact((size_t)N_ * D);

        // Pre-attention chunked loop: norm1 -> adaLN shift/scale -> compact_proj.
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            T* gx = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr); ggml_set_input(gx);
            T* gy = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr);     ggml_set_input(gy);

            T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
            mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
            auto slot = [&](int k) {
                return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                       mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
            };
            T* shift1 = slot(0), *scale1 = slot(1);
            T* xn = layernorm(c, gx, 1e-6f, m_.get(bp + ".norm1.weight"), m_.get(bp + ".norm1.bias"));
            xn = modulate(c, xn, scale1, shift1);
            T* flat = ggml_reshape_2d(c, xn, (int64_t)C * P3, nr);
            T* cmp = lin(c, m_, bp + ".compact_proj", flat, p_.cast_f32);   // [D, nr]

            auto res = run_graph(m_, c, cmp, {
                { gx, x.data() + (size_t)r0 * P3 * C },
                { gy, s.data() + (size_t)r0 * D },
            }, {}, 1024);
            std::copy(res.begin(), res.end(), compact.begin() + (size_t)r0 * D);
            ggml_free(c);
        }

        // Full-sequence windowed self-attention on compact tokens [D, N].
        std::vector<float> attended = run_windowed_attn_only(bp + ".attn1", compact);

        // Post-attention chunked loop: unproj + gate1 + norm2/adaLN + per-voxel MLP + gate2.
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            T* gx = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr); ggml_set_input(gx);
            T* gy = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr);     ggml_set_input(gy);
            T* ga = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr);     ggml_set_input(ga);

            T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
            mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
            auto slot = [&](int k) {
                return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                       mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
            };
            T* gate1 = slot(2), *shift2 = slot(3), *scale2 = slot(4), *gate2 = slot(5);

            T* unp = ggml_reshape_3d(c, lin(c, m_, bp + ".compact_unproj", ga, p_.cast_f32), C, P3, nr);
            T* res = ggml_add(c, gx, ggml_mul(c, gate1, unp));

            T* xn2 = layernorm(c, res, 1e-6f, m_.get(bp + ".norm2.weight"), m_.get(bp + ".norm2.bias"));
            xn2 = modulate(c, xn2, scale2, shift2);
            T* mlp = lin(c, m_, bp + ".mlp.fc1", xn2, p_.cast_f32);
            mlp = ggml_gelu_erf(c, mlp);
            mlp = lin(c, m_, bp + ".mlp.fc2", mlp, p_.cast_f32);
            T* out = ggml_add(c, res, ggml_mul(c, gate2, mlp));

            auto chunk_out = run_graph(m_, c, out, {
                { gx, x.data() + (size_t)r0 * P3 * C },
                { gy, s.data() + (size_t)r0 * D },
                { ga, attended.data() + (size_t)r0 * D },
            }, {}, 1024);
            std::copy(chunk_out.begin(), chunk_out.end(), x.begin() + (size_t)r0 * P3 * C);
            ggml_free(c);
        }
    }

    // 3. DecoderFinalLayer: non-affine LN(eps=1e-6) -> linear(C -> 1) -> clamp[-1, 1] on host.
    std::vector<float> fw = tensor_to_f32(m_.get("decoder.final_layer.linear.weight"));   // [C]
    std::vector<float> fb = tensor_to_f32(m_.get("decoder.final_layer.linear.bias"));     // [1]
    std::vector<float> sdf((size_t)N_ * P3);
    for (size_t i = 0; i < (size_t)N_ * P3; ++i) {
        const float* v = x.data() + i * C;
        float mean = 0.0f;
        for (int c = 0; c < C; ++c) mean += v[c];
        mean /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; ++c) { float d = v[c] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(var / (float)C + 1e-6f);
        float acc = fb[0];
        for (int c = 0; c < C; ++c) acc += ((v[c] - mean) * inv_std) * fw[c];
        sdf[i] = std::clamp(acc, -1.0f, 1.0f);
    }
    return sdf;
}

std::vector<float> D3DRunner::forward(const std::vector<float>& x_in, float t, const float* cond) {
    std::vector<float> t_emb = run_t_embed(t * p_.time_factor);
    std::vector<float> s = run_x_embed(x_in);

    const int half = p_.depth / 2;
    std::vector<std::vector<ggml_fp16_t>> skips;
    skips.reserve(half);
    for (int layer = 0; layer < p_.depth; ++layer) {
        std::vector<float> skip_buf;
        const std::vector<float>* skip_ptr = nullptr;
        if (layer > half) {
            skip_buf = f16_to_f32_vec(skips.back());
            skips.pop_back();
            skip_ptr = &skip_buf;
        }
        s = run_block(layer, s, skip_ptr, t_emb, cond);
        if (layer < half) {
            skips.push_back(f32_to_f16_vec(s));
        }
    }
    return run_decoder(x_in, s);
}

std::vector<float> d3d_sample_x0(D3DRunner& runner, const D3DParams& p,
                                 const float* cond, const float* uncond,
                                 uint32_t seed) {
    const int P3 = p.patch_size * p.patch_size * p.patch_size * p.in_channels;
    const size_t total = (size_t)runner.N() * P3;
    std::mt19937 rng(seed);
    std::normal_distribution<float> randn(0.0f, 1.0f);

    std::vector<float> latents(total);
    for (float& v : latents) v = randn(rng);

    const auto t0 = std::chrono::steady_clock::now();
    int n_fwd = 0;
    for (int i = 0; i < p.steps; ++i) {
        const float t      = (float)i / (float)p.steps;
        const float t_next = (float)(i + 1) / (float)p.steps;
        const bool use_cfg = uncond && p.guidance_scale > 1.0f &&
                             (t < p.cfg_high) && (p.cfg_low == 0.0f || t > p.cfg_low);

        std::vector<float> x_cond = runner.forward(latents, t, cond);
        ++n_fwd;
        std::vector<float> out;
        if (use_cfg) {
            std::vector<float> x_uncond = runner.forward(latents, t, uncond);
            ++n_fwd;
            out.resize(total);
            for (size_t k = 0; k < total; ++k) {
                float v = x_uncond[k] + p.guidance_scale * (x_cond[k] - x_uncond[k]);
                out[k] = std::clamp(v, p.clamp_min, p.clamp_max);
            }
        } else {
            out = std::move(x_cond);
            for (float& v : out) v = std::clamp(v, p.clamp_min, p.clamp_max);
        }

        if (i + 1 < p.steps) {
            for (size_t k = 0; k < total; ++k) {
                latents[k] = out[k] * t_next + (1.0f - t_next) * randn(rng);
            }
        } else {
            latents = std::move(out);
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("      [d3d %d] step %2d/%d  t=%.3f%s  %.1fs\n",
               p.resolution, i + 1, p.steps, t, use_cfg ? " (CFG)" : "", el);
        fflush(stdout);
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("      [d3d %d] %d steps, %d forwards, %.1fs\n", p.resolution, p.steps, n_fwd, el);
    fflush(stdout);
    return latents;
}

} // namespace trellis
