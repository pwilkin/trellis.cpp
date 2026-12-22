// Direct3D-V3 SparseDiT + PixelAttentionDecoder + x0-prediction sampler (native GGML).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace trellis {
struct Model;

struct D3DParams {
    int   resolution          = 512;
    float mc_threshold        = 0.1f;
    int   image_size          = 512;
    int   in_channels         = 1;
    int   hidden_size         = 1536;
    int   context_dim         = 5120;
    int   depth               = 22;    // 17 in v1.0, 22 in v1.1
    int   num_heads           = 16;
    int   patch_size          = 8;
    int   decoder_hidden_size = 4;     // 8 in v1.0, 4 in v1.1
    int   num_decoder_blocks  = 2;
    int   window_size         = 32;
    int   shift_window        = 16;
    float time_factor         = 1000.0f;
    int   steps               = 15;
    float guidance_scale      = 4.0f;
    float cfg_low             = 0.1f;
    float cfg_high            = 0.9f;
    float clamp_min           = -1.0f;
    float clamp_max           = 1.0f;
    bool  cast_f32            = false;
};

// Parse D3DParams from a Direct3D-V3 GGUF's embedded `trellis.config_json` (with fallback defaults).
D3DParams parse_d3d_config(const Model& m);

// Precomputed 3D window partition for Direct3D-V3 sparse self-attention.
struct D3DWindowPartition {
    std::vector<int32_t> fwd;      // [N] sorted token indices
    std::vector<int32_t> bwd;      // [N] inverse permutation
    std::vector<int32_t> starts;   // [n_win] start offset in sorted order
    std::vector<int32_t> lens;     // [n_win] token count per non-empty window
};

D3DWindowPartition d3d_window_partition(const std::vector<std::array<int, 3>>& coords,
                                        int window_size, int shift_window);

// Direct3D-V3 single-stage SparseDiT + PixelAttentionDecoder forward pass.
//   x_in: [patch_size^3 * N] patch-major noisy SDF latents
//   t   : scalar timestep in [0, 1] (multiplied internally by p.time_factor)
//   cond: [context_dim * Lc] channel-major DINOv3 ViT-H/16+ features
// Returns predicted x0 SDF [patch_size^3 * N] clamped to [-1, 1].
class D3DRunner {
public:
    D3DRunner(const Model& m, const D3DParams& p,
              const std::vector<std::array<int, 3>>& coords, int n_cond);
    ~D3DRunner();

    std::vector<float> forward(const std::vector<float>& x_in, float t, const float* cond);
    int N() const { return N_; }

private:
    const Model& m_;
    D3DParams p_;
    int N_ = 0, Lc_ = 0;
    D3DWindowPartition win0_, win1_;
    std::vector<float> rcos_, rsin_;   // [N * (head_dim/2)]

    std::vector<float> run_t_embed(float t_scaled);
    std::vector<float> run_x_embed(const std::vector<float>& x_in);
    std::vector<float> run_block(int layer, const std::vector<float>& s_in,
                                 const std::vector<float>* skip_in,
                                 const std::vector<float>& t_emb, const float* cond);
    std::vector<float> run_windowed_attn_only(const std::string& pre, const std::vector<float>& compact);
    std::vector<float> run_decoder(const std::vector<float>& x_raw, const std::vector<float>& s);
};

// Direct3D-V3 x0-prediction diffusion sampler (matching direct3d/schedulers/x0_prediction_sampler.py).
// Returns predicted sparse SDF [patch_size^3 * N].
std::vector<float> d3d_sample_x0(D3DRunner& runner, const D3DParams& p,
                                 const float* cond, const float* uncond,
                                 uint32_t seed);

} // namespace trellis
