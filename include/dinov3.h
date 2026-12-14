// DINOv3 image conditioners:
//   - ViT-L/16  (TRELLIS.2)   -> [Ntok * 1024]
//   - ViT-H/16+ (Direct3D-V3) -> [Ntok * 5120] (concat of normalized layers 4, 8, 16, 32)
#pragma once
#include <vector>

namespace trellis {
struct Model;

// chw: preprocessed image, torch [3,S,S] memory (== ggml [S,S,3,1]); S = 512 (or 1024).
// Returns conditioning tokens [Ntok * 1024], Ntok = (S/16)^2 + 5 (cls + 4 reg + patches),
// channel-major per token (ggml [1024, Ntok] read out as token-major [Ntok,1024]).
std::vector<float> dinov3_encode(const Model& m, const std::vector<float>& chw, int S);

// DINOv3 ViT-H/16+ (dim=1280, 32 layers, 20 heads, SwiGLU) for Direct3D-V3.
// Concatenates affine-normed outputs of blocks {4, 8, 16, 32} -> [Ntok * 5120] channel-major
// (ggml [5120, Ntok]). S = 512, 1024, or 1536.
std::vector<float> dinov3_vithplus_encode(const Model& m, const std::vector<float>& chw, int S);

} // namespace trellis
