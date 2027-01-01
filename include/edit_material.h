#pragma once
#include "edit_region.h"

namespace trellis {
struct BakedMesh;

// Decoded glTF inputs use their original UVs, not the regenerated atlas.
struct EditImage {
    int width = 0, height = 0;
    int wrap_s = 10497, wrap_t = 10497; // glTF REPEAT
    std::vector<uint8_t> rgb;
};
struct EditMaterial {
    std::vector<float> uv;
    EditImage base, mr;
    float color[3] = {1,1,1};
    float metallic = 1, roughness = 1;
};

struct MaterialSource {
    const Mesh& mesh; // normalized, in the same frame as the target
    const EditMaterial& material;
    EditBox box;
    float width;
};

struct TransferStats {
    size_t protected_pixels = 0, blended = 0, generated = 0;
};

// owner[t] gives the face which actually won the UV bake, or -1 for a gutter.
// Apply before padding. Only the base and metallic-roughness pixels change.
TransferStats transfer_edit_material(BakedMesh& target, const std::vector<int32_t>& owner,
                                     const MaterialSource& source);
} // namespace trellis
