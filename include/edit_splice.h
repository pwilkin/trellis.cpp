#pragma once
#include "edit_material.h"

namespace trellis {

// Only patch is unwrapped. kept indexes the source and still includes its UV seams.
struct EditSplice {
    Mesh patch;
    std::vector<int32_t> kept;
    std::vector<int> rim; // original vertex ids, in patch vertex order
    int bridges = 0;
};

// Operates on a welded scratch patch. Its first rim vertices belong to the
// source and its last bridges faces are the connecting strip. On failure
// discard this candidate. On success both sides of the strip stay fixed.
bool repair_edit_patch(Mesh& patch, int rim, int bridges);
// Check the welded patch once more after restoring source-space coordinates.
bool valid_edit_surface(const Mesh& patch);
EditSplice splice_edit(const Mesh& source, const Mesh& replacement, const EditBox& box);
void validate_splice_material(const EditMaterial& material);
void write_spliced_glb(const std::string& path, const EditSplice& splice, const BakedMesh& patch,
                       const EditableGlb& original, const EditMaterial& material, const MeshNorm& norm,
                       int64_t seed, const char* copyright);

} // namespace trellis
