// Localized mesh editing (--edit-mesh / --edit-region, docs/spec/32-localized-edit.md): the region
// bookkeeping. Pure data, no ggml: parsing the region, mapping it into the TRELLIS grid frame, and
// merging the source's voxel structure with a regenerated one around it.
#pragma once
#include <array>
#include <memory>
#include <cstddef>
#include <string>
#include <vector>
#include "mesh_io.h"

namespace trellis {

// An axis-aligned box. Used both in the source mesh's own coordinates (as parsed) and, after
// edit_region_to_grid, in the grid frame the pipeline works in ([-0.5, 0.5]^3, Z up).
struct EditBox {
    float lo[3] = {0, 0, 0};
    float hi[3] = {0, 0, 0};
    std::shared_ptr<const std::vector<uint16_t>> mask; // inward distances for painted regions
};

constexpr int kEditMaskSize = 96;
EditBox prepare_edit_mask(Mesh& source, MeshNorm& norm, const std::string& bytes, int grid);

// SPEC is either "minx,miny,minz,maxx,maxy,maxz" in the mesh's coordinates, or a side of the
// mesh's bounding box: top|bottom|left|right|front|back with an optional ":fraction" in (0, 1]
// (default 0.3), e.g. "top:0.25" = the upper quarter of a standing figure. Y is up; left is -X,
// right +X, front +Z (the default front camera), back -Z. `mesh_lo`/`mesh_hi` is the
// source mesh's bounding box. Returns false with `error` set on a malformed spec.
bool parse_edit_region(const std::string& spec, const float mesh_lo[3], const float mesh_hi[3],
                       EditBox& out, std::string& error);

// Source-space box -> grid frame: the same similarity + axis swap normalize_mesh_trellis applies
// to the vertices ((v - centre) * scale, then (x, y, z) -> (x, -z, y)).
EditBox edit_region_to_grid(const EditBox& source_box, const MeshNorm& norm);

// Shared by token selection and the final surface material transfer.
float edit_blend_width(const EditBox& box, int grid, float requested);
float edit_depth(const EditBox& box, const float point[3]);
float edit_source_weight(float depth, float width);

// Voxel structure of an edit at grid R: the source's cells OUTSIDE the region are kept exactly,
// the transition band combines both surfaces and the interior comes from generated.
// Coordinates are lexicographically sorted and unique.
struct EditStructure {
    std::vector<std::array<int,3>> coords;
    std::vector<float> weight;       // source contribution, 1 outside, 0 in the free interior
    std::vector<int> source_index;     // matching source row, even when free, or -1
};
EditStructure merge_edit_structure(const std::vector<std::array<int,3>>& source,
                                   const std::vector<std::array<int,3>>& generated,
                                   int R, const EditBox& grid_box, float blend = 0);

// Count the merged tokens before running the encoder. Generated cells must be unique.
std::size_t edit_token_count(const std::vector<std::array<int,3>>& source_voxels,
                        const std::vector<std::array<int,3>>& generated, int grid, const EditBox& box, float blend = 0);

EditBox prepare_edit(Mesh& source, MeshNorm& norm, const std::string& region, int grid = 32);

// Inputs in grid space except original_positions. Returns positions in the original GLB frame.
std::vector<float> deform_edit(const Mesh& source, const Mesh& target, const EditBox& box,
                               const MeshNorm& norm, const std::vector<float>& original_positions,
                               int grid = 32);

} // namespace trellis
