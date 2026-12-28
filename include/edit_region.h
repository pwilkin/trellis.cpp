// Localized mesh editing (--edit-mesh / --edit-region, docs/spec/32-localized-edit.md): the region
// bookkeeping. Pure data, no ggml: parsing the region, mapping it into the TRELLIS grid frame, and
// merging the source's voxel structure with a regenerated one around it.
#pragma once
#include <array>
#include <string>
#include <vector>
#include "mesh_io.h"

namespace trellis {

// An axis-aligned box. Used both in the source mesh's own coordinates (as parsed) and, after
// edit_region_to_grid, in the grid frame the pipeline works in ([-0.5, 0.5]^3, Z up).
struct EditBox { float lo[3] = {0, 0, 0}; float hi[3] = {0, 0, 0}; };

// SPEC is either "minx,miny,minz,maxx,maxy,maxz" in the mesh's coordinates, or a side of the
// mesh's bounding box: top|bottom|left|right|front|back with an optional ":fraction" in (0, 1]
// (default 0.3), e.g. "top:0.25" = the upper quarter of a standing figure. Y is up; left is -X,
// right +X, front -Z (the side a generated object faces), back +Z. `mesh_lo`/`mesh_hi` is the
// source mesh's bounding box. Returns false with `error` set on a malformed spec.
bool parse_edit_region(const std::string& spec, const float mesh_lo[3], const float mesh_hi[3],
                       EditBox& out, std::string& error);

// Source-space box -> grid frame: the same similarity + axis swap normalize_mesh_trellis applies
// to the vertices ((v - centre) * scale, then (x, y, z) -> (x, -z, y)).
EditBox edit_region_to_grid(const EditBox& source_box, const MeshNorm& norm);

// True when the centre of cell (x, y, z) of an R^3 grid ((i + 0.5) / R - 0.5) lies inside the box
// grown by `margin` (grid-frame units, i.e. fractions of the normalised object).
bool edit_cell_in_region(int x, int y, int z, int R, const EditBox& grid_box, float margin);

// 0 = kept (pinned to the source), 1 = free (regenerated), for the cells of a dense R^3 grid in
// x-major order (s = x*R*R + y*R + z) -- the layout of the sparse-structure latent's tokens at R = 16.
std::vector<unsigned char> edit_dense_free_mask(int R, const EditBox& grid_box, float margin);

// Voxel structure of an edit at grid R: the source's cells OUTSIDE the region are kept exactly,
// the cells INSIDE it come from `generated` (the regenerated structure, which may be larger,
// smaller or shifted: that is the edit). coords are lexicographically sorted and unique.
struct EditStructure {
    std::vector<std::array<int,3>> coords;
    std::vector<int> source_index;     // per coord: index into the source coords when kept, else -1
};
EditStructure merge_edit_structure(const std::vector<std::array<int,3>>& source,
                                   const std::vector<std::array<int,3>>& generated,
                                   int R, const EditBox& grid_box, float margin);

} // namespace trellis
