// Direct3D-V3 sparse surface voxelization (mesh -> patch coords) and sparse Marching Cubes (SDF -> mesh).
#pragma once
#include <array>
#include <vector>
#include "dual_grid.h"

namespace trellis {

// Voxelize `coarse` into active patch coordinates [N][3] in [0, resolution/patch_size)^3.
// Centers & scales the mesh to fit 1.9 * scale in [-1, 1]^3, iteratively shrinking by 0.99x
// until the occupied patch count <= max_tokens (matching direct3d/utils/voxelization.py).
std::vector<std::array<int, 3>> d3d_mesh_patches(const Mesh& coarse, int resolution,
                                                 int patch_size = 8, int max_tokens = 180000);

// Extract a triangle mesh from sparse SDF patch predictions `sdf` ([patch_size^3 * N],
// patch-major with voxel offset dx*64 + dy*8 + dz) at `patch_coords` ([N][3]).
// Output vertices are normalized to [-0.5, 0.5]^3 (matching direct3d/utils/sparse_mc.py).
Mesh d3d_sparse_mc(const std::vector<float>& sdf,
                   const std::vector<std::array<int, 3>>& patch_coords,
                   int resolution, int patch_size = 8, float mc_threshold = 0.0f);

} // namespace trellis
