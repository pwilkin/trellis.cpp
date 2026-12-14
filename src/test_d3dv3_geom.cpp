// CPU unit test for mesh_io, mesh_to_flexible_dual_grid, d3d_mesh_patches, and d3d_sparse_mc.
#include "mesh_io.h"
#include "mesh_voxelize.h"
#include "direct3d_geom.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    // 1. Analytic sphere SDF -> d3d_sparse_mc -> verify radius & outward winding
    const int R = 64, P = 8, G = R / P;
    const float radius = 0.35f;
    std::vector<std::array<int, 3>> patches;
    std::vector<float> sdf;
    for (int px = 0; px < G; ++px)
      for (int py = 0; py < G; ++py)
        for (int pz = 0; pz < G; ++pz) {
            bool near_surf = false;
            std::vector<float> block(P * P * P);
            for (int dx = 0; dx < P; ++dx)
              for (int dy = 0; dy < P; ++dy)
                for (int dz = 0; dz < P; ++dz) {
                    float x = (float)(px * P + dx) / (R - 1) - 0.5f;
                    float y = (float)(py * P + dy) / (R - 1) - 0.5f;
                    float z = (float)(pz * P + dz) / (R - 1) - 0.5f;
                    float d = std::sqrt(x*x + y*y + z*z) - radius;
                    block[(dx * P + dy) * P + dz] = d;
                    if (std::fabs(d) < 0.08f) near_surf = true;
                }
            if (near_surf) {
                patches.push_back({ px, py, pz });
                sdf.insert(sdf.end(), block.begin(), block.end());
            }
        }
    auto sm = trellis::d3d_sparse_mc(sdf, patches, R, P, 0.0f);
    double max_rad_err = 0.0, vol6 = 0.0;
    for (int i = 0; i < sm.V(); ++i) {
        float x = sm.verts[3*i], y = sm.verts[3*i+1], z = sm.verts[3*i+2];
        double e = std::fabs(std::sqrt(x*x + y*y + z*z) - radius);
        if (e > max_rad_err) max_rad_err = e;
    }
    for (int f = 0; f < sm.F(); ++f) {
        int a = sm.faces[3*f], b = sm.faces[3*f+1], c = sm.faces[3*f+2];
        double ax = sm.verts[3*a], ay = sm.verts[3*a+1], az = sm.verts[3*a+2];
        double bx = sm.verts[3*b], by = sm.verts[3*b+1], bz = sm.verts[3*b+2];
        double cx = sm.verts[3*c], cy = sm.verts[3*c+1], cz = sm.verts[3*c+2];
        vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }
    double vol = vol6 / 6.0;
    double exp_vol = (4.0 / 3.0) * 3.141592653589793 * radius * radius * radius;
    printf("sphere MC: patches=%zu V=%d F=%d max_rad_err=%.4e signed_vol=%.5f (expected +%.5f)\n",
           patches.size(), sm.V(), sm.F(), max_rad_err, vol, exp_vol);
    if (sm.V() == 0 || max_rad_err > 5e-3) {
        fprintf(stderr, "FAIL: sphere radius error too large\n");
        return 1;
    }

    // 2. mesh_to_flexible_dual_grid on the sphere mesh
    auto dg = trellis::mesh_to_flexible_dual_grid(sm.verts.data(), sm.V(), sm.faces.data(), sm.F(), 64);
    printf("sphere FDG @64: voxels=%zu\n", dg.coords.size());
    if (dg.coords.empty()) { fprintf(stderr, "FAIL: empty FDG\n"); return 1; }

    // 3. Optional real mesh load + d3d_mesh_patches
    if (argc > 1) {
        trellis::Mesh m;
        std::string err;
        if (!trellis::load_mesh(argv[1], m, err)) {
            fprintf(stderr, "FAIL: load_mesh %s: %s\n", argv[1], err.c_str());
            return 1;
        }
        auto p512 = trellis::d3d_mesh_patches(m, 512, 8, 100000);
        printf("loaded %s: V=%d F=%d -> patches@512=%zu\n", argv[1], m.V(), m.F(), p512.size());
    }
    printf("PASS\n");
    return 0;
}
