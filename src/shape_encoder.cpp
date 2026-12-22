#include "shape_encoder.h"
#include "sparse.h"
#include "trellis_model.h"
#include "trellis_debug.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace trellis {

ShapeLatent shape_encode_feats(const Model& m, const std::vector<float>& feats6,
                               const std::vector<std::array<int,3>>& coords_in, int grid) {
    static const int kCh[5] = { 64, 128, 256, 512, 1024 };
    static const int kBlocks[5] = { 0, 4, 8, 16, 4 };
    const int N0 = (int)coords_in.size();
    if (N0 == 0 || feats6.size() != (size_t)6 * N0) throw std::runtime_error("shape_encode: bad input");
    if (grid % 16 != 0) throw std::runtime_error("shape_encode: grid must be a multiple of 16");
    const bool dbg = std::getenv("TRELLIS_DBG_ENC") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    std::vector<std::array<int,3>> coords = coords_in;
    std::vector<float> h = sparse_linear_streamed(m, "input_layer", feats6, 6, N0);   // [64, N0]
    int C = kCh[0];
    std::vector<std::vector<std::array<int,3>>> stage_coords(4);
    std::vector<std::vector<uint8_t>> stage_subdiv(4);
    for (int i = 0; i < 5; ++i) {
        const int N = (int)coords.size();
        if (kBlocks[i] > 0) {
            std::vector<int32_t> nbr = build_neighbor_table(coords);
            for (int j = 0; j < kBlocks[i]; ++j)
                h = sparse_convnext_streamed(m, "blocks." + std::to_string(i) + "." + std::to_string(j), h, C, nbr, N);
        }
        if (i < 4) {
            S2CResult r = sparse_s2c(m, "blocks." + std::to_string(i) + "." + std::to_string(kBlocks[i]),
                                     h, C, coords, kCh[i + 1]);
            stage_coords[i] = r.coords;
            stage_subdiv[i] = std::move(r.subdiv);
            h = std::move(r.feats); coords = std::move(r.coords); C = r.C;
        }
        if (dbg || verbose())
            fprintf(stderr, "      [shape-enc] stage %d: C=%d N=%d -> %d voxels (%.1fs)\n",
                    i, C, N, (int)coords.size(), secs());
    }
    const int NL = (int)coords.size();
    h = sparse_norm_streamed(m, h, C, NL, 1e-5f);
    std::vector<float> lat64 = sparse_linear_streamed(m, "to_latent", h, C, NL);       // [64, NL]
    ShapeLatent out;
    out.coords = std::move(coords);
    out.grid = grid / 16;
    out.feats.resize((size_t)32 * NL);
    for (int n = 0; n < NL; ++n)
        for (int c = 0; c < 32; ++c) out.feats[(size_t)c + 32 * n] = lat64[(size_t)c + 64 * n];   // mean half

    // Re-index the 4 subdivision masks into exact coarse-to-fine C2S replay order so
    // tex_decode consumes them 1:1 and emits voxels matching out.fine_coords.
    out.subs.resize(4);
    std::vector<std::array<int,3>> cur = out.coords;
    for (int d = 0; d < 4; ++d) {
        const int s = 3 - d;
        const auto& sc = stage_coords[s];
        const auto& sd = stage_subdiv[s];
        std::vector<uint8_t> mask((size_t)8 * cur.size(), 0);
        std::vector<std::array<int,3>> nxt;
        nxt.reserve(cur.size() * 4);
        for (size_t i = 0; i < cur.size(); ++i) {
            size_t p = i;
            if (d > 0) {
                auto it = std::lower_bound(sc.begin(), sc.end(), cur[i]);
                if (it == sc.end() || *it != cur[i])
                    throw std::runtime_error("shape_encode: subdivision replay coordinate mismatch");
                p = (size_t)(it - sc.begin());
            }
            const int x = cur[i][0], y = cur[i][1], z = cur[i][2];
            for (int o = 0; o < 8; ++o) {
                const uint8_t on = sd[p * 8 + (size_t)o];
                mask[i * 8 + (size_t)o] = on;
                if (on) nxt.push_back({ 2 * x + (o & 1), 2 * y + ((o >> 1) & 1), 2 * z + ((o >> 2) & 1) });
            }
        }
        out.subs[d] = std::move(mask);
        cur = std::move(nxt);
    }
    out.fine_coords = std::move(cur);
    return out;
}

ShapeLatent shape_encode(const Model& m, const DualGrid& dg) {
    const size_t N = dg.coords.size();
    if (dg.dual.size() != N * 3 || dg.intersected.size() != N * 3)
        throw std::runtime_error("shape_encode: dual grid has no dual vertices (voxelize with coords_only = false)");
    std::vector<float> f((size_t)6 * N);
    for (size_t i = 0; i < N; ++i)
        for (int a = 0; a < 3; ++a) {
            f[6 * i + a] = dg.dual[3 * i + a] - 0.5f;
            f[6 * i + 3 + a] = (dg.intersected[3 * i + a] ? 1.0f : 0.0f) - 0.5f;
        }
    return shape_encode_feats(m, f, dg.coords, dg.grid);
}

} // namespace trellis
