// Localized edit (docs/spec/32-localized-edit.md): region parsing and frame mapping, structure
// merge, and the sampler's token pinning. No model weights: the flow is a toy constant velocity.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "edit_region.h"
#include "flow_runner.h"
#include "mesh_io.h"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static void test_parse() {
    const float lo[3] = {-1, 0, -2}, hi[3] = {1, 4, 2};
    trellis::EditBox b; std::string err;
    CHECK(trellis::parse_edit_region("top:0.25", lo, hi, b, err));
    CHECK(std::fabs(b.lo[1] - 3.0f) < 1e-6f && std::fabs(b.hi[1] - 4.0f) < 1e-6f);
    CHECK(b.lo[0] == -1 && b.hi[0] == 1 && b.lo[2] == -2 && b.hi[2] == 2);
    CHECK(trellis::parse_edit_region("left", lo, hi, b, err));        // default 0.3 of the X extent
    CHECK(std::fabs(b.hi[0] - (-1 + 2 * 0.3f)) < 1e-6f && b.lo[0] == -1);
    CHECK(trellis::parse_edit_region("front:0.5", lo, hi, b, err));   // front = -Z
    CHECK(b.lo[2] == -2 && std::fabs(b.hi[2]) < 1e-6f);
    CHECK(trellis::parse_edit_region("-1,0,0,1,2,1", lo, hi, b, err));
    CHECK(b.hi[1] == 2 && b.lo[2] == 0);
    CHECK(!trellis::parse_edit_region("top:0", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:1.5", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:0.25:x", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("middle", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("1,2,3", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("1,0,0,0,1,1", lo, hi, b, err));   // min above max
}

static void test_frame() {
    // A mesh whose top quarter is the region: after the same normalisation the vertices go through,
    // the top vertices must fall in the grid box and the bottom ones must not.
    trellis::Mesh m;
    m.verts = { 0,0,0,  1,0,0,  0,4,0,  1,4,0,  0,3.2f,1,  0,0.5f,1 };
    m.faces = { 0,1,2, 1,3,2, 4,2,3, 5,0,1 };
    const float lo[3] = {0,0,0}, hi[3] = {1,4,1};
    trellis::EditBox src, grid; std::string err;
    CHECK(trellis::parse_edit_region("top:0.25", lo, hi, src, err));
    trellis::MeshNorm norm;
    CHECK(trellis::normalize_mesh_trellis(m, norm));
    grid = trellis::edit_region_to_grid(src, norm);
    auto inside = [&](int v) { for (int a = 0; a < 3; ++a) if (m.verts[v*3+a] < grid.lo[a] - 1e-5f || m.verts[v*3+a] > grid.hi[a] + 1e-5f) return false; return true; };
    CHECK(inside(2) && inside(3));          // y = 4
    CHECK(inside(4));                        // y = 3.2, inside the top quarter [3, 4]
    CHECK(!inside(0) && !inside(1) && !inside(5));
}

static void test_merge() {
    // 4^3 grid; box covers the upper half in grid-z (cells z >= 2)
    trellis::EditBox box; for (int a = 0; a < 3; ++a) { box.lo[a] = -0.5f; box.hi[a] = 0.5f; } box.lo[2] = 0.0f;
    const std::vector<std::array<int,3>> source = { {0,0,0}, {1,1,1}, {1,1,2}, {2,2,3} };
    const std::vector<std::array<int,3>> generated = { {1,1,1}, {3,3,2}, {3,3,3} };
    auto es = trellis::merge_edit_structure(source, generated, 4, box, 0.0f);
    // kept: (0,0,0) and (1,1,1) (z < 2); the source cells inside the region are dropped;
    // generated cells inside the region: (3,3,2) and (3,3,3); generated (1,1,1) is outside -> ignored.
    CHECK(es.coords.size() == 4);
    int kept = 0; for (int i : es.source_index) kept += i >= 0;
    CHECK(kept == 2);
    for (size_t i = 1; i < es.coords.size(); ++i) CHECK(es.coords[i - 1] < es.coords[i]);   // sorted, unique
    const auto mask = trellis::edit_dense_free_mask(4, box, 0.0f);
    int free = 0; for (unsigned char b : mask) free += b;
    CHECK(free == 4 * 4 * 2);
    const auto grown = trellis::edit_dense_free_mask(4, box, 0.3f);
    int free2 = 0; for (unsigned char b : grown) free2 += b;
    CHECK(free2 > free);
}

static void test_pin() {
    const int N = 4, C = 3;
    std::vector<float> eps(N * C), x0(N * C);
    for (int i = 0; i < N * C; ++i) { eps[i] = 0.1f * (i + 1); x0[i] = -0.2f * (i % 5) + 1.0f; }
    // constant velocity: the free tokens end at eps - v; the pinned ones at x0 exactly
    const float v = 0.5f;
    trellis::FlowFwd fwd = [&](const std::vector<float>& x, float, const trellis::FlowCond&) { return std::vector<float>(x.size(), v); };
    const std::vector<float> cond(8, 0.0f);
    trellis::SamplerParams sp; sp.steps = 6; sp.guidance_strength = 1.0f; sp.rescale_t = 3.0f;
    const unsigned char mask[N] = { 1, 0, 1, 0 };
    sp.pin_mask = mask; sp.pin_x0 = x0.data(); sp.pin_tokens = N;
    const auto out = trellis::sample_flow(fwd, eps, trellis::FlowCond(cond.data()), trellis::FlowCond(cond.data()), sp);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            const float got = out[n * C + c];
            if (mask[n]) CHECK(std::fabs(got - x0[n * C + c]) < 1e-6f);
            else         CHECK(std::fabs(got - (eps[n * C + c] - v)) < 1e-5f);
        }
    // a mask without the matching latents (or the wrong token count) is rejected, not ignored
    trellis::SamplerParams bad = sp; bad.pin_x0 = nullptr;
    bool threw = false;
    try { trellis::sample_flow(fwd, eps, trellis::FlowCond(cond.data()), trellis::FlowCond(cond.data()), bad); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    bad = sp; bad.pin_tokens = 5;
    try { trellis::sample_flow(fwd, eps, trellis::FlowCond(cond.data()), trellis::FlowCond(cond.data()), bad); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

int main() {
    test_parse(); test_frame(); test_merge(); test_pin();
    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("trellis-test-edit: all checks passed\n");
    return 0;
}
