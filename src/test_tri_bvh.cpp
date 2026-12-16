// TriBvh::build: face-index validation and parallel bounds.
#include "tri_bvh.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace trellis;

#define CHECK(cond) do { if (!(cond)) throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " CHECK failed: " #cond); } while (0)

namespace {

struct Mesh {
    std::vector<float> verts;
    std::vector<int32_t> faces;
    int face_count() const { return (int)(faces.size() / 3); }
};

// (n+1)^2 vertices in the z=0 plane, 2*n^2 counter-clockwise (+z) triangles.
Mesh make_grid(int n) {
    Mesh m;
    for (int y = 0; y <= n; ++y)
        for (int x = 0; x <= n; ++x) m.verts.insert(m.verts.end(), {(float)x, (float)y, 0.f});
    auto id = [n](int x, int y) { return y * (n + 1) + x; };
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            m.faces.insert(m.faces.end(), {id(x, y), id(x+1, y), id(x+1, y+1)});
            m.faces.insert(m.faces.end(), {id(x, y), id(x+1, y+1), id(x, y+1)});
        }
    return m;
}

bool raises(const std::function<void()>& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_bvh_rejects_bad_face_ids() {
    const float verts[] = {0,0,0, 1,0,0, 0,1,0};
    const int32_t high[] = {0, 1, 3};
    const int32_t negative[] = {0, -1, 2};
    CHECK(raises([&] { TriBvh::build(verts, 3, high, 1); }));
    CHECK(raises([&] { TriBvh::build(verts, 3, negative, 1); }));
    const int32_t good[] = {0, 1, 2};
    CHECK(!TriBvh::build(verts, 3, good, 1).empty());
}

void test_bvh_empty_mesh() {
    CHECK(TriBvh::build(nullptr, 0, nullptr, 0).empty());
}

void test_bvh_single_and_small_meshes() {
    const Mesh m = make_grid(3);   // below the threshold: single-threaded path
    const TriBvh bvh = TriBvh::build(m.verts.data(), (int64_t)(m.verts.size() / 3), m.faces.data(), m.face_count());
    const float q[3] = {1.5f, 1.5f, 1.f};
    const auto hit = bvh.closest(q);
    CHECK(std::abs(hit.dist2 - 1.f) < 1e-5f);
}

// Closest point on the z=0 grid [0,n]^2 is the query clamped into the square, so the
// expected distance is known without a brute-force scan. Random probes cover the interior,
// the border and the outside.
void check_grid_queries_match_analytic(int n) {
    const Mesh m = make_grid(n);
    const TriBvh bvh = TriBvh::build(m.verts.data(), (int64_t)(m.verts.size() / 3), m.faces.data(), m.face_count());
    for (int i = 0; i < 400; ++i) {
        const float q[3] = {(i % 20 / 19.f * 1.2f - 0.1f) * n, (i / 20 / 19.f * 1.2f - 0.1f) * n, (i % 7) * 0.5f - 1.5f};
        const float cx = std::min(std::max(q[0], 0.f), (float)n), cy = std::min(std::max(q[1], 0.f), (float)n);
        const float expected = (q[0]-cx)*(q[0]-cx) + (q[1]-cy)*(q[1]-cy) + q[2]*q[2];
        const auto hit = bvh.closest(q);
        CHECK(hit.face >= 0);
        CHECK(std::abs(hit.dist2 - expected) < 1e-3f * (1.f + expected));
        CHECK(std::abs(hit.point[0] - cx) < 1e-2f && std::abs(hit.point[1] - cy) < 1e-2f && std::abs(hit.point[2]) < 1e-4f);
    }
}

// 49,928 faces stays single-threaded, 50,562 takes the parallel bounds path.
void test_bvh_matches_analytic_below_parallel_threshold() { check_grid_queries_match_analytic(158); }
void test_bvh_matches_analytic_above_parallel_threshold() { check_grid_queries_match_analytic(159); }

void test_bvh_identical_triangles() {
    // all centroids coincide, so the median split cannot separate them by position
    const float verts[] = {0,0,0, 1,0,0, 0,1,0};
    std::vector<int32_t> faces;
    for (int i = 0; i < 1000; ++i) faces.insert(faces.end(), {0, 1, 2});
    const TriBvh bvh = TriBvh::build(verts, 3, faces.data(), 1000);
    const float q[3] = {0.25f, 0.25f, 2.f};
    const auto hit = bvh.closest(q);
    CHECK(hit.face >= 0 && hit.face < 1000);
    CHECK(std::abs(hit.dist2 - 4.f) < 1e-5f);
}

void test_bvh_degenerate_triangles_stay_finite() {
    const float collinear[] = {0,0,0, 1,0,0, 2,0,0};
    const int32_t line[] = {0, 1, 2};
    const float q[3] = {1.f, 0.f, 1.f};
    auto hit = TriBvh::build(collinear, 3, line, 1).closest(q);
    CHECK(hit.face == 0);
    CHECK(std::isfinite(hit.dist2) && std::abs(hit.dist2 - 1.f) < 1e-5f);

    const float point[] = {1,1,1, 1,1,1, 1,1,1};
    hit = TriBvh::build(point, 3, line, 1).closest(q);
    CHECK(hit.face == 0);
    CHECK(std::isfinite(hit.dist2) && std::abs(hit.dist2 - 1.f) < 1e-5f);
}

// A triangle that repeats a vertex is the segment 0-1 (closest_on_tri used to divide 0/0 for it).
void test_bvh_repeated_vertex_triangle_is_found() {
    const float verts[] = {0,0,0, 1,0,0};
    const int32_t repeated[][3] = {{0, 0, 1}, {0, 1, 1}, {0, 1, 0}};
    const float q[3] = {1.f, 0.f, 1.f};
    for (const auto& face : repeated) {
        const auto hit = TriBvh::build(verts, 2, face, 1).closest(q);
        CHECK(hit.face == 0);
        CHECK(std::isfinite(hit.dist2) && std::abs(hit.dist2 - 1.f) < 1e-5f);
    }
}

void test_bvh_max_dist_limits_search() {
    const Mesh m = make_grid(3);
    const TriBvh bvh = TriBvh::build(m.verts.data(), (int64_t)(m.verts.size() / 3), m.faces.data(), m.face_count());
    const float q[3] = {1.5f, 1.5f, 2.f};
    CHECK(bvh.closest(q, 0.5f).face == -1);
    CHECK(bvh.closest(q, 10.f).face >= 0);
}

void test_bvh_query_on_empty_tree() {
    const TriBvh bvh = TriBvh::build(nullptr, 0, nullptr, 0);
    const float q[3] = {0.f, 0.f, 0.f};
    CHECK(bvh.closest(q).face == -1);
}

}  // namespace

int main() {
    struct Case { const char* name; void (*fn)(); };
    const Case cases[] = {
        {"TriBvh rejects bad face ids",                  test_bvh_rejects_bad_face_ids},
        {"TriBvh empty mesh",                            test_bvh_empty_mesh},
        {"TriBvh small mesh",                            test_bvh_single_and_small_meshes},
        {"TriBvh analytic, below parallel threshold",    test_bvh_matches_analytic_below_parallel_threshold},
        {"TriBvh analytic, above parallel threshold",    test_bvh_matches_analytic_above_parallel_threshold},
        {"TriBvh identical triangles",                   test_bvh_identical_triangles},
        {"TriBvh degenerate triangles stay finite",      test_bvh_degenerate_triangles_stay_finite},
        {"TriBvh repeated-vertex triangle is found",     test_bvh_repeated_vertex_triangle_is_found},
        {"TriBvh max_dist limits search",               test_bvh_max_dist_limits_search},
        {"TriBvh query on empty tree",                   test_bvh_query_on_empty_tree},
    };
    int failed = 0;
    for (const Case& c : cases) {
        try { c.fn(); std::printf("[ ok ] %s\n", c.name); }
        catch (const std::exception& e) { std::printf("[FAIL] %s: %s\n", c.name, e.what()); ++failed; }
    }
    std::printf("%d/%zu passed\n", (int)(sizeof(cases) / sizeof(cases[0])) - failed, sizeof(cases) / sizeof(cases[0]));
    return failed ? 1 : 0;
}
