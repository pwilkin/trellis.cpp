// the edge-table based mesh cleanup: clean_mesh and fill_holes.
#include "uv_bake.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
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

// Closed octahedron, outward winding. Face index = sign bits (x,y,z).
Mesh make_octahedron() {
    Mesh m;
    m.verts = {1,0,0, -1,0,0, 0,1,0, 0,-1,0, 0,0,1, 0,0,-1};
    for (int bits = 0; bits < 8; ++bits) {
        const bool px = bits & 1, py = bits & 2, pz = bits & 4;
        const int32_t x = px ? 0 : 1, y = py ? 2 : 3, z = pz ? 4 : 5;
        const bool outward_xyz = (px ^ py ^ pz) == 1;   // each negative axis flips handedness
        if (outward_xyz) m.faces.insert(m.faces.end(), {x, y, z});
        else      m.faces.insert(m.faces.end(), {x, z, y});
    }
    return m;
}

void erase_face(Mesh& m, int f) { m.faces.erase(m.faces.begin() + 3*f, m.faces.begin() + 3*f + 3); }

// directed edge -> use count
std::map<std::pair<int,int>, int> directed_uses(const std::vector<int32_t>& faces) {
    std::map<std::pair<int,int>, int> uses;
    for (size_t f = 0; f + 2 < faces.size(); f += 3)
        for (int k = 0; k < 3; ++k) ++uses[{faces[f+k], faces[f+(k+1)%3]}];
    return uses;
}

bool winding_consistent(const std::vector<int32_t>& faces) {
    for (const auto& kv : directed_uses(faces)) if (kv.second != 1) return false;
    return true;
}

// every undirected edge used by exactly two faces, once per direction
bool closed_manifold(const std::vector<int32_t>& faces) {
    const auto uses = directed_uses(faces);
    for (const auto& kv : uses) {
        if (kv.second != 1) return false;
        if (!uses.count({kv.first.second, kv.first.first})) return false;
    }
    return true;
}

void test_clean_mesh_flips_inconsistent_pair() {
    std::vector<int32_t> faces = {0, 1, 2,  1, 2, 3};   // both traverse edge 1->2
    CHECK(!winding_consistent(faces));
    clean_mesh(4, faces);
    CHECK(faces.size() == 6);
    CHECK(winding_consistent(faces));
}

void test_clean_mesh_drops_bad_faces() {
    std::vector<int32_t> faces = {
        0, 1, 2,      // good
        3, 3, 4,      // degenerate
        0, 1, 9,      // id >= V
        0, -1, 2,     // negative id
        0, 2, 0,      // degenerate
    };
    clean_mesh(5, faces);
    CHECK(faces == (std::vector<int32_t>{0, 1, 2}));
}

void test_clean_mesh_does_not_cross_nonmanifold_edge() {
    // three faces share edge 0-1: cnt == 3, must be left alone (and not crash)
    std::vector<int32_t> faces = {0, 1, 2,  0, 1, 3,  0, 1, 4};
    const auto before = faces;
    clean_mesh(5, faces);
    CHECK(faces == before);
}

void test_clean_mesh_empty() {
    std::vector<int32_t> faces;
    clean_mesh(0, faces);
    CHECK(faces.empty());
    faces = {1, 1, 1};
    clean_mesh(2, faces);
    CHECK(faces.empty());
}

void test_clean_mesh_large_grid_with_random_flips() {
    // 180k faces / ~270k unique edges: exercises probing, growth and collisions.
    Mesh m = make_grid(300);
    for (int f = 0; f < m.face_count(); f += 3) std::swap(m.faces[3*f+1], m.faces[3*f+2]);
    const int before = m.face_count();
    CHECK(!winding_consistent(m.faces));
    clean_mesh((int)(m.verts.size() / 3), m.faces);
    CHECK(m.face_count() == before);
    CHECK(winding_consistent(m.faces));
}

void test_fill_holes_closes_octahedron() {
    Mesh m = make_octahedron();
    CHECK(closed_manifold(m.faces));
    const int32_t a = m.faces[15], b = m.faces[16], c = m.faces[17];
    erase_face(m, 5);
    CHECK(!closed_manifold(m.faces));
    const int filled = fill_holes(m.verts, m.faces, 10.f);
    CHECK(filled == 1);
    CHECK(m.verts.size() == 7 * 3);        // one centroid vertex, at the removed face's centroid
    for (int k = 0; k < 3; ++k) CHECK(std::abs(m.verts[6*3+k] - (m.verts[3*a+k] + m.verts[3*b+k] + m.verts[3*c+k]) / 3.f) < 1e-5f);
    CHECK(m.face_count() == 7 + 3);        // 3-edge rim -> 3 fan faces
    CHECK(closed_manifold(m.faces));
}

void test_fill_holes_respects_max_perimeter() {
    Mesh m = make_octahedron();
    erase_face(m, 5);
    const auto faces_before = m.faces;
    CHECK(fill_holes(m.verts, m.faces, 1.f) == 0);   // rim perimeter is 3*sqrt(2)
    CHECK(m.faces == faces_before);
    CHECK(m.verts.size() == 6 * 3);
}

void test_fill_holes_closed_mesh_is_untouched() {
    Mesh m = make_octahedron();
    const auto faces_before = m.faces;
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 0);
    CHECK(m.faces == faces_before);
}

void test_fill_holes_rejects_out_of_range_ids() {
    Mesh m = make_octahedron();
    erase_face(m, 5);
    m.faces[0] = 99;
    const auto faces_before = m.faces;
    CHECK(fill_holes(m.verts, m.faces, 10.f) == -1);
    CHECK(m.faces == faces_before);
    m.faces[0] = -1;
    CHECK(fill_holes(m.verts, m.faces, 10.f) == -1);
}

void test_fill_holes_nonmanifold_rim_is_left_alone() {
    // two triangles touching only at vertex 0: the rim has a junction there, so no loop closes
    Mesh m;
    m.verts = {0,0,0, 1,0,0, 0,1,0, -1,0,0, 0,-1,0};
    m.faces = {0, 1, 2,  0, 3, 4};
    CHECK(fill_holes(m.verts, m.faces, 100.f) == 0);
    CHECK(m.face_count() == 2);
}

void test_fill_holes_large_open_grid() {
    // an open grid has one huge rim loop; the small perimeter limit must leave it alone
    Mesh m = make_grid(200);
    const size_t faces_before = m.faces.size();
    CHECK(fill_holes(m.verts, m.faces, 3e-2f) == 0);
    CHECK(m.faces.size() == faces_before);
}

void test_clean_mesh_duplicate_face() {
    std::vector<int32_t> faces = {0, 1, 2,  0, 1, 2};   // same triangle twice: every edge has 2 uses, same direction
    clean_mesh(3, faces);
    CHECK(faces.size() == 6);
    CHECK(winding_consistent(faces));
}

void test_clean_mesh_drops_trailing_partial_face() {
    std::vector<int32_t> faces = {0, 1, 2,  0, 1};
    clean_mesh(3, faces);
    CHECK(faces == (std::vector<int32_t>{0, 1, 2}));
}

void test_clean_mesh_components_are_oriented_independently() {
    std::vector<int32_t> faces = {
        0, 1, 2,  0, 2, 3,      // already consistent
        4, 5, 6,  5, 6, 7,      // both traverse 5->6
    };
    const auto first_component = std::vector<int32_t>(faces.begin(), faces.begin() + 6);
    clean_mesh(8, faces);
    CHECK(faces.size() == 12);
    CHECK(winding_consistent(faces));
    CHECK(std::vector<int32_t>(faces.begin(), faces.begin() + 6) == first_component);
}

void test_clean_mesh_non_orientable_strip_terminates() {
    // 5-vertex Moebius band: no consistent winding exists, so clean_mesh must finish and keep every face.
    std::vector<int32_t> faces;
    for (int i = 0; i < 5; ++i) faces.insert(faces.end(), {i, (i + 1) % 5, (i + 2) % 5});
    clean_mesh(5, faces);
    CHECK(faces.size() == 15);
    CHECK(!winding_consistent(faces));
}

void test_clean_mesh_largest_vertex_ids() {
    // edge keys built from ids near INT32_MAX must stay distinct from the table's empty marker
    const int32_t top = INT32_MAX;
    std::vector<int32_t> faces = {top - 3, top - 2, top - 1,  top - 2, top - 1, top - 4};
    clean_mesh(top, faces);
    CHECK(faces.size() == 6);
    CHECK(winding_consistent(faces));
}

void test_clean_mesh_is_idempotent() {
    Mesh m = make_grid(20);
    for (int f = 0; f < m.face_count(); f += 3) std::swap(m.faces[3*f+1], m.faces[3*f+2]);
    const int V = (int)(m.verts.size() / 3);
    clean_mesh(V, m.faces);
    const auto once = m.faces;
    clean_mesh(V, m.faces);
    CHECK(m.faces == once);
}

void test_fill_holes_two_separate_holes() {
    Mesh m = make_octahedron();
    erase_face(m, 7);   // opposite faces share no vertex
    erase_face(m, 0);
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 2);
    CHECK(m.verts.size() == 8 * 3);
    CHECK(m.face_count() == 6 + 6);
    CHECK(closed_manifold(m.faces));
}

void test_fill_holes_four_edge_rim() {
    Mesh m = make_octahedron();
    erase_face(m, 1);   // faces 0 and 1 share an edge, leaving a 4-edge rim
    erase_face(m, 0);
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 1);
    CHECK(m.verts.size() == 7 * 3);
    CHECK(m.face_count() == 6 + 4);
    CHECK(closed_manifold(m.faces));
}

void test_fill_holes_is_idempotent() {
    Mesh m = make_octahedron();
    erase_face(m, 5);
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 1);
    const auto faces = m.faces;
    const auto verts = m.verts;
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 0);
    CHECK(m.faces == faces);
    CHECK(m.verts == verts);
}

void test_fill_holes_perimeter_threshold() {
    // the rim of one missing octahedron face is 3*sqrt(2) = 4.243
    Mesh below = make_octahedron();
    erase_face(below, 5);
    CHECK(fill_holes(below.verts, below.faces, 4.2f) == 0);
    Mesh above = make_octahedron();
    erase_face(above, 5);
    CHECK(fill_holes(above.verts, above.faces, 4.3f) == 1);
}

void test_fill_holes_empty_inputs() {
    Mesh m;
    CHECK(fill_holes(m.verts, m.faces, 10.f) == 0);
    m.faces = {0, 1, 2};   // faces but no vertices
    CHECK(fill_holes(m.verts, m.faces, 10.f) == -1);
    CHECK(m.faces == (std::vector<int32_t>{0, 1, 2}));
}

}  // namespace

int main() {
    struct Case { const char* name; void (*fn)(); };
    const Case cases[] = {
        {"clean_mesh flips inconsistent pair",           test_clean_mesh_flips_inconsistent_pair},
        {"clean_mesh drops bad faces",                   test_clean_mesh_drops_bad_faces},
        {"clean_mesh skips non-manifold edge",           test_clean_mesh_does_not_cross_nonmanifold_edge},
        {"clean_mesh empty/degenerate input",            test_clean_mesh_empty},
        {"clean_mesh large grid random flips",           test_clean_mesh_large_grid_with_random_flips},
        {"fill_holes closes octahedron",                 test_fill_holes_closes_octahedron},
        {"fill_holes respects max_perimeter",            test_fill_holes_respects_max_perimeter},
        {"fill_holes leaves closed mesh",                test_fill_holes_closed_mesh_is_untouched},
        {"fill_holes rejects out-of-range ids",          test_fill_holes_rejects_out_of_range_ids},
        {"fill_holes non-manifold rim",                  test_fill_holes_nonmanifold_rim_is_left_alone},
        {"fill_holes large open grid",                   test_fill_holes_large_open_grid},
        {"clean_mesh duplicate face",                    test_clean_mesh_duplicate_face},
        {"clean_mesh trailing partial face",             test_clean_mesh_drops_trailing_partial_face},
        {"clean_mesh components oriented independently", test_clean_mesh_components_are_oriented_independently},
        {"clean_mesh non-orientable strip terminates",   test_clean_mesh_non_orientable_strip_terminates},
        {"clean_mesh largest vertex ids",                test_clean_mesh_largest_vertex_ids},
        {"clean_mesh idempotent",                        test_clean_mesh_is_idempotent},
        {"fill_holes two separate holes",                test_fill_holes_two_separate_holes},
        {"fill_holes four-edge rim",                     test_fill_holes_four_edge_rim},
        {"fill_holes idempotent",                        test_fill_holes_is_idempotent},
        {"fill_holes perimeter threshold",               test_fill_holes_perimeter_threshold},
        {"fill_holes empty inputs",                      test_fill_holes_empty_inputs},
    };
    int failed = 0;
    for (const Case& c : cases) {
        try { c.fn(); std::printf("[ ok ] %s\n", c.name); }
        catch (const std::exception& e) { std::printf("[FAIL] %s: %s\n", c.name, e.what()); ++failed; }
    }
    std::printf("%d/%zu passed\n", (int)(sizeof(cases) / sizeof(cases[0])) - failed, sizeof(cases) / sizeof(cases[0]));
    return failed ? 1 : 0;
}
