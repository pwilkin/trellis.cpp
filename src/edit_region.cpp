#include "edit_region.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>

namespace trellis {

static bool parse_float(const std::string& s, float& v) {
    char* end = nullptr;
    const std::string t = [&] { size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
                                return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); }();
    if (t.empty()) return false;
    v = std::strtof(t.c_str(), &end);
    return end && *end == 0 && std::isfinite(v);
}

bool parse_edit_region(const std::string& spec, const float mesh_lo[3], const float mesh_hi[3],
                       EditBox& out, std::string& error) {
    std::vector<std::string> parts;
    {
        std::stringstream ss(spec);
        std::string tok;
        const char sep = spec.find(',') != std::string::npos ? ',' : ':';
        while (std::getline(ss, tok, sep)) parts.push_back(tok);
    }
    if (spec.find(',') != std::string::npos) {
        if (parts.size() != 6) { error = "--edit-region box needs 6 numbers: minx,miny,minz,maxx,maxy,maxz"; return false; }
        float v[6];
        for (int i = 0; i < 6; ++i)
            if (!parse_float(parts[i], v[i])) { error = "--edit-region: bad number '" + parts[i] + "'"; return false; }
        for (int a = 0; a < 3; ++a) {
            if (!(v[a] < v[a + 3])) { error = "--edit-region: min must be below max on every axis"; return false; }
            out.lo[a] = v[a]; out.hi[a] = v[a + 3];
        }
        return true;
    }
    if (parts.empty() || parts.size() > 2) { error = "--edit-region: expected side[:fraction] or a 6-number box"; return false; }
    std::string side = parts[0];
    for (char& c : side) c = (char)std::tolower((unsigned char)c);
    float frac = 0.3f;
    if (parts.size() == 2 && !parse_float(parts[1], frac)) { error = "--edit-region: bad fraction '" + parts[1] + "'"; return false; }
    if (!(frac > 0.0f && frac <= 1.0f)) { error = "--edit-region: the fraction must be in (0, 1]"; return false; }
    int axis; bool high;
    if      (side == "top")    { axis = 1; high = true; }
    else if (side == "bottom") { axis = 1; high = false; }
    else if (side == "right")  { axis = 0; high = true; }
    else if (side == "left")   { axis = 0; high = false; }
    else if (side == "back")   { axis = 2; high = true; }
    else if (side == "front")  { axis = 2; high = false; }
    else { error = "--edit-region: unknown side '" + parts[0] + "' (top|bottom|left|right|front|back)"; return false; }
    for (int a = 0; a < 3; ++a) { out.lo[a] = mesh_lo[a]; out.hi[a] = mesh_hi[a]; }
    const float ext = mesh_hi[axis] - mesh_lo[axis];
    if (high) out.lo[axis] = mesh_hi[axis] - ext * frac; else out.hi[axis] = mesh_lo[axis] + ext * frac;
    return true;
}

EditBox edit_region_to_grid(const EditBox& b, const MeshNorm& norm) {
    // the 8 corners through the same map as the vertices; the map is a similarity plus an axis
    // permutation, so the image of a box is a box.
    EditBox g;
    for (int a = 0; a < 3; ++a) { g.lo[a] = 1e30f; g.hi[a] = -1e30f; }
    for (int i = 0; i < 8; ++i) {
        const float v[3] = { (i & 1) ? b.hi[0] : b.lo[0], (i & 2) ? b.hi[1] : b.lo[1], (i & 4) ? b.hi[2] : b.lo[2] };
        const float x = (v[0] - norm.center[0]) * norm.scale;
        const float y = (v[1] - norm.center[1]) * norm.scale;
        const float z = (v[2] - norm.center[2]) * norm.scale;
        const float p[3] = { x, -z, y };   // normalize_mesh_trellis: (x, y, z) -> (x, -z, y)
        for (int a = 0; a < 3; ++a) { g.lo[a] = std::min(g.lo[a], p[a]); g.hi[a] = std::max(g.hi[a], p[a]); }
    }
    return g;
}

bool edit_cell_in_region(int x, int y, int z, int R, const EditBox& b, float margin) {
    const float c[3] = { ((float)x + 0.5f) / R - 0.5f, ((float)y + 0.5f) / R - 0.5f, ((float)z + 0.5f) / R - 0.5f };
    for (int a = 0; a < 3; ++a)
        if (c[a] < b.lo[a] - margin || c[a] > b.hi[a] + margin) return false;
    return true;
}

std::vector<unsigned char> edit_dense_free_mask(int R, const EditBox& b, float margin) {
    std::vector<unsigned char> m((size_t)R * R * R, 0);
    for (int x = 0; x < R; ++x) for (int y = 0; y < R; ++y) for (int z = 0; z < R; ++z)
        m[((size_t)x * R + y) * R + z] = edit_cell_in_region(x, y, z, R, b, margin) ? 1 : 0;
    return m;
}

EditStructure merge_edit_structure(const std::vector<std::array<int,3>>& source,
                                   const std::vector<std::array<int,3>>& generated,
                                   int R, const EditBox& b, float margin) {
    std::map<std::array<int,3>, int> cells;   // sorted lexicographically, as the pipeline expects
    for (size_t i = 0; i < source.size(); ++i) {
        const auto& c = source[i];
        if (!edit_cell_in_region(c[0], c[1], c[2], R, b, margin)) cells[c] = (int)i;
    }
    for (const auto& c : generated)
        if (edit_cell_in_region(c[0], c[1], c[2], R, b, margin)) cells.emplace(c, -1);
    EditStructure es;
    es.coords.reserve(cells.size()); es.source_index.reserve(cells.size());
    for (const auto& kv : cells) { es.coords.push_back(kv.first); es.source_index.push_back(kv.second); }
    return es;
}

} // namespace trellis
