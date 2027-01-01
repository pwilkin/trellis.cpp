#include "edit_region.h"
#include "tri_bvh.h"
#include <stdexcept>
#include <cstdio>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>

namespace trellis {

static bool parse_float(const std::string& s, float& v) {
    char* end = nullptr;
    const size_t start = s.find_first_not_of(" \t");
    if (start == std::string::npos) return false;
    const auto t = s.substr(start, s.find_last_not_of(" \t") - start + 1);
    v = std::strtof(t.c_str(), &end);
    return end && *end == 0 && std::isfinite(v);
}

bool parse_edit_region(const std::string& spec, const float mesh_lo[3], const float mesh_hi[3],
                       EditBox& out, std::string& error) {
    if (spec.empty() || spec.back() == ',' || spec.back() == ':') {
        error = "--edit-region: missing value";
        return false;
    }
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
    else if (side == "back")   { axis = 2; high = false; }
    else if (side == "front")  { axis = 2; high = true; }
    else { error = "--edit-region: unknown side '" + parts[0] + "' (top|bottom|left|right|front|back)"; return false; }
    for (int a = 0; a < 3; ++a) { out.lo[a] = mesh_lo[a]; out.hi[a] = mesh_hi[a]; }
    const float ext = mesh_hi[axis] - mesh_lo[axis];
    if (high) out.lo[axis] = mesh_hi[axis] - ext * frac; else out.hi[axis] = mesh_lo[axis] + ext * frac;
    return true;
}

EditBox edit_region_to_grid(const EditBox& b, const MeshNorm& norm) {
    // The grid flips the source Z axis, so its upper bound becomes the lower grid Y.
    EditBox g;
    g.lo[0] = (b.lo[0] - norm.center[0]) * norm.scale;
    g.hi[0] = (b.hi[0] - norm.center[0]) * norm.scale;
    g.lo[1] = (norm.center[2] - b.hi[2]) * norm.scale;
    g.hi[1] = (norm.center[2] - b.lo[2]) * norm.scale;
    g.lo[2] = (b.lo[1] - norm.center[1]) * norm.scale;
    g.hi[2] = (b.hi[1] - norm.center[1]) * norm.scale;
    return g;
}

using CellCoord = std::array<int,3>;

// The mask uses source axes, X fastest, in a cube centered on the mesh.
// Store the inward distance once. Outside the cube the border extends, like
// named sides, so painting the top does not pin the very tip of the helmet.
static constexpr int N = kEditMaskSize;
static constexpr int volume = N*N*N;
static int sample_index(float x) {
    return std::clamp(int((x + 0.5f)*N), 0, N-1);
}

static float mask_depth(const EditBox& b, const float p[3]) {
    const float xyz[3] = {p[0],p[2],-p[1]};
    int i = 0;
    for (int a=2; a>=0; --a) i = i*N + sample_index(xyz[a]);
    const auto& d = *b.mask;
    if (!d[i]) return -1.f/N;
    // Interpolate the distance to avoid terraces in the feathered material.
    float result = 0;
    int base = 0;
    float f[3];
    for (int a=2; a>=0; --a) {
        float x = std::clamp((xyz[a]+.5f)*N-.5f, 0.f, float(N-1));
        int lo = std::min(int(x),N-2);
        f[a] = x-lo;
        base = base*N+lo;
    }
    for (int k=0; k<8; ++k) {
        int x=k&1, y=(k>>1)&1, z=k>>2;
        float w=(x?f[0]:1-f[0])*(y?f[1]:1-f[1])*(z?f[2]:1-f[2]);
        result += w*(d[base+x+N*(y+N*z)]-.5f);
    }
    return std::max(0.f,result)/N;
}

static float max_depth(const EditBox& b, int grid, bool validate) {
    float deepest = -1;
    bool outside = false;
    for (int x=0;x<grid;x++) for (int y=0;y<grid;y++) for (int z=0;z<grid;z++) {
        const float p[3] = {(x+.5f)/grid-.5f,(y+.5f)/grid-.5f,(z+.5f)/grid-.5f};
        float depth = mask_depth(b,p);
        deepest = std::max(deepest,depth);
        outside |= depth < 0;
    }
    if (validate && deepest <= 0) throw std::invalid_argument("Edit mask misses the grid. Paint a larger region or increase resolution.");
    if (validate && !outside) throw std::invalid_argument("Edit mask covers the entire grid. Leave some cells protected.");
    return std::max(0.f,deepest);
}

EditBox prepare_edit_mask(Mesh& source, MeshNorm& norm, const std::string& bytes, int grid) {
    if (bytes.size()!=volume || bytes.find_first_not_of("\0\1",0,2)!=std::string::npos)
        throw std::invalid_argument("Edit mask needs 96 cubed bytes, each 0 or 1");
    if (!std::all_of(source.verts.begin(),source.verts.end(),[](float x){ return std::isfinite(x); }) ||
        !normalize_mesh_trellis(source,norm) || !std::isfinite(norm.scale))
        throw std::invalid_argument("Invalid source geometry");
    auto d = std::make_shared<std::vector<uint16_t>>(volume);
    for (int i=0;i<volume;i++) (*d)[i] = bytes[i] ? 3*N : 0;
    // Separable Manhattan distance to the nearest protected cell.
    for (int stride : {1,N,N*N}) {
        for (int i=stride;i<volume;i++)
            if (i/stride%N) (*d)[i] = std::min<int>((*d)[i],(*d)[i-stride]+1);
        for (int i=volume-stride-1;i>=0;i--)
            if (i/stride%N!=N-1) (*d)[i] = std::min<int>((*d)[i],(*d)[i+stride]+1);
    }
    EditBox box;
    box.mask = d;
    max_depth(box,grid,true);
    return box;
}

float edit_blend_width(const EditBox& b, int R, float blend) {
    // Depth is positive inside the selection. Never feather across an exterior
    // face of the volume. Leave at least one layer free even in narrow boxes.
    if (b.mask) return blend > 0 ? std::min(blend,max_depth(b,R,false)) : 0;
    float width = blend;
    for (int a = 0; a < 3; ++a) {
        float deepest = 0;
        for (int i = 0; i < R; ++i) {
            float x = (i + 0.5f) / R - 0.5f;
            deepest = std::max(deepest, std::min(x-b.lo[a], b.hi[a]-x));
        }
        width = std::min(width, deepest);
    }
    return width;
}

float edit_depth(const EditBox& box, const float p[3]) {
    if (box.mask) return mask_depth(box,p);
    float depth = 1;
    for (int a = 0; a < 3; ++a)
        depth = std::min({depth, p[a]-box.lo[a], box.hi[a]-p[a]});
    return depth;
}

float edit_source_weight(float depth, float width) {
    if (depth >= width) return 0;
    if (depth <= 0) return 1;
    const float t = depth / width;
    return 1.f-t*t*(3.f-2.f*t);
}

EditStructure merge_edit_structure(const std::vector<CellCoord>& source,
                                   const std::vector<CellCoord>& generated,
                                   int R, const EditBox& b, float blend) {
    const float width = edit_blend_width(b, R, blend);
    auto depth = [&](const CellCoord& c) {
        float p[3];
        for (int a = 0; a < 3; ++a) p[a] = (c[a]+0.5f)/R-0.5f;
        return edit_depth(b,p);
    };
    auto index = [R](const CellCoord& c) { return (c[0]*R + c[1])*R + c[2]; };
    // City-block distance to the source shell. Allow the replacement silhouette
    // to expand gradually instead of starting with a wide ledge at the cut.
    std::vector<int> distance;
    if (width > 0) {
        const int n = R*R*R;
        distance.assign(n, 3*R);
        for (const auto& c : source) distance.at(index(c)) = 0;
        for (int stride : {1, R, R*R}) {
            for (int i = stride; i < n; ++i)
                if ((i/stride)%R) distance[i] = std::min(distance[i], distance[i-stride]+1);
            for (int i = n-stride-1; i >= 0; --i)
                if ((i/stride)%R != R-1) distance[i] = std::min(distance[i], distance[i+stride]+1);
        }
    }
    // Keep an index even in the free interior so a regenerated cell can
    // start from its matching source noise without pinning later steps.
    struct Cell { int source = -1; bool active = false; };
    std::map<CellCoord, Cell> cells;
    for (size_t i = 0; i < source.size(); ++i)
        cells[source[i]] = {(int)i, depth(source[i]) < width};
    for (const auto& c : generated) {
        const float d = depth(c);
        if (d < 0) continue;
        if (d < width && distance.at(index(c)) * (width-d) > R*d*width) continue;
        cells[c].active = true;
    }
    EditStructure out;
    out.coords.reserve(cells.size());
    out.source_index.reserve(cells.size());
    out.weight.reserve(cells.size());
    for (const auto& [cell, info] : cells) {
        if (!info.active) continue;
        const int src = info.source;
        out.coords.push_back(cell);
        out.source_index.push_back(src);
        out.weight.push_back(src < 0 ? 0.f : edit_source_weight(depth(cell), width));
    }
    return out;
}

size_t edit_token_count(const std::vector<CellCoord>& source_voxels,
                        const std::vector<CellCoord>& generated, int grid, const EditBox& box, float blend) {
    // Four stride-2 encoder blocks give each 16³ block one parent token.
    std::vector<uint8_t> seen(grid * grid * grid);
    std::vector<CellCoord> parents;
    for (const auto& v : source_voxels) {
        const int x = v[0]/16, y = v[1]/16, z = v[2]/16;
        auto& used = seen.at((x * grid + y) * grid + z);
        if (used) continue;
        used = 1;
        parents.push_back({x,y,z});
    }
    return merge_edit_structure(parents, generated, grid, box, blend).coords.size();
}

EditBox prepare_edit(Mesh& source, MeshNorm& norm, const std::string& region, int grid) {
    if (source.verts.empty()) throw std::runtime_error("empty source mesh");
    EditBox bounds;
    for (size_t i = 0; i < source.verts.size(); ++i) {
        const float x = source.verts[i];
        if (!std::isfinite(x)) throw std::runtime_error("non-finite source mesh");
        const int a = i % 3;
        bounds.lo[a] = i < 3 ? x : std::min(bounds.lo[a], x);
        bounds.hi[a] = i < 3 ? x : std::max(bounds.hi[a], x);
    }
    EditBox box;
    std::string error;
    if (!parse_edit_region(region, bounds.lo, bounds.hi, box, error)) throw std::invalid_argument(error);
    if (!normalize_mesh_trellis(source, norm) || !std::isfinite(norm.scale))
        throw std::runtime_error("degenerate source mesh");
    // A named side is a half-space. Extend the other five planes beyond the grid
    // so a thin source doesn't clip the new silhouette or pin its outermost vertices.
    box = edit_region_to_grid(box, norm);
    if (region.find(',') == std::string::npos) {
        bounds = edit_region_to_grid(bounds, norm);
        for (int a = 0; a < 3; ++a) {
            if (box.lo[a] == bounds.lo[a]) box.lo[a] = -1;
            if (box.hi[a] == bounds.hi[a]) box.hi[a] = 1;
        }
    }
    bool covers_grid = true;
    for (int a = 0; a < 3; ++a) {
        bool any = false;
        for (int i = 0; i < grid; ++i) {
            const float c = (i + 0.5f) / grid - 0.5f;
            const bool inside = c >= box.lo[a] && c <= box.hi[a];
            any |= inside;
            covers_grid &= inside;
        }
        if (!any) throw std::invalid_argument("--edit-region misses the target latent grid. Move or enlarge it");
    }
    if (covers_grid) throw std::invalid_argument("--edit-region covers the entire grid");
    return box;
}

// Average closest-surface displacements on a lattice before moving vertices.
// Coincident UV seam vertices sample an identical vector. Nearby details move
// together instead of collapsing independently onto the same target triangle.
std::vector<float> deform_edit(const Mesh& source, const Mesh& target, const EditBox& box,
                               const MeshNorm& norm, const std::vector<float>& original, int R) {
    if (source.verts.size() != original.size()) throw std::runtime_error("source vertex count mismatch");
    const auto bvh = TriBvh::build(target.verts.data(), target.V(), target.faces.data(), target.F());
    const int D = R + 2;
    using Vec = std::array<float, 3>;
    struct Cell { Vec delta{}; float weight = 0; };
    std::vector<Cell> field(D*D*D);
    auto visit = [&](const float* p, auto fn) {
        int base = 0;
        float frac[3];
        for (int a = 0; a < 3; ++a) {
            const float v = (p[a] + 0.5f) * R;
            base = D * base + int(v);
            frac[a] = v - int(v);
        }
        for (int k = 0; k < 8; ++k) {
            const int x = k >> 2, y = (k >> 1) & 1, z = k & 1;
            float w = (x ? frac[0] : 1-frac[0]) * (y ? frac[1] : 1-frac[1]) * (z ? frac[2] : 1-frac[2]);
            fn(field[base + x*D*D + y*D + z], w);
        }
    };
    auto blend = [&](const float* p) {
        float d = edit_depth(box,p);
        float t = std::clamp(d*R, 0.f, 1.f);
        return t*t*(3-2*t);
    };
    for (size_t i = 0; i < original.size(); i += 3) {
        const float* p = &source.verts[i];
        if (!blend(p)) continue;
        auto hit = bvh.closest(p, 3.f/R);
        if (hit.face < 0) continue;
        visit(p, [&](Cell& cell, float w) {
            for (int a = 0; a < 3; ++a) cell.delta[a] += w * (hit.point[a] - p[a]);
            cell.weight += w;
        });
    }
    for (auto& cell : field)
        if (cell.weight > 0) for (float& x : cell.delta) x /= cell.weight;

    auto out = original;
    size_t moved = 0;
    for (size_t i = 0; i < original.size(); i += 3) {
        const float* p = &source.verts[i];
        float f = blend(p);
        if (!f) continue;
        Vec d{};
        visit(p, [&](const Cell& cell, float w) {
            for (int a = 0; a < 3; ++a) d[a] += w * cell.delta[a];
        });
        // Limit the step to half a lattice cell. The inverse grid rotation is (x,z,-y).
        float len = std::hypot(d[0], d[1], d[2]);
        if (len == 0) continue;
        f *= std::min(1.f, 0.5f / (R * len)) / norm.scale;
        out[i] += f * d[0];
        out[i+1] += f * d[2];
        out[i+2] -= f * d[1];
        if (!std::equal(out.data()+i, out.data()+i+3, original.data()+i)) ++moved;
    }
    if (!moved) throw std::runtime_error("no surface displacement in edit region");
    printf("[edit] moved %zu of %zu source vertices\n", moved, original.size()/3);
    return out;
}

} // namespace trellis
