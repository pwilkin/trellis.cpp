// Recover the exterior of the unsigned distance band before extracting faces.
// Preserve the original sub-voxel distances on the outside for interpolation.
#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace trellis::remesh_exterior {

// Sorted, disjoint inclusive z runs, one row per (x,y). Both the wall and
// the air flood use O(res^2 + number of runs) storage.
struct Run {
    int lo, hi;
};
using Row = std::vector<Run>;
struct Grid {
    int n;
    std::vector<Row> rows;
    explicit Grid(int n) : n(n), rows(size_t(n) * n) {}
    Row& at(int x, int y) { return rows[size_t(x) * n + y]; }
    bool contains(int x, int y, int z) const {
        const auto& row = rows[size_t(x) * n + y];
        auto it = std::lower_bound(row.begin(), row.end(), z, [](Run a, int b) { return a.hi < b; });
        return it != row.end() && it->lo <= z;
    }
    static void merge_row(Row& row) {
        if (row.size() < 2) {
            return;
        }
        std::sort(row.begin(), row.end(), [](Run a, Run b) { return a.lo < b.lo; });
        size_t end = 0;
        for (Run r : row) {
            if (r.lo > row[end].hi + 1) {
                row[++end] = r;
            } else {
                row[end].hi = std::max(row[end].hi, r.hi);
            }
        }
        row.resize(end + 1);
    }
    void merge() {
        for (Row& row : rows) {
            merge_row(row);
        }
    }
    // Separable dilation by a box of radius r in all three grid axes.
    void expand(int radius) {
        if (!radius) {
            return;
        }
        for (int step : {1, n}) {
            Grid result(n);
            // Compact one row at a time; storing all overlapping runs
            // until the end of the pass costs O(radius) extra memory.
            Row dest;
            for (int x = 0; x < n; ++x) {
                for (int y = 0; y < n; ++y) {
                    dest.clear();
                    const int pos = step == 1 ? y : x;
                    for (int d = std::max(-pos, -radius); d <= std::min(n - 1 - pos, radius); ++d) {
                        const Row& src = rows[x * n + y + d * step];
                        dest.insert(dest.end(), src.begin(), src.end());
                    }
                    if (step == n) {
                        for (Run& r : dest) {
                            r.lo = std::max(0, r.lo - radius);
                            r.hi = std::min(n - 1, r.hi + radius);
                        }
                    }
                    merge_row(dest);
                    result.at(x, y) = dest;
                }
            }
            rows.swap(result.rows);
        }
    }
};

struct Air {
    int lo, hi, parent;
};

// Complement each wall row to get air runs. Join overlapping air runs in
// adjacent rows (six-connectivity). Union by minimum index makes zero
// the root of every component connected to the outside of the grid.
inline Grid pockets(const Grid& walls) {
    const int n = walls.n;
    std::vector<Air> runs(1, {0, 0, 0});
    std::vector<int> start(walls.rows.size() + 1);
    auto root = [&](int a) {
        while (a != runs[a].parent) {
            runs[a].parent = runs[runs[a].parent].parent;
            a = runs[a].parent;
        }
        return a;
    };
    auto link = [&](int row, int neighbor) {
        int i = start[row], j = start[neighbor];
        while (i < start[row + 1] && j < start[neighbor + 1]) {
            const Air& a = runs[i];
            const Air& b = runs[j];
            if (a.lo <= b.hi && b.lo <= a.hi) {
                const int p = root(i), q = root(j);
                runs[std::max(p, q)].parent = std::min(p, q);
            }
            if (a.hi < b.hi) {
                ++i;
            } else {
                ++j;
            }
        }
    };
    start[0] = 1;
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            const int row = x * n + y;
            int lo = 0;
            auto gap = [&](int hi) {
                if (hi < lo) {
                    return;
                }
                const bool edge = !x || !y || !lo || x == n - 1 || y == n - 1 || hi == n - 1;
                runs.push_back({lo, hi, edge ? 0 : int(runs.size())});
            };
            for (Run r : walls.rows[row]) {
                gap(r.lo - 1);
                lo = r.hi + 1;
            }
            gap(n - 1);
            start[row + 1] = int(runs.size());
            if (x) {
                link(row, row - n);
            }
            if (y) {
                link(row, row - 1);
            }
        }
    }
    Grid enclosed(n);
    for (int row = 0; row < n * n; ++row) {
        for (int k = start[row]; k < start[row + 1]; ++k) {
            if (root(k)) {
                enclosed.rows[row].push_back({runs[k].lo, runs[k].hi});
            }
        }
    }
    return enclosed;
}

// One dual vertex per cell needs a single surface patch in that cell.
// Remove checkerboards on shared faces and opposite-corner contacts in
// cubes. These configurations otherwise produce four-way edges or pinches.
inline bool simple(int mask) {
    // Corner number = x + 2*y + 4*z. Check each square face, then each
    // pair of opposite cube corners, for disconnected signs.
    for (int axis : {1, 2, 4}) {
        int u = axis == 1 ? 2 : 1, v = axis == 4 ? 2 : 4;
        for (int side : {0, axis}) {
            int a = (mask >> side) & 1, b = (mask >> (side + u)) & 1;
            int c = (mask >> (side + v)) & 1, d = (mask >> (side + u + v)) & 1;
            if (a == d && b == c && a != b) {
                return false;
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        int pair = (1 << i) | (1 << (7 - i));
        if (mask == pair || (255 - mask) == pair) {
            return false;
        }
    }
    return true;
}

template <class Ensure> void untangle(Grid& solid, const std::vector<int>& cells, Ensure ensure) {
    // Precompute a minimal, deterministic set of corners to add. Each
    // correction grows the solid, so revisiting affected cubes terminates.
    std::array<int, 256> fix{};
    for (int m = 0; m < 256; ++m) {
        if (!simple(m)) {
            int best = 9;
            for (int k = m + 1; k < 256; ++k) {
                if ((k & m) == m && simple(k)) {
                    int add = int(std::bitset<8>(k ^ m).count());
                    if (add < best) {
                        fix[m] = k ^ m;
                        best = add;
                    }
                }
            }
        }
    }
    std::vector<std::array<int, 3>> pending;
    int corrected = 0;
    auto visit = [&](int x, int y, int z) {
        int mask = 0;
        for (int c = 0; c < 8; ++c) {
            if (solid.contains(x + (c & 1), y + ((c >> 1) & 1), z + (c >> 2))) {
                mask |= 1 << c;
            }
        }
        if (!fix[mask]) {
            return;
        }
        for (int c = 0; c < 8; ++c) {
            if (fix[mask] & (1 << c)) {
                int a = x + (c & 1), b = y + ((c >> 1) & 1), d = z + (c >> 2);
                if (std::min({a, b, d}) < 1 || std::max({a, b, d}) >= solid.n - 1) {
                    continue;
                }
                Row& row = solid.at(a, b);
                auto it = std::lower_bound(row.begin(), row.end(), d, [](Run r, int k) { return r.hi < k; });
                row.insert(it, {d, d});
                ensure(a, b, d, solid);
                ++corrected;
                for (int corner = 0; corner < 8; ++corner) {
                    pending.push_back({a - (corner & 1), b - ((corner >> 1) & 1), d - (corner >> 2)});
                }
            }
        }
    };
    // ensure() can append to cells. Newly affected cubes are in pending.
    const size_t count = cells.size();
    for (size_t i = 0; i < count; i += 3) {
        visit(cells[i], cells[i + 1], cells[i + 2]);
    }
    while (!pending.empty()) {
        auto p = pending.back();
        pending.pop_back();
        visit(p[0], p[1], p[2]);
    }
    solid.merge();
    printf("  exterior: corrected %d ambiguous grid corners\n", corrected);
}

// ensure(x,y,z,solid) extends the sparse contourer's active set to cover
// newly bridged holes. It can append to cells, coords and field.
template <class Ensure>
void fill(int res, int radius, float cell, const std::vector<int>& cells, std::vector<int>& coords,
          std::vector<float>& field, Ensure ensure) {
    Grid solid(res + 1);
    for (size_t i = 0; i < field.size(); ++i) {
        if (field[i] < 0) {
            int z = coords[3 * i + 2];
            solid.at(coords[3 * i], coords[3 * i + 1]).push_back({z, z});
        }
    }
    solid.merge();
    int64_t added = 0;
    // Flood once with expanded walls to stop leaks through small holes.
    // Expand only the enclosed air back to the original wall, then flood
    // at radius zero to catch thin remaining pockets. Expanding the final
    // surface itself would also join nearby fingers.
    for (int r : {radius, 0}) {
        Grid inner(0);
        if (r) {
            Grid sealed = solid;
            sealed.expand(r);
            inner = pockets(sealed);
        } else {
            inner = pockets(solid);
        }
        inner.expand(r);
        for (size_t i = 0; i < solid.rows.size(); ++i) {
            auto& row = solid.rows[i];
            for (Run v : inner.rows[i]) {
                added += v.hi - v.lo + 1;
                row.push_back(v);
            }
        }
        solid.merge();
    }
    if (!added) {
        printf("  exterior: no enclosed volume (radius=%d)\n", radius);
        return;
    }
    auto bridge = [&](int x, int y, int z) {
        if (x < 1 || y < 1 || z < 1 || x >= res || y >= res || z >= res) {
            return;
        }
        ensure(x, y, z, solid);
    };
    {
        // For each pair of neighbouring columns, only the set difference
        // can introduce previously absent x/y crossing edges.
        auto diff = [&](int x, int y, const Row& a, const Row& b) {
            size_t j = 0;
            for (Run r : a) {
                int z = r.lo;
                while (j < b.size() && b[j].hi < z) {
                    ++j;
                }
                for (size_t k = j; k < b.size() && b[k].lo <= r.hi; ++k) {
                    while (z < b[k].lo) {
                        bridge(x, y, z++);
                    }
                    z = std::max(z, b[k].hi + 1);
                }
                while (z <= r.hi) {
                    bridge(x, y, z++);
                }
            }
        };
        for (int x = 1; x < res; ++x) {
            for (int y = 1; y < res; ++y) {
                const Row& a = solid.at(x, y);
                for (Run r : a) {
                    bridge(x, y, r.lo);
                    bridge(x, y, r.hi);
                }
                diff(x, y, a, solid.at(x - 1, y));
                diff(x, y, a, solid.at(x + 1, y));
                diff(x, y, a, solid.at(x, y - 1));
                diff(x, y, a, solid.at(x, y + 1));
            }
        }
    }
    // Check both the original active cells and any new pinhole caps.
    untangle(solid, cells, ensure);
    int64_t flipped = 0;
    for (size_t i = 0; i < field.size(); ++i) {
        if (field[i] >= 0 && solid.contains(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2])) {
            field[i] = -std::max(field[i], 0.5f * cell);
            ++flipped;
        }
    }
    printf("  exterior: interior samples=%lld, updated band corners=%lld, radius=%d\n", (long long)added,
           (long long)flipped, radius);
}
} // namespace trellis::remesh_exterior
