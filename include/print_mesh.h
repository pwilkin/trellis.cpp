#pragma once
#include <string>
#include <vector>
#include <string_view>

namespace trellis {
struct Mesh;
inline constexpr auto wall_map_type = "application/vnd.trellis.wall-map";
inline constexpr auto comparison_type = "application/vnd.trellis.print-comparison";

struct PrintOptions {
    double height_mm = 120, wall_mm = 1.2;
    int grid = 256, close_radius = 1, smooth = 0;
    bool largest_only = false, reinforce = false, reinforce_thin = false, detail = false;
    bool heatmap = false, auto_strength = false, comparison = false;
    std::string regions; // all, largest, top:N or comma-separated area ranks.
    int region_strength = 100; // Percent of the default quarter-cell step.
    std::string_view region_base, region_mask; // Preview STL and one byte per triangle.
};

struct PrintResult {
    std::string stl;
    std::string before_stl, regions_json;
    std::vector<float> before_mm, displacement;
    std::vector<int> region_ids;
    bool auto_strength = false;
    int strengths[10] = {}; // Number of selected regions at 0, 20, ..., 180%.
    int flagged_before = -1, flagged_after = 0;
    double peak_mm = 0;
    int parts = 0, removed = 0, probes = 0, thin = 0;
    int probes_before = 0, thin_before = 0, layers_added = 0, smooth = 0;
    int region_strength = 100;
    int region_selected = 0, region_improved = 0, region_resolved = 0, region_changed = 0;
    int surface_probes = 0, surface_thin = 0;
    int surface_thin_before = 0, surface_passes = 0;
    double surface_xyz[3] = {};
    double pitch_mm = 0, thin_xyz[3] = {};
    bool detail = false, detail_fitted = false;
    int detail_thin = -1; // Nine additional probes per face, or -1 if the fit was discarded.
    // Shortest sub-target path in mm per STL triangle. Zero means no short hit.
    // Empty when not requested or beyond the surface check limits.
    std::vector<float> short_mm;
    std::string stats_json() const;
    // Append measurements to the STL for transfer to wall map clients.
    std::string encode(bool comparison) &&;
};

// Rebuild a copy in millimetres, Z up. Throws on invalid settings or excessive work.
PrintResult prepare_print(const Mesh& mesh, const PrintOptions& options);
}
