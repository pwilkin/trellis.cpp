#include "print_cli.h"
#include "print_mesh.h"
#include "mesh_io.h"
#include "httplib.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace trellis {
namespace {
namespace fs = std::filesystem;
using Bytes = std::string_view;

std::string read(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read " + path.string());
    std::string data(fs::file_size(path), '\0');
    if (data.empty() || !in.read(data.data(), data.size()))
        throw std::runtime_error("Empty or incomplete file " + path.string());
    return data;
}

void write(const fs::path &file, Bytes data) {
    if (file.empty()) return;
    std::ofstream out(file, std::ios::binary);
    out.write(data.data(), data.size());
    out.close();
    if (!out) throw std::runtime_error("Could not write " + file.string());
}

uint32_t word(Bytes bytes, size_t i) {
    auto p = reinterpret_cast<const unsigned char *>(bytes.data() + i);
    return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24;
}

float number(Bytes bytes, size_t i) {
    uint32_t bits = word(bytes, i);
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

struct Outputs {
    fs::path stl, before, map, before_map, comparison, regions, csv, overlay;
    bool compare() const {
        return !before.empty() || !before_map.empty() || !comparison.empty() || !regions.empty() ||
               !csv.empty() || !overlay.empty();
    }
    void validate(std::vector<fs::path> inputs) const {
        for (auto &f : {stl, before, map, before_map, comparison, regions, csv, overlay}) {
            if (f.empty()) continue;
            if (fs::is_symlink(f) || (fs::exists(f) && !fs::is_regular_file(f)))
                throw std::invalid_argument("Choose a regular output file");
            for (const auto &other : inputs)
                if (fs::weakly_canonical(fs::absolute(f)) == fs::weakly_canonical(fs::absolute(other)) ||
                    (fs::exists(f) && fs::exists(other) && fs::equivalent(f, other)))
                    throw std::invalid_argument("Use separate input and output files");
            inputs.push_back(f);
        }
        if (stl.extension() != ".stl" && stl.extension() != ".STL")
            throw std::invalid_argument("Choose a separate .stl file");
    }

    void save(Bytes bytes, double pitch) const {
        if (bytes.size() < 84) throw std::runtime_error("Missing binary STL");
        const size_t n = word(bytes, 80), end = 84 + 50 * n, mapped = end + 4 * n;
        if (!n || n > 5000000 ||
            (compare() ? bytes.size() <= 2 * mapped + 8 * n || word(bytes, mapped + 80) != n
                       : bytes.size() != (map.empty() ? end : mapped)))
            throw std::runtime_error("Incomplete print response or unavailable wall map");
        write(stl, bytes.substr(0, end));
        write(map, bytes.substr(0, mapped));
        if (!compare()) return;
        write(comparison, bytes);
        write(before, bytes.substr(mapped, end));
        write(before_map, bytes.substr(mapped, mapped));
        write(regions, bytes.substr(2 * mapped + 8 * n));
        if (csv.empty() && overlay.empty()) return;
        std::ofstream table, ply;
        if (!csv.empty()) {
            table.open(csv);
            table << "face,region,before_mm,after_mm,displacement_mm\n" << std::setprecision(9);
        }
        if (!overlay.empty()) {
            ply.open(overlay);
            ply << "ply\nformat ascii 1.0\nelement vertex " << 3 * n
                << "\nproperty float x\nproperty float y\nproperty float z\nproperty float displacement_mm\n"
                   "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face "
                << n << "\nproperty list uchar int vertex_indices\nend_header\n"
                << std::setprecision(9);
        }
        for (size_t i = 0; i < n; ++i) {
            float shift = number(bytes, 2 * mapped + 4 * i);
            if (!csv.empty())
                table << i << ',' << word(bytes, 2 * mapped + 4 * n + 4 * i) << ','
                      << number(bytes, mapped + end + 4 * i) << ',' << number(bytes, end + 4 * i) << ','
                      << shift << '\n';
            if (!overlay.empty()) {
                const char *color = !shift                       ? "98 119 142"
                                    : shift > pitch * .25 + 1e-5 ? "255 113 188"
                                                                 : "66 219 230";
                for (int j = 0; j < 3; ++j) {
                    const size_t p = 96 + 50 * i + 12 * j;
                    ply << number(bytes, p) << ' ' << number(bytes, p + 4) << ' ' << number(bytes, p + 8)
                        << ' ' << shift << ' ' << color << '\n';
                }
            }
        }
        if (!overlay.empty()) {
            for (size_t i = 0; i < 3 * n; i += 3)
                ply << "3 " << i << ' ' << i + 1 << ' ' << i + 2 << '\n';
            ply.close();
            if (!ply) throw std::runtime_error("Could not write displacement overlay");
        }
        if (!csv.empty()) {
            table.close();
            if (!table) throw std::runtime_error("Could not write face readings");
        }
    }
};
} // namespace

int print_main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr
            << "Usage: trellis-print input.glb output.stl [options]\n"
               "       trellis-cli print input.obj output.stl [options]\n"
               "  --height-mm 120 --wall-mm 1.2 --grid 256 --close-radius 1 --largest-only\n"
               "  --reinforce | --reinforce-thin | --preserve-detail    --smooth 0..5\n"
               "  --regions all|largest|top:N|1,3  OR  --region-base preview.stl --region-mask faces.bin\n"
               "  --region-strength auto|20..180  (default 100, requires a selection)\n"
               "  --before original.stl --wall-map after.bin --before-map original.bin\n"
               "  --regions-json regions.json --faces-csv faces.csv --displacement-ply changes.ply\n"
               "  --comparison pair.bin --server http://127.0.0.1:8080\n";
        return argc == 2 && Bytes(argv[1]) == "--help" ? 0 : 1;
    }
    try {
        PrintOptions o;
        Outputs output;
        output.stl = argv[2];
        fs::path input = argv[1], base, mask;
        std::vector<fs::path> inputs{input};
        bool smooth = false, strength = false;
        std::string server;
        httplib::MultipartFormDataItems fields;
        for (int i = 3; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--reinforce") {
                o.reinforce = true;
                continue;
            }
            if (key == "--reinforce-thin") {
                o.reinforce_thin = true;
                continue;
            }
            if (key == "--preserve-detail") {
                o.detail = true;
                continue;
            }
            if (key == "--largest-only") {
                o.largest_only = true;
                continue;
            }
            if (++i == argc || !*argv[i]) throw std::invalid_argument("Missing value for " + key);
            std::string arg = argv[i];
            if (key == "--server") {
                server = arg;
                continue;
            }
            if (key == "--before") {
                output.before = arg;
                continue;
            }
            if (key == "--wall-map") {
                output.map = arg;
                continue;
            }
            if (key == "--before-map") {
                output.before_map = arg;
                continue;
            }
            if (key == "--regions-json") {
                output.regions = arg;
                continue;
            }
            if (key == "--faces-csv") {
                output.csv = arg;
                continue;
            }
            if (key == "--displacement-ply") {
                output.overlay = arg;
                continue;
            }
            if (key == "--comparison") {
                output.comparison = arg;
                continue;
            }
            if (key == "--region-base") {
                base = arg;
                continue;
            }
            if (key == "--region-mask") {
                mask = arg;
                continue;
            }
            size_t end = 0;
            if (key == "--grid")
                o.grid = std::stoi(arg, &end);
            else if (key == "--smooth") {
                o.smooth = std::stoi(arg, &end);
                smooth = true;
            } else if (key == "--close-radius")
                o.close_radius = std::stoi(arg, &end);
            else if (key == "--height-mm")
                o.height_mm = std::stod(arg, &end);
            else if (key == "--wall-mm")
                o.wall_mm = std::stod(arg, &end);
            else if (key == "--regions" && o.regions.empty()) {
                o.regions = arg;
                end = arg.size();
            } else if (key == "--region-strength" && !strength) {
                strength = true;
                if (arg == "auto") {
                    o.auto_strength = true;
                    end = arg.size();
                } else
                    o.region_strength = std::stoi(arg, &end);
            } else
                throw std::invalid_argument("Unknown or repeated option " + key);
            if (end != arg.size()) throw std::invalid_argument("Invalid value for " + key);
            auto field = key.substr(2);
            std::replace(field.begin(), field.end(), '-', '_');
            fields.push_back({field, arg, "", ""});
        }
        if (int(o.reinforce) + int(o.reinforce_thin) + int(o.detail) > 1)
            throw std::invalid_argument("Choose one reinforcement mode");
        if (mask.empty() != base.empty() || (!mask.empty() && !o.regions.empty()) ||
            (strength && mask.empty() && o.regions.empty()))
            throw std::invalid_argument("Specify --regions or a matching --region-base and --region-mask");
        if (o.detail && !smooth) o.smooth = 3;
        if (!mask.empty()) {
            inputs.push_back(base);
            inputs.push_back(mask);
        }
        output.validate(inputs);
        o.comparison = output.compare();
        const bool mapped = o.comparison || !output.map.empty() || !mask.empty();
        o.heatmap = mapped || !o.regions.empty();
        const auto type = o.comparison ? comparison_type : mapped ? wall_map_type : "model/stl";
        std::string stats, body;
        if (!server.empty()) {
            if (server.rfind("http://", 0) != 0) throw std::invalid_argument("Use an http:// server URL");
            fields.push_back(
                {"mesh", read(input), "mesh" + input.extension().string(), "application/octet-stream"});
            if (!mask.empty()) {
                fields.push_back({"region_base", read(base), "preview.stl", "application/octet-stream"});
                fields.push_back({"region_mask", read(mask), "faces.bin", "application/octet-stream"});
            }
            if (o.largest_only) fields.push_back({"largest_only", "on", "", ""});
            fields.push_back({"reinforce",
                              o.detail           ? "detail"
                              : o.reinforce_thin ? "thin"
                              : o.reinforce      ? "on"
                                                 : "off",
                              "", ""});
            httplib::Client client(server);
            client.set_read_timeout(600);
            auto res = client.Post("/print", {{"Accept", type}}, fields);
            if (!res) throw std::runtime_error(httplib::to_string(res.error()));
            if (res->status != 200) throw std::runtime_error(res->body.substr(0, 512));
            stats = res->get_header_value("X-Print-Stats");
            if (res->get_header_value("Content-Type") != type || stats.empty() ||
                ((!o.regions.empty() || !mask.empty()) &&
                 stats.find("\"region_selected\"") == std::string::npos))
                throw std::runtime_error("Missing print measurements or incompatible server");
            body = std::move(res->body);
        } else {
            Mesh mesh;
            std::string error, original, selected;
            if (!mask.empty()) {
                original = read(base);
                selected = read(mask);
                o.region_mask = selected;
                o.region_base = original;
            }
            if (!load_mesh(argv[1], mesh, error)) throw std::runtime_error(error);
            auto result = prepare_print(mesh, o);
            stats = result.stats_json();
            body = mapped ? std::move(result).encode(o.comparison) : std::move(result.stl);
        }
        if (!mask.empty() && !o.comparison && output.map.empty() && body.size() >= 84) {
            if (body.size() != 84 + 54ull * word(body, 80)) throw std::runtime_error("Incomplete wall map");
            body.resize(84 + 50ull * word(body, 80));
        }
        double pitch = 0;
        if (!output.overlay.empty()) {
            constexpr Bytes key = "\"pitch_mm\":";
            const auto at = stats.find(key);
            if (at == std::string::npos) throw std::runtime_error("Missing grid pitch");
            pitch = std::stod(stats.substr(at + key.size()));
        }
        output.save(body, pitch);
        std::cout << stats << '\n';
    } catch (const std::exception &e) {
        std::cerr << "trellis-print: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
} // namespace trellis
