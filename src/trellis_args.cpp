#include "trellis_args.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>

namespace trellis {

bool parse_camera_arg(const std::string& name, const char* value, TrellisParams& p, std::string& error) {
    char* end = nullptr;
    errno = 0;
    if (name == "extend-pixel") {
        const long n = std::strtol(value, &end, 10);
        if (end == value || *end || errno == ERANGE || n < 0 || n > INT_MAX) {
            error = "extend-pixel must be a nonnegative integer";
            return false;
        }
        p.extend_pixel = (int)n;
        return true;
    }
    const float n = std::strtof(value, &end);
    if (end == value || *end || errno == ERANGE || !std::isfinite(n) || n <= 0 ||
        (name == "fov" && n >= 180)) {
        error = name == "fov" ? "fov must be finite and between 0 and 180 degrees"
                              : "mesh-scale must be finite and positive";
        return false;
    }
    if (name == "fov") p.fov_deg = n;
    else p.mesh_scale = n;
    return true;
}

bool parse_faces_arg(const char* value, TrellisParams& p, std::string& error) {
    if (std::string(value) == "auto") { p.faces = -1; return true; }
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end || errno == ERANGE || n < kQemFacesMin || n > INT_MAX) {
        error = "faces must be an integer >= " + std::to_string(kQemFacesMin) + " (or auto)";
        return false;
    }
    p.faces = (int)n;
    return true;
}

bool parse_atlas_arg(const char* value, TrellisParams& p, std::string& error) {
    if (std::string(value) == "auto") { p.tex = -1; return true; }
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end || errno == ERANGE || n < kAtlasMin || n > kAtlasMax) {
        error = "atlas must be an integer from " + std::to_string(kAtlasMin) + " to " +
                std::to_string(kAtlasMax) + " (or auto)";
        return false;
    }
    p.tex = (int)n;
    return true;
}

bool check_faces_compat(const TrellisParams& p, std::string& error) {
    if (p.faces > 0 && p.decim >= 0) {
        error = "faces sets the QEM decimation target and cannot be combined with --decim";
        return false;
    }
    return true;
}

bool parse_mv_stages(const std::string& value, unsigned& out, std::string& error) {
    if (value == "all")  { out = 7; return true; }
    if (value == "none") { out = 0; return true; }
    unsigned bits = 0;
    size_t b = 0;
    while (b <= value.size()) {
        size_t e = value.find(',', b);
        if (e == std::string::npos) e = value.size();
        const std::string t = value.substr(b, e - b);
        if      (t == "ss")    bits |= 1u;
        else if (t == "shape") bits |= 2u;
        else if (t == "tex")   bits |= 4u;
        else { error = "mv-stages expects a comma list of ss,shape,tex (or all / none), got '" + value + "'"; return false; }
        b = e + 1;
    }
    out = bits;
    return true;
}

bool blend_params_of(const TrellisParams& p, BlendParams& out, std::string& error) {
    BlendParams bp;
    if (!(p.blend_temp > 0.0f) || !std::isfinite(p.blend_temp)) {
        error = "blend-temp must be a positive number";
        return false;
    }
    if (!std::isfinite(p.yaw_offset)) { error = "yaw-offset must be finite"; return false; }
    if (!parse_front_axis(p.front_axis, bp.front)) {
        error = "front-axis must be one of -y, +y, +x, -x, ref-z, ref-x (got '" + p.front_axis + "')";
        return false;
    }
    bp.temperature = p.blend_temp;
    bp.yaw_offset = p.yaw_offset;
    out = bp;
    return true;
}

bool resolve_views(const TrellisParams& p, std::vector<ViewSpec>& out, std::string& error) {
    std::vector<ViewSpec> v;
    if (!p.image.empty()) v.push_back(ViewSpec{ p.image, 0.0f, 0.0f });
    for (const ViewSpec& s : p.views) v.push_back(s);
    if (v.empty()) {
        error = p.refine_mesh.empty() ? "no input image (give <image.png>, --image or --view)"
                                      : "--refine-mesh needs at least one view image (--image or --view)";
        return false;
    }
    if ((int)v.size() > kMaxViews) {
        error = "at most " + std::to_string(kMaxViews) + " views are supported (got " + std::to_string(v.size()) + ")";
        return false;
    }
    BlendParams bp;
    if (!blend_params_of(p, bp, error)) return false;
    if (p.family == ModelFamily::Pixal3D && (v.size() > 1 || !p.refine_mesh.empty())) {
        error = "--model pixal3d does not support multi-view conditioning (--view) or --refine-mesh yet;"
                " use --model trellis, or pass a single image.";
        return false;
    }
    if ((p.family == ModelFamily::Direct3D || p.direct3d || !p.texture_mesh.empty()) &&
        (v.size() > 1 || !p.refine_mesh.empty())) {
        error = "--model direct3d and --texture-mesh use single-image conditioning and cannot be combined with --view or --refine-mesh";
        return false;
    }
    if (p.has_edit_options()) {
        if (p.edit_mesh.empty() || (p.edit_region.empty() == p.edit_mask.empty())) {
            error = "Give --edit-mesh and exactly one of --edit-region or --edit-mask";
            return false;
        }
        if (p.family != ModelFamily::Trellis || p.direct3d || !p.texture_mesh.empty() ||
            !p.refine_mesh.empty() || !p.coarse_mesh.empty() || p.retopo || p.bg_only ||
            !p.dump_post.empty() || !p.refine_restore ||
            (p.hr_res != 512 && p.hr_res != 1024 && p.hr_res != 1536) || p.cascade != (p.hr_res > 512)) {
            error = "--edit-mesh requires --model trellis --res 512|1024|1536 and standalone GLB output "
                    "(no refine, texture-mesh, retopo, bg-only or dump-post)";
            return false;
        }
        if (p.edit_splice && (p.edit_preserve || !p.texture || p.normal_map || p.webp==1)) {
            error = "--edit-splice needs textured regeneration without --edit-preserve, WebP or normal maps";
            return false;
        }
        if (p.edit_local_texture && (p.edit_preserve || !p.texture)) {
            error = "--edit-local-texture requires textured regeneration. Omit --edit-preserve and --no-texture";
            return false;
        }
        if (p.edit_source_image.empty() && (!p.edit_source_ss.empty() || p.edit_no_kv)) {
            error = "--edit-source-ss and --edit-no-kv require --edit-source-image";
            return false;
        }
        if (p.edit_blend != -1.f && !(p.edit_blend >= 0 && p.edit_blend <= 0.5f)) {
            error = "--edit-blend must be between 0 and 0.5";
            return false;
        }
        if (p.edit_preserve && (!p.texture || p.faces >= 0 || p.decim >= 0 || p.normal_map ||
                                p.band > 0 || p.tex > 0 || p.tex_res > 0 || p.webp >= 0 || !p.copyright.empty())) {
            error = "--edit-preserve keeps the input GLB material, metadata and topology. "
                    "Omit texture, copyright and decimation options";
            return false;
        }
    }
    out = std::move(v);
    return true;
}

const char* model_family_name(ModelFamily f) {
    if (f == ModelFamily::Pixal3D) return "pixal3d";
    if (f == ModelFamily::Direct3D) return "direct3d";
    return "trellis";
}

void print_usage(const char* argv0, bool server) {
    if (server) {
        fprintf(stderr,
            "usage: %s [--host H] [--port P] [--models DIR] [--gpu N] [generation defaults...]\n",
            argv0);
    } else {
        fprintf(stderr,
            "Print an existing mesh with trellis-cli print --help\n"
            "usage: %s <image.png> <out.glb> [options]\n"
            "   or: %s --image <image.png> --output <out.glb> [options]\n",
            argv0, argv0);
    }
    fprintf(stderr,
        "\n"
        "  -i, --image PATH        input image                  (image->3D)\n"
        "  -o, --output PATH       output .glb                  (default model.glb)\n"
        "      --view PATH[:AZ[:EL]]  add a view of the same object (repeatable; multi-view\n"
        "                          conditioning). AZ/EL in degrees: 0 front, 90 camera on the\n"
        "                          object's right as seen from the front (viewer +X), 180 back,\n"
        "                          270 left; EL +90 top. AZ may be a name: front|back|left|\n"
        "                          right|top|bottom. The positional/--image input is view 0\n"
        "                          (front). Up to 12 views; each costs one flow forward per step.\n"
        "                            trellis-cli front.png out.glb --view back.png:180\n"
        "                            trellis-cli --view f.png:0 --view r.png:90 --view b.png:180\n"
        "                                        --view l.png:270 -o out.glb\n"
        "      --blend-temp F      multi-view blend sharpness (softmax temperature, default 2.0)\n"
        "      --front-axis NAME   where the object's front lies on the latent grid: -y (default,\n"
        "                          TRELLIS canonical) | +y | +x | -x | ref-z | ref-x (the last two\n"
        "                          reproduce ComfyUI-Trellis2's front_axis 'z' / 'x' exactly)\n"
        "      --yaw-offset DEG    added to every view's azimuth (default 0)\n"
        "      --mv-stages LIST    stages that blend views: ss,shape,tex | all | none (default all;\n"
        "                          the others use the first view only)\n"
        "      --edit-mesh PATH    edit a mesh from the target image(s) (needs shape_enc)\n"
        "      --edit-region SPEC  top|bottom|left|right|front|back[:fraction] (default 0.3) or\n"
        "                          xmin,ymin,zmin,xmax,ymax,zmax in source axes (Y up, front +Z)\n"
        "      --edit-mask PATH    painted 96^3 byte mask from Studio instead of --edit-region\n"
        "      --edit-blend F      soften the boundary inside the selection (fraction of longest\n"
        "                          side, 0 to 0.5, 0 = hard cut)\n"
        "      --edit-source-image PATH  invert source shape and reuse self-attention\n"
        "      --edit-source-ss PATH     also invert structure (tools/encode_edit_source.py)\n"
        "      --edit-local-texture  transfer source GLB color, metallic and roughness outside\n"
        "                            the edit and blend across --edit-blend (GLB only)\n"
        "      --edit-splice       replace only selected triangles and join to the original GLB\n"
        "                          (repairs the new part, transfers material, needs a compatible rim)\n"
        "      --edit-no-kv        keep inversion but disable attention reuse\n"
        "      --edit-preserve     deform a static GLB on its original topology, keeping\n"
        "                          UVs and materials. Otherwise regenerate the surface.\n"
        "      --refine-mesh PATH  re-generate an existing mesh (.glb/.gltf/.obj) from the view(s):\n"
        "                          its voxels fix the shape SLAT coordinates; the sparse-structure\n"
        "                          and LR stages are skipped\n"
        "      --refine-coords M   auto (default) | encoder | voxel: where the refine coordinates\n"
        "                          come from (encoder needs shape_enc.gguf; auto falls back to voxel)\n"
        "      --refine-restore-transform on|off\n"
        "                          map the refined mesh back to the input's position and scale\n"
        "                          (default on)\n"
        "      --copyright TEXT    glTF asset.copyright metadata\n"
        "  -m, --models DIR        GGUF model directory\n"
        "      --model FAMILY      trellis (default) | pixal3d | direct3d — which model family\n"
        "                          to run. pixal3d swaps DINOv3 cross-attention for view-aligned\n"
        "                          projection; direct3d runs Direct3D-V3 sparse surface refinement\n"
        "                          (paired with TRELLIS.2 PBR texturing unless --no-texture).\n"
        "      --texture-mesh PATH texture an existing mesh (.glb/.gltf/.obj/.ply) from the input\n"
        "                          image using TRELLIS.2 shape_enc + tex_flow + tex_dec\n"
        "      --direct3d          alias for --model direct3d\n"
        "      --coarse-mesh PATH  coarse input mesh (.glb/.gltf/.obj/.ply) for Direct3D-V3\n"
        "                          (if omitted, TRELLIS.2 Stage-1 generates one automatically)\n"
        "      --geom-image PATH   separate image for Direct3D-V3 geometry conditioning\n"
        "                          (default: same as --image)\n"
        "      --d3d-steps N       Direct3D-V3 flow-matching steps               (default 10)\n"
        "      --d3d-cfg F         Direct3D-V3 CFG scale                         (default 7.0)\n"
        "      --d3d-max-tokens N  Direct3D-V3 max active 8^3 patches per stage  (default 20000)\n"
        "      --fov DEG           pixal3d: horizontal field of view of the input image, which\n"
        "                          fixes the projection camera (default 49.13, Pixal3D's own).\n"
        "                          Upstream estimates this with MoGe-2; that model is not ported,\n"
        "                          so a wrong FOV shows up as geometry drifting off the silhouette.\n"
        "      --mesh-scale F      pixal3d: object scale inside the unit grid   (default 1.0)\n"
        "      --extend-pixel N    pixal3d: push the camera's virtual image border outward by N\n"
        "                          pixels of a 512 frame (default 0). Rarely useful: background\n"
        "                          removal already reframes around the subject, and extending\n"
        "                          past the cutout projects onto pixels that do not exist.\n"
        "      --no-naf            pixal3d: skip NAF guided upsampling (needs no naf.gguf, but\n"
        "                          the shape/texture stages then lose their high-frequency\n"
        "                          projection branch)\n"
        "      --gpu N             GPU index, <0 = CPU          (default 0)\n"
        "      --backend NAME      force a ggml backend: Vulkan | HTP | CPU | ...\n"
        "                          (HTP is the Qualcomm Hexagon NPU. Default: auto.\n"
        "                          Run trellis-devices to list what this build sees.\n"
        "                          Needed on Snapdragon, where the NPU and the Adreno\n"
        "                          GPU both register as GPU devices.)\n"
        "  -t, --threads N         CPU backend threads (default: all cores. ggml's own\n"
        "                          default is 4 regardless of core count.)\n"
        "      --sched on|off      run graphs through the multi-backend scheduler so ops\n"
        "                          the chosen backend cannot execute fall back to another\n"
        "                          (default: on unless the backend is the CPU). Required\n"
        "                          for --backend HTP, whose op coverage is partial.\n"
        "      --vulkan-fallback  with HTP, try Vulkan before CPU for unsupported ops\n"
        "                          (same as TRELLIS_VULKAN_FALLBACK=1)\n"
        "      --no-vulkan-fallback\n"
        "                          disable Vulkan fallback even if the environment enables it\n"
        "  -v, --verbose           per-stage timings, graph node counts, and a heartbeat\n"
        "                          while a backend compute is running (TRELLIS_VERBOSE=1;\n"
        "                          =2 also dumps the per-op histogram of each graph)\n"
        "  -s, --seed N            RNG seed                     (default 0, random)\n"
        "      --steps N           flow sampler steps (default 12). Lower is faster and\n"
        "                          rougher; useful for backend bring-up, where a CPU and\n"
        "                          an NPU run at the same N stay directly comparable.\n"
        "      --res 512|1024|1536 geometry resolution\n"
        "      --max-tokens N      HR token budget              (default 49152)\n"
        "      --bg-removal MODE   auto | threshold | birefnet   (default: auto -- a pre-matted\n"
        "                          image keeps its alpha; otherwise BiRefNet when its model\n"
        "                          is present. The plain threshold matte cuts out specular\n"
        "                          highlights, which the flow then turns into holes.)\n"
        "      --birefnet          alias for --bg-removal birefnet\n"
        "      --no-texture        geometry only\n"
        "      --xatlas            xatlas UV unwrap (default)\n"
        "      --box-uv            voxel-native box projection (faster)\n"
        "      --band N            narrow-band DC remesh band width (default: auto —\n"
        "                          res/512, i.e. 1 @512 / 2 @1024, which suppresses the\n"
        "                          res-1024 outer-skin speckle; N forces that width)\n"
        "      --exterior          keep the outside of the textured remesh for solid\n"
        "                          objects (fills cavities, uses CPU QEM; default off)\n"
        "      --faces N           QEM decimation face target, >= 1000 (default 300K @1024\n"
        "                          and @1536 / 150K @512). Lower = lighter asset, faster\n"
        "                          UV unwrap; e.g. 50000 for a game prop\n"
        "      --decim GRID        legacy cluster-grid decimation instead of QEM\n"
        "                          (0 = keep the full-res mesh); not combinable with --faces\n"
        "      --atlas PX          UV atlas size (alias --tex), 256..8192 (default 2048 @1024 / 1024 @512)\n"
        "      --tex-res N         texture PBR resolution 512/1024 (default: auto — drops\n"
        "                          a dense res-1024 decode to a clean res-512 PBR volume)\n"
        "      --webp on|off       encode GLB textures as WebP (default: on when built with\n"
        "                          WebP support, off for --edit-local-texture). Off uses PNG.\n"
        "      --normal-map on|off bake a tangent-space normal map from the dense remeshed\n"
        "                          shell onto the decimated mesh (3rd GLB texture; default off)\n"
        "      --dump-bg           also write the background-removal cutout as <out>_cutout.png\n"
        "      --dump-post PATH    write the raw decoded mesh + sparse PBR volume to PATH and\n"
        "                          exit (skips remesh/decimate/UV/bake/GLB) -- for external\n"
        "                          post-processing pipelines\n"
        "      --bg-only           background removal only: write the cutout and skip the rest\n"
        "      --retopo GRID FIRST_FACES FINAL_FACES  native quad export (retopo build)\n"
        "      --retopo-atlas PX   quad atlas size: 1024, 2048, 4096 (default 4096)\n"
        "      --retopo-no-weld-fill  skip initial weld/fill before tetra remesh\n"
        "      --retopo-dual-pbr  decode 1024 PBR for quad export with 512 primary PBR\n"
        "      --retopo-workdir DIR   large intermediates (default .codex/retopo/runs)\n"
        "      --f32               f32 sparse-conv compute\n"
        "      --fa-fast           force F16 K/V + fast accumulation (default on HTP)\n"
        "      --fa-f32            use BF16 K/V + F32 accumulation (HTP opt-out)\n"
        "      --no-fa             disable FlashAttention\n"
        "      --require-gpu       refuse CPU fallback\n"
        "      --gss F  --gsh F    guidance strengths\n"
        "      --host H  --port P  trellis-server bind address\n"
        "      --voxply            also dump the voxel point cloud as .ply\n"
        "      --dump-slat         dump the structured latent to disk\n"
        "  -h, --help              show this help\n");
}

bool parse_args(int argc, char** argv, TrellisParams& p) {
    int positional = 0;
    std::string edit_res = std::to_string(p.hr_res);

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "[trellis] %s needs a value\n", name); return nullptr; }
            return argv[++i];
        };
        auto need = [&](const char* name) -> const char* {
            const char* v = next(name);
            return v;
        };
        auto integer = [&](const char* value, int& target) -> bool {
            try {
                size_t used=0;
                const int parsed=std::stoi(value,&used);
                if (used!=std::strlen(value)) throw std::invalid_argument("trailing characters");
                target=parsed;
                return true;
            } catch (...) {
                fprintf(stderr,"[trellis] invalid integer: %s\n",value);
                return false;
            }
        };

        if      (a == "-h" || a == "--help")    { p.help = true; return false; }
        else if (a == "-i" || a == "--image")   { const char* v = need(a.c_str()); if (!v) return false; p.image = v; }
        else if (a == "-o" || a == "--output")  { const char* v = need(a.c_str()); if (!v) return false; p.output = v; }
        else if (a == "--view")                 { const char* v = need(a.c_str()); if (!v) return false;
                                                  ViewSpec vs; std::string error;
                                                  if (!parse_view_spec(v, vs, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; }
                                                  p.views.push_back(vs); }
        else if (a == "--blend-temp")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  char* end = nullptr; const float f = std::strtof(v, &end);
                                                  if (end == v || *end || !std::isfinite(f) || f <= 0) { fprintf(stderr, "[trellis] --blend-temp must be a positive number\n"); return false; }
                                                  p.blend_temp = f; }
        else if (a == "--front-axis")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  FrontAxis fa;
                                                  if (!parse_front_axis(v, fa)) { fprintf(stderr, "[trellis] --front-axis must be one of -y, +y, +x, -x, ref-z, ref-x\n"); return false; }
                                                  p.front_axis = v; }
        else if (a == "--yaw-offset")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  char* end = nullptr; const float f = std::strtof(v, &end);
                                                  if (end == v || *end || !std::isfinite(f)) { fprintf(stderr, "[trellis] --yaw-offset must be a number of degrees\n"); return false; }
                                                  p.yaw_offset = f; }
        else if (a == "--mv-stages")            { const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_mv_stages(v, p.mv_stages, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--edit-mesh" || a == "--edit-region" || a == "--edit-mask") {
            const char* v = need(a.c_str());
            if (!v || !*v) return false;
            (a == "--edit-mesh" ? p.edit_mesh : a == "--edit-mask" ? p.edit_mask : p.edit_region) = v;
        }
        else if (a == "--edit-source-image" || a == "--edit-source-ss") {
            const char* v = need(a.c_str());
            if (!v || !*v) return false;
            (a == "--edit-source-image" ? p.edit_source_image : p.edit_source_ss) = v;
        }
        else if (a == "--edit-local-texture")    { p.edit_local_texture = true; }
        else if (a == "--edit-no-kv")            { p.edit_no_kv = true; }
        else if (a == "--edit-blend") {
            const char* v = need(a.c_str()); if (!v) return false;
            char* end = nullptr;
            const float width = std::strtof(v, &end);
            if (v == end || *end || !(width >= 0 && width <= 0.5f)) {
                fprintf(stderr, "[trellis] --edit-blend must be between 0 and 0.5\n");
                return false;
            }
            p.edit_blend = width;
        }
        else if (a == "--edit-splice")          { p.edit_splice = true; }
        else if (a == "--edit-preserve")        { p.edit_preserve = true; }
        else if (a == "--refine-mesh")          { const char* v = need(a.c_str()); if (!v) return false; p.refine_mesh = v; }
        else if (a == "--refine-coords")        { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v, "auto") == 0)    p.refine_coords = -1;
                                                  else if (std::strcmp(v, "voxel") == 0)   p.refine_coords = 0;
                                                  else if (std::strcmp(v, "encoder") == 0) p.refine_coords = 1;
                                                  else { fprintf(stderr, "[trellis] --refine-coords must be auto, encoder or voxel\n"); return false; } }
        else if (a == "--refine-restore-transform") { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v,"on")==0  || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0)  p.refine_restore = true;
                                                  else if (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) p.refine_restore = false;
                                                  else { fprintf(stderr, "[trellis] --refine-restore-transform must be on or off\n"); return false; } }
        else if (a == "--copyright")            { const char* v = need(a.c_str()); if (!v) return false; p.copyright = v; }
        else if (a == "-m" || a == "--models")  { const char* v = need(a.c_str()); if (!v) return false; p.models = v; }
        else if (a == "--model")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v, "trellis") == 0)  { p.family = ModelFamily::Trellis;  p.direct3d = false; }
                                                  else if (std::strcmp(v, "pixal3d") == 0)  { p.family = ModelFamily::Pixal3D;  p.direct3d = false; }
                                                  else if (std::strcmp(v, "direct3d") == 0) { p.family = ModelFamily::Direct3D; p.direct3d = true;  }
                                                  else { fprintf(stderr, "[trellis] unknown model family: %s (trellis|pixal3d|direct3d)\n", v); return false; } }
        else if (a == "--texture-mesh")         { const char* v = need(a.c_str()); if (!v) return false; p.texture_mesh = v; }
        else if (a == "--direct3d")             { p.family = ModelFamily::Direct3D; p.direct3d = true; }
        else if (a == "--coarse-mesh")          { const char* v = need(a.c_str()); if (!v) return false; p.coarse_mesh = v; }
        else if (a == "--geom-image")           { const char* v = need(a.c_str()); if (!v) return false; p.geom_image = v; }
        else if (a == "--d3d-steps")            { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.d3d_steps) || p.d3d_steps <= 0) return false; }
        else if (a == "--d3d-cfg")              { const char* v = need(a.c_str()); if (!v) return false; p.d3d_cfg = (float)atof(v); }
        else if (a == "--d3d-max-tokens")       { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.d3d_max_tokens) || p.d3d_max_tokens <= 0) return false; }
        else if (a == "--fov" || a == "--mesh-scale" || a == "--extend-pixel") {
            const char* v = need(a.c_str()); if (!v) return false;
            std::string error;
            if (!parse_camera_arg(a.substr(2), v, p, error)) {
                fprintf(stderr, "[trellis] %s\n", error.c_str());
                return false;
            }
        }
        else if (a == "--no-naf")               { p.naf = false; }
        else if (a == "--gpu")                  { const char* v = need(a.c_str()); if (!v) return false; p.gpu = atoi(v); }
        else if (a == "--backend")              { const char* v = need(a.c_str()); if (!v) return false; p.backend = v; }
        else if (a == "-t" || a == "--threads") { const char* v = need(a.c_str()); if (!v) return false; p.threads = atoi(v); }
        else if (a == "-v" || a == "--verbose") { p.verbose = true; }
        else if (a == "--steps")                { const char* v = need(a.c_str()); if (!v) return false; p.steps = atoi(v); }
        else if (a == "--sched")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  if (strcmp(v, "on") == 0 || strcmp(v, "1") == 0) p.sched = 1;
                                                  else if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) p.sched = 0;
                                                  else { fprintf(stderr, "[trellis] --sched expects on or off\n"); return false; } }
        else if (a == "--vulkan-fallback")      { p.vulkan_fallback = 1; }
        else if (a == "--no-vulkan-fallback")   { p.vulkan_fallback = 0; }
        else if (a == "-s" || a == "--seed")    { const char* v = need(a.c_str()); if (!v) return false; p.seed = (uint32_t)atoi(v); }
        else if (a == "--res")                  { const char* v = need(a.c_str()); if (!v) return false; edit_res = v; p.set_res(atoi(v)); }
        else if (a == "--max-tokens")           { const char* v = need(a.c_str()); if (!v) return false; p.max_tokens = atoi(v); }
        else if (a == "--bg-removal")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  if (std::strcmp(v, "auto") == 0) p.birefnet = -1;
                                                  else if (std::strcmp(v, "birefnet") == 0) p.birefnet = 1;
                                                  else p.birefnet = 0; }
        else if (a == "--birefnet")             { p.birefnet = 1; }
        else if (a == "--no-texture")           { p.texture = false; }
        else if (a == "--xatlas")               { p.xatlas = true; }
        else if (a == "--box-uv")               { p.xatlas = false; }
        else if (a == "--dump-post")            { const char* v = need(a.c_str()); if (!v) return false; p.dump_post = v; }
        else if (a == "--exterior")             { p.exterior = true; }
        else if (a == "--band")                 { const char* v = need(a.c_str()); if (!v) return false; p.band = atoi(v); }
        else if (a == "--decim")                { const char* v = need(a.c_str()); if (!v) return false; p.decim = atoi(v); }
        else if (a == "--faces")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_faces_arg(v, p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--atlas" || a == "--tex"){ const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_atlas_arg(v, p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--tex-res")              { const char* v = need(a.c_str()); if (!v) return false; p.tex_res = atoi(v); }
        else if (a == "--webp")                 { const char* v = need(a.c_str()); if (!v) return false;
                                                  p.webp = (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) ? 0
                                                         : (std::strcmp(v,"on")==0 || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0) ? 1 : -1; }
        else if (a == "--normal-map")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v,"on")==0  || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0)  p.normal_map = 1;
                                                  else if (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) p.normal_map = 0;
                                                  else { fprintf(stderr, "[trellis] --normal-map must be on or off\n"); return false; } }
        else if (a == "--dump-bg")              { p.dump_bg = true; }
        else if (a == "--bg-only")              { p.bg_only = true; p.dump_bg = true; }
        else if (a == "--retopo")               { const char* g=need(a.c_str()); if (!g) return false;
                                                  const char* f=need(a.c_str()); if (!f) return false;
                                                  const char* q=need(a.c_str()); if (!q) return false;
                                                  p.retopo=true;
                                                  if (!integer(g,p.retopo_grid) || !integer(f,p.retopo_first_faces) ||
                                                      !integer(q,p.retopo_final_faces)) return false; }
        else if (a == "--retopo-atlas")         { const char* v=need(a.c_str()); if (!v) return false;
                                                  if (!integer(v,p.retopo_atlas)) return false; }
        else if (a == "--retopo-no-weld-fill")  { p.retopo_no_weld_fill=true; }
        else if (a == "--retopo-dual-pbr")      { p.retopo_dual_pbr=true; }
        else if (a == "--retopo-workdir")       { const char* v=need(a.c_str()); if (!v) return false; p.retopo_workdir=v; }
        else if (a == "--f32")                  { p.f32 = true; }
        else if (a == "--fa-fast")              { p.fa_fast = 1; }
        else if (a == "--fa-f32")               { p.fa_fast = 0; }
        else if (a == "--no-fa")                { p.no_fa = true; }
        else if (a == "--require-gpu")          { p.require_gpu = true; }
        else if (a == "--gss")                  { const char* v = need(a.c_str()); if (!v) return false; p.gss = (float)atof(v); }
        else if (a == "--gsh")                  { const char* v = need(a.c_str()); if (!v) return false; p.gsh = (float)atof(v); }
        else if (a == "--host")                 { const char* v = need(a.c_str()); if (!v) return false; p.host = v; }
        else if (a == "--port")                 { const char* v = need(a.c_str()); if (!v) return false; p.port = atoi(v); }
        else if (a == "--voxply")               { p.voxply = true; }
        else if (a == "--dump-slat")            { p.dump_slat = true; }
        else if (!a.empty() && a[0] == '-')     { fprintf(stderr, "[trellis] unknown option: %s\n", a.c_str()); return false; }
        else if (positional == 0)               { p.image  = a; positional = 1; }
        else if (positional == 1)               { p.output = a; positional = 2; }
        else                                    { fprintf(stderr, "[trellis] unexpected argument: %s\n", a.c_str()); return false; }
    }
    if (!p.edit_mesh.empty() && edit_res != "512" && edit_res != "1024" && edit_res != "1536") {
        fprintf(stderr, "[trellis] --edit-mesh requires --res 512|1024|1536\n");
        return false;
    }
    if (p.retopo && ((p.retopo_grid!=512 && p.retopo_grid!=1024 && p.retopo_grid!=1536) ||
                     p.retopo_first_faces<0 || p.retopo_final_faces<=0 ||
                     (p.retopo_atlas!=1024 && p.retopo_atlas!=2048 && p.retopo_atlas!=4096) ||
                     p.retopo_workdir.empty())) {
        fprintf(stderr,"[trellis] invalid retopo settings\n");
        return false;
    }
    {
        std::string error;
        if (!check_faces_compat(p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; }
    }
    if (p.exterior && (!p.texture || p.retopo)) {
        fprintf(stderr, "[trellis] --exterior requires the textured remesh without --retopo\n");
        return false;
    }
    if (!p.retopo && p.retopo_no_weld_fill) {
        fprintf(stderr,"[trellis] --retopo-no-weld-fill requires --retopo\n");
        return false;
    }
    const bool dual_pbr_ok = p.retopo && p.tex_res == 512 &&
        (p.direct3d || !p.texture_mesh.empty() ||
         (p.family == ModelFamily::Trellis && p.cascade && p.hr_res == 1024));
    if (p.retopo_dual_pbr && !dual_pbr_ok) {
        fprintf(stderr,"[trellis] --retopo-dual-pbr requires --retopo and --tex-res 512 (with --model trellis --res 1024, --model direct3d, or --texture-mesh)\n");
        return false;
    }
    return true;
}

}  // namespace trellis
