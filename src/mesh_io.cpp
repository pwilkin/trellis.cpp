#include "mesh_io.h"
#include "edit_material.h"
#include "stb_image.h"
#ifdef TRELLIS_HAVE_WEBP
#include <webp/decode.h>
#endif
#include <memory>
#include <charconv>
#include <climits>
#include "mesh_glb.h"
#include <stdexcept>
#include <locale>

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

#include <algorithm>
#include <array>
#include <set>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace trellis {

namespace {

std::string lower_ext(const std::string& path) {
    const size_t d = path.find_last_of('.');
    if (d == std::string::npos) return "";
    std::string e = path.substr(d + 1);
    for (char& c : e) c = (char)std::tolower((unsigned char)c);
    return e;
}

// Use cgltf's bundled tokenizer to locate the two position bounds. Preserve the rest
// of the JSON, including material extensions that cgltf does not interpret.
void capture_glb(const cgltf_data& d, EditableGlb& out) {
    auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("Deformation or exact replacement needs a self-contained, static GLB with one "
            "untransformed triangle primitive and packed float positions (no tangents or morphs)");
    };
    require(d.bin && d.buffers_count == 1 && d.buffers[0].data == d.bin &&
            d.meshes_count == 1 && d.nodes_count == 1 && d.nodes[0].mesh &&
            !d.animations_count && !d.skins_count && d.meshes[0].primitives_count == 1);
    const auto& node = d.nodes[0];
    require(!node.has_translation && !node.has_rotation && !node.has_scale &&
            !node.has_matrix && !node.has_mesh_gpu_instancing);
    for (size_t i = 0; i < d.images_count; ++i) require(d.images[i].buffer_view && !d.images[i].uri);
    const auto& prim = d.meshes[0].primitives[0];
    require(prim.type == cgltf_primitive_type_triangles && !prim.targets_count && !prim.has_draco_mesh_compression);
    const cgltf_accessor *pos = nullptr, *normal = nullptr;
    for (size_t i = 0; i < prim.attributes_count; ++i) {
        auto& a = prim.attributes[i];
        require(a.type != cgltf_attribute_type_tangent);
        if (a.type == cgltf_attribute_type_position) { require(!pos); pos = a.data; }
        if (a.type == cgltf_attribute_type_normal) { require(!normal); normal = a.data; }
    }
    require(pos && pos->has_min && pos->has_max && pos->count > 0);
    auto packed_offset = [&](const cgltf_accessor* a) {
        const auto* view = a->buffer_view;
        require(view && !a->is_sparse && a->type == cgltf_type_vec3 &&
                a->component_type == cgltf_component_type_r_32f && a->stride == 12 &&
                a->count == pos->count && view->offset <= d.bin_size && a->offset <= d.bin_size - view->offset);
        const size_t offset = view->offset + a->offset;
        require(a->count <= (d.bin_size - offset) / 12);
        // Never patch bytes another accessor or image also references.
        for (size_t i = 0; i < d.buffer_views_count; ++i) {
            const auto& other = d.buffer_views[i];
            require(!other.has_meshopt_compression);
            if (&other != view)
                require(other.offset >= offset + 12 * a->count || other.offset + other.size <= offset);
        }
        for (size_t i = 0; i < d.accessors_count; ++i)
            require(!d.accessors[i].is_sparse && (&d.accessors[i] == a || d.accessors[i].buffer_view != view));
        for (size_t i = 0; i < d.images_count; ++i) require(d.images[i].buffer_view != view);
        for (size_t i = 0; i < prim.attributes_count; ++i)
            if (prim.attributes[i].data == a) require(prim.attributes[i].type ==
                    (a == pos ? cgltf_attribute_type_position : cgltf_attribute_type_normal));
        return offset;
    };
    out.position_offset = packed_offset(pos);
    out.has_normals = normal != nullptr;
    if (normal) {
        require(!normal->has_min && !normal->has_max);
        out.normal_offset = packed_offset(normal);
    }

    jsmn_parser parser{};
    int count = jsmn_parse(&parser, d.json, d.json_size, nullptr, 0);
    require(count > 0);
    std::vector<jsmntok_t> tok(count);
    jsmn_init(&parser);
    require(jsmn_parse(&parser, d.json, d.json_size, tok.data(), count) == count);
    auto member = [&](int obj, const char* key) {
        require(obj >= 0 && obj < count && tok[obj].type == JSMN_OBJECT);
        int k = obj + 1;
        for (int j = 0; j < tok[obj].size; ++j) {
            require(k >= 0 && k + 1 < count);
            if (cgltf_json_strcmp(&tok[k], (const uint8_t*)d.json, key) == 0) return k + 1;
            k = cgltf_skip_json(tok.data(), k + 1);
        }
        throw std::runtime_error(std::string("missing GLB field ") + key);
    };
    const int accessors = member(0, "accessors");
    require(tok[accessors].type == JSMN_ARRAY && (size_t)tok[accessors].size == d.accessors_count);
    int index = accessors + 1;
    for (auto* a = d.accessors; a != pos; ++a) index = cgltf_skip_json(tok.data(), index);
    for (int i = 0; i < 2; ++i) {
        const auto& t = tok[member(index, i ? "max" : "min")];
        require(t.type == JSMN_ARRAY && t.size == 3);
        out.bounds_start[i] = t.start;
        out.bounds_length[i] = t.end - t.start;
    }
    out.json.assign(d.json, d.json_size);
    const auto* bin = static_cast<const uint8_t*>(d.bin);
    out.bin.assign(bin, bin + d.bin_size);
    out.positions.resize(3 * pos->count);
    std::memcpy(out.positions.data(), bin + out.position_offset, 12 * pos->count);
}

// The bundled cgltf exposes EXT_texture_webp as raw JSON. Resolve its image
// index explicitly, since our own GLBs usually have no PNG fallback.
const cgltf_image* texture_image(const cgltf_data& d, const cgltf_texture& tex) {
    for (size_t i = 0; i < tex.extensions_count; ++i) {
        const auto& e = tex.extensions[i];
        if (std::strcmp(e.name, "EXT_texture_webp")) continue;
#ifndef TRELLIS_HAVE_WEBP
        if (tex.image) return tex.image;
        throw std::runtime_error("WebP source material needs a build with TRELLIS_WEBP=ON");
#else
        jsmn_parser parser{};
        const size_t len = std::strlen(e.data);
        int n = jsmn_parse(&parser, e.data, len, nullptr, 0);
        if (n < 3) throw std::runtime_error("invalid EXT_texture_webp");
        std::vector<jsmntok_t> tokens(n);
        jsmn_init(&parser);
        if (jsmn_parse(&parser, e.data, len, tokens.data(), n) != n || tokens[0].type != JSMN_OBJECT)
            throw std::runtime_error("invalid EXT_texture_webp");
        for (int k = 1; k+1 < n; k = cgltf_skip_json(tokens.data(), k+1)) {
            if (cgltf_json_strcmp(&tokens[k], (const uint8_t*)e.data, "source") != 0) continue;
            const auto& t = tokens[k+1];
            size_t index = 0;
            auto r = std::from_chars(e.data+t.start, e.data+t.end, index);
            if (t.type != JSMN_PRIMITIVE || r.ec != std::errc{} || r.ptr != e.data+t.end || index >= d.images_count)
                throw std::runtime_error("invalid EXT_texture_webp source index");
            return &d.images[index];
        }
        throw std::runtime_error("missing EXT_texture_webp source");
#endif
    }
    return tex.image;
}

void decode_edit_image(const cgltf_data& d, const cgltf_texture_view& view, EditImage& out) {
    if (!view.texture) return; // glTF defaults to a white texture
    if (view.texcoord != 0 || view.has_transform)
        throw std::runtime_error("--edit-local-texture needs untransformed TEXCOORD_0");
    if (const auto* sampler = view.texture->sampler) {
        out.wrap_s = sampler->wrap_s;
        out.wrap_t = sampler->wrap_t;
    }
    const auto* image = texture_image(d, *view.texture);
    const auto* buffer = image ? image->buffer_view : nullptr;
    if (!buffer || buffer->size > INT_MAX || !buffer->size || buffer->offset > d.bin_size ||
        buffer->size > d.bin_size - buffer->offset)
        throw std::runtime_error("--edit-local-texture needs embedded GLB images");
    const auto* bytes = cgltf_buffer_view_data(buffer);
    const int size = (int)buffer->size;
    int w = 0, h = 0, channels = 0;
    const bool webp = size >= 12 && !std::memcmp(bytes,"RIFF",4) && !std::memcmp(bytes+8,"WEBP",4);
    if (webp) {
#ifdef TRELLIS_HAVE_WEBP
        if (!WebPGetInfo(bytes, size, &w, &h)) throw std::runtime_error("invalid WebP image");
#else
        throw std::runtime_error("WebP source material needs a build with TRELLIS_WEBP=ON");
#endif
    } else if (!stbi_info_from_memory(bytes, size, &w, &h, &channels)) {
        throw std::runtime_error("cannot read source image header");
    }
    if (w <= 0 || h <= 0 || (int64_t)w*h > 8192LL*8192)
        throw std::runtime_error("source image exceeds 64 megapixels or has invalid dimensions");
    out.width = w;
    out.height = h;
    const size_t count = (size_t)w*h*3;
    if (webp) {
#ifdef TRELLIS_HAVE_WEBP
        out.rgb.resize(count);
        if (!WebPDecodeRGBInto(bytes, size, out.rgb.data(), count, w*3))
            throw std::runtime_error("cannot decode source WebP");
#endif
    } else {
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
            stbi_load_from_memory(bytes, size, &w, &h, &channels, 3), stbi_image_free);
        if (!rgb || w != out.width || h != out.height) throw std::runtime_error("cannot decode source image");
        out.rgb.assign(rgb.get(), rgb.get()+count);
    }
}

void read_edit_material(const cgltf_data& d, const cgltf_primitive& prim, size_t count, EditMaterial& out) {
    const auto* mat = prim.material;
    if (!mat || !mat->has_pbr_metallic_roughness || mat->alpha_mode != cgltf_alpha_mode_opaque ||
        mat->unlit || prim.targets_count || prim.has_draco_mesh_compression)
        throw std::runtime_error("--edit-local-texture needs a static opaque metallic-roughness material");
    const auto& pbr = mat->pbr_metallic_roughness;
    const cgltf_accessor* uv = nullptr;
    for (size_t i = 0; i < prim.attributes_count; ++i) {
        const auto& a = prim.attributes[i];
        if (a.type == cgltf_attribute_type_texcoord && a.index == 0) uv = a.data;
        if (a.type == cgltf_attribute_type_color)
            throw std::runtime_error("--edit-local-texture does not support vertex color factors");
    }
    out.uv.resize(count*2);
    if (pbr.base_color_texture.texture || pbr.metallic_roughness_texture.texture) {
        if (!uv || uv->count != count || uv->type != cgltf_type_vec2 ||
            cgltf_accessor_unpack_floats(uv, out.uv.data(), out.uv.size()) != out.uv.size())
            throw std::runtime_error("missing or invalid source TEXCOORD_0");
        for (float x : out.uv)
            if (!std::isfinite(x)) throw std::runtime_error("non-finite source UV");
    }
    auto factor = [](float x) {
        if (!(x >= 0 && x <= 1)) throw std::runtime_error("invalid material factor");
        return x;
    };
    for (int i = 0; i < 3; ++i) out.color[i] = factor(pbr.base_color_factor[i]);
    out.metallic = factor(pbr.metallic_factor);
    out.roughness = factor(pbr.roughness_factor);
    decode_edit_image(d, pbr.base_color_texture, out.base);
    decode_edit_image(d, pbr.metallic_roughness_texture, out.mr);
}

bool load_gltf(const std::string& path, Mesh& out, std::string& err, EditableGlb* original, EditMaterial* material, bool embedded_only) {
    cgltf_options opt{};
    cgltf_data* data = nullptr;
    cgltf_result r = cgltf_parse_file(&opt, path.c_str(), &data);
    if (r != cgltf_result_success) { err = "cannot parse glTF: " + path; return false; }
    struct Guard { cgltf_data* d; ~Guard() { cgltf_free(d); } } guard{data};
    if ((material || original) && (!data->bin || data->buffers_count != 1 || data->buffers[0].uri)) {
        err = material ? "--edit-local-texture requires a self-contained GLB" : "--edit-preserve requires a self-contained GLB";
        return false;
    }
    if (embedded_only) {
        for (size_t i = 0; i < data->buffers_count; ++i) {
            const char* uri = data->buffers[i].uri;
            if (uri && std::strncmp(uri,"data:",5)) {
                err = "Upload a self-contained mesh without external buffers";
                return false;
            }
        }
    }
    r = cgltf_load_buffers(&opt, data, path.c_str());
    if (r != cgltf_result_success) { err = "cannot load glTF buffers: " + path; return false; }
    if (cgltf_validate(data) != cgltf_result_success) { err = "invalid glTF: " + path; return false; }

    if (original) capture_glb(*data, *original);
    if (material) {
        if (data->skins_count || data->animations_count)
            throw std::runtime_error("--edit-local-texture requires a static mesh");
        *material = {};
    }
    std::vector<float> verts;
    std::vector<int32_t> faces;
    for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
        const cgltf_node* node = &data->nodes[ni];
        if (!node->mesh) continue;
        float M[16];
        cgltf_node_transform_world(node, M);   // column-major
        for (cgltf_size pi = 0; pi < node->mesh->primitives_count; ++pi) {
            const cgltf_primitive* prim = &node->mesh->primitives[pi];
            if (prim->type != cgltf_primitive_type_triangles) continue;
            const cgltf_accessor* pos = nullptr;
            for (cgltf_size a = 0; a < prim->attributes_count; ++a)
                if (prim->attributes[a].type == cgltf_attribute_type_position) pos = prim->attributes[a].data;
            if (!pos || pos->count == 0) continue;
            const int64_t base = (int64_t)verts.size() / 3;
            if (base + (int64_t)pos->count > INT32_MAX) { err = "mesh too large"; return false; }
            if (material) {
                if (base) throw std::runtime_error("--edit-local-texture requires one triangle primitive");
                read_edit_material(*data, *prim, pos->count, *material);
                if (original && (prim->material->normal_texture.texture || prim->material->occlusion_texture.texture ||
                                 prim->material->emissive_texture.texture || prim->material->double_sided))
                    throw std::runtime_error("Exact replacement needs a single-sided GLB without normal, occlusion or emissive maps");
            }
            std::vector<float> p(pos->count * 3);
            if (cgltf_accessor_unpack_floats(pos, p.data(), p.size()) != p.size()) {
                err = "cannot read POSITION accessor"; return false;
            }
            for (cgltf_size v = 0; v < pos->count; ++v) {
                const float x = p[v * 3], y = p[v * 3 + 1], z = p[v * 3 + 2];
                verts.push_back(M[0] * x + M[4] * y + M[8]  * z + M[12]);
                verts.push_back(M[1] * x + M[5] * y + M[9]  * z + M[13]);
                verts.push_back(M[2] * x + M[6] * y + M[10] * z + M[14]);
            }
            // A negative-determinant transform mirrors the mesh; flip winding to keep it outward.
            const float det = M[0] * (M[5] * M[10] - M[9] * M[6]) - M[4] * (M[1] * M[10] - M[9] * M[2])
                            + M[8] * (M[1] * M[6] - M[5] * M[2]);
            const bool flip = det < 0;
            auto push_tri = [&](cgltf_size a, cgltf_size b, cgltf_size c) -> bool {
                if (a >= pos->count || b >= pos->count || c >= pos->count) return false;
                faces.push_back((int32_t)(base + a));
                faces.push_back((int32_t)(base + (flip ? c : b)));
                faces.push_back((int32_t)(base + (flip ? b : c)));
                return true;
            };
            if (prim->indices) {
                const cgltf_size n = prim->indices->count / 3 * 3;
                for (cgltf_size i = 0; i < n; i += 3)
                    if (!push_tri(cgltf_accessor_read_index(prim->indices, i),
                                  cgltf_accessor_read_index(prim->indices, i + 1),
                                  cgltf_accessor_read_index(prim->indices, i + 2))) {
                        err = "index out of range in " + path; return false;
                    }
            } else {
                for (cgltf_size i = 0; i + 2 < pos->count; i += 3) push_tri(i, i + 1, i + 2);
            }
        }
    }
    if (faces.empty()) { err = "no triangle primitives in " + path; return false; }
    out.verts = std::move(verts);
    out.faces = std::move(faces);
    return true;
}

bool load_obj(const std::string& path, Mesh& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<float> verts;
    std::vector<int32_t> faces;
    std::string line;
    std::vector<int64_t> poly;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        if (line.size() < 2) continue;
        if (line[0] == 'v' && (line[1] == ' ' || line[1] == '\t')) {
            float x, y, z;
            if (std::sscanf(line.c_str() + 2, "%f %f %f", &x, &y, &z) != 3 ||
                !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                err = "bad vertex at " + path + ":" + std::to_string(lineno); return false;
            }
            verts.push_back(x); verts.push_back(y); verts.push_back(z);
        } else if (line[0] == 'f' && (line[1] == ' ' || line[1] == '\t')) {
            poly.clear();
            std::istringstream is(line.substr(2));
            std::string tok;
            const int64_t nv = (int64_t)verts.size() / 3;
            while (is >> tok) {
                char* end = nullptr;
                const long long i = std::strtoll(tok.c_str(), &end, 10);   // "i", "i/t", "i//n", "i/t/n"
                if (end == tok.c_str() || i == 0) { err = "bad face at " + path + ":" + std::to_string(lineno); return false; }
                const int64_t idx = i > 0 ? i - 1 : nv + i;
                if (idx < 0 || idx >= nv) { err = "face index out of range at " + path + ":" + std::to_string(lineno); return false; }
                poly.push_back(idx);
            }
            for (size_t k = 2; k < poly.size(); ++k) {     // fan triangulation
                faces.push_back((int32_t)poly[0]);
                faces.push_back((int32_t)poly[k - 1]);
                faces.push_back((int32_t)poly[k]);
            }
        }
    }
    if (faces.empty()) { err = "no faces in " + path; return false; }
    if (verts.size() / 3 > (size_t)INT32_MAX) { err = "mesh too large"; return false; }
    out.verts = std::move(verts);
    out.faces = std::move(faces);
    return true;
}

size_t ply_type_size(const std::string& t) {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 0;
}

double read_ply_scalar_le(const uint8_t*& p, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); p += 4; return v; }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); p += 8; return v; }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, p, 2); p += 2; return v; }
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, p, 2); p += 2; return v; }
    if (t == "char" || t == "int8") { int8_t v = (int8_t)*p++; return v; }
    if (t == "uchar" || t == "uint8") { uint8_t v = *p++; return v; }
    return 0.0;
}

bool load_ply(const std::string& path, Mesh& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path; return false; }
    std::string line;
    if (!std::getline(in, line) || line.rfind("ply", 0) != 0) {
        err = "invalid PLY header in " + path;
        return false;
    }
    bool binary_le = false, ascii = false;
    int64_t n_verts = 0, n_faces = 0;
    enum Section { NONE, VERT, FACE, OTHER } sec = NONE;
    struct Prop { std::string type, name; bool is_list = false; std::string count_type; };
    std::vector<Prop> vprops, fprops;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") break;
        std::istringstream ss(line);
        std::string kw;
        ss >> kw;
        if (kw == "format") {
            std::string fmt; ss >> fmt;
            if (fmt == "binary_little_endian") binary_le = true;
            else if (fmt == "ascii") ascii = true;
        } else if (kw == "element") {
            std::string name; int64_t cnt = 0;
            ss >> name >> cnt;
            if (name == "vertex") { sec = VERT; n_verts = cnt; }
            else if (name == "face") { sec = FACE; n_faces = cnt; }
            else sec = OTHER;
        } else if (kw == "property") {
            Prop pr;
            std::string a; ss >> a;
            if (a == "list") {
                pr.is_list = true;
                ss >> pr.count_type >> pr.type >> pr.name;
            } else {
                pr.type = a;
                ss >> pr.name;
            }
            if (sec == VERT) vprops.push_back(pr);
            else if (sec == FACE) fprops.push_back(pr);
        }
    }
    if (!binary_le && !ascii) { err = "unsupported PLY format in " + path; return false; }
    if (n_verts <= 0 || n_verts > INT32_MAX || n_faces <= 0) { err = "empty or invalid PLY counts in " + path; return false; }
    int ix = -1, iy = -1, iz = -1;
    for (int i = 0; i < (int)vprops.size(); ++i) {
        if (vprops[i].name == "x") ix = i;
        else if (vprops[i].name == "y") iy = i;
        else if (vprops[i].name == "z") iz = i;
    }
    if (ix < 0 || iy < 0 || iz < 0) { err = "PLY missing x/y/z vertex properties in " + path; return false; }

    std::vector<float> verts;
    std::vector<int32_t> faces;
    verts.reserve((size_t)n_verts * 3);
    faces.reserve((size_t)n_faces * 3);

    if (ascii) {
        for (int64_t v = 0; v < n_verts; ++v) {
            if (!std::getline(in, line)) { err = "truncated PLY vertices in " + path; return false; }
            std::istringstream ss(line);
            float xyz[3] = {0, 0, 0};
            for (int i = 0; i < (int)vprops.size(); ++i) {
                double val = 0; ss >> val;
                if (i == ix) xyz[0] = (float)val;
                else if (i == iy) xyz[1] = (float)val;
                else if (i == iz) xyz[2] = (float)val;
            }
            verts.insert(verts.end(), xyz, xyz + 3);
        }
        for (int64_t f = 0; f < n_faces; ++f) {
            if (!std::getline(in, line)) { err = "truncated PLY faces in " + path; return false; }
            std::istringstream ss(line);
            int k = 0; ss >> k;
            std::vector<int32_t> poly(k);
            for (int j = 0; j < k; ++j) {
                ss >> poly[j];
                if (poly[j] < 0 || poly[j] >= n_verts) { err = "PLY face index out of range in " + path; return false; }
            }
            for (int j = 1; j + 1 < k; ++j) {
                faces.push_back(poly[0]);
                faces.push_back(poly[j]);
                faces.push_back(poly[j + 1]);
            }
        }
    } else {
        std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const uint8_t* p = buf.data();
        const uint8_t* end = buf.data() + buf.size();
        for (int64_t v = 0; v < n_verts; ++v) {
            float xyz[3] = {0, 0, 0};
            for (int i = 0; i < (int)vprops.size(); ++i) {
                size_t sz = ply_type_size(vprops[i].type);
                if (!sz || p + sz > end) { err = "truncated binary PLY vertices in " + path; return false; }
                double val = read_ply_scalar_le(p, vprops[i].type);
                if (i == ix) xyz[0] = (float)val;
                else if (i == iy) xyz[1] = (float)val;
                else if (i == iz) xyz[2] = (float)val;
            }
            verts.insert(verts.end(), xyz, xyz + 3);
        }
        for (int64_t f = 0; f < n_faces; ++f) {
            for (const auto& pr : fprops) {
                if (pr.is_list) {
                    size_t csz = ply_type_size(pr.count_type);
                    size_t esz = ply_type_size(pr.type);
                    if (!csz || !esz || p + csz > end) { err = "truncated binary PLY faces in " + path; return false; }
                    int k = (int)read_ply_scalar_le(p, pr.count_type);
                    if (k < 0 || p + (size_t)k * esz > end) { err = "truncated binary PLY face list in " + path; return false; }
                    std::vector<int32_t> poly(k);
                    for (int j = 0; j < k; ++j) poly[j] = (int32_t)read_ply_scalar_le(p, pr.type);
                    if (pr.name == "vertex_indices" || pr.name == "vertex_index") {
                        for (int j = 0; j < k; ++j)
                            if (poly[j] < 0 || poly[j] >= n_verts) { err = "PLY face index out of range in " + path; return false; }
                        for (int j = 1; j + 1 < k; ++j) {
                            faces.push_back(poly[0]);
                            faces.push_back(poly[j]);
                            faces.push_back(poly[j + 1]);
                        }
                    }
                } else {
                    size_t sz = ply_type_size(pr.type);
                    if (!sz || p + sz > end) { err = "truncated binary PLY face prop in " + path; return false; }
                    p += sz;
                }
            }
        }
    }
    if (faces.empty()) { err = "no faces in " + path; return false; }
    out.verts = std::move(verts);
    out.faces = std::move(faces);
    return true;
}

}  // namespace

bool load_mesh(const std::string& path, Mesh& out, std::string& err, EditableGlb* original, EditMaterial* material, bool embedded_only) {
    char magic[4] = {0, 0, 0, 0};
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open " + path; return false; }
        const size_t n = std::fread(magic, 1, 4, f);
        std::fclose(f);
        if (n < 4) { err = "file too short: " + path; return false; }
    }
    const std::string ext = lower_ext(path);
    try {
        if (std::memcmp(magic, "glTF", 4) == 0 || ext == "glb" || ext == "gltf") return load_gltf(path, out, err, original, material, embedded_only);
        if (material) { err = "--edit-local-texture requires a GLB"; return false; }
        if (original) { err = "--edit-preserve requires a GLB"; return false; }
        if (ext == "obj") return load_obj(path, out, err);
        if (ext == "ply" || std::memcmp(magic, "ply\n", 4) == 0 || std::memcmp(magic, "ply\r", 4) == 0) return load_ply(path, out, err);
    } catch (const std::exception& e) {
        err = std::string("failed to load ") + path + ": " + e.what();
        return false;
    }
    err = "unsupported mesh format (expected .glb, .gltf, .obj or .ply): " + path;
    return false;
}

// A smooth offset can still fold a narrow triangle. Reduce only the offsets
// involved, including all UV seam copies, then recheck their neighbours.
static void limit_edit_folds(const std::vector<float>& source, std::vector<float>& edited,
                             const std::vector<int32_t>& faces) {
    using Point = std::array<float, 3>;
    using Normal = std::array<double, 3>;
    auto point = [&](size_t i) { return Point{source[i], source[i+1], source[i+2]}; };
    auto normal = [&](const std::vector<float>& pos, size_t i) {
        const float* a = pos.data() + 3u * faces[i];
        const float* b = pos.data() + 3u * faces[i+1];
        const float* c = pos.data() + 3u * faces[i+2];
        Normal u, v;
        for (int k = 0; k < 3; ++k) {
            u[k] = double(b[k]) - a[k];
            v[k] = double(c[k]) - a[k];
        }
        return Normal{u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]};
    };
    for (int pass = 0; pass <= 12; ++pass) {
        std::set<Point> affected;
        for (size_t i = 0; i < faces.size(); i += 3) {
            const auto a = normal(source, i);
            if (a == Normal{}) continue;
            const auto b = normal(edited, i);
            if (a[0]*b[0] + a[1]*b[1] + a[2]*b[2] > 0) continue;
            for (int k = 0; k < 3; ++k) affected.insert(point(3u * faces[i+k]));
        }
        if (affected.empty()) return;
        if (pass == 12) throw std::runtime_error("edit would fold a triangle. Adjust the edit region");
        printf("[edit] reducing displacement at %zu positions to prevent folded triangles\n", affected.size());
        for (size_t i = 0; i < source.size(); i += 3) {
            if (!affected.count(point(i))) continue;
            for (int k = 0; k < 3; ++k)
                edited[i+k] = float((double(source[i+k]) + edited[i+k]) * 0.5);
        }
    }
}

void write_edited_glb(const std::string& path, EditableGlb& original,
                      std::vector<float> positions, const std::vector<int32_t>& faces) {
    if (positions.empty() || positions.size() != original.positions.size())
        throw std::runtime_error("edited vertex count changed");
    if (!std::all_of(positions.begin(), positions.end(), [](float x){ return std::isfinite(x); }))
        throw std::runtime_error("non-finite edited positions");
    limit_edit_folds(original.positions, positions, faces);
    auto& bin = original.bin;
    std::memcpy(bin.data() + original.position_offset, positions.data(), positions.size() * sizeof(float));
    if (original.has_normals) {
        auto normals = welded_normals_gltf(positions.data(), positions.size()/3, faces.data(), faces.size()/3);
        for (size_t i = 0; i < positions.size(); i += 3)
            if (!std::equal(positions.data()+i, positions.data()+i+3, original.positions.data()+i))
                std::memcpy(bin.data() + original.normal_offset + i*4, normals.data()+i, 12);
    }
    std::string json = original.json;
    // Replace the later span first so the earlier offset stays valid.
    const int last = original.bounds_start[0] > original.bounds_start[1] ? 0 : 1;
    for (int kind : {last, 1-last}) {
        float bound[3] = {positions[0], positions[1], positions[2]};
        for (size_t i = 0; i < positions.size(); ++i) {
            float& b = bound[i % 3];
            b = kind ? std::max(b, positions[i]) : std::min(b, positions[i]);
        }
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s.precision(9);
        s << '[' << bound[0] << ',' << bound[1] << ',' << bound[2] << ']';
        json.replace(original.bounds_start[kind], original.bounds_length[kind], s.str());
    }
    while (json.size() % 4) json.push_back(' ');
    const uint64_t bytes = 28ull + bin.size() + json.size();
    if (bytes > UINT32_MAX) throw std::runtime_error("edited GLB too large");
    const uint32_t header[] = {0x46546c67, 2, (uint32_t)bytes, (uint32_t)json.size(), 0x4e4f534a};
    const uint32_t chunk[] = {(uint32_t)bin.size(), 0x004e4942};
    std::ofstream out(path, std::ios::binary);
    out.write((const char*)header, sizeof(header));
    out.write(json.data(), json.size());
    out.write((const char*)chunk, sizeof(chunk));
    out.write((const char*)bin.data(), bin.size());
    out.close();
    if (!out) throw std::runtime_error("cannot write edited GLB: " + path);
}

bool normalize_mesh_trellis(Mesh& m, MeshNorm& norm) {
    if (m.verts.size() < 9) return false;
    double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
    for (size_t i = 0; i < m.verts.size(); i += 3)
        for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], (double)m.verts[i + a]); hi[a] = std::max(hi[a], (double)m.verts[i + a]); }
    const double ext = std::max({ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] });
    if (!(ext > 0) || !std::isfinite(ext)) return false;
    for (int a = 0; a < 3; ++a) norm.center[a] = (float)((lo[a] + hi[a]) / 2);
    norm.scale = (float)(0.99999 / ext);
    for (size_t i = 0; i < m.verts.size(); i += 3) {
        const float x = (m.verts[i]     - norm.center[0]) * norm.scale;
        const float y = (m.verts[i + 1] - norm.center[1]) * norm.scale;
        const float z = (m.verts[i + 2] - norm.center[2]) * norm.scale;
        m.verts[i] = x; m.verts[i + 1] = -z; m.verts[i + 2] = y;
        for (int a = 0; a < 3; ++a) m.verts[i + a] = std::min(0.5f, std::max(-0.5f, m.verts[i + a]));
    }
    return true;
}

void restore_mesh_transform(std::vector<float>& v, const MeshNorm& norm) {
    // grid (x, y, z) = (gx, -gz_glTF, gy_glTF)  =>  glTF centre (cx, cy, cz) is (cx, -cz, cy) in grid axes.
    const float c[3] = { norm.center[0], -norm.center[2], norm.center[1] };
    const float inv = 1.0f / norm.scale;
    for (size_t i = 0; i + 2 < v.size(); i += 3)
        for (int a = 0; a < 3; ++a) v[i + a] = v[i + a] * inv + c[a];
}

}  // namespace trellis
