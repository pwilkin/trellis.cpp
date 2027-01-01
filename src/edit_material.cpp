#include "edit_material.h"
#include "tri_bvh.h"
#include "uv_bake.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

namespace trellis {
namespace {

float linear(uint8_t value) {
    static const auto table = [] {
        std::array<float,256> entries{};
        for (int i = 0; i < 256; ++i) {
            const float s = i / 255.f;
            entries[i] = s <= 0.04045f ? s/12.92f : std::pow((s+0.055f)/1.055f, 2.4f);
        }
        return entries;
    }();
    return table[value];
}

uint8_t byte(float x) {
    return (uint8_t)std::lround(255.f * std::clamp(x, 0.f, 1.f));
}

uint8_t srgb(float x) {
    return byte(x <= 0.0031308f ? 12.92f*x : 1.055f*std::pow(x, 1.f/2.4f)-0.055f);
}

struct Axis { int i, j; float frac; };

Axis texel(double uv, int n, int wrap) {
    if (wrap == 33071) uv = std::clamp(uv, 0., 1.); // CLAMP_TO_EDGE
    else if (wrap == 33648) uv = std::abs(std::remainder(uv, 2.)); // MIRRORED_REPEAT
    else uv -= std::floor(uv);
    const double x = uv*n - 0.5;
    const int i = (int)std::floor(x);
    auto at = [&](int k) {
        return wrap == 10497 ? (k+n)%n : std::clamp(k, 0, n-1);
    };
    return {at(i), at(i+1), (float)(x-i)};
}

// glTF base color is sRGB. Filter and blend in linear light. Metallic
// and roughness are already linear, in the blue and green channels.
std::array<float,3> sample(const EditImage& img, double u, double v, bool color) {
    if (img.rgb.empty()) return {1,1,1};
    const Axis x = texel(u, img.width, img.wrap_s);
    const Axis y = texel(v, img.height, img.wrap_t);
    std::array<float,3> result;
    for (int c = 0; c < 3; ++c) {
        auto get = [&](int i, int j) {
            uint8_t s = img.rgb[3*((size_t)j*img.width+i)+c];
            return color ? linear(s) : s / 255.f;
        };
        auto row = [&](int j) { return (1-x.frac)*get(x.i,j) + x.frac*get(x.j,j); };
        result[c] = (1-y.frac)*row(y.i) + y.frac*row(y.j);
    }
    return result;
}

// The nearest source triangle identifies the right UV island at a seam.
// Compute barycentrics in double precision for thin source triangles.
bool source_uv(const MaterialSource& source, int face, const float point[3], double& u, double& v) {
    if (face < 0) return false;
    const auto* idx = source.mesh.faces.data()+3*(size_t)face;
    auto vertex = [&](int i) { return source.mesh.verts.data()+3*(size_t)idx[i]; };
    const float *a = vertex(0), *b = vertex(1), *c = vertex(2);
    double xx=0, xy=0, yy=0, xp=0, yp=0;
    for (int k = 0; k < 3; ++k) {
        const double x = (double)b[k]-a[k], y = (double)c[k]-a[k], p = (double)point[k]-a[k];
        xx += x*x; xy += x*y; yy += y*y; xp += x*p; yp += y*p;
    }
    const double d = xx*yy-xy*xy;
    if (!(d > 0)) return false;
    const double wb = std::clamp((yy*xp-xy*yp)/d, 0., 1.);
    const double wc = std::clamp((xx*yp-xy*xp)/d, 0., 1.-wb);
    auto attr = [&](int k) {
        auto uv = [&](int i) { return source.material.uv[2*(size_t)idx[i]+k]; };
        return (1-wb-wc)*uv(0) + wb*uv(1) + wc*uv(2);
    };
    u = attr(0); v = attr(1);
    return std::isfinite(u) && std::isfinite(v);
}

// If a collapsed triangle wins the distance test, repeat the query while
// skipping faces without a usable barycentric frame.
bool project(const MaterialSource& source, const TriBvh& tree, const float p[3], double& u, double& v) {
    auto hit = tree.closest(p);
    if (source_uv(source, hit.face, hit.point, u, v)) return true;
    MaterialSource ref = source;
    auto valid = [](void* ctx, int32_t face, const float q[3]) {
        double s, t;
        return source_uv(*static_cast<const MaterialSource*>(ctx), face, q, s, t);
    };
    hit = tree.closest_filtered(p, valid, &ref, 2.f);
    return source_uv(source, hit.face, hit.point, u, v);
}

bool surface_point(const BakedMesh& bm, int face, int x, int y, float point[3]) {
    const auto* indices = bm.faces.data()+3*(size_t)face;
    const auto* a = bm.uv.data()+2*indices[0];
    const auto* b = bm.uv.data()+2*indices[1];
    const auto* c = bm.uv.data()+2*indices[2];
    const double px = (x+0.5)/bm.T-a[0], py = (y+0.5)/bm.T-a[1];
    const double bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
    const double det = bx*cy-by*cx;
    if (det == 0) return false;
    const double wb = std::clamp((px*cy-py*cx)/det, 0., 1.);
    const double wc = std::clamp((bx*py-by*px)/det, 0., 1.-wb);
    for (int k = 0; k < 3; ++k) {
        auto pos = [&](int i) { return bm.verts[3*indices[i]+k]; };
        point[k] = (float)((1-wb-wc)*pos(0) + wb*pos(1) + wc*pos(2));
    }
    return true;
}

} // namespace

TransferStats transfer_edit_material(BakedMesh& target, const std::vector<int32_t>& owner,
                                     const MaterialSource& source) {
    const auto& mesh = source.mesh;
    const auto& mat = source.material;
    const int T = target.T;
    auto valid_image = [](const EditImage& img) {
        return img.rgb.empty() || (img.width > 0 && img.height > 0 &&
                                   img.rgb.size() == (size_t)img.width*img.height*3);
    };
    if (!valid_image(mat.base) || !valid_image(mat.mr) ||
        T <= 0 || owner.size() != (size_t)T*T || target.base.size() != owner.size()*4 ||
        target.mr.size() != target.base.size() || target.uv.size() != target.verts.size()/3*2 ||
        !mesh.F() || mat.uv.size() != (size_t)mesh.V()*2)
        throw std::invalid_argument("invalid material transfer dimensions");
    const auto tree = TriBvh::build(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F());
    auto rows = [&](int start, int end) {
        TransferStats stats;
        for (int y = start; y < end; ++y) for (int x = 0; x < T; ++x) {
            const size_t t = (size_t)y*T+x;
            if (owner[t] < 0) continue;
            float p[3];
            if ((size_t)owner[t] >= target.faces.size()/3 || !surface_point(target,owner[t],x,y,p))
                throw std::runtime_error("invalid target UV owner");
            const float w = edit_source_weight(edit_depth(source.box,p), source.width);
            if (!w) { ++stats.generated; continue; }
            double u, v;
            if (!project(source, tree, p, u, v))
                throw std::runtime_error("cannot project onto source material");
            const auto base = sample(mat.base,u,v,true);
            const auto mr = sample(mat.mr,u,v,false);
            auto* dst = target.base.data()+4*t;
            auto* params = target.mr.data()+4*t;
            for (int k = 0; k < 3; ++k)
                dst[k] = srgb(w*base[k]*mat.color[k] + (1-w)*linear(dst[k]));
            params[1] = byte(w*mr[1]*mat.roughness + (1-w)*params[1]/255.f);
            params[2] = byte(w*mr[2]*mat.metallic + (1-w)*params[2]/255.f);
            if (w == 1) ++stats.protected_pixels;
            else ++stats.blended;
        }
        return stats;
    };
    const int workers = std::clamp((int)std::thread::hardware_concurrency(), 1, 16);
    const int chunk = std::max(32, (T+workers-1)/workers);
    std::vector<std::future<TransferStats>> jobs;
    for (int y = 0; y < T; y += chunk)
        jobs.push_back(std::async(std::launch::async, rows, y, std::min(T,y+chunk)));
    TransferStats total;
    for (auto& job : jobs) {
        const auto s = job.get();
        total.protected_pixels += s.protected_pixels;
        total.blended += s.blended;
        total.generated += s.generated;
    }
    if (!total.generated && !total.blended && !total.protected_pixels)
        throw std::runtime_error("material transfer found no covered pixels");
    printf("[edit] material: %zu source, %zu blended, %zu generated texels\n",
           total.protected_pixels, total.blended, total.generated);
    return total;
}
} // namespace trellis
