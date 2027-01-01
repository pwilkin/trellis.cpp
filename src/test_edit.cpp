// Localized edit (docs/spec/32-localized-edit.md): region parsing and frame mapping, structure
// merge, and the sampler's token pinning. The sampler tests use analytic velocities and need no weights.
#include <cmath>
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <string>
#include <vector>

#include <algorithm>
#include <filesystem>
#include <random>
#include <stdexcept>
#include "mesh_glb.h"
#include "trellis_args.h"
#include "edit_region.h"
#include "edit_material.h"
#include "edit_splice.h"
#include <map>
#include "uv_bake.h"
#include "flow_runner.h"
#include "mesh_io.h"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static void test_parse() {
    const float lo[3] = {-1, 0, -2}, hi[3] = {1, 4, 2};
    trellis::EditBox b; std::string err;
    CHECK(trellis::parse_edit_region("top:0.25", lo, hi, b, err));
    CHECK(std::fabs(b.lo[1] - 3.0f) < 1e-6f && std::fabs(b.hi[1] - 4.0f) < 1e-6f);
    CHECK(b.lo[0] == -1 && b.hi[0] == 1 && b.lo[2] == -2 && b.hi[2] == 2);
    CHECK(trellis::parse_edit_region("left", lo, hi, b, err));        // default 0.3 of the X extent
    CHECK(std::fabs(b.hi[0] - (-1 + 2 * 0.3f)) < 1e-6f && b.lo[0] == -1);
    CHECK(trellis::parse_edit_region("front:0.5", lo, hi, b, err));   // front = +Z
    CHECK(b.hi[2] == 2 && std::fabs(b.lo[2]) < 1e-6f);
    CHECK(trellis::parse_edit_region("-1,0,0,1,2,1", lo, hi, b, err));
    CHECK(b.hi[1] == 2 && b.lo[2] == 0);
    CHECK(!trellis::parse_edit_region("top:", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("1,2,3,4,5,6,", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:inf", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:0", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:1.5", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("top:0.25:x", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("middle", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("1,2,3", lo, hi, b, err));
    CHECK(!trellis::parse_edit_region("1,0,0,0,1,1", lo, hi, b, err));   // min above max
}

static void test_frame() {
    // A mesh whose top quarter is the region: after the same normalisation the vertices go through,
    // the top vertices must fall in the grid box and the bottom ones must not.
    trellis::Mesh m;
    m.verts = { 0,0,0,  1,0,0,  0,4,0,  1,4,0,  0,3.2f,1,  0,0.5f,1 };
    m.faces = { 0,1,2, 1,3,2, 4,2,3, 5,0,1 };
    const float lo[3] = {0,0,0}, hi[3] = {1,4,1};
    trellis::EditBox src, grid; std::string err;
    CHECK(trellis::parse_edit_region("top:0.25", lo, hi, src, err));
    trellis::MeshNorm norm;
    CHECK(trellis::normalize_mesh_trellis(m, norm));
    grid = trellis::edit_region_to_grid(src, norm);
    auto inside = [&](int v) { for (int a = 0; a < 3; ++a) if (m.verts[v*3+a] < grid.lo[a] - 1e-5f || m.verts[v*3+a] > grid.hi[a] + 1e-5f) return false; return true; };
    CHECK(inside(2) && inside(3));          // y = 4
    CHECK(inside(4));                        // y = 3.2, inside the top quarter [3, 4]
    CHECK(!inside(0) && !inside(1) && !inside(5));
    // GLB +Z points toward the default front camera, or -Y on the grid.
    CHECK(trellis::parse_edit_region("front:0.5", lo, hi, src, err));
    grid = trellis::edit_region_to_grid(src, norm);
    CHECK(inside(4) && !inside(0) && grid.hi[1] == 0.f);
    for (const char* bad : {"top:1", "3,3,3,4,4,4", "0,0,0,0.001,0.001,0.001"}) {
        auto copy = m;
        bool rejected = false;
        try { trellis::prepare_edit(copy, norm, bad); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
}

static void test_merge() {
    // 4^3 grid; box covers the upper half in grid-z (cells z >= 2)
    trellis::EditBox box; for (int a = 0; a < 3; ++a) { box.lo[a] = -0.5f; box.hi[a] = 0.5f; } box.lo[2] = 0.0f;
    const std::vector<std::array<int,3>> source = { {0,0,0}, {1,1,1}, {1,1,2}, {2,2,3} };
    const std::vector<std::array<int,3>> generated = { {1,1,1}, {3,3,2}, {3,3,3} };
    auto es = trellis::merge_edit_structure(source, generated, 4, box);
    // kept: (0,0,0) and (1,1,1) (z < 2); the source cells inside the region are dropped;
    // generated cells inside the region: (3,3,2) and (3,3,3); generated (1,1,1) is outside -> ignored.
    CHECK(es.coords.size() == 4);
    int kept = 0; for (int i : es.source_index) kept += i >= 0;
    CHECK(kept == 2);
    CHECK(es.source_index == std::vector<int>({0, 1, -1, -1}));
    for (size_t i = 1; i < es.coords.size(); ++i) CHECK(es.coords[i - 1] < es.coords[i]);   // sorted, unique

}

static void test_edit_grids() {
    using namespace trellis;
    // At 512 the top one percent has no cell center. The fine grids can select it.
    for (int grid : {32, 64, 72, 80, 88, 96}) {
        Mesh mesh;
        mesh.verts = {0,0,0, 1,0,0, 0,1,0};
        mesh.faces = {0,1,2};
        MeshNorm norm;
        EditBox box;
        bool accepted = true;
        try { box = prepare_edit(mesh, norm, "top:0.01", grid); }
        catch (const std::invalid_argument&) { accepted = false; }
        CHECK(accepted == (grid > 32));
        if (!accepted) continue;

        // Two fine voxels in one parent. Drop the top source cell, keep the
        // generated one and ignore generated cells below the selection.
        using Cells = std::vector<std::array<int,3>>;
        const Cells voxels = {{0,0,0}, {15,15,15}, {31,0,grid*16-1}, {32,0,16}};
        const Cells parents = {{0,0,0}, {1,0,grid-1}, {2,0,1}};
        const Cells generated = {{1,1,1}, {1,2,grid-1}};
        const auto merged = merge_edit_structure(parents, generated, grid, box);
        CHECK(merged.source_index == std::vector<int>({0,-1,2}));
        CHECK(merged.coords.size() == edit_token_count(voxels, generated, grid, box));
        CHECK(edit_token_count(voxels, {}, grid, box) == 2);
    }
}

static void test_blend() {
    using namespace trellis;
    using Cells = std::vector<std::array<int,3>>;
    EditBox box{{-1,-1,0},{1,1,1}};
    for (int r : {32,64,72,80,88,96}) {
        const int h = r/2;
        Cells src{{1,1,h+1}, {1,1,h-1}, {1,1,h}, {1,1,h+5}};
        Cells generated{{1,1,h}, {5,5,h}, {5,5,h+5}};
        auto m = merge_edit_structure(src, generated, r, box, 3.f/r);
        CHECK(m.coords == Cells({{1,1,h-1}, {1,1,h}, {1,1,h+1}, {5,5,h+5}}));
        CHECK(m.source_index == std::vector<int>({1,2,0,-1}));
        auto hard = merge_edit_structure(src, generated, r, box, 0);
        CHECK(hard.weight == std::vector<float>({1,0,0,0}));
        CHECK(hard.source_index == std::vector<int>({1,2,-1,-1}));
        CHECK(m.weight[0] == 1 && m.weight[1] < 1 && m.weight[1] > m.weight[2]);
        CHECK(std::fabs(m.weight[2]-0.5f) < 1e-5f && m.weight[3] == 0);
        Cells voxels;
        for (auto c : src) voxels.push_back({16*c[0],16*c[1],16*c[2]});
        voxels.push_back(voxels.front());
        CHECK(edit_token_count(voxels, generated, r, box, 3.f/r) == m.coords.size());
    }
}

static void test_replay() {
    using namespace trellis;
    using Vec = std::vector<float>;
    SamplerParams sp;
    sp.steps = 2;
    sp.rescale_t = 3;
    sp.guidance_strength = 1;
    // v(t) = 2t integrates exactly to t^2 under midpoint, even on a warped grid.
    FlowPins pins;
    pins.trajectory = invert_flow([](const Vec& x, float t, const FlowCond&) {
        return Vec(x.size(), t/500);
    }, {2,4,8}, {}, {}, sp);
    CHECK(pins.trajectory == std::vector<Vec>({{3,5,9},{2.5625f,4.5625f,8.5625f},{2,4,8}}));
    pins.mask = {1,0.5f,0,0};
    pins.source_index = {2,0,-1,1};
    sp.pins = &pins;
    int step = -1;
    sp.begin_step = [&](int i) { step = i; };
    FlowFwd fwd = [&](const Vec& x, float, const FlowCond&) {
        if (step == 0) CHECK(x == Vec({9,3,7,5}));
        if (step == 1) CHECK(x == Vec({8.5625f,2.78125f,7,5}));
        return Vec(x.size(),0);
    };
    Vec noise{1,2,7,8};
    CHECK(sample_flow(fwd, noise, {}, {}, sp) == Vec({8,2.390625f,7,5}));
    CHECK(step == 1);
    // Two target views share one negative. Every call in a step must
    // see the same source state, including the negative branch.
    const float a = 1, b = 2, negative = 0;
    Vec weights(8,0.5f);
    MultiViewCond views{{&a,&b},&negative,weights.data(),4};
    sp.guidance_strength = 2;
    int calls = 0, negatives = 0;
    auto replay = sample_flow_mv([&](const Vec& x, float t, const FlowCond& c) {
        ++calls;
        if (c.cond == &negative) ++negatives;
        return fwd(x,t,c);
    }, noise, views, sp);
    CHECK(calls == 6 && negatives == 2);
    CHECK(replay == Vec({8,2.390625f,7,5}));
    sp.guidance_strength = 1;
    pins.source_index[0] = 3;
    bool threw = false;
    try { sample_flow(fwd, noise, {}, {}, sp); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    pins.source_index[0] = 2;
    pins.trajectory.pop_back();
    threw = false;
    try { sample_flow(fwd, noise, {}, {}, sp); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

static void test_guided_inversion() {
    using namespace trellis;
    using Vec = std::vector<float>;
    const float positive = 3, negative = 1;
    SamplerParams sp;
    sp.steps = 2;
    sp.gi0 = 0.6f;
    sp.guidance_strength = 2;
    Vec times;
    auto source = invert_flow([&](const Vec&, float t, const FlowCond& c) {
        times.push_back(t);
        return Vec{*c.cond};
    }, {0}, &positive, &negative, sp);
    // First interval uses only positive. The second midpoint uses CFG.
    CHECK(times == Vec({0,250,500,750,750}));
    CHECK(source == std::vector<Vec>({{4},{1.5f},{0}}));
}

static void test_kv() {
    using namespace trellis;
    auto* ctx = ggml_init({2*1024*1024,nullptr,false});
    DiTReference ref{};
    ref.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ref.weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 3);
    auto* src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
    auto* live = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 3);
    const int32_t rows[] = {1,0,0};
    const float weight[] = {1,0,0.25f};
    std::copy_n(rows, 3, static_cast<int32_t*>(ref.rows->data));
    std::copy_n(weight, 3, static_cast<float*>(ref.weight->data));
    for (int i = 0; i < 16; ++i) static_cast<float*>(src->data)[i] = i;
    for (int i = 0; i < 24; ++i) static_cast<float*>(live->data)[i] = i+16;
    auto* out = reuse_attention_rows(ctx, live, src, ref);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    auto* data = static_cast<float*>(out->data);
    for (int i = 0; i < 8; ++i) {
        CHECK(data[i] == 8+i);
        CHECK(data[8+i] == 24+i);
        CHECK(data[16+i] == 24+i);
    }
    // Matching rows can use the source tensor directly.
    ref.rows=nullptr;
    ref.live_weight=ggml_scale_bias(ctx, ref.weight, -1, 1);
    auto* direct=reuse_attention_rows(ctx,live,out,ref);
    auto* graph2=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph2,direct);
    CHECK(ggml_graph_compute_with_ctx(ctx,graph2,1)==GGML_STATUS_SUCCESS);
    auto* mixed=static_cast<float*>(direct->data);
    for (int i=0;i<8;++i) {
        CHECK(mixed[i]==8+i);
        CHECK(mixed[8+i]==24+i);
        CHECK(mixed[16+i]==30+i);
    }
    ggml_free(ctx);
}

static void test_pin() {
    const int N = 4, C = 3;
    std::vector<float> eps(N * C), x0(N * C);
    for (int i = 0; i < N * C; ++i) { eps[i] = 0.1f * (i + 1); x0[i] = -0.2f * (i % 5) + 1.0f; }
    // constant velocity: the free tokens end at eps - v; the pinned ones at x0 exactly
    const float v = 0.5f;
    trellis::FlowFwd fwd = [&](const std::vector<float>& x, float, const trellis::FlowCond&) { return std::vector<float>(x.size(), v); };
    const std::vector<float> cond(8, 0.0f);
    trellis::SamplerParams sp; sp.steps = 6; sp.guidance_strength = 1.0f; sp.rescale_t = 3.0f;
    const unsigned char mask[N] = { 1, 0, 1, 0 };
    trellis::FlowPins pins{{mask, mask + N}, x0};
    sp.pins = &pins;
    std::vector<std::vector<float>> trace;
    const auto out = trellis::sample_flow(fwd, eps, cond.data(), cond.data(), sp, &trace);
    CHECK(trace.size() == 6);
    for (int step = 1; step <= sp.steps; ++step) {
        float u = 1.f - float(step) / sp.steps;
        float t = 3*u / (1+2*u);
        for (int i = 0; i < N*C; ++i)
            if (mask[i/C]) CHECK(std::fabs(trace[step-1][i] - (t*eps[i]+(1-t)*x0[i])) < 1e-6f);
    }
    const std::vector<float> weights(2*N, 0.5f);
    trellis::MultiViewCond mv{{cond.data(), cond.data()}, cond.data(), weights.data(), N};
    CHECK(trellis::sample_flow_mv(fwd, eps, mv, sp) == out);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) {
            const float got = out[n * C + c];
            if (mask[n]) CHECK(std::fabs(got - x0[n * C + c]) < 1e-6f);
            else         CHECK(std::fabs(got - (eps[n * C + c] - v)) < 1e-5f);
        }
    // a mask without the matching latents (or the wrong token count) is rejected, not ignored
    trellis::SamplerParams bad = sp; pins.clean.clear();
    bool threw = false;
    try { trellis::sample_flow(fwd, eps, trellis::FlowCond(cond.data()), trellis::FlowCond(cond.data()), bad); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    threw = false;
    pins.clean = x0; pins.mask.resize(5);
    try { trellis::sample_flow(fwd, eps, trellis::FlowCond(cond.data()), trellis::FlowCond(cond.data()), bad); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

static void test_mask() {
    using namespace trellis;
    constexpr int n = kEditMaskSize;
    // Keep an island in the upper, front, right octant. In grid axes
    // this is +X, -Y, +Z, even on a translated and scaled source.
    std::string bytes(n*n*n,0);
    for (int z=n/2;z<n;z++) for (int y=n/2;y<n;y++) for (int x=n/2;x<n;x++)
        bytes[x+n*(y+n*z)] = 1;
    Mesh src;
    src.verts = {0,0,0, 4,0,0, 0,4,0, 4,4,4, 0,4,4};
    src.faces = {0,1,2, 1,3,2, 2,3,4};
    MeshNorm norm;
    for (int r : {32,64,96}) {
        Mesh mesh=src;
        auto box=prepare_edit_mask(mesh,norm,bytes,r);
        CHECK(edit_depth(box,&mesh.verts[9])>.4f);
        CHECK(edit_depth(box,&mesh.verts[12])<0);
        std::vector<std::array<int,3>> s={{1,1,r-2},{r-2,1,r-2},{r-2,r-2,r-2},{r-2,1,1}};
        auto hard=merge_edit_structure(s,{},r,box);
        CHECK(hard.coords.size()==3);
        CHECK(std::find(hard.coords.begin(),hard.coords.end(),s[1])==hard.coords.end());
        s.push_back({r/2,1,r-2});
        auto soft=merge_edit_structure(s,{},r,box,.1f);
        CHECK(std::count_if(soft.weight.begin(),soft.weight.end(),[](float w){ return w>0 && w<1; })==1);
        CHECK(soft.coords.size()==4);
        const float edge[3]={.05f,-.2f,.2f};
        CHECK(std::fabs(edit_source_weight(edit_depth(box,edge),.1f)-.5f)<.001f);
        Mesh dst=mesh;
        for (size_t i=0;i<dst.verts.size();i+=3) dst.verts[i]-=.01f;
        auto moved=deform_edit(mesh,dst,box,norm,src.verts,r);
        CHECK(moved[9]<src.verts[9]);
        for (size_t i=0;i<moved.size();i++) if (i<9 || i>=12) CHECK(moved[i]==src.verts[i]);
    }
    for (const auto& data : {std::string(8,1),std::string(bytes.size(),0),std::string(bytes.size(),1),std::string(bytes.size(),2)}) {
        Mesh m=src;
        bool rejected=false;
        try { prepare_edit_mask(m,norm,data,32); } catch (const std::invalid_argument&) { rejected=true; }
        CHECK(rejected);
    }
}

static void test_options() {
    using namespace trellis;
    TrellisParams p;
    std::vector<ViewSpec> views;
    std::string err;
    p.image = "front.png";
    p.set_res(512);
    p.edit_mesh = "in.glb";
    CHECK(!resolve_views(p, views, err));
    p.edit_mask = "part.mask";
    CHECK(resolve_views(p, views, err));
    p.edit_region = "top";
    CHECK(!resolve_views(p, views, err));
    p.edit_mask.clear();
    p.edit_source_ss = "mesh.ssc";
    CHECK(!resolve_views(p, views, err));
    p.edit_source_ss.clear();
    p.edit_no_kv = true;
    CHECK(!resolve_views(p, views, err));
    p.edit_source_image = "source.png";
    CHECK(resolve_views(p, views, err));
    p.edit_source_ss = "mesh.ssc";
    p.edit_no_kv = false;
    p.edit_blend = 0.6f;
    CHECK(!resolve_views(p, views, err));
    p.edit_blend = 0.1f;
    p.edit_splice = true;
    CHECK(resolve_views(p, views, err));
    p.edit_preserve = true;
    CHECK(!resolve_views(p, views, err));
    p.edit_preserve = false;
    p.edit_splice = false;
    p.edit_local_texture = true;
    CHECK(resolve_views(p, views, err));
    p.texture = false;
    CHECK(!resolve_views(p, views, err));
    p.texture = true;
    p.edit_preserve = true;
    CHECK(!resolve_views(p, views, err));
    p.edit_local_texture = false;
    p.edit_preserve = true;
    CHECK(resolve_views(p, views, err));
    for (int res : {1024, 1536}) {
        p.set_res(res);
        CHECK(resolve_views(p, views, err));
        p.edit_preserve = false;
        CHECK(resolve_views(p, views, err));
        p.edit_preserve = true;
    }
    p.set_res(768);
    CHECK(!resolve_views(p, views, err));
    p.set_res(1536);
    p.cascade = false;
    CHECK(!resolve_views(p, views, err));
    p.set_res(512);
    p.texture = false;
    CHECK(!resolve_views(p, views, err));
    p.edit_preserve = false;
    CHECK(resolve_views(p, views, err));
    p.refine_mesh = "other.obj";
    CHECK(!resolve_views(p, views, err));
    p.refine_mesh.clear();
    p.family = ModelFamily::Pixal3D;
    CHECK(!resolve_views(p, views, err));
}

static void test_material() {
    using namespace trellis;
    // UVs on the right half of the source are on a separate island.
    Mesh mesh;
    mesh.verts = {-.5f,0,0, 0,0,0, 0,1,0, -.5f,1,0, 0,0,0, .5f,0,0, .5f,1,0, 0,1,0};
    mesh.faces = {0,1,2, 0,2,3, 4,5,6, 4,6,7};
    EditMaterial mat;
    for (int i=0; i<8; ++i) mat.uv.insert(mat.uv.end(), {i<4 ? .25f : .75f,.5f});
    mat.base.width = mat.mr.width = 2;
    mat.base.height = mat.mr.height = 1;
    mat.base.rgb = {255,0,0, 0,255,0};
    mat.mr.rgb = {0,20,240, 0,60,200};
    BakedMesh bm;
    bm.T = 4;
    bm.verts = {-.5f,0,.001f, .5f,0,.001f, .5f,1,.001f, -.5f,1,.001f};
    bm.faces = {0,1,2, 0,2,3};
    // Reverse the target U axis. Copying texture pixels by atlas index would fail.
    bm.uv = {1,0, 0,0, 0,1, 1,1};
    for (int i=0; i<16; ++i) {
        bm.base.insert(bm.base.end(),{0,0,255,255});
        bm.mr.insert(bm.mr.end(),{0,180,40,255});
    }
    const auto target = bm;
    EditBox box{{-1,.25f,-1},{1,2,1}};
    auto owner = rasterize_owner(bm);
    owner[1] = -1;
    auto stats = transfer_edit_material(bm,owner,{mesh,mat,box,.25f});
    CHECK(stats.protected_pixels == 3 && stats.blended == 4 && stats.generated == 8);
    CHECK(bm.verts == target.verts && bm.faces == target.faces && bm.uv == target.uv);
    CHECK(bm.base[1] == 255 && bm.base[12] == 255 && bm.base[6] == 255);
    CHECK(bm.mr[1] == 60 && bm.mr[2] == 200 && bm.mr[14] == 240);
    // Linear-light midpoint between blue and green encodes as sRGB 188.
    CHECK(bm.base[17] == 188 && bm.base[18] == 188);
    CHECK(bm.mr[17] == 120 && bm.mr[18] == 120);
    CHECK(std::equal(bm.base.begin()+32,bm.base.end(),target.base.begin()+32));
    CHECK(std::equal(bm.mr.begin()+32,bm.mr.end(),target.mr.begin()+32));
    bm = target;
    mat.roughness = .5f; mat.metallic = .25f; mat.color[1] = .5f;
    stats = transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(!stats.blended && stats.generated == 12);
    CHECK(bm.base[1] == 188 && bm.mr[1] == 30 && bm.mr[2] == 50);
    CHECK(std::equal(bm.base.begin()+16,bm.base.end(),target.base.begin()+16));
    // A collapsed face is closer to pixel zero than the source plane.
    mesh.verts.insert(mesh.verts.end(), {.375f,.125f,.001f});
    mesh.faces.insert(mesh.faces.end(), {8,8,8});
    mat.uv.insert(mat.uv.end(), {.25f,.5f});
    bm = target;
    transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(bm.base[1] == 188 && bm.mr[1] == 30 && bm.mr[2] == 50);
    // A repeated edge interpolates the last and first columns in linear light.
    mat.color[1] = 1;
    for (size_t i = 0; i < mat.uv.size(); i+=2) mat.uv[i] = 1;
    transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(bm.base[0] == 188 && bm.base[1] == 188);
    mat.base.wrap_s = 33071; // CLAMP_TO_EDGE
    transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(bm.base[0] == 0 && bm.base[1] == 255);
    mat.base.wrap_s = 33648; // MIRRORED_REPEAT
    for (size_t i = 0; i < mat.uv.size(); i+=2) mat.uv[i] = 1.75f;
    transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(bm.base[0] == 255 && bm.base[1] == 0);
    mat.color[1] = .5f;
    // A solid-color material has no images. Factors alone determine the result.
    mat.base = {}; mat.mr = {};
    bm = target;
    transfer_edit_material(bm,owner,{mesh,mat,box,0});
    CHECK(bm.base[0] == 255 && bm.base[1] == 188 && bm.mr[1] == 128 && bm.mr[2] == 64);
}

static void test_material_bake() {
    using namespace trellis;
    Mesh mesh;
    mesh.verts = {-.4f,-.4f,0, .4f,-.4f,0, .4f,.4f,0, -.4f,.4f,0};
    mesh.faces = {0,1,2,0,2,3};
    EditMaterial mat;
    mat.uv.resize(8);
    mat.color[1] = mat.color[2] = 0;
    mat.metallic = 1; mat.roughness = 0;
    MaterialSource src{mesh,mat,{{0,-1,-1},{1,1,1}},.1f};
    std::vector<std::array<int,3>> coords;
    std::vector<float> pbr;
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) for (int k = 0; k < 2; ++k) {
        coords.push_back({i,j,k});
        pbr.insert(pbr.end(), {0,0,1,0,1,1});
    }
    VoxelPbr vox{&coords,&pbr,2,nullptr,&src};
    for (auto bake : {uv_chart_project,uv_box_project,uv_bake}) {
        auto bm = bake(mesh.verts,mesh.V(),mesh.faces,mesh.F(),{},128,&vox,nullptr);
        CHECK(bm.ok());
        int red = 0, blue = 0;
        for (size_t i = 0; i < bm.base.size(); i+=4) {
            if (bm.base[i] == 255 && bm.base[i+2] == 0 && bm.mr[i+2] == 255) ++red;
            if (bm.base[i+2] == 255 && bm.base[i] == 0 && bm.mr[i+1] == 255) ++blue;
        }
        CHECK(red > 64 && blue > 64);
    }
}

static void test_preserve() {
    using namespace trellis;
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("trellis-edit-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(dir)) { CHECK(false); return; }
    const auto input = (dir / "input.glb").string(), output = (dir / "output.glb").string();
    // Two coincident vertices at a UV seam. Nonzero origin and non-unit extent.
    const float v[] = {2,1,1, 4,1,1, 4,1,5, 2,1,5, 4,1,5};
    const int32_t f[] = {0,1,2, 0,4,3};
    const float uv[] = {0,0, 1,0, 1,1, 0,1, 0.9f,1};
    const unsigned char color[] = {27,56,89,255}, mr[] = {0,127,255,255};
    CHECK(write_glb_textured(input.c_str(), v, 5, uv, f, 2, color, mr, 1));
    Mesh mesh, result;
    EditableGlb src, dst;
    std::string err;
    if (!load_mesh(input, mesh, err, &src)) { CHECK(false); return; }
    EditMaterial material;
    Mesh loaded;
    if (load_mesh(input, loaded, err, nullptr, &material)) {
        CHECK(material.uv == std::vector<float>(uv,uv+10));
        CHECK(material.base.width == 1 && material.mr.height == 1);
    } else { CHECK(false); }
    const auto original = src.bin;
    MeshNorm norm;
    auto box = prepare_edit(mesh, norm, "top:0.5");
    Mesh target = mesh;
    for (size_t i = 1; i < target.verts.size(); i += 3) target.verts[i] += 0.01f;
    const auto out = deform_edit(mesh, target, box, norm, src.positions);
    CHECK(std::equal(out.begin(), out.begin()+6, src.positions.begin()));
    CHECK(out[8] < src.positions[8] && out[8] == out[14]);
    CHECK(std::fabs(out[8] - src.positions[8] + 0.04f) < 1e-5f);
    for (int grid : {64, 96}) {
        const auto fine = deform_edit(mesh, target, box, norm, src.positions, grid);
        CHECK(std::equal(fine.begin(), fine.begin()+6, src.positions.begin()));
        CHECK(fine[8] == fine[14]);
        CHECK(std::fabs((src.positions[8] - fine[8]) * norm.scale - 0.5f/grid) < 1e-6f);
    }
    write_edited_glb(output, src, out, mesh.faces);
    if (!load_mesh(output, result, err, &dst)) { CHECK(false); return; }
    CHECK(result.verts == out && result.faces == mesh.faces);
    CHECK(dst.bin.size() == original.size());
    CHECK(std::equal(original.begin()+5*24, original.end(), dst.bin.begin()+5*24));
    CHECK(std::equal(original.begin()+5*12, original.begin()+5*12+24, dst.bin.begin()+5*12));
    // Vertex 2 crosses the opposite edge. Its UV duplicate (4) belongs to
    // another triangle and must follow the correction without opening a crack.
    auto folded = src.positions;
    folded[7] = folded[13] = -1;
    write_edited_glb(output, src, folded, mesh.faces);
    if (!load_mesh(output, result, err, &dst)) { CHECK(false); return; }
    CHECK(result.verts[7] == 2 && result.verts[13] == 2);
    CHECK(std::equal(result.verts.begin(), result.verts.begin()+6, src.positions.begin()));
    fs::remove(input);
    fs::remove(output);
    fs::remove(dir);
}

// Two cones with different tessellations. Split a vertex on the source
// rim like a UV seam. The cut may only remove the selected upper cone.
static void test_repair() {
    using namespace trellis;
    // Two closed bipyramids meet along a single short edge. After contracting
    // that edge, the shared point must split into two separate vertex fans.
    Mesh touch{{0,-.002f,0, 0,.002f,0},{}};
    for (int sign:{-1,1}) {
        int base=touch.V();
        float x=sign*.006f;
        touch.verts.insert(touch.verts.end(),{
            x,0,.005f, x,0,-.005f, x,.005f,0, 2*x,.002f,0, 2*x,-.002f,0, x,-.005f,0});
        int ring[]={0,1,base+2,base+3,base+4,base+5};
        for (int i=0;i<6;++i) {
            int a=ring[i],b=ring[(i+1)%6];
            if (sign>0) std::swap(a,b);
            touch.faces.insert(touch.faces.end(),{base,a,b,base+1,b,a});
        }
    }
    auto wide=touch;
    for (float& x:wide.verts) x*=10;
    CHECK(!repair_edit_patch(wide,0,0));
    CHECK(repair_edit_patch(touch,0,0));
    CHECK(touch.F()==20 && touch.V()==14 && valid_edit_surface(touch));
    auto closed=[](const Mesh& m) {
        std::map<std::pair<int,int>,int> edges;
        for (int i=0;i<m.F();++i) for (int j=0;j<3;++j)
            ++edges[{m.faces[3*i+j],m.faces[3*i+(j+1)%3]}];
        for (auto e:edges) {
            CHECK(e.second==1);
            CHECK(edges.count({e.first.second,e.first.first})==1);
        }
    };
    closed(touch);
    auto clean=touch;
    CHECK(repair_edit_patch(clean,0,0));
    CHECK(clean.verts==touch.verts && clean.faces==touch.faces);
    auto duplicate=touch;
    duplicate.faces.insert(duplicate.faces.end(),touch.faces.begin(),touch.faces.begin()+3);
    duplicate.faces.insert(duplicate.faces.end(),{touch.faces[0],touch.faces[2],touch.faces[1]});
    CHECK(repair_edit_patch(duplicate,0,0));
    CHECK(duplicate.F()==touch.F());
    closed(duplicate);

    auto hole=touch;
    hole.faces.resize(hole.faces.size()-3);
    auto large=hole;
    for (float& x:large.verts) x*=10;
    CHECK(!repair_edit_patch(large,0,0));
    CHECK(repair_edit_patch(hole,0,0));
    CHECK(hole.F()==touch.F());
    closed(hole);

    // Remove the top of a small box. The missing quadrilateral needs a
    // correctly oriented fan, while the other five sides keep their winding.
    Mesh box{{0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1},
             {0,2,1, 0,3,2, 0,1,5, 0,5,4, 1,2,6, 1,6,5, 2,3,7, 2,7,6, 3,0,4, 3,4,7}};
    for (float& x:box.verts) x*=.005f;
    CHECK(repair_edit_patch(box,0,0));
    CHECK(box.F()==14 && box.V()==9 && valid_edit_surface(box));
    closed(box);
    auto reversed=box;
    std::swap(reversed.faces[0],reversed.faces[1]);
    CHECK(!repair_edit_patch(reversed,0,0));
    Mesh crossing{{0,0,0, 1,0,0, 0,1,0, .1f,.1f,-1, .1f,.1f,1, .4f,.1f,0},
                  {0,1,2,3,4,5}};
    CHECK(!valid_edit_surface(crossing));
}

static void test_splice() {
    using namespace trellis;
    auto shape=[](int n,float z,float tip) {
        Mesh m{{0,0,-.2f, 0,0,tip},{}};
        for (int i=0;i<n;++i) {
            double a=6.283185307179586*i/n;
            m.verts.insert(m.verts.end(),{float(.065*std::cos(a)),float(.065*std::sin(a)),z});
            int u=i+2,v=(i+1)%n+2;
            m.faces.insert(m.faces.end(),{0,v,u,1,u,v});
        }
        return m;
    };
    auto source=shape(8,.01f,.18f),target=shape(13,.03f,.25f);
    source.verts.insert(source.verts.end(),{.065f,0,.01f});
    source.faces[2]=10;
    EditBox box{{-1,-1,0},{1,1,1},{}};
    auto join=splice_edit(source,target,box);
    CHECK(join.kept.size()==24 && join.bridges==21 && join.patch.F()==34);
    CHECK(join.rim.size()==8 && join.kept[2]==10);
    for (int i=0;i<8;++i) for (int k=0;k<3;++k)
        CHECK(join.kept[3*i+k]==source.faces[6*i+k]);

    // Replace a solid cap with a handle. The retained bottom fan must remain
    // unchanged while the closed surface gains a through-hole (Euler 2 -> 0).
    Mesh handle;
    constexpr int major=32,minor=16;
    for (int i=0;i<major;++i) for (int j=0;j<minor;++j) {
        const double a=6.283185307179586*i/major,b=6.283185307179586*j/minor;
        const double radius=.085+.035*std::cos(b);
        handle.verts.insert(handle.verts.end(),{float(radius*std::cos(a)),float(.035*std::sin(b)),
                                                float(.12+radius*std::sin(a))});
        int u=i*minor,v=((i+1)%major)*minor,k=(j+1)%minor;
        handle.faces.insert(handle.faces.end(),{u+j,u+k,v+k,u+j,v+k,v+j});
    }
    auto loop=splice_edit(source,handle,box);
    CHECK(loop.kept==join.kept);
    std::map<std::pair<int,int>,int> directed;
    auto add_face=[&](int a,int b,int c) {
        ++directed[{a,b}]; ++directed[{b,c}]; ++directed[{c,a}];
    };
    for (int i=0;i<loop.patch.F();++i) {
        auto p=&loop.patch.faces[3*i];
        add_face(p[0],p[1],p[2]);
    }
    // Remap the UV split at source vertex 10 to the first rim vertex.
    std::map<int,int> rim;
    for (size_t i=0;i<loop.rim.size();++i) rim[loop.rim[i]]=int(i);
    rim[10]=rim.at(2);
    for (size_t i=0;i<loop.kept.size();i+=3)
        add_face(loop.patch.V(),rim.at(loop.kept[i+1]),rim.at(loop.kept[i+2]));
    for (const auto& e:directed) {
        CHECK(e.second==1);
        CHECK(directed.count({e.first.second,e.first.first})==1);
    }
    CHECK((loop.patch.V()+1)-int(directed.size()/2)+(loop.patch.F()+8)==0);

    // Put a single protected mask cell through a cap triangle, away from
    // its corners. None of the other vertices is available for a safe cut
    // once the cap is protected, so this edit must fail without a fallback.
    constexpr int side=kEditMaskSize;
    auto distance=std::make_shared<std::vector<uint16_t>>(side*side*side,0);
    for (int z=0;z<side;++z) for (int y=side/2;y<side;++y)
        for (int x=0;x<side;++x) (*distance)[x+side*(y+side*z)]=y-side/2+1;
    EditBox paint;
    paint.mask=distance;
    CHECK(splice_edit(source,target,paint).bridges==21);
    // All eight source cap faces span the central cell in their bounding boxes.
    (*distance)[48+side*(64+side*48)]=0;
    for (int i=1;i<source.V();++i) CHECK(edit_depth(paint,&source.verts[3*i])>0);
    bool blocked=false;
    try { splice_edit(source,target,paint); }
    catch (const std::runtime_error&) { blocked=true; }
    CHECK(blocked);

    namespace fs=std::filesystem;
    auto path=(fs::temp_directory_path()/("exact-"+std::to_string(std::random_device{}())+".glb")).string();
    EditMaterial mat;
    mat.base={1,1,10497,10497,{27,56,89}};
    mat.mr={1,1,10497,10497,{0,127,255}};
    mat.uv.resize(2*source.V(),.5f);
    EditableGlb glb;
    // Translating the source back from grid coordinates would round away
    // this small nonzero value. The export must copy the original instead.
    MeshNorm norm{{.1f,0,0},1};
    for (int i=0;i<source.V();++i) {
        const float* p=source.verts.data()+3*i;
        glb.positions.insert(glb.positions.end(),{p[0]+.1f,p[2],-p[1]});
    }
    glb.positions[0]=.10000001f;
    BakedMesh bm;
    bm.verts=join.patch.verts;
    bm.faces=join.patch.faces;
    bm.uv.resize(2*join.patch.V(),.5f);
    bm.base={230,47,19,255};
    bm.mr={0,42,128,255};
    bm.T=1;
    write_spliced_glb(path,join,bm,glb,mat,norm,42,nullptr);
    Mesh out;
    EditableGlb captured;
    EditMaterial combined;
    std::string err;
    if (load_mesh(path,out,err,&captured,&combined)) {
        CHECK(out.F()==42 && combined.base.width==18 && combined.base.height==9);
        CHECK(combined.base.rgb[3*(4+4*18)]==27 && combined.base.rgb[3*(13+4*18)]==230);
        for (size_t j=0;j<join.kept.size();++j) for (int k=0;k<3;++k)
            CHECK(out.verts[3*out.faces[j]+k]==glb.positions[3*join.kept[j]+k]);
        std::map<std::array<float,3>,int> ids;
        std::map<std::pair<int,int>,int> edges;
        for (int f=0;f<out.F();++f) {
            int v[3];
            for (int k=0;k<3;++k) {
                auto p=out.verts.data()+3*out.faces[3*f+k];
                v[k]=ids.emplace(std::array<float,3>{p[0],p[1],p[2]},int(ids.size())).first->second;
            }
            for (int k=0;k<3;++k) ++edges[{v[k],v[(k+1)%3]}];
        }
        for (auto e:edges) {
            CHECK(e.second==1);
            CHECK(edges.count({e.first.second,e.first.first})==1);
        }
    } else CHECK(false);
    fs::remove(path);

    bool failed=false;
    bm.faces.pop_back();
    try { write_spliced_glb(path,join,bm,glb,mat,norm,0,nullptr); }
    catch (const std::runtime_error&) { failed=true; }
    CHECK(failed && !fs::exists(path));
    auto reject=[&](Mesh m) {
        try { splice_edit(source,m,box); CHECK(false); }
        catch (const std::runtime_error&) {}
    };
    auto reversed=target;
    std::reverse(reversed.faces.begin(),reversed.faces.end());
    reject(reversed);
    for (size_t i=0;i<target.verts.size();i+=3) target.verts[i]+=.3f;
    reject(target);
    reject(Mesh{});
}

int main() {
    test_repair();
    test_splice();
    test_mask(); test_options(); test_material(); test_material_bake(); test_preserve(); test_blend(); test_replay(); test_guided_inversion(); test_kv();
    test_parse(); test_frame(); test_merge(); test_edit_grids(); test_pin();
    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("trellis-test-edit: all checks passed\n");
    return 0;
}
