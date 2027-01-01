#include "mesh_io.h"
#include "print_mesh.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>

using namespace trellis;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

static void box(Mesh& m, float x, float y, float z, float w, float h, float d) {
    int v=m.V();
    for (int i=0;i<8;++i)
        m.verts.insert(m.verts.end(), {x+w*(i&1),y+h*((i>>1)&1),z+d*(i>>2)});
    for (int i:{0,1,3, 0,3,2, 4,6,7, 4,7,5, 0,4,5, 0,5,1, 2,3,7, 2,7,6,
               0,2,6, 0,6,4, 1,5,7, 1,7,3}) m.faces.push_back(v+i);
}

static double audit(const PrintResult& r, double height) {
    using P=std::array<float,3>;
    std::map<std::pair<P,P>,int> edges;
    double volume=0, low=1e9, high=-1e9;
    const auto& s=r.stl;
    CHECK(s.size()>84 && (s.size()-84)%50==0);
    for (size_t i=84;i<s.size();i+=50) {
        P pt[3];
        std::memcpy(pt,&s[i+12],36);
        for (int j=0;j<3;++j) {
            const auto &a=pt[j], &b=pt[(j+1)%3];
            CHECK(a!=b);
            CHECK(++edges[std::make_pair(a,b)]==1);
            low=std::min<double>(low,a[2]);
            high=std::max<double>(high,a[2]);
            int k=(j+1)%3, l=(j+2)%3;
            volume+=pt[0][j]*(pt[1][k]*pt[2][l]-pt[1][l]*pt[2][k])/6.;
        }
    }
    for (const auto& e:edges) CHECK(edges.count({e.first.second,e.first.first}));
    CHECK(low==0 && std::abs(high-height)<1e-4);
    return volume;
}

int main() {
    PrintOptions o;
    o.grid=64; o.height_mm=64; o.wall_mm=3;
    Mesh m;
    box(m,0,0,0,63,63,63);
    auto before=m.verts;
    auto solid=prepare_print(m,o);
    CHECK(solid.parts==1 && solid.probes>0 && solid.thin==0 && before==m.verts);
    CHECK(std::abs(audit(solid,64)-64*64*64)<256);
    box(m,18,18,18,20,20,20);
    CHECK(prepare_print(m,o).stl==solid.stl);
    // One missing square in a tessellated face.
    Mesh gap;
    box(gap,0,0,0,63,63,63);
    gap.faces.erase(gap.faces.begin(),gap.faces.begin()+6);
    for (int x=0;x<63;++x) for (int y=0;y<63;++y) {
        if (x>=30 && x<=31 && y>=30 && y<=31) continue;
        int v=gap.V();
        float a=float(x), b=float(y);
        gap.verts.insert(gap.verts.end(),{a,b,0,a+1,b,0,a+1,b+1,0,a,b+1,0});
        for (int j:{0,1,2,0,2,3}) gap.faces.push_back(v+j);
    }
    CHECK(prepare_print(gap,o).stl==solid.stl);
    o.close_radius=0;
    CHECK(audit(prepare_print(gap,o),64)<64000);
    o.close_radius=1;
    // A diagonal contact with the outside at a cube corner is not an
    // opening in the extracted surface. The interior voxel must fill.
    Mesh corner;
    auto dot=[&](float x,float y,float z) {
        int i=corner.V();
        corner.verts.insert(corner.verts.end(), {x,y,z, x+.1f,y,z, x,y+.1f,z});
        corner.faces.insert(corner.faces.end(), {i,i+1,i+2});
    };
    dot(0,0,0); dot(63,63,63);
    for (int x=4;x<=6;++x) for (int y=4;y<=6;++y) for (int z=4;z<=6;++z)
        if (!(x==y && y==z && x<=5)) dot(x,y,z);
    o.close_radius=0;
    auto diagonal=prepare_print(corner,o);
    dot(5,5,5);
    CHECK(prepare_print(corner,o).stl==diagonal.stl);
    o.close_radius=1;
    Mesh thin;
    box(thin,0,0,0,1,63,34);
    auto sheet=prepare_print(thin,o);
    CHECK(sheet.thin>1000 && sheet.short_mm.empty());
    o.heatmap=true;
    auto mapped=prepare_print(thin,o);
    CHECK(mapped.stl==sheet.stl && mapped.short_mm.size()==(sheet.stl.size()-84)/50);
    CHECK(std::count_if(mapped.short_mm.begin(),mapped.short_mm.end(),
          [](float v){return v>0;})==mapped.surface_thin);
    // Flat sides of this plate are two millimetres apart.
    CHECK(std::count(mapped.short_mm.begin(),mapped.short_mm.end(),2.f)>1000);
    // Reinforce only one side of the plate. The opposite flagged faces
    // must keep every STL byte even if their measured path gets longer.
    std::string selected(mapped.short_mm.size(),0);
    for (size_t i=0;i<selected.size();++i) {
        float normal;
        std::memcpy(&normal,&sheet.stl[84+i*50],4);
        selected[i] = mapped.short_mm[i]>0 && normal>.99f;
    }
    o.region_base=sheet.stl;
    o.region_mask=selected;
    auto regional=prepare_print(thin,o);
    CHECK(regional.region_changed>0 && regional.region_improved>0);
    CHECK(regional.region_selected==std::count(selected.begin(),selected.end(),1));
    CHECK(audit(regional,64)>audit(mapped,64));
    for (size_t i=0;i<selected.size();++i) {
        if (!selected[i] && mapped.short_mm[i])
            CHECK(regional.stl.compare(84+50*i,50,sheet.stl,84+50*i,50)==0);
        CHECK(!regional.short_mm[i] || (mapped.short_mm[i] && regional.short_mm[i]>=mapped.short_mm[i]));
    }
    auto rejected=[&] {
        try { prepare_print(thin,o); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    for (int strength : {20, 100, 180}) {
        o.region_strength=strength;
        auto trial=prepare_print(thin,o);
        CHECK(trial.region_strength==strength && trial.region_improved>0);
        if (strength==100) CHECK(trial.stl==regional.stl);
        audit(trial,64);
        double peak=0;
        for (size_t i=0;i<selected.size();++i) {
            if (!selected[i] && mapped.short_mm[i])
                CHECK(trial.stl.compare(84+50*i,50,sheet.stl,84+50*i,50)==0);
            CHECK(!trial.short_mm[i] || (mapped.short_mm[i] && trial.short_mm[i]>=mapped.short_mm[i]));
            for (int j=0;j<3;++j) {
                float a[3],b[3];
                const size_t off=96+50*i+12*j;
                std::memcpy(a,&sheet.stl[off],12);
                std::memcpy(b,&trial.stl[off],12);
                peak=std::max(peak,std::hypot(double(a[0])-b[0],a[1]-b[1],a[2]-b[2]));
            }
        }
        CHECK(peak>0 && peak<=trial.pitch_mm*strength/400+1e-5);
        if (strength!=100) CHECK(trial.stl!=regional.stl);
    }
    for (int invalid : {19,181}) { o.region_strength=invalid; CHECK(rejected()); }
    o.region_strength=100;
    o.auto_strength=true;
    o.comparison=true;
    auto automatic=prepare_print(thin,o);
    CHECK(automatic.before_stl==sheet.stl && automatic.before_mm==mapped.short_mm);
    CHECK(automatic.flagged_after<=automatic.flagged_before);
    CHECK(automatic.peak_mm<=automatic.pitch_mm*.45+1e-5);
    for (size_t i=0;i<selected.size();++i) {
        CHECK((automatic.region_ids[i]>0)==(mapped.short_mm[i]>0));
        CHECK(!automatic.short_mm[i] || (mapped.short_mm[i] && automatic.short_mm[i]>=mapped.short_mm[i]));
        if (!selected[i] && mapped.short_mm[i]) CHECK(automatic.displacement[i]==0);
    }
    o.regions="all";
    CHECK(rejected());
    o.regions.clear();
    o.auto_strength=o.comparison=false;
    o.region_base=regional.stl; CHECK(rejected());
    o.region_base=sheet.stl;
    selected[0]=2; CHECK(rejected());
    o.region_base={};
    o.region_mask={};
    o.auto_strength=true;
    CHECK(rejected());
    for (auto spec : {"0","-1","1,",",1","top:0","top:1a","10000000"}) {
        o.regions=spec;
        CHECK(rejected());
    }
    o.regions="largest";
    o.wall_mm=2.14;
    auto first=prepare_print(thin,o);
    CHECK(first.region_selected>0 && first.region_resolved>0);
    o.regions="1";
    CHECK(prepare_print(thin,o).stl==first.stl);
    o.wall_mm=0.01;
    o.regions="all";
    auto clean=prepare_print(thin,o);
    CHECK(clean.stl==sheet.stl && !clean.flagged_before && clean.peak_mm==0);
    o.wall_mm=3;
    o.regions.clear();
    o.auto_strength=false;
    o.heatmap=false;
    o.smooth=1;
    auto measured=prepare_print(thin,o);
    CHECK(measured.surface_probes>1000 && measured.surface_thin>1000);
    CHECK(measured.surface_thin<measured.surface_probes);
    o.smooth=0;
    o.reinforce=true;
    auto reinforced=prepare_print(thin,o);
    CHECK(reinforced.thin==0 && audit(reinforced,64)>audit(sheet,64));
    o.reinforce=false;
    // Two distant components. Only the thin plate should grow.
    Mesh pair=thin;
    box(pair,30,10,5,12,12,12);
    auto plain=prepare_print(pair,o);
    o.reinforce_thin=true;
    auto local=prepare_print(pair,o);
    CHECK(local.surface_probes>0 && local.surface_thin<measured.surface_thin);
    CHECK(local.parts==2 && local.layers_added>0);
    CHECK(local.thin_before==plain.thin && local.probes_before==plain.probes);
    CHECK(local.thin==0 && audit(local,64)>audit(plain,64));
    auto right=[](const PrintResult& r) {
        std::string faces;
        for (size_t i=84;i<r.stl.size();i+=50) {
            float x;
            std::memcpy(&x,&r.stl[i+12],4);
            if (x>0) faces.append(r.stl,i,50);
        }
        return faces;
    };
    CHECK(!right(plain).empty() && right(plain)==right(local));
    auto unchanged=prepare_print(m,o);
    CHECK(unchanged.stl==solid.stl && unchanged.layers_added==0);
    o.smooth=3;
    auto smoothed=prepare_print(pair,o);
    CHECK(smoothed.smooth==3 && smoothed.stl!=local.stl);
    CHECK(smoothed.stl.size()==local.stl.size() && smoothed.thin==local.thin);
    CHECK(audit(smoothed,64)>0);
    for (size_t i=84;i<local.stl.size();i+=50) {
        float a[12], b[12];
        std::memcpy(a,&local.stl[i],48);
        std::memcpy(b,&smoothed.stl[i],48);
        CHECK(a[0]*b[0]+a[1]*b[1]+a[2]*b[2]>0);
        for (int j=3;j<12;j+=3) {
            double dist=0;
            for (int k=j;k<j+3;++k) dist+=std::pow(a[k]-b[k],2);
            CHECK(std::sqrt(dist)<=.34001);
        }
    }
    // A two-cell wall passes the grid check exactly. Smoothing leaves
    // short surface paths on the plate but the distant box needs no repair.
    // Keep the same grid padding for byte comparisons. A smaller wall
    // target leaves the smoothed geometry unchanged.
    o.wall_mm=1;
    auto baseline=prepare_print(pair,o);
    CHECK(baseline.layers_added==0 && baseline.surface_passes==0);
    o.wall_mm=2;
    auto fixed=prepare_print(pair,o);
    CHECK(fixed.thin==0 && fixed.layers_added==0 && fixed.surface_thin_before>0);
    CHECK(fixed.surface_passes>0 && fixed.surface_passes<=3 && fixed.surface_thin==0);
    CHECK(fixed.surface_probes==baseline.surface_probes && fixed.parts==2);
    CHECK(fixed.surface_xyz[0]==0 && fixed.surface_xyz[1]==0 && fixed.surface_xyz[2]==0);
    CHECK(audit(fixed,64)>audit(baseline,64));
    CHECK(right(fixed)==right(baseline));
    o.heatmap=true;
    auto repaired=prepare_print(pair,o);
    CHECK(fixed.stl==repaired.stl && !repaired.short_mm.empty());
    CHECK(std::all_of(repaired.short_mm.begin(),repaired.short_mm.end(),[](float v){return v==0;}));
    o.heatmap=false;
    for (size_t i=84;i<fixed.stl.size();i+=50) {
        float a[12], b[12];
        std::memcpy(a,&baseline.stl[i],48);
        std::memcpy(b,&fixed.stl[i],48);
        CHECK(a[0]*b[0]+a[1]*b[1]+a[2]*b[2]>0);
        for (int j=3;j<12;j+=3) {
            double dist=0;
            for (int k=j;k<j+3;++k) dist+=std::pow(a[k]-b[k],2);
            CHECK(std::sqrt(dist)<=.45001);
            if (a[j+2]==0 || a[j+2]==64) CHECK(a[j+2]==b[j+2]);
        }
    }
    o.smooth=0;
    o.wall_mm=20;
    o.heatmap=true;
    auto capped=prepare_print(thin,o);
    CHECK(capped.short_mm.empty());
    o.heatmap=false;
    CHECK(capped.layers_added==3 && capped.thin>0);
    CHECK(!capped.surface_passes && !capped.surface_probes);
    o.reinforce_thin=false;
    o.wall_mm=3;
    o.height_mm=128;
    CHECK(prepare_print(thin,o).thin==0);
    box(thin,10,5,5,2,2,2);
    CHECK(prepare_print(thin,o).parts==2);
    o.largest_only=true;
    auto kept=prepare_print(thin,o);
    CHECK(kept.parts==1 && kept.removed==1);
    audit(kept,128);
    auto invalid=[&] {
        try { prepare_print(m,o); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    o.smooth=-1; CHECK(invalid());
    o.smooth=6; CHECK(invalid());
    o.smooth=0; o.reinforce=o.reinforce_thin=true; CHECK(invalid());
    o.reinforce=o.reinforce_thin=false;
    // Detail repair uses the requested physical height even for a wide
    // assembly. It must leave the input and the old export modes untouched.
    PrintOptions detail;
    detail.grid=64;
    detail.height_mm=42;
    detail.wall_mm=2.5;
    detail.smooth=3;
    detail.detail=true;
    Mesh assembly;
    box(assembly,-64,-8,3,80,40,20);
    box(assembly,35,3,4,8,7,8);
    auto original=assembly.verts;
    auto all=prepare_print(assembly,detail);
    CHECK(assembly.verts==original);
    CHECK(all.detail && all.parts==2 && !all.removed && all.surface_probes>0);
    CHECK(all.detail_fitted && all.detail_thin>=0 && all.smooth==3);
    CHECK(all.stats_json().find("\"detail\":true")!=std::string::npos);
    CHECK(all.stats_json().find("\"detail_thin\":")!=std::string::npos);
    CHECK(audit(all,42)>0);
    detail.heatmap=true;
    auto detail_map=prepare_print(assembly,detail);
    CHECK(all.stl==detail_map.stl && all.stats_json()==detail_map.stats_json());
    CHECK(detail_map.short_mm.size()==size_t(all.surface_probes));
    detail.largest_only=true;
    auto one=prepare_print(assembly,detail);
    CHECK(one.parts==1 && one.removed==1 && audit(one,42)>0);
    detail.height_mm*=2;
    detail.wall_mm*=2;
    auto doubled=prepare_print(assembly,detail);
    CHECK(doubled.surface_probes==one.surface_probes && doubled.surface_thin==one.surface_thin);
    CHECK(std::abs(audit(doubled,84)/audit(one,42)-8)<.001);
    detail.largest_only=false;
    detail.smooth=0;
    detail.close_radius=0;
    detail.wall_mm=.6;
    auto open_sheet=prepare_print(thin,detail);
    CHECK(open_sheet.surface_probes>0 && audit(open_sheet,84)>0);
    detail.close_radius=5;
    detail.smooth=5;
    auto nested=prepare_print(m,detail);
    CHECK(nested.parts==1 && audit(nested,84)>500000);
    o=detail;
    o.reinforce_thin=true; CHECK(invalid());
    o.reinforce_thin=false; o.reinforce=true; CHECK(invalid());
    o.reinforce=false; o.wall_mm=20; CHECK(invalid());
    o.detail=false;
    o.grid=500; CHECK(invalid());
    o.grid=64; o.wall_mm=NAN; CHECK(invalid());
    o.wall_mm=1; m.faces[0]=-1; CHECK(invalid());
    std::cout << "PASS print topology, height, cavities, closing, thin walls, parts and invalid inputs\n";
}
