#include "edit_splice.h"
#include "mesh_glb.h"
#include "tri_bvh.h"
#include "triangle_intersection.h"
#include "uv_bake.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace trellis {
namespace {

using Point = std::array<float,3>;
using Ring = std::vector<int>;
using Rings = std::vector<Ring>;
Point point(const Mesh& m, int i) {
    auto p = m.verts.data()+3*i;
    return {p[0],p[1],p[2]};
}
Point sub(Point a, Point b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
Point cross(Point a, Point b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
double dot(Point a, Point b) {
    return double(a[0])*b[0]+double(a[1])*b[1]+double(a[2])*b[2];
}
double length2(Point p) { return dot(p,p); }

// Keep even a crossing triangle intact. For a painted mask, all three corners can
// be selected while a protected cell still cuts through the triangle's interior.
// A summed volume gives a conservative constant-time check of the entire box.
struct Region {
    static constexpr int N = kEditMaskSize, D = N+1;
    const EditBox& box;
    std::vector<int> outside;
    explicit Region(const EditBox& b) : box(b) {
        if (!b.mask) return;
        outside.resize(D*D*D);
        for (int z=0;z<N;++z) for (int y=0;y<N;++y) for (int x=0;x<N;++x)
            outside[x+1+D*(y+1+D*(z+1))] = !b.mask->at(x+N*(y+N*z));
        for (int step : {1,D,D*D})
            for (int i=step;i<D*D*D;++i) if ((i/step)%D) outside[i]+=outside[i-step];
    }
    bool contains(Point a, Point b, Point c) const {
        if (!box.mask) return edit_depth(box,a.data())>=0 && edit_depth(box,b.data())>=0 &&
                               edit_depth(box,c.data())>=0;
        auto cell=[](float x){ return std::clamp(int((x+.5f)*N),0,N-1); };
        int lo=0, step[3];
        for (int k=0;k<3;++k) {
            const int axis = k==0 ? 0 : 3-k;
            const int stride = k==0 ? 1 : k==1 ? D : D*D;
            const float s = k==2 ? -1.f : 1.f;
            const int i=cell(s*a[axis]), j=cell(s*b[axis]), l=cell(s*c[axis]);
            int low=std::min({i,j,l});
            lo += stride*low;
            step[k] = stride*(std::max({i,j,l})+1-low);
        }
        auto layer=[&](int i) {
            return outside[i+step[0]+step[1]] - outside[i+step[1]] - outside[i+step[0]] + outside[i];
        };
        return layer(lo+step[2])==layer(lo);
    }
};

uint64_t edge(int a,int b) { return (uint64_t(uint32_t(a))<<32) | uint32_t(b); }
struct Cut {
    const Mesh& mesh;
    std::vector<float> depth;
    std::vector<int> id;
    std::vector<uint8_t> inside;
    Rings rings;

    Cut(const Mesh& m, const Region& r) : mesh(m), depth(m.F()), id(m.V()), inside(m.F()) {
        // Only weld for adjacency. Original GLB vertex records stay distinct.
        std::map<Point,int> ids;
        std::vector<float> d(m.V());
        for (int i=0;i<m.V();++i) {
            Point p=point(m,i);
            id[i]=ids.emplace(p,i).first->second;
            d[i]=edit_depth(r.box,p.data());
        }
        for (int f=0;f<m.F();++f) {
            auto t=m.faces.data()+3*f;
            float v=std::min({d[t[0]],d[t[1]],d[t[2]]});
            if (v>0 && !r.contains(point(m,t[0]),point(m,t[1]),point(m,t[2]))) v=-1;
            depth[f]=v;
        }
    }

    bool slice(float inset,bool generated=false) {
        rings.clear();
        struct Edge { int in=0,out=0,from=0,to=0,balance=0; };
        std::unordered_map<uint64_t,Edge> edges;
        int n=0;
        for (int f=0;f<mesh.F();++f) {
            inside[f]=depth[f]>=inset;
            n+=inside[f];
        }
        if (!n || n==mesh.F()) return false;
        // Count both sides of each interior edge, including UV-split faces.
        for (int pass=1;pass>=0;--pass) for (int f=0;f<mesh.F();++f) {
            if (inside[f]!=pass) continue;
            auto t=mesh.faces.data()+3*f;
            for (int j=0;j<3;++j) {
                int a=id[t[j]], b=id[t[(j+1)%3]];
                auto key=edge(std::min(a,b),std::max(a,b));
                if (!pass && !edges.count(key)) continue;
                auto& e=edges[key];
                if (pass) { ++e.in; e.from=a; e.to=b; }
                else ++e.out;
                e.balance+=a<b ? 1 : -1;
            }
        }
        std::map<int,int> next;
        for (const auto& pair:edges) {
            const auto& e=pair.second;
            // Generated interior holes are checked and filled after the cut.
            if (!e.out && (e.in>1 || generated)) continue;
            if (e.in!=1 || e.out!=1 || e.balance || !next.emplace(e.from,e.to).second) return false;
        }
        if (next.empty() || next.size()>8192) return false;
        while (!next.empty()) {
            int v=next.begin()->first;
            Ring ring;
            do {
                auto i=next.find(v);
                if (i==next.end()) return false;
                ring.push_back(v);
                v=i->second;
                next.erase(i);
            } while(v!=ring.front());
            if (ring.size()<3 || rings.size()>=32) return false;
            rings.push_back(std::move(ring));
        }
        return true;
    }
};

Point area(const Mesh& m,const Ring& loop) {
    Point sum{};
    for (size_t i=0;i<loop.size();++i) {
        auto n=cross(point(m,loop[i]),point(m,loop[(i+1)%loop.size()]));
        for (int k=0;k<3;++k) sum[k]+=n[k];
    }
    return sum;
}

// A monotone path from (0,0) to (m,n) consumes each oriented boundary
// edge once. Each step adds a triangle to the strip between the two loops.
bool bridge(Mesh& patch, const Region& region, Ring a, Ring b, float limit) {
    int m=(int)a.size(),n=(int)b.size();
    if (size_t(m)*n>2000000) return false;
    auto p=[&](int i){ return point(patch,a[i%m]); };
    auto q=[&](int j){ return point(patch,b[j%n]); };
    double best=1e30;
    int x=0,y=0;
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        double d=length2(sub(p(i),q(j)));
        if (d<best) { best=d; x=i; y=j; }
    }
    std::rotate(a.begin(),a.begin()+x,a.end());
    std::rotate(b.begin(),b.begin()+y,b.end());
    std::vector<double> cost((m+1)*(n+1),1e30);
    std::vector<char> from(cost.size());
    cost[0]=0;
    for (int i=0;i<=m;++i) for (int j=0;j<=n;++j) {
        auto u=p(i),v=q(j);
        double d=length2(sub(u,v));
        if (d>limit*limit || d==0) continue;
        int k=i*(n+1)+j;
        auto step=[&](Point w,int prev,char dir) {
            if (cost[prev]>=1e30 || !region.contains(u,v,w)) return;
            double size=std::sqrt(length2(cross(sub(u,w),sub(v,w))));
            if (size<1e-14) return;
            double score=cost[prev]+d+1e-6*(d+length2(sub(u,w))+length2(sub(v,w)))/size;
            if (score<cost[k]) { cost[k]=score; from[k]=dir; }
        };
        if (i) step(p(i-1),k-n-1,'a');
        if (j) step(q(j-1),k-1,'b');
    }
    if (!from.back()) return false;
    std::unordered_set<uint64_t> seen;
    for (int i=m,j=n;i||j;) {
        int u=a[i%m],v=b[j%n];
        if (!seen.insert(edge(u,v)).second) return false;
        if (from[i*(n+1)+j]=='a') patch.faces.insert(patch.faces.end(),{a[--i],u,v});
        else patch.faces.insert(patch.faces.end(),{u,v,b[--j]});
    }
    return true;
}

Triangle3 triangle(const Mesh& m,int f) {
    Triangle3 t;
    for (int i=0;i<3;++i) {
        auto p=point(m,m.faces[3*f+i]);
        std::copy(p.begin(),p.end(),t[i].begin());
    }
    return t;
}

// Check new triangles against the retained surface. Inset shared edges so ordinary adjacency is legal.
bool intersects(const Mesh& mesh, const TriBvh& tree, const Mesh& patch,
                const std::vector<uint8_t>& skip) {
    struct Test {
        const Mesh& mesh;
        const std::vector<uint8_t>& skip;
        Triangle3 tri;
    };
    for (int f=0;f<patch.F();++f) {
        Test test{mesh,skip,inset_triangle(triangle(patch,f))};
        Point lo=point(patch,patch.faces[3*f]),hi=lo;
        for (auto v:test.tri) for (int i=0;i<3;++i) {
            lo[i]=std::min(lo[i],float(v[i]));
            hi[i]=std::max(hi[i],float(v[i]));
        }
        auto accept=[](void* data,int32_t g) {
            const Test& t=*static_cast<Test*>(data);
            if (t.skip[g]) return true;
            return !triangles_overlap_interior(t.tri,inset_triangle(triangle(t.mesh,g)));
        };
        if (!tree.visit_overlapping(lo.data(),hi.data(),accept,&test)) return true;
    }
    return false;
}

bool assemble(const Cut& src,const Cut& dst,const Region& region,const TriBvh& tree,
              float limit,EditSplice& result,bool& failed_repair) {
    const auto& s=src.mesh;
    const auto& d=dst.mesh;
    if (src.rings.size()!=dst.rings.size()) return false;
    Mesh patch;
    std::vector<int> rim, remap(d.V(),-1);
    auto append=[&](Point p) {
        patch.verts.insert(patch.verts.end(),p.begin(),p.end());
        return patch.V()-1;
    };
    for (auto& ring:src.rings) for (int v:ring) {
        rim.push_back(v);
        append(point(s,v));
    }
    for (int f=0;f<d.F();++f) if (dst.inside[f]) {
        for (int i=0;i<3;++i) {
            int v=dst.id[d.faces[3*f+i]];
            if (remap[v]<0) remap[v]=append(point(d,v));
            patch.faces.push_back(remap[v]);
        }
    }
    int start=patch.F(),base=0;
    std::vector<bool> used(dst.rings.size());
    for (const auto& ring:src.rings) {
        auto normal=area(s,ring);
        int hit=-1;
        double best=1e30;
        for (size_t j=0;j<dst.rings.size();++j) {
            const auto& candidate=dst.rings[j];
            if (used[j] || dot(normal,area(d,candidate))<=0) continue;
            double sum=0;
            for (int i:ring) {
                double nearest=1e30;
                for (int v:candidate) nearest=std::min(nearest,length2(sub(point(s,i),point(d,v))));
                sum+=nearest;
            }
            if (sum<best) { best=sum; hit=(int)j; }
        }
        if (hit<0) return false;
        used[hit]=true;
        Ring a(ring.size()),b=dst.rings[hit];
        std::iota(a.begin(),a.end(),base);
        base+=(int)ring.size();
        for (int& v:b) v=remap[v];
        if (!bridge(patch,region,a,b,limit)) return false;
    }
    result.bridges=patch.F()-start;
    if (!repair_edit_patch(patch,int(rim.size()),result.bridges)) {
        failed_repair=true;
        return false;
    }
    for (int f=0;f<patch.F()-result.bridges;++f) {
        auto t=patch.faces.data()+3*f;
        if (!region.contains(point(patch,t[0]),point(patch,t[1]),point(patch,t[2]))) return false;
    }
    if (intersects(s,tree,patch,src.inside)) return false;
    result.patch=std::move(patch);
    result.rim=std::move(rim);
    for (int f=0;f<s.F();++f) if (!src.inside[f])
        result.kept.insert(result.kept.end(),s.faces.begin()+3*f,s.faces.begin()+3*f+3);
    return true;
}

} // namespace

EditSplice splice_edit(const Mesh& source,const Mesh& replacement,const EditBox& box) {
    Region region(box);
    Cut src(source,region),dst(replacement,region);
    const auto tree=TriBvh::build(source.verts.data(),source.V(),source.faces.data(),source.F());
    EditSplice result;
    bool failed_repair=false;
    // Search inwards only. Some cuts hit a branch or pinch at a vertex.
    // Prefer a narrow strip and keep the furthest cut within the edited part.
    for (float inset:{.003f,.006f,.009f,.012f,.015f,.018f,.021f,.024f,.027f,.030f,.001f}) {
        if (!src.slice(inset)) continue;
        for (float gap:{.012f,.018f,.009f,.024f,.006f,.003f}) {
            if (!dst.slice(inset+gap,true)) continue;
            if (assemble(src,dst,region,tree,.06f,result,failed_repair)) {
                printf("[edit] exact join: %zu source faces, %d replacement faces, %d bridge faces, "
                       "%zu loops at %.4f / %.4f\n",result.kept.size()/3,result.patch.F()-result.bridges,
                       result.bridges,src.rings.size(),inset,inset+gap);
                return result;
            }
        }
    }
    if (failed_repair)
        throw std::runtime_error("Cannot repair the replacement without damaging the join. Try a wider "
                                 "selection, a higher face target or a different seed.");
    throw std::runtime_error("Cannot join the selected surfaces safely. Select a wider area with a simple "
                             "boundary, isolate one part or use regular replacement.");
}

void validate_splice_material(const EditMaterial& m) {
    if (!m.base.width || m.base.width!=m.mr.width || m.base.height!=m.mr.height ||
        m.metallic!=1 || m.roughness!=1 || m.color[0]!=1 || m.color[1]!=1 || m.color[2]!=1 ||
        std::any_of(m.uv.begin(),m.uv.end(),[](float u){return !(u>=0 && u<=1);}))
        throw std::runtime_error("Exact replacement needs matching base and metallic-roughness maps, "
                                 "unit factors and UVs in [0,1]. Use regular replacement for other materials.");
}

void write_spliced_glb(const std::string& path, const EditSplice& splice, const BakedMesh& patch,
                       const EditableGlb& original, const EditMaterial& material, const MeshNorm& norm,
                       int64_t seed, const char* copyright) {
    validate_splice_material(material);
    if (!patch.ok() || patch.faces.size()!=splice.patch.faces.size())
        throw std::runtime_error("UV unwrap dropped faces from the replacement");
    // Match every split UV vertex back to its exact geometric vertex. A second
    // normalization round trip at the rim would leave sub-pixel cracks.
    std::map<Point,int> ids;
    for (int i=0;i<splice.patch.V();++i)
        if (!ids.emplace(point(splice.patch,i),i).second)
            throw std::runtime_error("Coincident vertices at the replacement boundary");
    std::vector<int> index;
    for (size_t i=0;i<patch.verts.size();i+=3) {
        auto it=ids.find({patch.verts[i],patch.verts[i+1],patch.verts[i+2]});
        if (it==ids.end()) throw std::runtime_error("UV unwrap moved the replacement boundary");
        index.push_back(it->second);
    }
    auto ordered=[](const std::vector<int32_t>& faces,const std::vector<int>* map) {
        std::vector<std::array<int,3>> tris;
        for (size_t i=0;i<faces.size();i+=3) {
            std::array<int,3> t;
            for (int j=0;j<3;++j) t[j]=map ? map->at(faces[i+j]) : faces[i+j];
            std::rotate(t.begin(),std::min_element(t.begin(),t.end()),t.end());
            tris.push_back(t);
        }
        std::sort(tris.begin(),tris.end());
        return tris;
    };
    if (ordered(patch.faces,&index)!=ordered(splice.patch.faces,nullptr))
        throw std::runtime_error("UV unwrap changed the replacement triangles");

    // Pack the two images at native resolution in one lossless atlas. Keep a
    // single primitive so this output can be the source of another edit.
    constexpr int pad=4;
    int w=material.base.width,h=material.base.height,t=patch.T;
    const bool right=w<=h;
    int width=(right ? w+t+2*pad : std::max(w,t))+2*pad;
    int height=(right ? std::max(h,t) : h+t+2*pad)+2*pad;
    if (width>8192 || height>8192)
        throw std::runtime_error("Combined atlas exceeds 8192 pixels. Choose a smaller patch atlas.");
    const int px=right ? w+3*pad : pad,py=right ? pad : h+3*pad;
    auto combine=[&](const EditImage& src,const std::vector<uint8_t>& dest) {
        std::vector<uint8_t> pixels(size_t(width)*height*4,255);
        auto wrap=[](int x,int n,int mode) {
            if (mode==33071) return std::clamp(x,0,n-1);
            x=(x%(2*n)+2*n)%(2*n);
            return mode==33648 && x>=n ? 2*n-1-x : x%n;
        };
        for (int y=-pad;y<h+pad;++y) for (int x=-pad;x<w+pad;++x) {
            const int i=wrap(x,w,src.wrap_s)+w*wrap(y,h,src.wrap_t);
            std::copy_n(src.rgb.data()+3*i,3,pixels.data()+4*(x+pad+width*(y+pad)));
        }
        for (int y=-pad;y<t+pad;++y) for (int x=-pad;x<t+pad;++x) {
            int i=std::clamp(x,0,t-1)+t*std::clamp(y,0,t-1);
            std::copy_n(dest.data()+4*i,4,pixels.data()+4*(x+px+width*(y+py)));
        }
        return pixels;
    };

    std::vector<float> positions,uv;
    std::vector<int32_t> faces,remap(original.positions.size()/3,-1),source;
    auto original_vertex=[&](int i) {
        source.push_back(i);
        auto p=original.positions.data()+3*i;
        positions.insert(positions.end(),{p[0],-p[2],p[1]});
    };
    for (int i:splice.kept) {
        if (remap[i]<0) {
            remap[i]=(int)source.size();
            original_vertex(i);
            uv.push_back((pad+w*material.uv[2*i])/width);
            uv.push_back((pad+h*material.uv[2*i+1])/height);
        }
        faces.push_back(remap[i]);
    }
    int base=(int)source.size();
    for (size_t j=0;j<index.size();++j) {
        int i=index[j];
        if (i<(int)splice.rim.size()) original_vertex(splice.rim[i]);
        else {
            auto p=point(splice.patch,i);
            source.push_back(-1);
            positions.insert(positions.end(),{p[0]/norm.scale+norm.center[0],
                                              p[1]/norm.scale-norm.center[2],
                                              p[2]/norm.scale+norm.center[1]});
        }
        uv.push_back((px+t*patch.uv[2*j])/width);
        uv.push_back((py+t*patch.uv[2*j+1])/height);
    }
    // Restoring large offsets in float can merge vertices or create a new
    // intersection. Check the actual exported coordinates before writing.
    Mesh restored=splice.patch;
    for (size_t j=0;j<index.size();++j)
        std::copy_n(positions.data()+3*(base+j),3,restored.verts.data()+3*index[j]);
    if (!valid_edit_surface(restored))
        throw std::runtime_error("Replacement lost precision in the source frame. Recenter the mesh and retry.");
    for (int i:patch.faces) faces.push_back(i+base);
    auto gltf=positions;
    for (size_t i=0;i<gltf.size();i+=3) {
        gltf[i+1]=positions[i+2];
        gltf[i+2]=-positions[i+1];
    }
    auto normals=welded_normals_gltf(gltf.data(),source.size(),faces.data(),faces.size()/3);
    if (original.has_normals) for (size_t i=0;i<source.size();++i) if (source[i]>=0)
        std::memcpy(normals.data()+3*i,original.bin.data()+original.normal_offset+12*size_t(source[i]),12);
    auto color=combine(material.base,patch.base),mr=combine(material.mr,patch.mr);
    if (!write_glb_textured(path.c_str(),positions.data(),source.size(),uv.data(),faces.data(),faces.size()/3,
                            color.data(),mr.data(),width,false,seed,copyright,false,nullptr,nullptr,
                            height,normals.data()))
        throw std::runtime_error("Cannot write exact replacement GLB: "+path);
    printf("[edit] kept original surface, %zu total faces, %d x %d atlas\n",faces.size()/3,width,height);
}

} // namespace trellis
