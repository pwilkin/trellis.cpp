#include "edit_splice.h"
#include "tri_bvh.h"
#include "triangle_intersection.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>
#include <vector>

namespace trellis {
namespace {
using Point = std::array<float,3>;
using Edge = std::pair<int,int>;
using Face = std::array<int,3>;
// Coordinates in the normalized source frame, where the longest side is one.
constexpr double max_span=.015;
constexpr int max_passes=24;
int next(int i) { return i%3==2 ? i-2 : i+1; }
Point point(const Mesh& m,int i) {
    return {m.verts[3*i],m.verts[3*i+1],m.verts[3*i+2]};
}
double distance2(Point a,Point b) {
    double d=0;
    for (int k=0;k<3;++k) d+=double(a[k]-b[k])*(a[k]-b[k]);
    return d;
}

// Opposite copies are internal sheets of zero thickness. Cancel in pairs,
// retaining the original order of the surviving triangles for the UV baker.
void cancel(Mesh& m,int bridges) {
    struct Copies { int count=0, forward=-1, reverse=-1; };
    std::map<Face,Copies> copies;
    std::vector<char> drop(m.F());
    for (int f=0;f<m.F()-bridges;++f) {
        Face t{m.faces[3*f],m.faces[3*f+1],m.faces[3*f+2]};
        std::rotate(t.begin(),std::min_element(t.begin(),t.end()),t.end());
        drop[f]=1;
        if (t[0]==t[1] || t[0]==t[2] || t[1]==t[2]) continue;
        bool forward=t[1]<t[2];
        if (!forward) std::swap(t[1],t[2]);
        auto& c=copies[t];
        c.count+=forward ? 1 : -1;
        (forward ? c.forward : c.reverse)=f;
    }
    for (auto& pair:copies) {
        const auto& c=pair.second;
        if (c.count) drop[c.count>0 ? c.forward : c.reverse]=0;
    }
    int out=0;
    for (int f=0;f<m.F();++f) if (!drop[f])
        for (int k=0;k<3;++k) m.faces[out++]=m.faces[3*f+k];
    m.faces.resize(out);
}

struct Components {
    std::vector<int> parent;
    explicit Components(int n):parent(n) { std::iota(parent.begin(),parent.end(),0); }
    int root(int i) {
        while (parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
        return i;
    }
    void join(int i,int j) { parent[root(i)]=root(j); }
};

// Join triangle corners across paired edges. Multiple roots at the same
// position mean two sheets touch only at a point.
bool inspect(const Mesh& m,int rim,Components& fans,std::vector<Edge>& bad,std::map<int,int>& holes) {
    struct Info { int first=-1,count=0,balance=0; };
    std::map<Edge,Info> edges;
    for (int i=0;i<int(m.faces.size());++i) {
        int a=m.faces[i],b=m.faces[next(i)];
        auto& e=edges[std::minmax(a,b)];
        if (!e.count++) e.first=i;
        else if (e.count==2) {
            fans.join(e.first,next(i));
            fans.join(next(e.first),i);
        }
        e.balance+=a<b ? 1 : -1;
    }
    int boundary=0;
    for (const auto& pair:edges) {
        auto [a,b]=pair.first;
        auto& e=pair.second;
        if (b<rim && e.count==1) { ++boundary; continue; }
        if (e.count==1) {
            if (!holes.emplace(m.faces[next(e.first)],m.faces[e.first]).second) return false;
            continue;
        }
        if (e.balance) return false;
        if (e.count>2) bad.push_back(pair.first);
    }
    return boundary==rim;
}

// A hole has one directed edge per vertex. Only fill small, simple loops
// away from both sides of the strip. Reject concave fans that fold back.
bool fill(Mesh& m,int bridges,const std::vector<char>& fixed,std::map<int,int>& holes) {
    std::vector<int32_t> caps;
    while (!holes.empty()) {
        std::vector<int> ring;
        int v=holes.begin()->first;
        do {
            auto it=holes.find(v);
            if (fixed[v] || it==holes.end() || ring.size()>=12) return false;
            for (int w:ring) if (distance2(point(m,v),point(m,w))>max_span*max_span) return false;
            ring.push_back(v);
            v=it->second;
            holes.erase(it);
        } while (v!=ring.front());
        if (ring.size()<3) return false;
        if (ring.size()==3) {
            caps.insert(caps.end(),ring.begin(),ring.end());
            continue;
        }
        Point center{};
        for (int a:ring) for (int k=0;k<3;++k) center[k]+=m.verts[3*a+k]/ring.size();
        int id=m.V();
        m.verts.insert(m.verts.end(),center.begin(),center.end());
        Point normal{};
        for (size_t j=0;j<ring.size();++j) {
            int a=ring[j],b=ring[(j+1)%ring.size()];
            Point x=point(m,a),y=point(m,b),n{};
            for (int k=0;k<3;++k) {
                int u=(k+1)%3,w=(k+2)%3;
                n[k]=(x[u]-center[u])*(y[w]-center[w])-(x[w]-center[w])*(y[u]-center[u]);
            }
            if (!j) normal=n;
            if (std::inner_product(n.begin(),n.end(),normal.begin(),0.)<=0) return false;
            caps.insert(caps.end(),{a,b,id});
        }
    }
    m.faces.insert(m.faces.end()-3*bridges,caps.begin(),caps.end());
    return true;
}

bool separate(Mesh& m,Components& fans,const std::vector<char>& fixed,std::vector<char>& separated,int& splits) {
    std::vector<int> first(m.V(),-1);
    std::map<int,std::vector<int>> groups;
    for (int i=0;i<int(m.faces.size());++i) {
        int a=m.faces[i],r=fans.root(i);
        if (first[a]<0) first[a]=r;
        if (first[a]!=r) groups[a].push_back(i);
    }
    if (groups.empty()) return true;
    for (int i=0;i<int(m.faces.size());++i) {
        int a=m.faces[i];
        if (first[a]==fans.root(i) && groups.count(a)) groups[a].push_back(i);
    }
    // Retract each fan slightly towards its own neighbours. Coincident copies
    // alone would weld back into a pinch when the GLB is imported for printing.
    const auto original=m;
    for (const auto& [v,corners]:groups) {
        if (fixed[v]) return false;
        std::map<int,std::vector<int>> parts;
        for (int i:corners) parts[fans.root(i)].push_back(i);
        for (const auto& [r,fan]:parts) {
            int id=v;
            if (r!=first[v]) {
                id=m.V();
                m.verts.resize(m.verts.size()+3);
                separated.push_back(1);
                ++splits;
            }
            separated[id]=1;
            for (int k=0;k<3;++k) {
                double d=0;
                for (int i:fan) d+=original.verts[3*original.faces[next(i)]+k]-original.verts[3*v+k];
                m.verts[3*id+k]=float(original.verts[3*v+k]+.05*d/fan.size());
            }
            if (distance2(point(original,v),point(m,id))>.002*.002) return false;
            for (int i:fan) m.faces[i]=id;
        }
    }
    return true;
}

Triangle3 tri(const Mesh& m,int f) {
    Triangle3 t;
    for (int i=0;i<3;++i) {
        auto p=point(m,m.faces[3*f+i]);
        std::copy(p.begin(),p.end(),t[i].begin());
    }
    return inset_triangle(t,1e-8);
}

bool collisions(const Mesh& m,std::vector<Edge>& pairs) {
    auto tree=TriBvh::build(m.verts.data(),m.V(),m.faces.data(),m.F());
    struct Query { const Mesh& m; int f; Triangle3 t; std::vector<Edge>& pairs; };
    for (int f=0;f<m.F();++f) {
        Query q{m,f,tri(m,f),pairs};
        Point lo{},hi{};
        for (int k=0;k<3;++k) {
            lo[k]=float(std::min({q.t[0][k],q.t[1][k],q.t[2][k]}));
            hi[k]=float(std::max({q.t[0][k],q.t[1][k],q.t[2][k]}));
        }
        auto visit=[](void* data,int32_t g) {
            auto& q=*static_cast<Query*>(data);
            if (g<q.f && triangles_overlap_interior(q.t,tri(q.m,g))) q.pairs.emplace_back(q.f,g);
            return q.pairs.size()<=size_t(q.m.F());
        };
        if (!tree.visit_overlapping(lo.data(),hi.data(),visit,&q)) return false;
    }
    return true;
}

// Repair may free small scraps that touched the patch at a single edge
// or vertex. Never prune a component connected to a bridge.
int prune(Mesh& m,int bridges,const std::vector<char>& separated) {
    Components parts(m.V());
    for (int i=0;i<3*m.F();++i) parts.join(m.faces[i],m.faces[next(i)]);
    struct Part {
        int count=0;
        bool attached=false, split=false;
        Point lo{1,1,1},hi{-1,-1,-1};
    };
    std::map<int,Part> info;
    for (int f=0;f<m.F();++f) {
        auto& p=info[parts.root(m.faces[3*f])];
        p.attached|=f>=m.F()-bridges;
        ++p.count;
        for (int j=0;j<3;++j) {
            p.split|=separated[m.faces[3*f+j]];
            Point x=point(m,m.faces[3*f+j]);
            for (int k=0;k<3;++k) {
                p.lo[k]=std::min(p.lo[k],x[k]);
                p.hi[k]=std::max(p.hi[k],x[k]);
            }
        }
    }
    int out=0,removed=0;
    for (int f=0;f<m.F();++f) {
        const auto& p=info.at(parts.root(m.faces[3*f]));
        if (p.split && !p.attached && p.count<=32 && distance2(p.lo,p.hi)<=.03*.03) { ++removed; continue; }
        for (int k=0;k<3;++k) m.faces[out++]=m.faces[3*f+k];
    }
    m.faces.resize(out);
    return removed;
}

bool valid(const Mesh& m) {
    std::set<Point> positions;
    for (int i=0;i<m.V();++i) if (!positions.insert(point(m,i)).second) return false;
    for (int i=0;i<m.F();++i) {
        auto t=tri(m,i);
        double area=0;
        for (int k=0;k<3;++k) {
            int u=(k+1)%3,v=(k+2)%3;
            double n=(t[1][u]-t[0][u])*(t[2][v]-t[0][v])-(t[1][v]-t[0][v])*(t[2][u]-t[0][u]);
            area+=n*n;
        }
        if (!(area>0)) return false;
    }
    return true;
}

void compact(Mesh& m) {
    std::vector<int> index(m.V(),-1);
    for (int v:m.faces) index[v]=0;
    int n=0;
    for (int v=0;v<m.V();++v) if (index[v]==0) {
        for (int k=0;k<3;++k) m.verts[3*n+k]=m.verts[3*v+k];
        index[v]=n++;
    }
    for (auto& i:m.faces) i=index[i];
    m.verts.resize(3*n);
}
} // namespace

bool valid_edit_surface(const Mesh& m) {
    std::vector<Edge> pairs;
    return valid(m) && collisions(m,pairs) && pairs.empty();
}

bool repair_edit_patch(Mesh& m,int rim,int bridges) {
    const int original=m.F()-bridges;
    if (bridges<0 || original<=0 || rim<0 || rim>m.V()) return false;
    int splits=0,collapses=0,filled=0;
    std::vector<char> separated(m.V());
    // Keep at least three quarters of the generated faces. Never substitute
    // a large cap or simplify the entire model to make a local edit pass.
    for (int pass=0;pass<max_passes;++pass) {
        cancel(m,bridges);
        if (m.F()<=bridges || (m.F()-bridges)*4LL<3LL*original) return false;
        std::vector<char> fixed(m.V());
        for (int i=3*(m.F()-bridges);i<3*m.F();++i) fixed[m.faces[i]]=1;
        Components fans(int(m.faces.size()));
        std::vector<Edge> bad;
        std::map<int,int> holes;
        if (!inspect(m,rim,fans,bad,holes)) return false;
        if (!holes.empty()) {
            int before=m.F();
            if (pass || !fill(m,bridges,fixed,holes)) return false;
            filled=m.F()-before;
            separated.resize(m.V());
            continue;
        }
        if (bad.empty()) {
            int before=splits;
            if (!separate(m,fans,fixed,separated,splits)) return false;
            if (before!=splits) continue;
            std::vector<Edge> pairs;
            if (!collisions(m,pairs)) return false;
            if (pairs.empty()) {
                int removed=bridges && splits ? prune(m,bridges,separated) : 0;
                if (m.F()<=bridges || (m.F()-bridges-filled)*4LL<3LL*original) return false;
                compact(m);
                if (!valid(m)) return false;
                if (collapses || splits || filled || m.F()-bridges!=original)
                    printf("[edit] repaired patch: %d -> %d faces, %d collapses, %d splits, %d cap faces, %d loose faces removed\n",
                           original,m.F()-bridges,collapses,splits,filled,removed);
                return true;
            }
            for (auto [f,g]:pairs) {
                if (f>=m.F()-bridges) return false;
                Edge best{-1,-1};
                double d=1e30;
                for (int t:{f,g}) for (int i=3*t;i<3*t+3;++i) {
                    int a=m.faces[i],b=m.faces[next(i)];
                    double length=distance2(point(m,a),point(m,b));
                    if (!fixed[a] && !fixed[b] && length<d) { d=length; best={a,b}; }
                }
                if (best.first<0) return false;
                bad.push_back(best);
            }
        }
        // Contract disjoint short edges only. Rebuild adjacency after each
        // batch because a collapse can expose a new pinch or duplicate pair.
        std::vector<int> index(m.V());
        std::iota(index.begin(),index.end(),0);
        int before=collapses;
        for (auto [a,b]:bad) {
            if (fixed[a] || fixed[b]) continue;
            if (distance2(point(m,a),point(m,b))>max_span*max_span) continue;
            fixed[a]=fixed[b]=1;
            index[b]=a;
            separated[a]|=separated[b];
            for (int k=0;k<3;++k) m.verts[3*a+k]=(m.verts[3*a+k]+m.verts[3*b+k])*.5f;
            ++collapses;
        }
        if (before==collapses) return false;
        for (auto& i:m.faces) i=index[i];
    }
    return false;
}
} // namespace trellis
