#include "print_mesh.h"
#include "dual_grid.h"
#include "tri_bvh.h"
#include "triangle_intersection.h"
#include "mc_cases_classic.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <atomic>
#include <thread>
#include <cstring>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace trellis {
namespace {
using Point = std::array<double,3>;
using Cells = std::vector<uint8_t>;

struct Grid {
    int w, h, d, plane;
    Cells cells;
    int low[3]={}, high[3]={};

    Grid(int x, int y, int z) : w(x), h(y), d(z), plane(x*y), cells(x*y*z) {}

    // Sample a triangular lattice at most half a cell apart along either edge.
    // This also handles open, inconsistently wound and overlapping triangles.
    void raster(const Mesh& m, const Point& lo, double scale, int pad, int extra) {
        auto vertex = [&](int v) {
            const float* p = &m.verts[3*v];
            return Point{pad+(p[0]-lo[0])*scale, pad+(-p[2]-lo[1])*scale, pad+(p[1]-lo[2])*scale};
        };
        // Add working space only after rounding. Changing the floating-point
        // origin can otherwise move borderline samples even on a no-op edit.
        int offset=extra*(1+w+plane);
        int64_t budget = 200000000;
        for (int f=0; f<m.F(); ++f) {
            Point a=vertex(m.faces[3*f]), b=vertex(m.faces[3*f+1]), c=vertex(m.faces[3*f+2]);
            double span=0;
            for (int k=0;k<3;++k) {
                b[k]-=a[k];
                c[k]-=a[k];
                span=std::max({span,std::abs(b[k]),std::abs(c[k]),std::abs(b[k]-c[k])});
            }
            int n=std::max(1,int(std::ceil(2*span)));
            budget-= (n+1)*(n+2)/2;
            if (budget<0) throw std::invalid_argument("Mesh too complex. Reduce grid size or simplify the input.");
            for (int k=0;k<3;++k) { b[k]/=n; c[k]/=n; }
            for (int j=0;j<=n;++j) {
                Point p;
                for (int k=0;k<3;++k) p[k]=a[k]+j*b[k]+.5;
                for (int i=0;i<=n-j;++i)
                    cells[offset+int(p[0]+i*c[0])+w*int(p[1]+i*c[1])+plane*int(p[2]+i*c[2])]=1;
            }
        }
    }

    // Separable box filter. The zero border is wider than the dilation.
    void morph(int radius, bool expand) {
        if (!radius) return;
        Cells tmp(cells.size());
        for (int stride : {1,w,plane}) {
            if (radius==1) {
                // The default 3-wide filter vectorizes across contiguous rows.
                auto* a=cells.data();
                auto* b=tmp.data();
                int end=int(cells.size())-stride;
                if (expand)
                    for (int i=stride;i<end;++i) b[i]=a[i-stride]|a[i]|a[i+stride];
                else
                    for (int i=stride;i<end;++i) b[i]=a[i-stride]&a[i]&a[i+stride];
            } else for (int i=radius*stride;i<int(cells.size())-radius*stride;++i) {
                int value=cells[i];
                for (int r=1;r<=radius;++r) {
                    int j=r*stride;
                    if (expand) value |= cells[i-j] | cells[i+j];
                    else        value &= cells[i-j] & cells[i+j];
                }
                tmp[i]=uint8_t(value);
            }
            cells.swap(tmp);
        }
    }

    // Flood whole X runs so the stack stores spans instead of individual voxels.
    // Require a shared face. A corner contact can leave a sealed pocket in the STL.
    int flood(int seed, uint8_t from, uint8_t to) {
        std::vector<int> stack{seed};
        int count=0;
        while (!stack.empty()) {
            int p=stack.back();
            stack.pop_back();
            if (cells[p]!=from) continue;
            const int x=p%w, y=(p/w)%h, z=p/plane;
            int left=p, right=p, start=p-x, end=start+w-1;
            while (left>start && cells[left-1]==from) --left;
            while (right<end && cells[right+1]==from) ++right;
            std::fill(cells.begin()+left,cells.begin()+right+1,to);
            count+=right-left+1;
            for (int dz=-1;dz<=1;++dz) for (int dy=-1;dy<=1;++dy) {
                if ((!dz && !dy) || (dz && dy)) continue;
                if (y+dy<0 || y+dy>=h || z+dz<0 || z+dz>=d) continue;
                int off=dz*plane+dy*w;
                bool run=false;
                for (int j=left+off;j<=right+off;++j) {
                    bool next=cells[j]==from;
                    if (next && !run) stack.push_back(j);
                    run=next;
                }
            }
        }
        return count;
    }

    void solidify(const PrintOptions& o, PrintResult& out) {
        morph(o.close_radius,true);
        flood(0,0,2);
        for (auto& v:cells) v=v!=2;
        morph(o.close_radius,false);
        if (o.reinforce) {
            // Adding material can enclose fresh cavities. Fill those as well.
            morph(1,true);
            flood(0,0,2);
            for (auto& v:cells) v=v!=2;
        }
        components(o,out);
    }

    void components(const PrintOptions& o, PrintResult& out) {
        int biggest=0, seed=0;
        for (int i=0;i<int(cells.size());++i) if (cells[i]==1) {
            int size=flood(i,1,2);
            if (size>biggest) { biggest=size; seed=i; }
            if (++out.parts>100000) throw std::invalid_argument("Too many disconnected parts");
        }
        if (!biggest) throw std::invalid_argument("No surface at this resolution");
        if (o.largest_only && out.parts>1) {
            flood(seed,2,1);
            out.removed=out.parts-1;
            out.parts=1;
        }
        low[0]=w; low[1]=h; low[2]=d;
        for (int z=0;z<d;++z) for (int y=0;y<h;++y) {
            uint8_t* row=cells.data()+z*plane+y*w;
            for (int x=0;x<w;++x) row[x]=out.removed ? row[x]==1 : row[x]!=0;
            const auto* first=static_cast<uint8_t*>(std::memchr(row,1,w));
            if (!first) continue;
            int last=w-1;
            while (!row[last]) --last;
            low[0]=std::min(low[0],int(first-row));
            low[1]=std::min(low[1],y);
            low[2]=std::min(low[2],z);
            high[0]=std::max(high[0],last);
            high[1]=std::max(high[1],y);
            high[2]=z;
        }
    }

    // Estimate a chord along the inward occupancy gradient. A one-cell
    // sheet has no gradient along its thin axis, so check both sides.
    bool thin_at(int p, double pitch, double target, int& probes) const {
        int dir=0, axes=0;
        for (int step:{1,w,plane}) {
            if (!cells[p+step] && !cells[p-step]) {
                ++probes;
                return pitch<target;
            }
            int sign=int(cells[p+step])-int(cells[p-step]);
            dir+=step*sign;
            axes+=std::abs(sign);
        }
        if (!axes) return false;
        ++probes;
        double length=std::sqrt(double(axes))*pitch;
        double thickness=length;
        for (int q=p+dir;thickness<target && cells[q];q+=dir) thickness+=length;
        return thickness<target;
    }

    // Work from an immutable snapshot on each pass. Keep the original bounds
    // for the print transform and never grow through the bed or height limit.
    void thicken_thin(const PrintOptions& o, PrintResult& out) {
        double pitch=o.height_mm/(high[2]-low[2]+1);
        Cells next(cells.size());
        for (int pass=0;pass<3;++pass) {
            next=cells;
            int probes=0, thin=0;
            bool changed=false;
            for (int z=low[2];z<=high[2];++z) for (int y=low[1]-pass;y<=high[1]+pass;++y)
                for (int x=low[0]-pass;x<=high[0]+pass;++x) {
                    int p=x+w*y+plane*z;
                    if (!cells[p] || !thin_at(p,pitch,o.wall_mm,probes)) continue;
                    ++thin;
                    for (int dz=-1;dz<=1;++dz) {
                        if (z+dz<low[2] || z+dz>high[2]) continue;
                        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) {
                            auto& v=next[p+dx+w*dy+plane*dz];
                            changed |= !v;
                            v=1;
                        }
                    }
                }
            if (!pass) { out.probes_before=probes; out.thin_before=thin; }
            if (!changed) break;
            ++out.layers_added;
            cells.swap(next);
            // Reinforcement may seal a previously open passage.
            flood(0,0,2);
            for (auto& v:cells) v=v!=2;
        }
        if (out.parts>1 && out.layers_added) {
            out.parts=0;
            for (int i=0;i<int(cells.size());++i) if (cells[i]==1) {
                flood(i,1,2);
                ++out.parts;
            }
            for (auto& v:cells) v=v!=0;
        }
    }
};

// Midpoints of the 12 cube edges in half-cell units. Binary samples give
// identical endpoints in adjacent cubes without a global vertex hash.
constexpr int edge[12][3]={{1,0,0},{2,1,0},{1,2,0},{0,1,0},{1,0,2},{2,1,2},
                          {1,2,2},{0,1,2},{0,0,1},{2,0,1},{2,2,1},{0,2,1}};

void put32(char* p, uint32_t v) {
    for (int k=0;k<4;++k) p[k]=char(v>>(8*k));
}
void put_float(char* p, float v) {
    uint32_t bits;
    std::memcpy(&bits,&v,4);
    put32(p,bits);
}

using Triangle = std::array<int,3>;
using Position = std::array<float,3>;

Point normal(const Position& a, const Position& b, const Position& c) {
    Point u,v;
    for (int k=0;k<3;++k) { u[k]=b[k]-a[k]; v[k]=c[k]-a[k]; }
    return {u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
}

double dot(const Point& a, const Point& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

// Each marching-cubes vertex lies on exactly one lattice edge. Cache indices
// for just two Z slices so adjacent triangles move the same vertex together.
struct Surface {
    std::vector<std::array<int,3>> slots;
    std::vector<Position> points;
    std::vector<Triangle> faces;

    int vertex(int x,int y,int z,int e,int w,int plane) {
        const auto& d=edge[e];
        int axis=d[0]==1 ? 0 : d[1]==1 ? 1 : 2;
        int offset=x+d[0]/2 + w*(y+d[1]/2) + plane*((z+d[2]/2)%2);
        int& id=slots[offset][axis];
        if (!id) {
            if (points.size()>=3000000)
                throw std::invalid_argument("Over three million smoothing vertices. Reduce grid size.");
            points.push_back({float(2*x+d[0]),float(2*y+d[1]),float(2*z+d[2])});
            id=int(points.size());
        }
        return id-1;
    }

    // Constrained Laplacian smoothing in half-cell coordinates. Bound total
    // motion across all passes and keep the bottom and top planes fixed.
    void smooth(int passes,int bottom,int top) {
        const auto original=points;
        std::vector<Position> next(points.size());
        std::vector<int> degree(points.size());
        for (auto f:faces) for (int i:f) ++degree[i];
        for (int pass=0;pass<passes;++pass) {
            std::fill(next.begin(),next.end(),Position{});
            // On a closed oriented mesh, each neighbour occurs once as the
            // next vertex in an incident triangle.
            for (auto f:faces) for (int j=0;j<3;++j) {
                int i=f[j], b=f[(j+1)%3];
                for (int k=0;k<3;++k) next[i][k]+=points[b][k]-points[i][k];
            }
            for (size_t i=0;i<points.size();++i) {
                Point delta;
                for (int k=0;k<3;++k)
                    delta[k]=points[i][k]-original[i][k]+.6*next[i][k]/degree[i];
                if (original[i][2]==bottom || original[i][2]==top) delta[2]=0;
                double length=std::sqrt(dot(delta,delta));
                double scale=length>.68 ? .68/length : 1;
                for (int k=0;k<3;++k) next[i][k]=float(original[i][k]+scale*delta[k]);
            }
            points.swap(next);
        }
        // A small triangle at a sharp tip can fold before reaching the
        // motion limit. Restore its corners and recheck adjacent faces.
        for (int attempt=0;attempt<8;++attempt) {
            bool valid=true;
            for (auto [a,b,c]:faces) {
                Point old=normal(original[a],original[b],original[c]);
                Point now=normal(points[a],points[b],points[c]);
                if (dot(old,now)>=.2*dot(old,old)) continue;
                valid=false;
                for (int i:{a,b,c}) points[i]=original[i];
            }
            if (valid) return;
        }
        throw std::invalid_argument("Smoothing would fold a triangle. Reduce smoothing or increase grid size.");
    }
};

// Probe the exported triangles independently of the grid. A ray starts
// at a face centre and stops at the first exit within the requested wall.
// Reject grazing exits whose normals are over 60 degrees from the ray.
struct WallProbe {
    const Mesh& mesh;
    Point start, direction;
    int face;
    double limit;
    int exit_face;
    int thin=0;
    double area=0;
    Point example{};
    std::vector<float> growth;

    explicit WallProbe(const Mesh& m) : mesh(m) {}

    Point vertex(int f,int j) const {
        const auto* v=mesh.verts.data()+3*mesh.faces[3*f+j];
        return {v[0],v[1],v[2]};
    }
    static Point sub(Point a,Point b) {
        return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
    }
    static Point cross(Point a,Point b) {
        return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    }
    void intersect(int f, bool two_sided=false) {
        if (f==face) return;
        Point a=vertex(f,0), b=sub(vertex(f,1),a), c=sub(vertex(f,2),a);
        Point n=cross(b,c);
        double det=dot(direction,n);
        // Imported triangles may face either way. Only the reference fit
        // uses both sides. Thickness probes still require an outward exit.
        if (two_sided && det<0) {
            std::swap(b,c);
            n=cross(b,c);
            det=-det;
        }
        if (det<=0) return;
        Point v=sub(start,a);
        double t=-dot(v,n)/det;
        if (!(t>0 && t<limit)) return;
        // Barycentric coordinates of the intersection, scaled by det.
        Point p=cross(v,direction);
        double x=-dot(c,p), y=dot(b,p);
        double eps=1e-8*det;
        if (x < -eps || y < -eps || x+y>det+eps) return;
        limit=t;
        exit_face=4*det*det>=dot(n,n) ? f : -1;
    }
    // Use the same positions for detail fitting and local repair. Only
    // fitting freezes paths just beyond the target.
    template <class Hit>
    void samples(const TriBvh& tree, int f, double wall, bool extra, Hit hit, bool margin = false) {
        face = f;
        Point n = face_normal(f);
        double L = std::sqrt(dot(n, n));
        for (int k = 0; k < 3; ++k)
            direction[k] = -n[k] / L;
        auto [a, b, c] = triangle(f);
        for (int j = -1; j < (extra ? 9 : 0); ++j) {
            limit = j < 0 && !margin ? wall : wall * (1. + .055 / 1.2);
            const double pad = j < 0 && !margin ? 0 : 1e-5;
            exit_face = -1;
            float lo[3], hi[3];
            for (int k = 0; k < 3; ++k) {
                start[k] = (a[k] + b[k] + c[k]) / 3;
                if (j >= 0) {
                    double t = j < 3 ? .5 : j < 6 ? .7 : -.35;
                    start[k] += (vertex(f, j % 3)[k] - start[k]) * t;
                }
                double end = start[k] + limit * direction[k];
                lo[k] = std::min(start[k], end) - pad;
                hi[k] = std::max(start[k], end) + pad;
            }
            tree.visit_overlapping(
                lo, hi,
                [](void* obj, int32_t g) {
                    static_cast<WallProbe*>(obj)->intersect(g);
                    return true;
                },
                this);
            if (exit_face >= 0 && (margin || limit < wall)) hit(j, exit_face, limit);
        }
    }

    void check(const TriBvh& tree,double wall,double pitch,bool repair,
               std::vector<float>* readings=nullptr) {
        if (readings) readings->assign(mesh.F(),0);
        if (repair) growth.resize(mesh.V());
        for (face=0;face<mesh.F();++face) {
            Point a=vertex(face,0), b=vertex(face,1), c=vertex(face,2);
            direction=cross(sub(c,a),sub(b,a));
            double length=std::sqrt(dot(direction,direction));
            float lo[3],hi[3];
            for (int k=0;k<3;++k) {
                direction[k]/=length;
                start[k]=(a[k]+b[k]+c[k])/3;
                double end=start[k]+wall*direction[k];
                lo[k]=float(std::min(start[k],end));
                hi[k]=float(std::max(start[k],end));
            }
            limit=wall;
            exit_face=-1;
            tree.visit_overlapping(lo,hi,[](void* arg,int32_t f) {
                static_cast<WallProbe*>(arg)->intersect(f);
                return true;
            },this);
            if (exit_face<0) continue;
            if (readings) (*readings)[face]=float(limit);
            if (++thin==1) example=start;
            area+=.5*length;
            if (!repair) continue;
            // Share the deficit across both ends, with a small allowance for
            // angled faces. Multiple hits on one vertex must not add up.
            float step=float(.5*(wall-limit)+.04*pitch);
            for (int f:{face,exit_face}) for (int j=0;j<3;++j) {
                auto& distance=growth[mesh.faces[3*f+j]];
                distance=std::max(distance,step);
            }
        }
    }

    Triangle3 triangle(int f) const {
        return {vertex(f,0),vertex(f,1),vertex(f,2)};
    }

    Point face_normal(int f) const {
        auto [a,b,c]=triangle(f);
        return cross(sub(b,a),sub(c,a));
    }

    // Move shared vertices along area-weighted normals. Taper the change
    // over one ring of neighbours, leaving the rest of the model alone.
    void expand(const std::vector<float>& original,double pitch,double height,
                std::vector<float>& result, double strength=1) const {
        std::vector<Point> normals(mesh.V());
        std::vector<float> amount=growth;
        for (int f=0;f<mesh.F();++f) {
            Point n=face_normal(f);
            for (int j=0;j<3;++j) {
                int i=mesh.faces[3*f+j];
                for (int k=0;k<3;++k) normals[i][k]+=n[k];
                int next=mesh.faces[3*f+(j+1)%3];
                amount[i]=std::max(amount[i],.4f*growth[next]);
            }
        }
        result=mesh.verts;
        for (int i=0;i<mesh.V();++i) {
            if (!amount[i]) continue;
            auto n=normals[i];
            double length=std::sqrt(dot(n,n));
            if (!length) continue;
            double offset=std::min(double(amount[i]),.25*pitch)*strength/length;
            Point delta;
            for (int k=0;k<3;++k)
                delta[k]=mesh.verts[3*i+k]-original[3*i+k]+offset*n[k];
            double z=original[3*i+2];
            if (z==0 || z==float(height)) delta[2]=0;
            double dist=std::sqrt(dot(delta,delta));
            double scale=dist>.45*pitch ? .45*pitch/dist : 1;
            for (int k=0;k<3;++k) result[3*i+k]=float(original[3*i+k]+scale*delta[k]);
            result[3*i+2]=std::clamp(result[3*i+2],0.f,float(height));
        }
    }

    // Reject folds and intersections on the same float coordinates the
    // slicer will receive. Ignore the common edges of adjacent triangles.
    bool safe(const TriBvh& tree,const WallProbe& old,std::vector<int>& restore) {
        for (face=0;face<mesh.F();++face) {
            auto t=triangle(face);
            if (t==old.triangle(face)) continue;
            Point n=old.face_normal(face);
            if (dot(n,face_normal(face))<.2*dot(n,n)) {
                restore.push_back(face);
                continue;
            }
            float lo[3],hi[3];
            for (int k=0;k<3;++k) {
                lo[k]=float(std::min({t[0][k],t[1][k],t[2][k]}));
                hi[k]=float(std::max({t[0][k],t[1][k],t[2][k]}));
            }
            if (!tree.visit_overlapping(lo,hi,[](void* arg,int32_t f) {
                auto& p=*static_cast<WallProbe*>(arg);
                if (f==p.face) return true;
                auto a=p.triangle(p.face), b=p.triangle(f);
                for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
                    if (p.mesh.faces[3*p.face+i]==p.mesh.faces[3*f+j])
                        return !triangles_overlap_interior(inset_triangle(a),inset_triangle(b));
                }
                return !triangles_overlap_interior(a,b);
            },this)) restore.push_back(face);
        }
        return restore.empty();
    }
};

void check_surface(Mesh& mesh,const PrintOptions& o,PrintResult& out) {
    auto tree=TriBvh::build(mesh.verts.data(),mesh.V(),mesh.faces.data(),mesh.F());
    WallProbe probe(mesh);
    probe.check(tree,o.wall_mm,out.pitch_mm,o.reinforce_thin,o.heatmap ? &out.short_mm : nullptr);
    out.surface_probes=mesh.F();
    out.surface_thin_before=probe.thin;
    out.surface_thin=probe.thin;
    std::copy(probe.example.begin(),probe.example.end(),out.surface_xyz);
    if (!o.reinforce_thin || !probe.thin) return;

    Mesh candidate;
    candidate.faces=mesh.faces;
    const auto original=mesh.verts;
    constexpr int max_passes=3;
    for (int pass=0;pass<max_passes && probe.thin;++pass) {
        probe.expand(original,out.pitch_mm,o.height_mm,candidate.verts);
        if (candidate.verts==mesh.verts) break;
        WallProbe next(candidate);
        // Freeze conflicting triangles and recheck neighbours before accepting.
        std::vector<int> restore;
        for (int attempt=0;attempt<4;++attempt) {
            restore.clear();
            tree=TriBvh::build(candidate.verts.data(),candidate.V(),candidate.faces.data(),candidate.F());
            if (next.safe(tree,probe,restore)) break;
            for (int f:restore) for (int j=0;j<3;++j) {
                int v=3*mesh.faces[3*f+j];
                std::copy_n(mesh.verts.data()+v,3,candidate.verts.data()+v);
            }
        }
        if (!restore.empty()) break;
        std::vector<float> readings;
        next.check(tree,o.wall_mm,out.pitch_mm,pass+1<max_passes,o.heatmap ? &readings : nullptr);
        if (next.thin>=probe.thin || next.area>=probe.area) break;
        out.short_mm.swap(readings);
        mesh.verts.swap(candidate.verts);
        probe.growth.swap(next.growth);
        probe.area=next.area;
        probe.thin=next.thin;
        ++out.surface_passes;
        out.surface_thin=next.thin;
        std::copy(next.example.begin(),next.example.end(),out.surface_xyz);
    }
}

int cell_code(const uint8_t* a,int w,int s) {
    return a[0] | a[1]<<1 | a[w+1]<<2 | a[w]<<3 |
           a[s]<<4 | a[s+1]<<5 | a[s+w+1]<<6 | a[s+w]<<7;
}

// Process independent slices or groups of rays without requiring OpenMP.
// Futures propagate allocation failures and join all workers on unwind.
template <class F> void parallel_blocks(int size, int step, F work) {
    std::atomic<int> next{0};
    auto run = [&] {
        for (;;) {
            int begin = next.fetch_add(step, std::memory_order_relaxed);
            if (begin >= size) return;
            for (int i = begin; i < std::min(begin + step, size); ++i) work(i);
        }
    };
    std::vector<std::future<void>> workers;
    int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 12);
    for (int i = 1; i < threads && i * step < size; ++i)
        workers.push_back(std::async(std::launch::async, run));
    run();
    for (auto& worker : workers) worker.get();
}

struct DistanceField : Grid {
    std::vector<float> phi;
    double pitch;
    static constexpr int pad = 11;

    DistanceField(const Point& size, double spacing)
        : Grid(2 * int(std::ceil(size[0] / 2)) + 2 * pad + 1, 2 * int(std::ceil(size[1] / 2)) + 2 * pad + 1,
               int(std::ceil(size[2])) + 2 * pad + 1),
          phi(cells.size()), pitch(spacing) {}

    // Positive outside, negative inside. Flood from the padded border to
    // fill closed cavities, including any created when two thin walls meet.
    void seal() {
        for (size_t p = 0; p < cells.size(); ++p) cells[p] = phi[p] <= 0;
        flood(0, 0, 2);
        for (size_t p = 0; p < cells.size(); ++p) {
            if (!cells[p]) phi[p] = -1;
            cells[p] = cells[p] != 2;
        }
    }

    // Extract the zero crossing on each edge. Keep crossings clear of the
    // lattice corners to avoid zero-area triangles after float conversion.
    Mesh surface(int smooth) const {
        Surface s;
        s.slots.resize(2 * plane);
        for (int z = 1; z < d - 1; z++) {
            std::fill_n(s.slots.begin() + ((z + 1) % 2) * plane, plane, Triangle{});
            for (int y = 1; y < h - 1; y++)
                for (int x = 1; x < w - 1; x++) {
                    int p = x + y * w + z * plane;
                    int code = cell_code(cells.data() + p, w, plane);
                    if (code == 0 || code == 255) continue;
                    auto row = MC_CASES_CLASSIC[code];
                    for (int j = 0; row[j] >= 0; j += 3) {
                        if (s.faces.size() >= 2000000)
                            throw std::invalid_argument("Preserve detail supports two million surface "
                                                        "triangles. Reduce the grid size.");
                        Triangle f = {row[j], row[j + 2], row[j + 1]};
                        for (int& i : f) i = s.vertex(x, y, z, i, w, plane);
                        s.faces.push_back(f);
                    }
                }
        }
        if (s.faces.empty())
            throw std::invalid_argument("No surface at this resolution. Increase the grid size.");
        for (auto& q : s.points) {
            int axis = int(q[0]) % 2 ? 0 : int(q[1]) % 2 ? 1 : 2;
            int p = int(q[0]) / 2 + w * (int(q[1]) / 2) + plane * (int(q[2]) / 2);
            int next = p + (axis == 0 ? 1 : axis == 1 ? w : plane);
            double t = phi[p] / (phi[p] - phi[next]);
            q[axis] += 2 * std::clamp(t, .08, .92) - 1;
        }
        if (smooth) s.smooth(smooth, -1, 2 * d + 2);
        Mesh m;
        m.verts.reserve(3 * s.points.size());
        m.faces.reserve(3 * s.faces.size());
        for (auto& q : s.points)
            for (auto x : q) m.verts.push_back(.5f * x);
        for (auto f : s.faces) m.faces.insert(m.faces.end(), f.begin(), f.end());
        return m;
    }

    // Source triangles can be open or inconsistently wound. Seal an unsigned
    // offset, then measure from that exterior before removing the offset.
    void reconstruct(const Mesh& src, double radius) {
        {
            auto tree = TriBvh::build(src.verts.data(), src.V(), src.faces.data(), src.F());
            parallel_blocks(d, 2, [&](int z) {
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        float pt[] = {float((x - w / 2) * pitch), float((y - h / 2) * pitch),
                                      float((z - pad) * pitch)};
                        phi[x + y * w + z * plane] =
                            std::sqrt(tree.closest(pt, float((radius + 7) * pitch)).dist2) / pitch - radius;
                    }
            });
        }
        seal();
        auto outer = surface(0);
        auto tree = TriBvh::build(outer.verts.data(), outer.V(), outer.faces.data(), outer.F());
        parallel_blocks(d, 2, [&](int z) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int p = x + w * y + plane * z;
                    float pt[] = {float(x), float(y), float(z)};
                    double distance = std::sqrt(tree.closest(pt, float(radius + 7)).dist2);
                    // Keep a provisional skin to measure sheets thinner than a cell.
                    phi[p] = radius + (cells[p] ? -distance : distance) - .8;
                }
        });
        seal();
    }
    // Work in cells. Recede by .55 of the provisional .8-cell skin on
    // either side. Include that loss in the measured deficit.
    void reinforce(int smooth, double wall_cells) {
        Mesh mesh = surface(smooth);
        WallProbe probe(mesh);
        auto tree = TriBvh::build(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F());
        probe.check(tree, wall_cells + 1.1, 1., true);
        std::vector<float> offset(phi.size());
        const double r = std::clamp(wall_cells * 8 / 3, 3., 11.);
        // Blend overlapping corrections by maximum, so a denser tessellation
        // does not thicken a region more than once.
        for (int i = 0; i < mesh.V(); ++i)
            if (probe.growth[i] > 0) {
                auto v = mesh.verts.data() + 3 * i;
                float dist = probe.growth[i] * 1.26;
                for (int z = std::max(1, int(std::ceil(v[2] - r))); z <= std::min(d - 2, int(v[2] + r)); ++z)
                    for (int y = std::max(1, int(std::ceil(v[1] - r))); y <= std::min(h - 2, int(v[1] + r));
                         ++y) {
                        double b = y - v[1], c = z - v[2];
                        if (b * b + c * c >= r * r) continue;
                        for (int x = std::max(1, int(std::ceil(v[0] - r)));
                             x <= std::min(w - 2, int(v[0] + r)); ++x) {
                            int p = x + w * y + plane * z;
                            if (phi[p] + .55 > dist + 1 || offset[p] >= dist) continue;
                            double a = x - v[0], fall = 1. - (a * a + b * b + c * c) / (r * r);
                            if (fall > 0) offset[p] = std::max(offset[p], float(dist * fall * fall));
                        }
                    }
            }
        std::vector<float> tmp(offset.size());
        for (int pass = 0; pass < 2; ++pass)
            for (int delta : {1, w, plane}) {
                for (int i = delta; i < int(offset.size()) - delta; i++)
                    tmp[i] = .25f * (offset[i - delta] + 2 * offset[i] + offset[i + delta]);
                tmp.swap(offset);
            }
        for (size_t p = 0; p < phi.size(); ++p) phi[p] += .55 - offset[p];
        seal();
    }
};
// Recover detail along the repaired surface normal. A continuous weight
// based on spare thickness protects thin features and both wall endpoints.
bool restore_detail(Mesh& mesh, const Mesh& src, double pitch, const PrintOptions& options,
                    PrintResult& out) {
    const double wall = options.wall_mm;
    const float top = float(options.height_mm);
    const double radius = wall * 1.375;
    WallProbe base(mesh);
    auto current = TriBvh::build(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F());
    auto source = TriBvh::build(src.verts.data(), src.V(), src.faces.data(), src.F());
    const double protect = wall * 29 / 24, span = 2 * radius;
    base.check(current, protect + span, pitch, true);
    std::vector<Point> normals(mesh.V());
    std::vector<double> weight(mesh.V()), shift(mesh.V()), count(mesh.V());
    for (int f = 0; f < mesh.F(); ++f) {
        Point n = base.face_normal(f);
        for (int j = 0; j < 3; ++j) {
            int i = mesh.faces[3 * f + j];
            for (int k = 0; k < 3; ++k) normals[i][k] += n[k];
            ++count[i];
        }
    }
    // Average the direction first so nearby rays stay roughly parallel.
    auto diffuse = [&](std::vector<Point>& values, double rate) {
        std::vector<Point> sum(mesh.V());
        for (int pass = 0; pass < 6; ++pass) {
            std::fill(sum.begin(), sum.end(), Point{});
            for (int f = 0; f < mesh.F(); ++f)
                for (int j = 0; j < 3; ++j) {
                    int a = mesh.faces[3 * f + j], b = mesh.faces[3 * f + (j + 1) % 3];
                    for (int k = 0; k < 3; ++k) sum[a][k] += values[b][k];
                }
            for (int i = 0; i < mesh.V(); ++i)
                for (int k = 0; k < 3; ++k) values[i][k] += rate * (sum[i][k] / count[i] - values[i][k]);
        }
    };
    diffuse(normals, .68);
    parallel_blocks(mesh.V(), 256, [&](int i) {
        auto& n = normals[i];
        double len = std::sqrt(dot(n, n));
        if (len <= 1e-12) return;
        for (double& x : n) x /= len;
        const auto v = mesh.verts.data() + 3 * i;
        double spare = std::clamp(1. - base.growth[i] / radius, 0., 1.);
        if (!spare || v[2] <= 0 || v[2] >= top) return;
        weight[i] = spare;
        // Nearest source crossing along the normal. Skip grazing contacts.
        struct SourceRay : WallProbe {
            using WallProbe::WallProbe;
            double distance;
        };
        SourceRay ray(src);
        ray.distance = radius;
        ray.direction = n;
        ray.face = -1;
        ray.exit_face = -1;
        ray.limit = 2 * radius;
        float lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            ray.start[k] = v[k] - n[k] * radius;
            lo[k] = v[k] - std::abs(n[k]) * radius - 1e-5;
            hi[k] = v[k] + std::abs(n[k]) * radius + 1e-5;
        }
        source.visit_overlapping(
            lo, hi,
            [](void* obj, int32_t f) {
                auto& r = *static_cast<SourceRay*>(obj);
                double best = r.limit;
                int id = r.exit_face;
                r.limit = 2 * r.distance;
                r.exit_face = -1;
                r.intersect(f,true);
                if (r.exit_face < 0 ||
                    (id >= 0 && std::abs(r.limit - r.distance) >= std::abs(best - r.distance))) {
                    r.exit_face = id;
                    r.limit = best;
                }
                return true;
            },
            &ray);
        if (ray.exit_face < 0) return;
        shift[i] = std::clamp(ray.limit - radius, -wall * 23 / 24, wall * 3 / 8);
    });
    // Keep a buffer around the locked vertices, then diffuse the correction
    // vectors on the original mesh to avoid ridges where the fit stops.
    std::vector<double> buffer = weight;
    for (int pass = 0; pass < 2; ++pass) {
        for (int f = 0; f < mesh.F(); ++f)
            for (int j = 0; j < 3; ++j) {
                int a = mesh.faces[3 * f + j], b = mesh.faces[3 * f + (j + 1) % 3];
                buffer[a] = std::min(buffer[a], weight[b]);
            }
        weight = buffer;
    }
    std::vector<Point> delta(mesh.V());
    for (int i = 0; i < mesh.V(); ++i)
        for (int k = 0; k < 3; ++k) delta[i][k] = weight[i] * shift[i] * normals[i][k];
    diffuse(delta, .57);
    for (int i = 0; i < mesh.V(); ++i) weight[i] = weight[i] > 0 ? 1. : 0.;
    // Check candidate thickness. Freeze both endpoints of short paths
    // and feather that restriction outwards over neighbouring triangles.
    Mesh candidate = mesh;
    // Test ten locations per face, including points near the edges. Freeze
    // both faces at the ends of each short path.
    auto freeze = [&](const TriBvh& tree) {
        std::atomic<int> warnings{0};
        if (options.heatmap) out.short_mm.assign(mesh.F(), 0);
        std::vector<std::atomic_bool> freezeFace(mesh.F());
        for (auto& flag : freezeFace) flag.store(false, std::memory_order_relaxed);
        parallel_blocks(mesh.F(), 256, [&](int f) {
            WallProbe ray(candidate);
            ray.samples(tree, f, wall, true, [&](int j, int exit_face, double distance) {
                if (j >= 0 && distance < wall) {
                    warnings.fetch_add(1, std::memory_order_relaxed);
                    if (options.heatmap) {
                        auto& path = out.short_mm[f];
                        if (!path || distance < path) path = float(distance);
                    }
                }
                freezeFace[f].store(true, std::memory_order_relaxed);
                freezeFace[exit_face].store(true, std::memory_order_relaxed);
            }, true);
        });
        int locked = 0;
        for (int i = 0; i < mesh.F(); ++i)
            if (freezeFace[i])
                for (int j = 0; j < 3; ++j) {
                    int k = mesh.faces[3 * i + j];
                    if (weight[k] > 0) {
                        weight[k] = 0;
                        ++locked;
                    }
                }
        out.detail_thin = warnings.load();
        return locked;
    };
    auto taper = [&]() {
        for (int pass = 0; pass < 5; ++pass) {
            buffer = weight;
            for (int f = 0; f < mesh.F(); ++f)
                for (int j = 0; j < 3; ++j) {
                    int a = mesh.faces[3 * f + j], b = mesh.faces[3 * f + (j + 1) % 3];
                    buffer[a] = std::min(buffer[a], weight[b] + .14);
                }
            weight.swap(buffer);
        }
    };
    for (int pass = 0; pass < 12; ++pass) {
        taper();
        for (int i = 0; i < mesh.V(); ++i) {
            for (int k = 0; k < 3; ++k) {
                auto j = 3 * i + k;
                candidate.verts[j] = mesh.verts[j] + weight[i] * delta[i][k];
            }
            candidate.verts[3 * i + 2] = std::clamp(candidate.verts[3 * i + 2], 0.f, top);
        }
        auto tree =
            TriBvh::build(candidate.verts.data(), candidate.V(), candidate.faces.data(), candidate.F());
        WallProbe test(candidate);
        std::vector<int> bad;
        test.safe(tree, base, bad);
        int locked = bad.empty() ? freeze(tree) : 0;
        if (!locked && bad.empty()) {
            if (mesh.verts == candidate.verts) return false;
            mesh.verts.swap(candidate.verts);
            return true;
        }
        for (int f : bad)
            for (int j = 0; j < 3; ++j) weight[mesh.faces[3 * f + j]] *= pass < 3 ? .55 : 0;
    }
    out.short_mm.clear();
    out.detail_thin = -1;
    // Keep the checked, reinforced surface if the fit did not converge.
    return false;
}
void write_face(std::string& stl, const WallProbe& p, int f) {
    char* at = stl.data() + 84 + 50 * f;
    Point n = p.face_normal(f);
    double length = std::sqrt(dot(n, n));
    if (!(length > 0)) throw std::invalid_argument("Degenerate print triangle. Try a different grid.");
    for (int k = 0; k < 3; ++k) {
        put_float(at + 4 * k, float(n[k] / length));
        for (int j = 0; j < 3; ++j)
            put_float(at + 12 * (j + 1) + 4 * k, float(p.vertex(f, j)[k]));
    }
}

// Rank components of the original warnings by surface area. The indexed
// print mesh already shares vertices wherever the STL repeats a corner.
struct Regions {
    struct Entry {
        double area = 0;
        int first = -1, count = 0, selected = 0, cleared = 0, strength = 0;
    };
    std::vector<Entry> list;
    std::vector<int> id;

    Regions(const Mesh &mesh, const std::vector<float> &paths) : id(mesh.F(), -1) {
        std::vector<int> owner(mesh.V(), -1);
        auto root = [&](int f) {
            while (id[f] != f) {
                id[f] = id[id[f]];
                f = id[f];
            }
            return f;
        };
        for (int f = 0; f < mesh.F(); ++f) {
            if (!paths[f]) continue;
            id[f] = f;
            for (int j = 0; j < 3; ++j) {
                int &g = owner[mesh.faces[3 * f + j]];
                if (g < 0)
                    g = f;
                else
                    id[root(g)] = root(f);
            }
        }
        WallProbe probe(mesh);
        std::vector<int> rank(mesh.F(), -1);
        for (int f = 0; f < mesh.F(); ++f) {
            if (!paths[f]) continue;
            int &index = rank[root(f)];
            if (index < 0) {
                index = int(list.size());
                list.emplace_back();
            }
            auto &e = list[index];
            if (e.first < 0 || paths[f] < paths[e.first]) e.first = f;
            ++e.count;
            auto n = probe.face_normal(f);
            e.area += .5 * std::sqrt(dot(n, n));
        }
        for (int &x : id)
            if (x >= 0) x = root(x);
        std::sort(list.begin(), list.end(), [&](const Entry &a, const Entry &b) {
            if (a.area != b.area) return a.area > b.area;
            if (paths[a.first] != paths[b.first]) return paths[a.first] < paths[b.first];
            return a.first < b.first;
        });
        for (int i = 0; i < int(list.size()); ++i)
            rank[id[list[i].first]] = i;
        for (int &x : id)
            if (x >= 0) x = rank[x];
    }

    std::string select(std::string_view spec) const {
        Cells chosen(list.size());
        auto number = [](std::string_view s) {
            if (s.empty() || s.size() > 7 || s.find_first_not_of("0123456789") != s.npos)
                throw std::invalid_argument("Choose all, largest, top:N or numbered regions");
            int n = std::stoi(std::string(s));
            if (n < 1) throw std::invalid_argument("Region numbers start at 1");
            return n;
        };
        if (spec == "all" || spec == "largest" || spec.substr(0, 4) == "top:") {
            size_t n = spec == "all" ? list.size() : spec == "largest" ? 1 : number(spec.substr(4));
            std::fill_n(chosen.begin(), std::min(n, list.size()), 1);
        } else {
            for (;;) {
                auto comma = spec.find(',');
                int n = number(spec.substr(0, comma));
                if (n > int(list.size())) throw std::invalid_argument("Region number exceeds warning count");
                chosen[n - 1] = 1;
                if (comma == spec.npos) break;
                spec.remove_prefix(comma + 1);
            }
        }
        std::string mask(id.size(), 0);
        for (size_t f = 0; f < id.size(); ++f)
            if (id[f] >= 0) mask[f] = chosen[id[f]];
        return mask;
    }
};

void repair_selection(const Mesh &mesh, const PrintOptions &o, PrintResult &out, Regions &regions,
                      std::string_view mask) {
    WallProbe base(mesh);
    base.growth.resize(mesh.V());
    Cells pinned(mesh.V());
    for (int f = 0; f < mesh.F(); ++f) {
        const float path = out.short_mm[f];
        if (mask[f] == 0) {
            if (path)
                for (int j = 0; j < 3; ++j)
                    pinned[mesh.faces[3 * f + j]] = 1;
            continue;
        }
        if (mask[f] != 1 || !path)
            throw std::invalid_argument("Select only flagged faces on the prepared STL.");
        ++out.region_selected;
        ++regions.list[regions.id[f]].selected;
        for (int j = 0; j < 3; ++j) {
            auto &g = base.growth[mesh.faces[3 * f + j]];
            g = std::max(g, float(o.wall_mm - path + .04 * out.pitch_mm));
        }
    }
    if (!out.region_selected) throw std::invalid_argument("Select a thin region first.");

    Mesh candidate;
    candidate.faces = mesh.faces;
    out.region_strength = o.region_strength;
    const double strength = o.auto_strength ? 1.8 : o.region_strength / 100.;
    base.expand(mesh.verts, out.pitch_mm, o.height_mm, candidate.verts, strength);
    for (int i = 0; i < mesh.V(); ++i)
        if (pinned[i]) std::copy_n(&mesh.verts[3 * i], 3, &candidate.verts[3 * i]);

    // Recheck the selected faces and all nearby rays, including rays entering
    // the patch from the other side. Restore conflicting vertices locally.
    const bool extra = out.detail_thin >= 0;
    auto tree = TriBvh::build(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F());
    Cells nearby(mesh.F());
    int changed = 0;
    WallProbe proposed(candidate);
    for (int f = 0; f < mesh.F(); ++f) {
        auto tri = base.triangle(f);
        if (tri == proposed.triangle(f)) continue;
        nearby[f] = 1;
        if (++changed > (o.auto_strength ? 16384 : 4096)) {
            std::fill(nearby.begin(), nearby.end(), 1);
            break;
        }
        // Include rays from stationary faces that can now reach a moved endpoint.
        double reach = o.wall_mm + (.25 * strength + .01) * out.pitch_mm + 1e-4;
        float lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            lo[k] = float(std::min({tri[0][k], tri[1][k], tri[2][k]}) - reach);
            hi[k] = float(std::max({tri[0][k], tri[1][k], tri[2][k]}) + reach);
        }
        tree.visit_overlapping(
            lo, hi,
            [](void *arg, int32_t g) {
                (*static_cast<Cells *>(arg))[g] = 1;
                return true;
            },
            &nearby);
    }

    auto publish = [&](const TriBvh &tree, const WallProbe &check, const std::vector<float> &readings,
                       int improved) {
        // Recount every sample on the final surface. Keep old STL
        // records byte for byte wherever the vertices did not move.
        std::atomic<int> corners{0};
        std::vector<float> final(mesh.F());
        Cells centres(mesh.F());
        parallel_blocks(mesh.F(), 256, [&](int f) {
            WallProbe ray(candidate);
            ray.samples(tree, f, o.wall_mm, extra, [&](int j, int, double distance) {
                if (j < 0)
                    centres[f] = 1;
                else
                    corners.fetch_add(1, std::memory_order_relaxed);
                if (!final[f] || distance < final[f]) final[f] = float(distance);
            });
        });
        if (final != readings) return;
        out.short_mm.swap(final);
        out.surface_thin = 0;
        std::fill_n(out.surface_xyz, 3, 0.);
        if (extra) out.detail_thin = corners.load();
        out.region_improved = improved;
        for (int f = 0; f < mesh.F(); ++f) {
            auto tri = check.triangle(f);
            if (centres[f] && ++out.surface_thin == 1)
                for (int k = 0; k < 3; ++k)
                    out.surface_xyz[k] = (tri[0][k] + tri[1][k] + tri[2][k]) / 3;
            if (mask[f] && !out.short_mm[f]) ++out.region_resolved;
            if (tri == base.triangle(f)) continue;
            double shift = 0;
            for (int j = 0; j < 3; ++j) {
                auto d = WallProbe::sub(tri[j], base.vertex(f, j));
                shift = std::max(shift, std::sqrt(dot(d, d)));
            }
            out.peak_mm = std::max(out.peak_mm, shift);
            if (o.comparison) out.displacement[f] = float(shift);
            ++out.region_changed;
            write_face(out.stl, check, f);
        }
    };

    // If damping all conflicts left no useful move, try freezing their
    // endpoints immediately instead. This can preserve a nearby safe move.
    auto solve = [&](auto accept, bool trial = false) {
        const auto full_step = candidate.verts;
        bool retry = false;
        for (int pass = 0; pass < 8; ++pass) {
            if (candidate.verts == mesh.verts) {
                if (retry || pass == 0) return;
                retry = true;
                candidate.verts = full_step;
                pass = 4;
            }
            if (trial)
                tree.refit(candidate.verts.data());
            else
                tree = TriBvh::build(candidate.verts.data(), candidate.V(), candidate.faces.data(),
                                     candidate.F());
            WallProbe check(candidate);
            std::vector<int> restore;
            if (check.safe(tree, base, restore)) {
                std::vector<float> readings = out.short_mm;
                std::vector<int> exits(mesh.F(), -1);
                parallel_blocks(mesh.F(), 256, [&](int f) {
                    if (!nearby[f]) return;
                    WallProbe ray(candidate);
                    ray.samples(tree, f, o.wall_mm, extra, [&](int, int hit, double distance) {
                        if (exits[f] < 0 || distance < readings[f]) {
                            readings[f] = float(distance);
                            exits[f] = hit;
                        }
                    });
                    if (exits[f] < 0) readings[f] = 0;
                });
                int improved = 0;
                for (int f = 0; f < mesh.F(); ++f) {
                    const float before = out.short_mm[f], after = readings[f];
                    if (after && (!before || after < before)) {
                        restore.push_back(f);
                        restore.push_back(exits[f]);
                    }
                    if (mask[f] && (!after || after > before)) ++improved;
                }
                if (restore.empty()) {
                    if (improved) {
                        accept(tree, check, readings, improved);
                        return;
                    }
                    if (retry) return;
                    retry = true;
                    candidate.verts = full_step;
                    pass = 3;
                    continue;
                }
            }
            // Halve a risky move before abandoning it. Include a ring around
            // each conflict to avoid leaving a ridge along its boundary.
            Cells conflict(mesh.V()), affected(mesh.V());
            for (int f : restore)
                for (int j = 0; j < 3; ++j)
                    conflict[mesh.faces[3 * f + j]] = 1;
            for (int f = 0; f < mesh.F(); ++f) {
                const auto *v = mesh.faces.data() + 3 * f;
                if (pass >= 6 && (conflict[v[0]] || conflict[v[1]] || conflict[v[2]]))
                    for (int j = 0; j < 3; ++j)
                        affected[v[j]] = 1;
            }
            for (int i = 0; i < mesh.V(); ++i)
                if (affected[i] || conflict[i])
                    for (int j = 3 * i; j < 3 * i + 3; ++j)
                        candidate.verts[j] =
                            pass < 2 ? .5f * (mesh.verts[j] + candidate.verts[j]) : mesh.verts[j];
        }
    };
    if (!o.auto_strength) {
        solve(publish);
        for (auto &e : regions.list)
            if (e.selected) e.strength = o.region_strength;
        return;
    }

    // Regions whose tapers share a vertex need the same trial. Otherwise
    // choosing a weaker neighbour can undo the clearance at that vertex.
    std::vector<int> group(regions.list.size());
    for (int r = 0; r < int(group.size()); ++r)
        group[r] = r;
    auto root = [&](int r) {
        while (r != group[r]) {
            group[r] = group[group[r]];
            r = group[r];
        }
        return r;
    };
    std::vector<int> owner(mesh.V(), -1);
    for (int f = 0; f < mesh.F(); ++f)
        if (mask[f])
            for (int j = 0; j < 3; ++j)
                owner[mesh.faces[3 * f + j]] = regions.id[f];
    for (int f = 0; f < mesh.F(); ++f)
        for (int j = 0; j < 3; ++j) {
            int v = mesh.faces[3 * f + j], w = mesh.faces[3 * f + (j + 1) % 3];
            if (pinned[v] || !base.growth[w]) continue;
            if (owner[v] < 0)
                owner[v] = owner[w];
            else
                group[root(owner[v])] = root(owner[w]);
        }
    for (int &r : group)
        r = root(r);
    for (int &r : owner)
        if (r >= 0) r = group[r];

    // Maximize cleared warnings, then minimize total squared displacement.
    // The initial zero score keeps unchanged groups in place.
    struct Score {
        int cleared = 0;
        double movement = 0;
    };
    std::vector<Score> best(regions.list.size());
    auto combined = mesh.verts;
    for (int level = 20; level <= 180; level += 20) {
        base.expand(mesh.verts, out.pitch_mm, o.height_mm, candidate.verts, level / 100.);
        for (int i = 0; i < mesh.V(); ++i)
            if (pinned[i]) std::copy_n(&mesh.verts[3 * i], 3, &candidate.verts[3 * i]);
        solve(
            [&](const TriBvh &, const WallProbe &, const std::vector<float> &paths, int) {
                std::vector<Score> trial(best.size());
                for (int f = 0; f < mesh.F(); ++f)
                    if (mask[f] && !paths[f]) ++trial[group[regions.id[f]]].cleared;
                for (int v = 0; v < mesh.V(); ++v)
                    if (owner[v] >= 0)
                        for (int k = 3 * v; k < 3 * v + 3; ++k) {
                            double d = double(candidate.verts[k]) - mesh.verts[k];
                            trial[owner[v]].movement += d * d;
                        }
                for (size_t r = 0; r < best.size(); ++r) {
                    auto &b = best[r];
                    auto &t = trial[r];
                    if (t.cleared > b.cleared || (t.cleared == b.cleared && t.movement < b.movement)) {
                        b = t;
                        regions.list[r].strength = level;
                    }
                }
                for (int v = 0; v < mesh.V(); ++v)
                    if (owner[v] >= 0 && regions.list[owner[v]].strength == level)
                        std::copy_n(&candidate.verts[3 * v], 3, &combined[3 * v]);
            },
            true);
    }
    // Neighbours can change one another's exit rays. Check the actual
    // combination again and drop moves that no longer clear any warning.
    candidate.verts = std::move(combined);
    for (int attempt = 0; attempt < 3; ++attempt) {
        bool prune = false;
        solve([&](const TriBvh &tree, const WallProbe &check, const std::vector<float> &paths, int improved) {
            Cells useful(best.size());
            for (int f = 0; f < mesh.F(); ++f)
                if (mask[f] && !paths[f]) useful[group[regions.id[f]]] = 1;
            for (size_t r = 0; r < regions.list.size(); ++r) {
                if (attempt < 2 && regions.list[r].strength && !useful[r]) {
                    regions.list[r].strength = 0;
                    prune = true;
                }
            }
            if (!prune) publish(tree, check, paths, improved);
        });
        if (!prune) break;
        for (int v = 0; v < mesh.V(); ++v)
            if (owner[v] >= 0 && !regions.list[owner[v]].strength)
                std::copy_n(&mesh.verts[3 * v], 3, &candidate.verts[3 * v]);
    }
    for (size_t r = 0; r < group.size(); ++r)
        regions.list[r].strength =
            out.region_changed && regions.list[r].selected ? regions.list[group[r]].strength : 0;
}

void reinforce_regions(const Mesh &mesh, const PrintOptions &o, PrintResult &out) {
    if (o.region_mask.empty() && o.regions.empty() && !o.comparison) return;
    if (out.short_mm.empty() || out.short_mm.size() != size_t(mesh.F()))
        throw std::invalid_argument("Surface measurements unavailable. Reduce the grid or wall target.");
    if (!o.region_mask.empty() && (o.region_base != out.stl || o.region_mask.size() != out.short_mm.size()))
        throw std::invalid_argument("The preview changed. Prepare the STL again before selecting regions.");
    Regions regions(mesh, out.short_mm);
    std::string selection;
    if (!o.regions.empty()) selection = regions.select(o.regions);
    std::string_view mask = o.regions.empty() ? o.region_mask : std::string_view(selection);
    out.auto_strength = o.auto_strength;
    out.flagged_before =
        int(std::count_if(out.short_mm.begin(), out.short_mm.end(), [](float v) { return v > 0; }));
    if (o.comparison) {
        out.before_mm = out.short_mm;
        out.before_stl = out.stl;
        out.displacement.resize(mesh.F());
    }
    if (!mask.empty() && (o.regions.empty() || !regions.list.empty()))
        repair_selection(mesh, o, out, regions, mask);
    for (int f = 0; f < mesh.F(); ++f) {
        if (out.short_mm[f])
            ++out.flagged_after;
        else if (!mask.empty() && mask[f])
            ++regions.list[regions.id[f]].cleared;
    }
    if (o.auto_strength)
        for (const auto &e : regions.list)
            if (e.selected) ++out.strengths[e.strength / 20];
    if (!o.comparison) return;
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << "[";
    int index = 0;
    for (const auto &e : regions.list) {
        if (index) json << ',';
        json << "{\"id\":" << ++index << ",\"area_mm2\":" << e.area << ",\"faces\":" << e.count
             << ",\"first_face\":" << e.first << ",\"min_mm\":" << out.before_mm[e.first]
             << ",\"selected\":" << e.selected << ",\"cleared\":" << e.cleared
             << ",\"strength\":" << e.strength << "}";
    }
    json << "]";
    out.regions_json = json.str();
    out.region_ids = std::move(regions.id);
    for (auto &id : out.region_ids)
        ++id;
}

PrintResult detailed_print(const Mesh& input, const PrintOptions& o, const Point& lo, const Point& hi,
                           double longest) {
    // Use the longest span for resolution, but always scale to the requested
    // vertical height. Work on a private Z-up copy in millimetres.
    double span = hi[2] - lo[2];
    if (span * o.grid / longest < .5)
        throw std::invalid_argument("Model has no measurable height. Use Y up.");
    double scale = o.height_mm / span;
    double pitch = longest * scale / o.grid;
    const double cells = o.wall_mm / pitch;
    if (cells > 8.000001)
        throw std::invalid_argument("Preserve detail supports walls up to eight cells thick. Choose a "
                                    "coarser grid or a smaller wall target.");
    Mesh src;
    src.faces = input.faces;
    src.verts.resize(input.verts.size());
    Point size;
    for (int k = 0; k < 3; ++k) size[k] = (hi[k] - lo[k]) * o.grid / longest;
    for (int i : input.faces) {
        const auto* p = &input.verts[3 * i];
        auto* v = &src.verts[3 * i];
        v[0] = (p[0] - (lo[0] + hi[0]) * .5) * scale;
        v[1] = (-p[2] - (lo[1] + hi[1]) * .5) * scale;
        v[2] = (p[1] - lo[2]) * scale;
    }

    PrintResult out;
    out.detail = true;
    out.smooth = o.smooth;
    Mesh mesh;
    {
        DistanceField field(size, pitch);
        // Even at zero closing radius we need a connected sample of the
        // source sheet. Limit the temporary offset to the padded band.
        double radius = std::clamp(.65 * cells, 1.15, 3.) + o.close_radius - 1;
        field.reconstruct(src, o.close_radius ? radius : .9);
        field.reinforce(o.smooth, cells);
        field.components(o, out);
        if (out.removed)
            for (size_t i = 0; i < field.cells.size(); ++i)
                if (!field.cells[i] && field.phi[i] <= 0) field.phi[i] = 1;
        mesh = field.surface(o.smooth);
        double bottom = INFINITY, top = -INFINITY;
        for (int i = 2; i < int(mesh.verts.size()); i += 3) {
            bottom = std::min(bottom, double(mesh.verts[i]));
            top = std::max(top, double(mesh.verts[i]));
        }
        if (!(top > bottom)) throw std::invalid_argument("No remaining print height");
        out.pitch_mm = o.height_mm / (top - bottom);
        for (int i = 0; i < mesh.V(); ++i) {
            auto* v = &mesh.verts[3 * i];
            v[0] = (v[0] - field.w / 2) * out.pitch_mm;
            v[1] = (v[1] - field.h / 2) * out.pitch_mm;
            v[2] = (v[2] - bottom) * out.pitch_mm;
        }
        if (out.removed) {
            // A discarded part may have set either height extreme. Map
            // reference hits into the surviving part's frame as well.
            for (int i = 0; i < src.V(); ++i)
                for (int k = 0; k < 3; ++k) {
                    auto& v = src.verts[3 * i + k];
                    v = (v / pitch + (k == 2 ? field.pad - bottom : 0)) * out.pitch_mm;
                }
        }
    }

    // Leave a small margin for off-centre paths during correction. Report
    // the actual target on the final STL, never this higher threshold.
    PrintOptions repair = o;
    repair.heatmap = false;
    repair.reinforce_thin = true;
    repair.wall_mm += o.wall_mm / 12;
    check_surface(mesh, repair, out);
    out.detail_fitted = restore_detail(mesh, src, out.pitch_mm, o, out);
    PrintResult measured;
    check_surface(mesh, o, measured);
    // Only the accepted fit contributes off-centre readings. On rollback
    // use the centre measurements from the exported mesh alone.
    if (out.short_mm.empty()) out.short_mm.swap(measured.short_mm);
    else for (int f = 0; f < mesh.F(); ++f) {
        float centre = measured.short_mm[f];
        if (centre && (!out.short_mm[f] || centre < out.short_mm[f])) out.short_mm[f] = centre;
    }
    out.surface_probes = measured.surface_probes;
    out.surface_thin = measured.surface_thin;
    std::copy_n(measured.surface_xyz, 3, out.surface_xyz);
    out.stl.resize(84 + 50 * mesh.F());
    put32(out.stl.data() + 80, mesh.F());
    WallProbe p(mesh);
    for (int f = 0; f < mesh.F(); ++f) write_face(out.stl, p, f);
    reinforce_regions(mesh, o, out);
    return out;
}

void extract(const Grid& g, const PrintOptions& o, PrintResult& out) {
    const auto& a=g.cells;
    int w=g.w, s=g.plane;
    const int *low=g.low, *high=g.high;
    out.pitch_mm=o.height_mm/(high[2]-low[2]+1);
    int origin[]={low[0]+high[0],low[1]+high[1],2*low[2]-1};
    auto mm=[&](int k, double v){ return (v-origin[k])*(.5*out.pitch_mm); };
    out.stl.reserve(84+50*size_t(w*g.h+g.h*g.d+w*g.d)*2);
    out.stl.resize(84);
    auto emit=[&](const Position& a,const Position& b,const Position& c,bool in_mm=false) {
        size_t pos=out.stl.size();
        out.stl.resize(pos+50);
        char* rec=out.stl.data()+pos;
        auto n=normal(a,b,c);
        double length=std::sqrt(dot(n,n));
        for (int k=0;k<3;++k) {
            put_float(rec+4*k,n[k]==0 ? 0.f : float(n[k]/length));
            put_float(rec+12+4*k,in_mm ? a[k] : float(mm(k,a[k])));
            put_float(rec+24+4*k,in_mm ? b[k] : float(mm(k,b[k])));
            put_float(rec+36+4*k,in_mm ? c[k] : float(mm(k,c[k])));
        }
    };
    // Limit memory and query lengths for untrusted print requests.
    const bool check=(o.smooth || o.reinforce_thin || !o.region_mask.empty() || !o.regions.empty() || o.comparison) && o.wall_mm<=8*out.pitch_mm;
    const bool indexed=o.smooth || check;
    // Keep unsmoothed exports streaming. Collect only the bounded preview
    // triangle soup, without imposing the indexed mesh limit on larger STLs.
    Mesh preview;
    const bool preview_only=o.heatmap && !indexed && o.wall_mm<=8*out.pitch_mm;
    Surface surface;
    if (indexed) surface.slots.resize(2*s);
    uint32_t count=0;
    for (int z=1;z<g.d-1;++z) {
        if (indexed) std::fill_n(surface.slots.begin()+((z+1)%2)*s,s,Triangle{});
        for (int y=1;y<g.h-1;++y) for (int x=1;x<w-1;++x) {
            int p=x+w*y+s*z;
            if (!a[p] && !a[p+1] && !a[p+w] && !a[p+w+1] &&
                !a[p+s] && !a[p+s+1] && !a[p+s+w] && !a[p+s+w+1]) continue;
            int code=cell_code(a.data()+p,w,s);

            if (code==255 && a[p-1] && a[p-w] && a[p-s]) continue;
            if (a[p] && g.thin_at(p,out.pitch_mm,o.wall_mm,out.probes) && ++out.thin==1) {
                out.thin_xyz[0]=mm(0,2*x);
                out.thin_xyz[1]=mm(1,2*y);
                out.thin_xyz[2]=mm(2,2*z);
            }
            if (!code || code==255) continue;
            const auto* row=MC_CASES_CLASSIC[code];
            for (int j=0;row[j]>=0;j+=3) {
                if (++count>5000000) throw std::invalid_argument("Over five million print faces. Reduce grid size.");
                Triangle v={row[j],row[j+2],row[j+1]};
                if (indexed) {
                    for (int& e:v) e=surface.vertex(x,y,z,e,w,s);
                    surface.faces.push_back(v);
                } else {
                    auto at=[&](int e) -> Position {
                        return {float(2*x+edge[e][0]),float(2*y+edge[e][1]),float(2*z+edge[e][2])};
                    };
                    emit(at(v[0]),at(v[1]),at(v[2]));
                    if (preview_only && count<=1000000) {
                        for (int e:v) {
                            auto vertex=at(e);
                            preview.faces.push_back(preview.V());
                            for (int k=0;k<3;++k) preview.verts.push_back(float(mm(k,vertex[k])));
                        }
                    }
                }
            }
        }
    }
    if (indexed) {
        if (o.smooth) surface.smooth(o.smooth,2*low[2]-1,2*high[2]+1);
        out.smooth=o.smooth;
    }
    Mesh mesh;
    if (check && count<=1000000) {
        mesh.verts.reserve(3*surface.points.size());
        mesh.faces.reserve(3*surface.faces.size());
        for (const auto& p:surface.points)
            for (int k=0;k<3;++k) mesh.verts.push_back(float(mm(k,p[k])));
        for (const auto& f:surface.faces) mesh.faces.insert(mesh.faces.end(),f.begin(),f.end());
        check_surface(mesh,o,out);
    }
    if (indexed) {
        // Preserve the original STL normals on every unchanged triangle.
        Cells moved;
        if (out.surface_passes) {
            moved.resize(mesh.V());
            for (int i=0;i<mesh.V();++i) for (int k=0;k<3;++k)
                moved[i] |= mesh.verts[3*i+k]!=float(mm(k,surface.points[i][k]));
        }
        auto at=[&](int i) -> Position {
            return {mesh.verts[3*i],mesh.verts[3*i+1],mesh.verts[3*i+2]};
        };
        for (auto [a,b,c]:surface.faces) {
            if (!moved.empty() && (moved[a] || moved[b] || moved[c])) emit(at(a),at(b),at(c),true);
            else emit(surface.points[a],surface.points[b],surface.points[c]);
        }
    }
    if (preview_only && count<=1000000) check_surface(preview,o,out);
    put32(out.stl.data()+80,count);
    reinforce_regions(mesh, o, out);
}
} // namespace

PrintResult prepare_print(const Mesh& m, const PrintOptions& o) {
    if ((!o.regions.empty() && !o.region_mask.empty()) ||
        (o.auto_strength && (o.region_strength!=100 || (o.regions.empty() && o.region_mask.empty()))))
        throw std::invalid_argument("Choose one region selection and one strength mode");
    if ((!o.regions.empty() || o.comparison) && !o.heatmap)
        throw std::invalid_argument("Region selection requires wall measurements");
    if (o.region_strength < 20 || o.region_strength > 180 ||
        (o.regions.empty() && o.region_mask.empty() && o.region_strength != 100))
        throw std::invalid_argument("Use 20 to 180 percent strength with a region selection");
    if (o.region_mask.empty() != o.region_base.empty() ||
        (!o.region_mask.empty() && (!o.heatmap || o.region_mask.size() > 2000000 ||
                                    o.region_base.size() != 84 + 50 * o.region_mask.size())))
        throw std::invalid_argument("Expected a wall map selection and its prepared STL");
    if (int(o.reinforce)+int(o.reinforce_thin)+int(o.detail)>1)
        throw std::invalid_argument("Choose one reinforcement mode");
    if (o.smooth<0 || o.smooth>5)
        throw std::invalid_argument("Use 0 to 5 smoothing passes");
    if (!(o.height_mm>=1 && o.height_mm<=5000 && o.wall_mm>=0.01 && o.wall_mm<=100) ||
        o.grid<64 || o.grid>384 || o.close_radius<0 || o.close_radius>5)
        throw std::invalid_argument("Use height 1–5000 mm, wall 0.01–100 mm, grid 64–384 and closing radius 0–5");
    if (m.faces.empty() || m.faces.size()%3 || m.verts.size()%3 ||
        m.faces.size()>15000000 || m.verts.size()>15000000)
        throw std::invalid_argument("Expected up to five million vertices and triangles");
    Point lo={INFINITY,INFINITY,INFINITY}, hi={-INFINITY,-INFINITY,-INFINITY};
    for (int v:m.faces) {
        if (v<0 || v>=m.V()) throw std::invalid_argument("Invalid triangle index");
        Point p={m.verts[3*v],-m.verts[3*v+2],m.verts[3*v+1]};
        for (int k=0;k<3;++k) {
            if (!std::isfinite(p[k])) throw std::invalid_argument("Non-finite coordinate");
            lo[k]=std::min(lo[k],p[k]);
            hi[k]=std::max(hi[k],p[k]);
        }
    }
    double longest=std::max({hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]});
    if (longest==0) throw std::invalid_argument("Empty model");
    if (o.detail) return detailed_print(m,o,lo,hi,longest);
    double scale=(o.grid-1)/longest;
    int extra=o.reinforce_thin ? 3 : 0;
    int pad=o.close_radius+3+int(o.reinforce)+extra;
    auto dim=[&](int k){ return int(std::round((hi[k]-lo[k])*scale))+1+2*pad; };
    if (dim(2)<=2*pad+1) throw std::invalid_argument("Model has no measurable height. Use Y up.");
    Grid g(dim(0),dim(1),dim(2));
    PrintResult out;
    g.raster(m,lo,scale,pad-extra,extra);
    g.solidify(o,out);
    if (o.reinforce_thin) g.thicken_thin(o,out);
    extract(g,o,out);
    return out;
}

std::string PrintResult::encode(bool comparison) && {
    const size_t n = short_mm.size();
    if (comparison && (before_stl.size() != stl.size() || before_mm.size() != n || displacement.size() != n ||
                       region_ids.size() != n || !n))
        throw std::invalid_argument("Incomplete print comparison");
    // After STL and map form a complete wall-map response on their own.
    stl.reserve(stl.size() + 4 * n + (comparison ? before_stl.size() + 12 * n + regions_json.size() : 0));
    auto append = [&](const std::vector<float> &values) {
        size_t pos = stl.size();
        stl.resize(pos + 4 * values.size());
        for (float v : values) {
            put_float(stl.data() + pos, v);
            pos += 4;
        }
    };
    append(short_mm);
    if (comparison) {
        stl += before_stl;
        append(before_mm);
        append(displacement);
        size_t pos = stl.size();
        stl.resize(pos + 4 * n);
        for (int id : region_ids) {
            put32(stl.data() + pos, id);
            pos += 4;
        }
        stl += regions_json;
    }
    return std::move(stl);
}

std::string PrintResult::stats_json() const {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << "{";
    if (auto_strength) {
        s << "\"region_strength\":\"auto\",\"strength_counts\":[";
        for (int i = 0; i < 10; ++i)
            s << (i ? "," : "") << strengths[i];
        s << "],";
    } else if (region_selected)
        s << "\"region_strength\":" << region_strength << ',';
    if (flagged_before >= 0)
        s << "\"flagged_before\":" << flagged_before << ",\"flagged_after\":" << flagged_after
          << ",\"peak_mm\":" << peak_mm << ',' << "\"region_selected\":" << region_selected
          << ",\"region_improved\":" << region_improved << ",\"region_resolved\":" << region_resolved
          << ",\"region_changed\":" << region_changed << ',';
    if (detail) s << "\"detail\":true,\"detail_fitted\":" << (detail_fitted ? "true" : "false") << ',';
    if (detail_thin>=0) s << "\"detail_thin\":" << detail_thin << ',';
    s << "\"triangles\":" << (stl.size()-84)/50 << ",\"parts\":" << parts
      << ",\"removed\":" << removed << ",\"pitch_mm\":" << pitch_mm
      << ",\"surface_probes\":" << surface_probes << ",\"surface_thin\":" << surface_thin
      << ",\"surface_thin_before\":" << surface_thin_before << ",\"surface_passes\":" << surface_passes
      << ",\"surface_xyz\":[" << surface_xyz[0] << ',' << surface_xyz[1] << ',' << surface_xyz[2] << ']'
      << ",\"thin_before\":" << thin_before << ",\"probes_before\":" << probes_before
      << ",\"layers_added\":" << layers_added << ",\"smooth\":" << smooth
      << ",\"probes\":" << probes << ",\"thin\":" << thin << ",\"thin_xyz\":["
      << thin_xyz[0] << ',' << thin_xyz[1] << ',' << thin_xyz[2] << "]}";
    return s.str();
}
} // namespace trellis
