// Parity test for DINOv3 ViT-H/16+ (4-layer concat -> [Ntok, 5120]).
//   trellis-test-dinov3-hplus <dinov3_vithplus.gguf> <chw.npy> <ref_out.npy> [S] [gpu]
#include "trellis_model.h"
#include "dinov3.h"
#include "npy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <dinov3_vithplus.gguf> <chw.npy> <ref_out.npy> [S=512] [gpu=0]\n", argv[0]);
        return 1;
    }
    const int S   = argc > 4 ? std::atoi(argv[4]) : 512;
    const int gpu = argc > 5 ? std::atoi(argv[5]) : 0;
    auto chw = npy::load(argv[2]);
    auto ref = npy::load(argv[3]);

    trellis::Model m = trellis::Model::load(argv[1], gpu);
    auto out = trellis::dinov3_vithplus_encode(m, chw.data, S);
    m.free();

    if (out.size() != ref.data.size()) {
        fprintf(stderr, "FAIL: size mismatch %zu vs %zu\n", out.size(), ref.data.size());
        return 1;
    }
    double l2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        double d = (double)out[i] - (double)ref.data[i];
        l2 += d * d; ref2 += (double)ref.data[i] * ref.data[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel = std::sqrt(l2 / (ref2 + 1e-20));
    printf("dinov3_vithplus S=%d n=%zu rel=%.4e max_abs=%.4e\n", S, out.size(), rel, max_abs);
    if (rel > 5e-2 || !std::isfinite(rel)) {
        fprintf(stderr, "FAIL: rel=%.4e\n", rel);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
