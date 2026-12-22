// Parity test for Direct3D-V3 SparseDiT + PixelAttentionDecoder single forward pass.
//   trellis-test-d3dv3-dit <d3dv3.gguf> <coords.npy> <x.npy> <cond.npy> <ref_sdf.npy> [t=0.5] [gpu=0]
#include "trellis_model.h"
#include "direct3d_dit.h"
#include "npy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <d3dv3.gguf> <coords.npy> <x.npy> <cond.npy> <ref_sdf.npy> [t=0.5] [gpu=0]\n", argv[0]);
        return 1;
    }
    const float t   = argc > 6 ? (float)std::atof(argv[6]) : 0.5f;
    const int   gpu = argc > 7 ? std::atoi(argv[7]) : 0;

    auto nc = npy::load(argv[2]);   // [N, 3] float32 coords
    auto nx = npy::load(argv[3]);   // [N, 512]
    auto nk = npy::load(argv[4]);   // [Lc, 5120]
    auto nr = npy::load(argv[5]);   // [N, 512]

    const int N = (int)nc.shape[0];
    const int Lc = (int)nk.shape[0];
    std::vector<std::array<int, 3>> coords(N);
    for (int i = 0; i < N; ++i) coords[i] = { (int)nc.data[3*i], (int)nc.data[3*i+1], (int)nc.data[3*i+2] };

    trellis::Model m = trellis::Model::load(argv[1], gpu);
    auto p = trellis::parse_d3d_config(m);
    printf("d3d config: res=%d depth=%d C_dec=%d win=%d shift=%d N=%d Lc=%d t=%.3f\n",
           p.resolution, p.depth, p.decoder_hidden_size, p.window_size, p.shift_window, N, Lc, t);
    trellis::D3DRunner runner(m, p, coords, Lc);
    auto out = runner.forward(nx.data, t, nk.data.data());
    m.free();

    if (out.size() != nr.data.size()) {
        fprintf(stderr, "FAIL: size mismatch %zu vs %zu\n", out.size(), nr.data.size());
        return 1;
    }
    double l2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        double d = (double)out[i] - (double)nr.data[i];
        l2 += d * d; ref2 += (double)nr.data[i] * nr.data[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel = std::sqrt(l2 / (ref2 + 1e-20));
    printf("d3dv3_dit n=%zu rel=%.4e max_abs=%.4e\n", out.size(), rel, max_abs);
    if (rel > 5e-2 || !std::isfinite(rel)) {
        fprintf(stderr, "FAIL: rel=%.4e\n", rel);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
