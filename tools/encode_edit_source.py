#!/usr/bin/env python3
"""Encode the mesh for --edit-source-ss using a local TRELLIS SS encoder.

Requires numpy, trimesh and onnxruntime. See docs/spec/32-localized-edit.md.
"""
import argparse
from pathlib import Path

import numpy as np


def occupancy(mesh):
    # Use the same world axes and extent as normalize_mesh_trellis.
    p = np.asarray(mesh.vertices, dtype=np.float64)
    if not len(p) or not len(mesh.faces) or not np.isfinite(p).all():
        raise ValueError("expected a finite triangle mesh")
    extent = np.ptp(p, axis=0).max()
    if not extent > 0:
        raise ValueError("zero mesh extent")
    p = (p - (p.min(axis=0) + p.max(axis=0)) / 2) * (0.99999 / extent)
    p = p[:, [0, 2, 1]] * [1, -1, 1]
    # Sample each triangle with a barycentric grid, at most half a voxel
    # per edge step. Bound temporary storage even for many large triangles.
    out = np.zeros((64, 64, 64), dtype=np.float32)
    tri = p[np.asarray(mesh.faces)]
    lengths = np.linalg.norm(np.roll(tri, 1, axis=1) - tri, axis=2)
    steps = np.maximum(1, np.ceil(lengths.max(axis=1) * 128).astype(int))
    for n in np.unique(steps):
        i, j = np.tril_indices(n + 1)
        weights = np.stack((n - i, i - j, j), axis=1) / n
        indices = np.flatnonzero(steps == n)
        batch = max(1, 500000 // len(i))
        for start in range(0, len(indices), batch):
            pts = weights @ tri[indices[start:start + batch]]
            cells = np.clip((pts.reshape(-1, 3) + .5) * 64, 0, 63).astype(int)
            out[tuple(cells.T)] = 1
    return out[None, None]


def main():
    import onnxruntime as ort
    import trimesh
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.mesh.resolve(), args.encoder.resolve()):
        parser.error("choose a separate output file")
    occ = occupancy(trimesh.load(args.mesh, force="mesh", process=False))
    session = ort.InferenceSession(str(args.encoder), providers=["CPUExecutionProvider"])
    z = session.run(None, {"occupancy": occ})[0]
    if z.shape != (1, 8, 16, 16, 16) or not np.isfinite(z).all():
        raise ValueError("expected a finite 8-channel 16³ latent")
    np.ascontiguousarray(z.reshape(8, 4096).T, dtype=np.float32).tofile(args.output)
    print(f"{int(occ.sum())} occupied cells, wrote {args.output}")


if __name__ == "__main__":
    main()
