#!/usr/bin/env python3
"""CPU-only narrow-band regression. Run python3 tools/test_exterior.py build/post-replay.

Requires NumPy, no model weights. All fixtures are in the normalized world cube.
"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from glb_metrics import geometry_metrics


def revolve(radius, z):
    """Sweep a radial profile around the z axis, merging poles and wrap seams."""
    theta = np.arange(48)[:, None] * (2 * np.pi / 48)
    xyz = np.stack([np.cos(theta) * radius, np.sin(theta) * radius,
                    np.broadcast_to(z, (48, len(z)))], axis=-1)
    vertices, ids = np.unique(xyz.reshape(-1, 3).round(9), axis=0, return_inverse=True)
    ids = ids.reshape(48, -1)
    nxt = np.roll(ids, -1, axis=0)
    quads = np.stack([ids[:, :-1], nxt[:, :-1], nxt[:, 1:], ids[:, 1:]], axis=-1)
    faces = quads[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return vertices, faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]


def replay(exe, folder, name, mesh, exterior=True, components=1, euler=2):
    with (folder / 'in.obj').open('w') as stream:
        np.savetxt(stream, mesh[0], fmt='v %.10g %.10g %.10g')
        np.savetxt(stream, mesh[1] + 1, fmt='f %d %d %d')
    # Disable the separate hole filler so the sheet stays open and pinholes
    # exercise the remesher. Use the normal QEM simplification path.
    target = name + '.obj'
    command = [exe, 'in.obj', 'unused.glb', '--no-bake', '--no-fill', '--geometry-res',
               '512', '--faces', '13000', '--dump-geometry', target]
    if exterior:
        command.append('--exterior')
    subprocess.run(command, cwd=folder, check=True)
    lines = (folder / target).read_text().splitlines()
    v = np.loadtxt([s[2:] for s in lines if s.startswith('v ')])
    f = np.loadtxt([s[2:] for s in lines if s.startswith('f ')], dtype=np.int64) - 1
    m = geometry_metrics(v, f)
    assert m['watertight'] and m['winding_pct'] == 100 and m['welded_watertight'], name
    assert m['components'] == components, name
    assert len(np.unique(f)) - m['mult2_edges'] + len(f) == euler, name
    a, b, c = v[f].transpose(1, 0, 2)
    volume = (a * np.cross(b, c)).sum() / 6
    print(f'{name}: components={components}, volume={volume:.7f}', flush=True)
    return v, volume


def check_shapes(exe, folder):
    angle = np.linspace(-np.pi/2, np.pi/2, 25)
    sphere = revolve(.1 * np.cos(angle), .1 * np.sin(angle))
    expected = 4 * np.pi * .1**3 / 3
    _, shell = replay(exe, folder, 'default', sphere, exterior=False, components=2, euler=4)
    assert 0 < shell < .2 * expected
    _, solid = replay(exe, folder, 'sphere', sphere)
    assert abs(solid / expected - 1) < .1

    angle[-1] -= .04  # Leave a two-cell-radius opening at the pole.
    leak = revolve(.1 * np.cos(angle), .1 * np.sin(angle))
    _, repaired = replay(exe, folder, 'pinhole', leak)
    assert abs(repaired / expected - 1) < .1

    angle = np.linspace(0, 2 * np.pi, 25)
    torus = revolve(.085 + .028 * np.cos(angle), .028 * np.sin(angle))
    v, _ = replay(exe, folder, 'torus', torus, euler=0)
    assert np.hypot(v[:, 0], v[:, 1]).min() > .05  # through-hole

    bowl = revolve([0, .095, .095, .07, .07, 0], [0, 0, .12, .12, .03, .03])
    v, volume = replay(exe, folder, 'bowl', bowl)
    assert 0 < volume < .8 * np.pi * .095**2 * .12  # recess must not be filled
    assert .025 < v[np.hypot(v[:, 0], v[:, 1]) < .02, 2].max() < .04

    sheet = (np.array([[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .1, 0]]),
             np.array([[0, 1, 2], [0, 2, 3]]))
    v, _ = replay(exe, folder, 'sheet', sheet)
    assert .003 < np.ptp(v[:, 2]) < .005  # no enclosed volume, keep both sides


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('post_replay', type=Path)
    with TemporaryDirectory() as tmp:
        check_shapes(parser.parse_args().post_replay.resolve(strict=True), Path(tmp))
