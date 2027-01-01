"""Exercise the local mesh editor HTTP contract without model weights.

Run from the repo root with a built server. Tests start an isolated loopback
server and use only previews, print exports and invalid requests. Set TMPDIR to a writable
scratch directory for the server and Python.
"""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


COMPARISON = "application/vnd.trellis.print-comparison"
WALL_MAP = "application/vnd.trellis.wall-map"


def post(url, path, fields, status=400, accept="*/*", inspect_map=None):
    chunks = []
    for key, value in fields.items():
        name = f'name="{key}"'
        if isinstance(value, tuple):
            filename, value = value
            name += f'; filename="{filename}"'
        chunks.extend([f'--test-boundary\r\nContent-Disposition: form-data; {name}\r\n\r\n'.encode(),
                       value if isinstance(value, bytes) else value.encode(), b'\r\n'])
    chunks.append(b'--test-boundary--\r\n')
    req = Request(url + path, b''.join(chunks),
                  {'Content-Type': 'multipart/form-data; boundary=test-boundary', 'Accept': accept})
    try:
        response = urlopen(req, timeout=15)
    except HTTPError as exc:
        response = exc
    with response:
        body = response.read()
        if response.status != status:
            raise AssertionError((path, fields.keys(), response.status, body[:180]))
        if path == '/print' and status == 200:
            stats = json.loads(response.headers['X-Print-Stats'])
            if accept == COMPARISON:
                assert response.headers['Content-Type'] == COMPARISON
                n = stats['triangles']
                mapped = 84 + 54*n
                assert n == struct.unpack_from('<I', body, 80)[0] == struct.unpack_from('<I', body, mapped+80)[0]
                groups = json.loads(body[2*mapped+8*n:])
                assert sum(g['selected'] for g in groups) == stats['region_selected']
                assert sum(g['cleared'] for g in groups) == stats['region_resolved']
                if inspect_map is not None:
                    inspect_map.update(stats=stats, groups=groups)
                return body
            if accept == WALL_MAP and stats['surface_probes']:
                assert response.headers['Content-Type'] == WALL_MAP
                count = stats['triangles']
                assert count == stats['surface_probes'] == struct.unpack_from('<I', body, 80)[0]
                split = 84 + 50 * count
                paths = struct.unpack('<%df' % count, body[split:])
                assert all(0 <= v <= float(fields.get('wall_mm', 1.2)) + 1e-6 for v in paths)
                marked = sum(v > 0 for v in paths)
                assert stats['surface_thin'] <= marked <= stats['surface_thin'] + stats.get('detail_thin', 0)
                if inspect_map is not None:
                    inspect_map.update(stats=stats, paths=paths)
                body = body[:split]
            else:
                assert response.headers['Content-Type'] == 'model/stl'
            assert len(body) == 84 + 50 * stats['triangles']
            assert stats['parts'] == 1 and stats['probes'] >= stats['thin']
            detail = fields.get('reinforce') == 'detail'
            assert stats['smooth'] == int(fields.get('smooth', 3 if detail else 0))
            if detail:
                assert stats['detail'] and isinstance(stats['detail_fitted'], bool)
                assert stats['surface_probes'] == stats['triangles'] and not stats['probes']
                assert 0 <= stats['detail_thin'] <= 9 * stats['triangles']
            elif fields.get('reinforce') == 'thin':
                assert stats['surface_probes'] == stats['triangles']
                assert 0 <= stats['surface_passes'] <= 3
                assert (stats['surface_thin_before'] > stats['surface_thin']) == (stats['surface_passes'] > 0)
                assert stats['thin_before'] > stats['thin'] and 0 < stats['layers_added'] <= 3
            elif fields.get('reinforce') != 'on':
                assert stats['thin'] > 0
        return body


def check(url):
    with urlopen(url + '/capabilities') as response:
        caps = json.load(response)
    assert caps['edit_repair'] and caps['edit_splice'] and caps['editing'] and not caps['models']['editing']
    obj = ('tri.obj', b'v 0 0 0\nv 2 0 0\nv 0 3 0\nf 1 2 3\n')
    data = post(url, '/edit/preview', dict(mesh=obj), 200)
    assert struct.unpack('<II9f3I', data) == (3, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 1, 2)
    post(url, '/edit/preview', dict(mesh=obj, output='preserve'))
    post(url, '/edit/preview', dict(mesh=obj, output='splice'))
    post(url, "/edit/preview", dict(mesh=obj, output="unknown"))
    external = ('test.gltf', b'{"asset":{"version":"2.0"},"buffers":[{"uri":"external.bin","byteLength":4}]}')
    assert b'self-contained' in post(url, '/edit/preview', dict(mesh=external))
    post(url, '/edit/preview', {})
    assert caps['print_mesh'] and caps['print_auto'] and caps['print_comparison']
    post(url, '/print', dict(mesh=obj, grid='64', height_mm='32', largest_only='on'), 200)
    post(url, '/print', dict(mesh=obj, grid='64', height_mm='32', reinforce='thin', smooth='3'), 200)
    fine = dict(mesh=obj, grid='64', height_mm='32', reinforce='detail')
    assert post(url, '/print', fine, 200) == post(url, '/print', fine | dict(smooth='3'), 200)
    post(url, '/print', fine | dict(smooth='0'), 200)
    for mode in ('off', 'thin', 'detail', 'on'):
        fields = fine | dict(reinforce=mode)
        assert post(url, '/print', fields, 200) == post(url, '/print', fields, 200, WALL_MAP)
    compared = False
    for mode in ('off', 'thin', 'on', 'detail'):
        fields = fine | dict(reinforce=mode)
        info = {}
        original = post(url, '/print', fields, 200, WALL_MAP, info)
        mask = bytes(v > 0 for v in info['paths'])
        selection = fields | dict(region_mask=('mask.bin', mask), region_base=('preview.stl', original))
        if any(mask):
            if not compared:
                auto = fields | dict(regions='all', region_strength='auto')
                result = {}
                pair = post(url, '/print', auto, 200, COMPARISON, result)
                mapped = len(original) + 4*len(mask)
                assert pair[mapped:mapped+len(original)] == original
                assert pair[:len(original)] == post(url, '/print', auto, 200)
                assert pair == post(url, '/print', selection | dict(region_strength='auto'), 200, COMPARISON)
                assert result['stats']['region_strength'] == 'auto'
                assert sum(result['stats']['strength_counts']) == len(result['groups'])
                assert post(url, '/print', fields | dict(regions='1'), 200) == post(
                    url, '/print', fields | dict(regions='top:1'), 200)
                post(url, '/print', selection | dict(regions='all'), 400, COMPARISON)
                for bad in ['0', '1,', 'top:-1', 'none']:
                    post(url, '/print', fields | dict(regions=bad), 400, COMPARISON)
                if len(sys.argv)>2:
                    check_clients(url, fields, pair)
                compared = True
            after = {}
            changed = post(url, '/print', selection, 200, WALL_MAP, after)
            stats = after['stats']
            assert stats['region_strength'] == 100
            assert changed == post(url, '/print', selection | dict(region_strength='100'), 200, WALL_MAP)
            for strength in [20, 180]:
                check_info = {}
                post(url, '/print', selection | dict(region_strength=str(strength)), 200, WALL_MAP, check_info)
                assert check_info['stats']['region_strength'] == strength
            assert stats['region_selected'] == sum(mask)
            assert stats['region_selected'] >= stats['region_improved'] >= stats['region_resolved']
            assert bool(stats['region_changed']) == (changed != original)
            assert all(y == 0 or y >= x > 0 for x,y in zip(info['paths'], after['paths']))
        for invalid in ['19','181','1.2','abc']:
            post(url, '/print', selection | dict(region_strength=invalid), 400, WALL_MAP)
        post(url, '/print', fields | dict(region_strength='120'), 400, WALL_MAP)
        post(url, '/print', selection | dict(region_mask=b'x'), 400, WALL_MAP)
        post(url, '/print', selection | dict(region_base=bytes(len(original))), 400, WALL_MAP)
        post(url, '/print', selection | dict(region_mask=bytes(len(mask))), 400, WALL_MAP)
        post(url, '/print', selection | dict(region_mask=bytes([2])*len(mask)), 400, WALL_MAP)
        post(url, '/print', selection)
    assert compared
    print('PASS regional selection, invalid and stale previews, final wall readings')
    post(url, '/print', dict(mesh=obj, grid='64', height_mm='32', wall_mm='8'), 200, WALL_MAP)
    assert b'eight cells' in post(url, '/print', fine | dict(wall_mm='5'))
    post(url, '/print', {})
    post(url, '/print', dict(mesh=external))
    for override in (dict(grid='4294967360'), dict(grid='400'), dict(close_radius='-1'),
                     dict(smooth='6'), dict(smooth='1.5'), dict(reinforce='invalid'),
                     dict(wall_mm='nan'), dict(height_mm='1x'), dict(largest_only='maybe')):
        post(url, '/print', dict(mesh=obj, **override))
    print('PASS print export, diagnostics, embedded inputs and parameter bounds')
    base = dict(task='edit', mesh=obj, image=('test.png', b'placeholder'), edit_region='top:0.25')
    mask = ('test.mask', bytes([1]) + bytes(96**3 - 1))
    invalid = [
        dict(task='generate'), dict(edit_region='top:0'), dict(edit_region='unknown'),
        dict(edit_mask=mask), dict(edit_mask=('bad.mask', bytes(96**3))),
        dict(edit_mask=('bad.mask', b'x')), dict(edit_blend='-1'), dict(edit_blend='nan'),
        dict(edit_blend='0.6'), dict(resolution='256'), dict(resolution='garbage'),
        dict(steps='0'), dict(steps='101'), dict(edit_no_kv='on'),
        dict(edit_source_ss=('bad.ssc', b'x')), dict(edit_source_ss=('guide.ssc',bytes(131072))),
        dict(edit_splice='on'), dict(edit_splice='invalid'),
        dict(mesh=('a.glb',b'glTF'),edit_splice='on', texture='off'),
        dict(mesh=('a.glb',b'glTF'),edit_splice='on', edit_preserve='on'),
        dict(mesh=('a.glb',b'glTF'),edit_splice='on', webp='on'),
        dict(mesh=('a.glb',b'glTF'),edit_splice='on', normal_map='on'),
        dict(edit_preserve='on'), dict(edit_local_texture='on'), dict(edit_preserve='maybe'),
        dict(model='direct3d'), dict(model='pixal3d'), dict(retopo='on'), dict(texture_mesh=obj),
        dict(coarse_mesh=obj), dict(restore_transform='off'),
        dict(mesh=('a.glb',b'glTF'),edit_local_texture='on',texture='off'),
        dict(mesh=('a.glb',b'glTF'),edit_preserve='on',edit_local_texture='on'),
    ]
    for override in invalid:
        post(url, '/jobs', base | override)
    for key in ('mesh', 'image', 'edit_region'):
        post(url, '/edit', {k:v for k,v in base.items() if k != key})
    post(url, '/generate', base)
    print(f'PASS capabilities, preview coordinates, embedded buffers and {len(invalid)+4} invalid edit requests')


def check_clients(url, fields, pair):
    # Pass the paths to trellis-cli and trellis-print after the server.
    with tempfile.TemporaryDirectory() as work:
        d = Path(work)
        source = d / 'tri.obj'
        source.write_bytes(fields['mesh'][1])
        mode = dict(off=[], thin=['--reinforce-thin'], on=['--reinforce'], detail=['--preserve-detail'])
        args = [source, d/'out.stl', '--grid', '64', '--height-mm', '32', *mode[fields['reinforce']],
                '--regions', 'all', '--region-strength', 'auto', '--comparison', d/'pair.bin',
                '--wall-map', d/'map.bin', '--before-map', d/'before.bin', '--before', d/'before.stl',
                '--faces-csv', d/'faces.csv', '--displacement-ply', d/'shift.ply', '--regions-json', d/'list.json']
        for command in [[sys.argv[2], 'print', *args], [sys.argv[3], *args, '--server', url]]:
            stats = json.loads(subprocess.check_output(command))
            n = stats['triangles']
            end, mapped = 84 + 50*n, 84 + 54*n
            assert (d/'pair.bin').read_bytes() == pair
            assert (d/'map.bin').read_bytes() == pair[:mapped]
            assert (d/'before.bin').read_bytes() == pair[mapped:2*mapped]
            assert (d/'out.stl').read_bytes() == pair[:end]
            assert (d/'before.stl').read_bytes() == pair[mapped:mapped+end]
            assert (d/'list.json').read_bytes() == pair[2*mapped+8*n:]
            assert len((d/'faces.csv').read_text().splitlines()) == n+1
            assert f'element vertex {3*n}' in (d/'shift.ply').read_text()
        assert subprocess.call([sys.argv[3], source, d/'out.stl', '--before', d/'out.stl']) != 0
        print('PASS local and remote command-line print comparisons')


def main():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    with tempfile.TemporaryDirectory() as work:
        server = subprocess.Popen([sys.argv[1], '--models', work, '--backend', 'CPU',
                                   '--host', '127.0.0.1', '--port', str(port)],
                                  env=dict(os.environ, TMPDIR=work, TEMP=work, TMP=work))
        try:
            for _ in range(80):
                if server.poll() is not None:
                    raise RuntimeError('server exited')
                try:
                    with urlopen(url + '/health', timeout=1):
                        break
                except URLError:
                    time.sleep(.1)
            other = Path(work) / "trellis-req-0_preview.obj"
            other.write_bytes(b"other server")
            check(url)
            assert other.is_file() and other.read_bytes() == b"other server", "preview replaced another server file"
            other.unlink()
            assert not list(Path(work).glob('trellis-req-*')), 'staged uploads leaked'
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == '__main__':
    main()
