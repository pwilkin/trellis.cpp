# trellis.cpp 0.9.1

[Feature gallery](https://pwilkin.github.io/trellis.cpp/) · [Install](https://pwilkin.github.io/trellis.cpp/install.html) · [CLI reference](https://pwilkin.github.io/trellis.cpp/cli.html) · [Server API](https://pwilkin.github.io/trellis.cpp/server.html)

Turn images into textured 3D models locally. Run the native GGML pipeline in
Trellis Studio, from a shell or through the HTTP server. The C++ runtime needs
no Python. Start with one image or combine up to twelve views of an object.

**0.9.1** fixes a Winsock header conflict that blocked Windows server builds in 0.9.0.

**New in 0.9.0** — [Edit a region](#edit-a-region-of-an-existing-mesh) with a
brush, box or preset. Keep the original topology, splice in a replacement or
regenerate the surface. [Prepare a separate STL](docs/spec/32-localized-edit.md)
for printing, inspect thin walls and compare how far reinforcement moves the
surface. The textured GLB stays intact.

The project ports [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
and also supports Pixal3D and Direct3D-V3. You can make the input image with
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

```
./build/trellis-cli assets/goblin.png out/goblin.glb      # image -> UV-textured GLB (atlas + PBR)
python tools/render_glb.py out/goblin.glb out/view.png    # quick multi-view render
```

Prebuilt binaries for Linux and Windows (Vulkan, ROCm, CUDA) are published on the
[releases page](../../releases). trellis.cpp serves as the `trellis` backend of
[Lemonade](https://github.com/lemonade-sdk/lemonade).

## Quick start

**Linux source build** — Install Git, a C++17 compiler, CMake, Ninja, Node.js 22
and npm. The [build script](docs/install.sh) builds the CLI, server, print tool
and optional browser UI. It leaves model downloads to you. See the
[installation guide](https://pwilkin.github.io/trellis.cpp/install.html) for
GPU toolkits, weights and first run.

```bash
curl -fsSLo install.sh https://pwilkin.github.io/trellis.cpp/install.sh
bash install.sh --backend cpu --web
```

**Desktop packages** — The installers below fetch the latest published
release. Use the source build for features newer than those packages.

The **Trellis Studio** installer selects CUDA or Vulkan, downloads the server and
weights, and installs the desktop app. For ROCm, select the backend explicitly
and install the matching TheRock runtime.

```bash
# Linux (x86-64)
curl -fsSL https://raw.githubusercontent.com/pwilkin/trellis.cpp/main/install/install.sh | bash
```
```powershell
# Windows (x64), in PowerShell
irm https://raw.githubusercontent.com/pwilkin/trellis.cpp/main/install/install.ps1 | iex
```

See [**Trellis Studio (desktop app)**](#trellis-studio-desktop-app) below for what it
does and how to use it, or [`docs/getting-started.md`](docs/getting-started.md) for the
full walkthrough and installer options.

## Showcase

Seven image→3D reconstructions produced end-to-end by trellis.cpp **v0.4.3** on a
single Radeon 8060S (all res-1024 cascade, seed 42, ~300K faces, 2048² atlas; the
GLBs and their Z-Image-Turbo source images live in
[`assets/showcase/`](assets/showcase/)):

<p>
<a href="assets/showcase/axe/axe_quad4k.png"><img src="assets/showcase/axe/axe_quad4k.png" width="49%"></a>
<a href="assets/showcase/chest/chest_quad4k.png"><img src="assets/showcase/chest/chest_quad4k.png" width="49%"></a>
<a href="assets/showcase/cottage/cottage_quad4k.png"><img src="assets/showcase/cottage/cottage_quad4k.png" width="49%"></a>
<a href="assets/showcase/drone/drone_quad4k.png"><img src="assets/showcase/drone/drone_quad4k.png" width="49%"></a>
<a href="assets/showcase/golem/golem_quad4k.png"><img src="assets/showcase/golem/golem_quad4k.png" width="49%"></a>
<a href="assets/showcase/knight/knight_quad4k.png"><img src="assets/showcase/knight/knight_quad4k.png" width="49%"></a>
<a href="assets/showcase/racer/racer_quad4k.png"><img src="assets/showcase/racer/racer_quad4k.png" width="49%"></a>
</p>

Each grid is a 4096×4096 four-view capture — front / right / back / left at 75°
elevation, 2048² per view — made with
[`tools/mv_preview/render_quad.js`](tools/mv_preview/render_quad.js), a headless
Playwright driver around Google's `<model-viewer>`: it serves
`tools/mv_preview/quad.html`, loads the GLB into a 2×2 grid of viewers, waits for
auto-framing to settle, captures each view via `toBlob`, and
[`stitch_quad.py`](tools/mv_preview/stitch_quad.py) assembles the final grid.

## Trellis Studio (desktop app)

**Trellis Studio** is the standalone desktop app (built with [Tauri](https://tauri.app))
for anyone who wants image→3D without touching the command line. The one-command
installer above auto-detects your GPU runtime, downloads the matching
`trellis-server` build plus the ~16.5 GB of weights, and installs the app; on launch
it starts and supervises the server for you, so the whole flow is drag-image →
click → rotate the result.

<p align="center">
<img src="docs/site/studio.png" width="92%" alt="Trellis Studio — drop an image, generate a textured 3D model, preview it interactively">
</p>

**Using it:**

1. **Add an image** — drag-and-drop onto the drop zone, click to browse, or paste
   from the clipboard.
2. **Set options** (optional) — model/mode (TRELLIS.2, Direct3D-V3, Pixal3D, or
   Texture existing mesh), resolution (512 light / 1024 cascade / 1536 high),
   texture on/off and PBR resolution, seed, background removal (auto / birefnet /
   threshold), UV unwrap (xatlas / box), multi-view inputs (TRELLIS.2), Direct3D-V3
   sampling/coarse-mesh options, Pixal3D camera fields, and Quad Retopology & Atlas
   when `trellis-retopo-atlas` is available. Defaults match the CLI.
3. **Generate 3D** — this takes a few minutes; a live stage line shows progress.
4. **Inspect** — rotate and zoom in the interactive preview (Google's three.js-based
   `<model-viewer>`); **Reset view** re-frames the camera and **Save GLB…** exports
   the model.
5. **Reuse** — every result is kept in a local **gallery** (IndexedDB): click a
   thumbnail to reload its model, input image, and settings — even after restarting
   the app.

The **Settings** panel (gear icon) points the app at a different models directory,
GPU index, or port; the models directory, backend, and server binary come from the
`config.json` the installer writes. Because the UI is a plain web bundle you can also
skip the app entirely and open it in a browser against a `trellis-server` you started
yourself — see [`docs/getting-started.md`](docs/getting-started.md) for that, the full
installer options, and troubleshooting. The app source lives in [`app/`](app/).

The sections below document the **CLI and HTTP server** directly, for advanced and
scripted use.

## Usage

The default is the **1024 cascade** (LR `flow_512` → upsample → HR `flow_1024` →
res-1024 decode, sharper geometry); `--res 512` selects the lighter res-512 path.
All behavior is driven by CLI flags — run `trellis-cli --help` for the full list.

For an optional all-quad textured export on Linux or Windows, build with both
retopology options enabled. CMake downloads pinned LEMON, CGAL, and Boost sources.
Linux additionally builds GMP and MPFR; Windows uses CGAL's Boost Multiprecision
backend. No separate dependency paths or installs are needed. Building
`trellis-cli` also builds the retopology driver and its helper executables. The
prebuilt release binaries omit this optional path.

```bash
# Linux
cmake -S . -B build -DGGML_VULKAN=ON \
  -DTRELLIS_RETOPO_MATCHING=ON -DTRELLIS_RETOPO_COLLISION=ON
cmake --build build --target trellis-cli -j
mkdir -p out/retopo-work
TMPDIR="$PWD/out/retopo-work" ./build/trellis-cli assets/goblin.png out/goblin-quads.glb \
  --models /path/to/gguf --seed 42 --res 1024 --tex-res 512 \
  --retopo 512 0 900000 --retopo-no-weld-fill --retopo-dual-pbr \
  --retopo-atlas 4096 --retopo-workdir out/retopo-work
```

```powershell
# Windows x64, in an MSVC developer PowerShell with Ninja and the Vulkan SDK
cmake -S . -B build-retopo -G Ninja -DGGML_VULKAN=ON -DGGML_OPENMP=OFF `
  -DTRELLIS_RETOPO_MATCHING=ON -DTRELLIS_RETOPO_COLLISION=ON
cmake --build build-retopo --target trellis-cli --parallel
New-Item -ItemType Directory -Force out/retopo-work | Out-Null
.\build-retopo\trellis-cli.exe assets/goblin.png out/goblin-quads.glb `
  --models C:\path\to\gguf --seed 42 --res 1024 --tex-res 512 `
  --retopo 512 0 900000 --retopo-no-weld-fill --retopo-dual-pbr `
  --retopo-atlas 4096 --retopo-workdir out/retopo-work
```

The three `--retopo` numbers select the tetra remesh grid, initial QEM face
target (zero preserves the full shell), and final QEM face target. On Linux, this
configuration passed a full Vulkan goblin run; a thin-feature humanoid passed
with the same 512-grid, no-weld preparation. `--retopo-dual-pbr` requires
`--res 1024 --tex-res 512`: it decodes a 1024-resolution PBR field for the
quad atlas when the 512 field leaves texture holes, at extra compute and
storage cost. The raw POST, intermediate meshes, logs, and acceptance report
stay in a unique run directory under `--retopo-workdir`. Choose a disk-backed
location with ample free space for it and `TMPDIR`, particularly if your system
uses a RAM-backed temporary directory. The requested GLB is published only
after the geometry, topology, source-cover, exact-UV, and bake gates pass.
The standalone `trellis-retopo-atlas --from-post` command can resume from an existing POST
without repeating image generation.

Other useful CLI flags:

| flag | effect |
|------|--------|
| `--res 512\|1024\|1536` | geometry resolution (512 = light path, no cascade) |
| `--bg-removal threshold\|birefnet` | default **auto**: pre-matted images keep their alpha, otherwise the BiRefNet matte (~13s on GPU). The plain white-bg keyer cuts specular highlights out of the alpha — the flow then generates holes there — so it is opt-in only |
| `--no-texture` | geometry only |
| `--faces N` | QEM decimation face target, ≥ 1000 (default 300K @1024/1536, 150K @512). Lower gives lighter game/web assets and a faster UV unwrap; the baked texture keeps the surface detail |
| `--decim GRID` | legacy cluster-grid decimation instead of QEM (`0` = keep the full-res mesh); not combinable with `--faces` |
| `--atlas PX` | UV atlas size (default 2048 @1024 / 1024 @512) |
| `--box-uv` | voxel-native 6-way box projection instead of the default xatlas unwrap (O(faces), faster, looser packing) |
| `--seed N` | RNG seed |
| `--model trellis\|pixal3d` | which family of flow weights `--models` holds (see [Pixal3D backend](docs/pixal3d/README.md)) |
| `--steps N` | flow sampler steps (default 12; lower values are useful for backend bring-up) |
| `--backend NAME` | select a registered ggml backend explicitly, such as `HTP`, `Vulkan`, or `CPU` |
| `--threads N` | CPU threads (defaults to the detected hardware thread count) |
| `--sched on\|off` | enable multi-backend scheduling; automatic for the partial-coverage HTP backend |
| `--vulkan-fallback` | with HTP, try Vulkan before the CPU for unsupported operations |
| `--fa-fast` / `--fa-f32` | select fast F16 or BF16/F32 FlashAttention accumulation |
| `--verbose` | graph timings and progress heartbeats for long-running stages |
| `--require-gpu` | fail instead of falling back to the (very slow, RAM-hungry) CPU path |

### Pixal3D

Available starting with v0.8.0. `--model pixal3d` runs
[TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) on the same engine. Pixal3D is a TRELLIS.2 fine-tune that replaces cross-attention over the DINOv3
patch tokens with **pixel-aligned projection conditioning**: each DiT token is a grid cell,
projected into the image and sampled there. The samplers, decoders, remesh and bake are
shared, so the integration is a conditioning module plus one branch inside the DiT block.
The shape/texture stages also run the NAF guided feature upsampler, ported in
`src/naf.cpp`.

Both families use the **same model directory**: the Pixal3D flows and NAF are named
`pixal3d_*.gguf`, while the decoders, DINOv3 and BiRefNet are byte-identical and shared,
so adding Pixal3D to a working TRELLIS.2 set is 5 new files — pre-built at
[`vegax87/Pixal3D`](https://huggingface.co/vegax87/Pixal3D). See
**[docs/pixal3d/README.md](docs/pixal3d/README.md)** for the model list, the `--fov`
camera flag (MoGe-2 estimation is not ported) and the known gaps.

The postprocess matches the reference pipeline op for op (see
`docs/spec/27-reference-postprocess.md` / `28-divergence-matrix.md`): the raw
dual-grid mesh is welded and hole-filled, **remeshed with narrow-band UDF dual
contouring**, quadric-simplified to the face budget,
coarse-clustered with the reference's bottom-up normal-cone merge, unwrapped with
stock xatlas per cluster and packed at auto resolution (UVs normalized to fill the
full atlas), shaded per texel by trilinear sampling of the voxel PBR volume (with
BVH closest-point snap onto the original surface), gutter-filled with a Telea
inpaint port, and exported as a GLB with smooth normals and **lossy-WebP textures**
(`EXT_texture_webp`; PNG fallback when built with `-DTRELLIS_WEBP=OFF`). Output
quality is at parity with the reference CUDA postprocess on identical inputs.

Prefer the CLI flags above. The corresponding `TRELLIS_*` environment variables remain
available for test binaries and backwards-compatible automation.

### Exterior remesh for solid objects

The default remesh follows both sides of an unsigned distance band. A solid
character can acquire a second wall just inside its surface, even when both
walls belong to one connected mesh. To keep the outside for rigging or
remeshing, use `trellis-cli input.png model.glb --exterior` or send the
multipart field `exterior=on` to the server. Each request can override the
launch setting with `exterior=on` or `exterior=off`.

This option fills enclosed air before contouring and uses topology-preserving
CPU simplification on the QEM path. It can close small openings and remove
intentional cavities. Leave it off for hollow objects. Larger openings can
still let air reach the interior. The mode requires textured generation and
is incompatible with `--retopo`. It defaults to off.

To compare the same decoded geometry, run `post-replay` with and without
`--exterior` on a `TRELLIS_DUMP_POST` capture. Match the original band width
with `--band` (replay defaults to 1). The CPU regression test needs NumPy
and no model weights. Run `python3 tools/test_exterior.py build/post-replay`.

### Multi-view

Several photos or renders of the same object can condition one run. Each flow (sparse
structure, shape, texture) runs once per view, and the per-view velocities are blended token
by token, weighting each voxel by how directly it faces that view's camera. This is the
ComfyUI-Trellis2 multi-view sampler, generalised to any number of views (up to 12) at
arbitrary azimuth/elevation.

```bash
trellis-cli front.png out.glb --view back.png:180                     # front + back
trellis-cli --view f.png:0 --view r.png:90 --view b.png:180 --view l.png:270 -o out.glb
trellis-cli front.png out.glb --view top.png:top --view side.png:45:20  # names, elevation
```

`PATH:AZ:EL` gives the angles in degrees: 0 front, 90 the camera on the object's right as seen
from the front, 180 back, 270 left, EL +90 top. AZ may also be a name
(`front|back|left|right|top|bottom`). The positional image is view 0.

| flag | meaning |
|---|---|
| `--view PATH[:AZ[:EL]]` | add a view (repeatable) |
| `--blend-temp F` | blend sharpness (default 2.0) |
| `--front-axis -y\|+y\|+x\|-x\|ref-z\|ref-x` | where the front lies on the latent grid (default `-y`; `ref-*` reproduce ComfyUI exactly) |
| `--yaw-offset DEG` | added to every azimuth |
| `--mv-stages ss,shape,tex` | which stages blend (default all) |

Each extra view costs about one flow forward per step. All views share the negative CFG
branch, so a guided step costs V+1 forwards, not 2V. Peak VRAM is unchanged. With a single
image the output is bit-identical to before. Pixal3D is single-view only. See
[`docs/spec/30-multiview.md`](docs/spec/30-multiview.md) for the method, the axis convention
and the test results.

### Mesh refinement

`--refine-mesh in.glb|in.obj` re-generates an existing mesh from one or more views. The mesh's
voxels fix the shape SLAT's coordinates; the shape and texture are re-sampled, blended over the
views. The sparse-structure and LR stages are skipped.

```bash
trellis-cli --refine-mesh rough.glb --view front.png:0 --view back.png:180 -o refined.glb --res 1024
```

`--refine-coords auto|encoder|voxel` picks the coordinate source. `encoder` runs the TRELLIS.2
shape VAE encoder, as the reference refiner does, and needs `shape_enc.gguf` (published in
[`ilintar/trellis2-gguf`](https://huggingface.co/ilintar/trellis2-gguf), or convert with
`TRELLIS_MODELS=<TRELLIS.2-4B> TRELLIS_GGUF_OUT=models python tools/convert.py shape_enc`
from `ckpts/shape_enc_next_dc_f16c32_fp16.*` of `microsoft/TRELLIS.2-4B`); `voxel` uses the
mesh's own voxels. `auto` uses the encoder when the file is present. The result keeps the
input's position and scale (turn this off with `--refine-restore-transform off`). See
[`docs/spec/31-mesh-refine.md`](docs/spec/31-mesh-refine.md).

### Edit a region of an existing mesh

In Trellis Studio, choose **Edit existing mesh**, or click **Edit this model** on a gallery result. Paint or erase directly on the mesh. To change one part of a larger selection, choose **Isolate part** and click the part to keep highlighted. You can save the selection and pass `--edit-mask selection.mask` in place of `--edit-region`.

Give the model an image of the full object with the desired change. This example adjusts the upper quarter of a textured GLB while keeping the original topology, UVs and texture maps.

```sh
trellis-cli -i edited-front.png --edit-mesh knight.glb --edit-region top:0.25 \
  --edit-preserve --res 1024 -m models -o edited.glb
```

For larger changes, choose **Replace part · lock outside mesh** or pass `--edit-splice`. The editor joins the new part to the original GLB and keeps the original triangles outside the selection. It automatically [repairs the generated part](docs/spec/32-localized-edit.md#automatic-repair) and stops if the repair or join fails. For a separate solid STL, choose [Prepare for printing…](docs/spec/32-localized-edit.md#prepare-for-printing) or run `trellis-print edited.glb edited-print.stl --height-mm 120 --wall-mm 1.2`. This reconstructs the whole mesh, fills enclosed voids and checks for thin features. Add `--preserve-detail` to reinforce thin walls and recover grooves and edges. For faster grid reinforcement, use `--reinforce-thin --smooth 3`. The original GLB stays intact.

For remaining wall warnings, choose **Auto per region** in Studio or run `trellis-cli print edited.glb after.stl --preserve-detail --regions all --region-strength auto --before before.stl --displacement-ply shift.ply`. Add `--server http://127.0.0.1:8080` to use the HTTP server. See [comparison files and region selection](docs/spec/32-localized-edit.md#command-line-comparison).

For regular replacement, omit both `--edit-preserve` and `--edit-splice`. Regeneration blends the join inside the selection over 10% of the model’s longest side. Use `--edit-blend 0` for a hard cut. Decoding and texturing can alter the rest of the mesh too.

Add `--edit-local-texture` to keep the original GLB's base color, metallic and roughness outside the edit. The editor projects these onto the new surface and blends them into the generated material over the same band. Use a static GLB with one opaque metallic-roughness material. The new UV layout can soften fine details.

Add `--edit-source-image front.png` to invert the original shape and reuse its attention during generation. The optional `--edit-source-ss` guide also inverts coarse structure. Both take extra model passes.

All editing modes need `shape_enc.gguf` and support `--res 512`, `1024` (default) and `1536`. Higher resolutions refine the model grid. Painted masks stay at 96³. Preservation keeps the original vertex count. See [local mesh editing](docs/spec/32-localized-edit.md) for box selection, input restrictions and tests.

### Direct3D-V3 and arbitrary-mesh texturing

`--model direct3d` (alias `--direct3d`) runs [Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3)'s
latent-free sparse surface refiner (DINOv3 ViT-H/16+ conditioning + SparseDiT + PixelAttention
decoder + sparse Marching Cubes at 512³, 1024³, or 1536³), then textures the resulting surface
with TRELLIS.2's PBR pipeline (`shape_enc.gguf` + `tex_flow_*` + `tex_dec.gguf`) and the shared
watertight postprocess (or `--retopo` for gated quad retopology). Pass `--no-texture` for clay
geometry only.

If `--coarse-mesh` is omitted, `trellis-cli` runs TRELLIS.2 Stage-1 (`res 512`) and remeshes it
to produce the aligned coarse shell automatically. You can also texture any external mesh
(`.glb`, `.gltf`, `.obj`, `.ply`) from a reference image with `--texture-mesh`:

```bash
# Single-image Direct3D-V3 (auto Stage-1 coarse mesh) + TRELLIS.2 PBR texture
trellis-cli --model direct3d --res 512 -m models image.png out.glb

# Direct3D-V3 refining an existing coarse mesh + optional quad retopology
trellis-cli --model direct3d --res 1024 --coarse-mesh coarse.glb -m models image.png out.glb \
            --tex-res 512 --retopo 512 0 50000

# Clay geometry only (skip texturing)
trellis-cli --model direct3d --res 512 --no-texture -m models image.png clay.glb

# Texture any existing mesh with TRELLIS.2 PBR + watertight postprocess
trellis-cli --texture-mesh mesh.glb -m models image.png textured.glb
```

Direct3D-V3 options: `--coarse-mesh PATH`, `--geom-image PATH` (separate geometry reference),
`--d3d-steps N` (default 10), `--d3d-cfg F` (default 7.0), `--d3d-max-tokens N` (default 20000).
Pre-built F16 GGUFs live at [`ilintar/direct3d-v3-gguf`](https://huggingface.co/ilintar/direct3d-v3-gguf)
(drop `dinov3_vithplus.gguf` and `d3dv3_{512,1024,1536}.gguf` into the same `--models` directory,
or convert them with `python tools/convert_direct3d.py`).

### trellis-server

`trellis-server` keeps the process resident (no Vulkan re-init per request) and exposes:

```
GET  /health        -> "ok"
GET  /capabilities  -> features, installed model families and retopology support
POST /generate      multipart/form-data with an "image" file part; optional text
                    fields "model" (trellis|pixal3d|direct3d), "seed", "resolution"
                    (512/1024/1536), "bg_removal" (auto|threshold|birefnet), "uv"
                    (xatlas|box), "texture" (on|off), "tex_res" (auto|512|1024),
                    "faces" (QEM face target, >= 1000 or "auto"), "atlas" (256..8192
                    or "auto"), "exterior" (on|off), "normal_map" (on|off),
                    "webp" (on|off), Direct3D-V3
                    options ("d3d_steps", "d3d_cfg", "d3d_max_tokens") and optional
                    file parts ("texture_mesh", "coarse_mesh", "geom_image"), Pixal3D
                    camera ("fov", "mesh_scale", "extend_pixel"), and quad retopo
                    ("retopo", "retopo_grid", "retopo_first_faces", "retopo_final_faces",
                    "retopo_atlas", "retopo_no_weld_fill", "retopo_dual_pbr"). Returns
                    model/gltf-binary.
                    Multi-view (model=trellis): repeat the "image" part and add
                    "azimuths" (one per image, comma-separated; degrees or names) and
                    optionally "elevations", "blend_temp", "front_axis", "yaw_offset".
POST /refine        a "mesh" part (GLB or OBJ) + one or more "image" parts and the
                    same fields, plus "refine_coords" (auto|encoder|voxel) and
                    "restore_transform" (on|off).
POST /edit          "mesh" + target "image" parts and either "edit_region" or
                    "edit_mask". See the local editing guide for optional fields.
POST /print         "mesh" with optional height_mm, wall_mm, grid, close_radius, reinforce,
                    largest_only, smooth, regions or region_base + region_mask, region_strength
                    -> STL, wall map or full before/after comparison
POST /edit/preview  "mesh" + "output" -> CPU preview positions and triangle indices
POST /jobs          asynchronous generation, refinement or edit ("task"=generate,
                    refine or edit) -> 202 {"id","status","position"}; errors in the fields
                    still answer 400 at once.
GET  /jobs/{id}     -> {"status": queued|running|done|error, "position", "elapsed", "error"}
GET  /jobs/{id}/result   -> model/gltf-binary (409 while queued or running)
DELETE /jobs/{id}   cancels a queued job or frees a finished one (409 while running).
```

Generation jobs run one at a time, in arrival order. `/generate`, `/refine` and `/edit` hold the connection
open for the whole run, which at 1024 can be 20 minutes, longer than browsers and proxies
wait for a response (Firefox gives up after 300 s). Use `/jobs` for long runs or remote
clients; Trellis Studio does. Finished jobs are kept for 60 minutes.

```bash
curl -F image=@front.png -F image=@back.png -F azimuths=0,180 -F resolution=512 \
     http://127.0.0.1:8080/generate -o out.glb
curl -F mesh=@rough.glb -F image=@front.png -F image=@back.png -F azimuths=0,180 \
     http://127.0.0.1:8080/refine -o refined.glb

id=$(curl -s -F image=@front.png -F resolution=1024 http://127.0.0.1:8080/jobs | jq -r .id)
curl -s http://127.0.0.1:8080/jobs/$id                       # poll until "done"
curl -s http://127.0.0.1:8080/jobs/$id/result -o out.glb
```

Launch-time flags (including `--res`) set the per-request defaults; each request can
override them with its own fields.

## Pipeline

```
text prompt
  │  stable-diffusion.cpp (Z-Image)              [external binary]
  ▼
RGB image
  │  BiRefNet / RMBG  (background removal)        [GGML]   → RGBA cutout
  ▼
DINOv3 ViT-L/16 feature extractor                [GGML]   → patch tokens [N,1024]
  │  (image conditioning, + null cond for CFG)
  ▼
① Sparse-Structure flow DiT (1.3B, dense 16³)    [GGML]
  │  → 8-ch 16³ latent → SS conv3d decoder → 64³ occupancy → active voxels
  ▼
② Shape-SLAT flow DiT (1.3B, sparse)             [GGML]   → 32-ch latent / active voxel
  │  → FlexiDualGrid shape decoder (sparse ConvNeXt) → dual grid → FlexiCubes mesh
  ▼
③ Texture-SLAT flow DiT (1.3B, sparse)           [GGML]   → 32-ch latent / active voxel
  │  → Sparse U-Net tex decoder (6-ch PBR per voxel)
  ▼
textured mesh
  │  weld → fill → narrow-band DC remesh → QEM edge-collapse decimate → cluster + xatlas →
  │  trilinear PBR bake (BVH snap) → Telea inpaint    [decimate: CPU / CUDA / HIP / Vulkan]
  ▼
UV-textured GLB (WebP PBR textures)
```

The decimation is a faithful port of the reference's CuMesh QEM edge-collapse simplifier
(Garland-Heckbert quadrics + a skinny-triangle shape metric + flip rejection + boundary
weighting), replacing an off-the-shelf simplifier that produced a fragmented, non-adaptive
mesh. The result matches the reference's adaptive triangulation — a single watertight
component with reference-level surface smoothness. It runs on the GPU (CUDA, ROCm/HIP, or a
Vulkan compute shader) behind one dispatch, with an automatic CPU fallback.

All three flow stages use a `FlowEulerGuidanceIntervalSampler` (rectified-flow Euler,
12 steps, classifier-free guidance with a guidance interval + rescale). Optional
512→1024 cascade for higher resolution.

The 1024 cascade runs on a 16 GB card thanks to **FlashAttention with padded K/V**
(`src/dit.cpp::sdpa`): the manual softmax needed a single ~18 GB score-matrix alloc at
the sparse-structure stage, and at the HR token count (≈53k) ggml's tiled FA NaN'd on
the unpadded last key-tile — zero-padding K/V to a 256 multiple + BF16 fixes both.
f16 compute is the default and matches torch (`--f32` forces f32; `--no-fa` restores
the plain-softmax path for A/B testing). On the Qualcomm HTP backend, FlashAttention
defaults to F16 K/V and fast accumulation after a 12-step quality gate showed a 3.53x
end-to-end speedup with identical sparse voxels; `--fa-f32` restores BF16 K/V + F32
accumulation. Other backends retain BF16/F32 by default (`--fa-fast` forces the HTP mode).

Every neural component is validated against PyTorch (the `trellis-test-*` binaries +
`tools/ref_*.py`): SS sampler matches torch to rel 4.3e-3 (exact voxel match), DiT
2.8e-3, DINOv3 1.8e-2, sparse conv 1e-3, BiRefNet 4e-4, C2S exact.

## Models

**Pre-built GGUFs:** [`ilintar/trellis2-gguf`](https://huggingface.co/ilintar/trellis2-gguf)
(TRELLIS.2 + `shape_enc.gguf`) and [`ilintar/direct3d-v3-gguf`](https://huggingface.co/ilintar/direct3d-v3-gguf)
(Direct3D-V3) — download the files you need into one folder and point `trellis-cli` /
`trellis-server` (`--models DIR`) at it. Or convert your own from the source checkpoints below
(see `docs/spec/` and `tools/` for safetensors→GGUF conversion).

| role | source | notes |
|------|--------|-------|
| SS flow DiT | `microsoft/TRELLIS.2-4B` `ss_flow_img_dit_1_3B_64` | 1.3B, bf16 |
| Shape SLAT flow | `…/slat_flow_img2shape_dit_1_3B_{512,1024}` | 1.3B, bf16; `_1024` drives the cascade's HR pass |
| Tex SLAT flow | `…/slat_flow_imgshape2tex_dit_1_3B_{512,1024}` | 1.3B, bf16; `_1024` drives the cascade's HR pass |
| Shape encoder | `…/shape_enc_next_dc_f16c32` | FlexiDualGrid VAE encoder (`shape_enc.gguf`, for `--edit-mesh`, `--refine-mesh`, `--texture-mesh`, textured Direct3D-V3) |
| Shape decoder | `…/shape_dec_next_dc_f16c32` | FlexiDualGrid VAE |
| Tex decoder | `…/tex_dec_next_dc_f16c32` | Sparse U-Net VAE, 6-ch |
| SS decoder | `microsoft/TRELLIS-image-large` `ss_dec_conv3d_16l8` | reused from v1 |
| Image cond | `timm/vit_large_patch16_dinov3.lvd1689m` | ungated mirror of DINOv3 ViT-L (same weights) |
| BG removal | `ZhengPeng7/BiRefNet` | ungated BiRefNet (RMBG-2.0 substitute) |
| Direct3D-V3 cond | `timm/vit_huge_plus_patch16_dinov3.lvd1689m` | DINOv3 ViT-H/16+ (`dinov3_vithplus.gguf`, 4-layer concat) |
| Direct3D-V3 DiT | `wushuang98/Direct3D-V3` `refiner_{512,1024,1536}` | latent-free sparse surface refiner (`d3dv3_{512,1024,1536}.gguf`) |

The two helper models are HF-gated upstream; the ungated equivalents above avoid needing
a token.

## Performance

Measured end-to-end (image → GLB, res 1024, 12-step flows, includes model load;
`docs/spec/29-perf-profile.md` has the per-flow breakdown and methodology):

| input class | Strix Halo iGPU (Vulkan) | RTX 5060 Ti (CUDA) | reference Python, same GPU (cold) |
|---|---|---|---|
| light (goblin, 17k HR tokens) | 6:09 | **3:16** | 3:37 |
| heavy (turret, ~45k HR tokens) | 12:39 | **7:23** | 5:20 |

The postprocess (weld → remesh → decimate → unwrap → bake → WebP) uses the faithful
CuMesh QEM decimation described above. With a GPU backend it decimates a 5.4M→300k-face
mesh in ~5 s on ROCm (gfx1151) — ~18× the single-threaded CPU path — matching the
reference's on-GPU decimation; the CPU fallback stays available for GPU-less builds.
On Strix Halo, Vulkan is the fastest backend: ROCm requires
`GGML_CUDA_DISABLE_GRAPHS=1` (ggml's HIP graph capture stalls on these graphs)
and still trails Vulkan by 10–40 %.

**Apple Silicon (Metal):** verified end-to-end on an Apple M5 (24 GB unified):
res-512 image → textured GLB in **9:21** with a **5.6 GB** peak RSS, all
neural stages on Metal (2.4M decoded voxels, 4.8M-face raw mesh). bfloat16 and
f16 tensor APIs are available from M2 on; on M1 use `TRELLIS_FA_FAST=1`
(f16 K/V) since the default FlashAttention path casts K/V to bf16.

## Tools

| tool | purpose |
|------|---------|
| `post-replay <dump.bin> <out.glb>` | re-run the whole postprocess from a `TRELLIS_DUMP_POST` dump in seconds (flags: `--no-remesh`, `--band`, `--no-snap`, `--box-uv`, `--faces`, `--atlas`, …) |
| `trellis-retopo-atlas --from-post SOURCE.post OUTPUT.glb GRID FIRST_FACES FINAL_FACES [ATLAS] [--no-weld-fill]` | optional native POST-to-textured-quad pipeline with geometry, topology, UV, and bake acceptance gates |
| `tools/glb_metrics.py` | CPU geometry/UV/material metrics (components, boundary edges, winding, texel density, doubleSided/WebP flags) for ours-vs-reference GLB comparison |
| `tools/render_glb.py` / `render_glb_fast.py` | quick multi-view flat renders |
| `tools/mv_preview/` | PBR-correct GLB previews via the `<model-viewer>` web component (see its README) |

## Building

GGML is vendored in `thirdparty/ggml`. Pick a backend:

```
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON   # Vulkan
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON    # CUDA
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON     # ROCm
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release                   # macOS: Metal (auto)
cmake --build build -j
```

On **macOS/Apple Silicon** no backend flag is needed — ggml's Metal backend
defaults ON for Apple builds and the generic device selection picks the GPU.
The two custom kernels (BiRefNet deformable conv, QEM decimation) run their
CPU fallbacks there.

See `.github/workflows/release.yml` for the exact flags the release binaries use
(GPU target lists, `-DGGML_OPENMP=OFF` on Windows). Releases also include a
`cuda12` variant built with CUDA 12.9 for Pascal/Volta GPUs (compute capability
6.0/6.1/7.0); the standalone installers select it automatically for devices such
as the Tesla P100.

### Windows ARM64 and Qualcomm HTP

The native ARM64 helper configures clang for Windows-on-ARM and can build CPU, Vulkan,
or Hexagon variants. For HTP, install the Hexagon SDK using the official
[llama.cpp Windows Snapdragon guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/windows.md).
The trimmed `hexagon-sdk-v6.6.0.0-arm64-wos.tar.xz` package described there is sufficient;
extract it anywhere and pass the directory containing `hexagon_sdk.json` to
`-HexagonSdk`:

```powershell
scripts\build-arm64.ps1 -Backend cpu
scripts\build-arm64.ps1 -Backend vulkan
scripts\build-arm64.ps1 -Backend hexagon -HexagonSdk C:\Qualcomm\Hexagon_SDK\6.6.0.0
```

Windows requires the generated HTP Ops libraries and catalog to be signed with a trusted
certificate before the NPU driver will load them. The linked guide documents the required
driver, certificate, test-signing, and `HEXAGON_HTP_CERT` setup.

List registered devices with `trellis-devices --init`. A typical NPU run uses:

```powershell
build-arm64-hexagon\trellis-cli.exe input.png output.glb `
  --models models\q4 --backend HTP --sched on --verbose
```

Add `--vulkan-fallback` when the same build includes Vulkan and unsupported HTP operations
should prefer the GPU over the CPU.

## Layout

```
src/            C++ implementation (models, ops, pipeline, drivers)
src/test_*.cpp  parity / unit tests vs reference tensors (built as the trellis-test-* binaries)
include/        public headers
tools/          python conversion scripts (safetensors → GGUF) + reference-dump checks, via the uv venv
docs/spec/      reverse-engineered per-component architecture spec
thirdparty/     vendored ggml (gitignored), plus stb + xatlas
```
