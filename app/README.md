# Trellis Studio

Desktop app (Tauri v2) for local image→3D generation with
[trellis.cpp](../). It wraps the resident `trellis-server`, drives the
image→3D pipeline, and previews the result in an interactive
`<model-viewer>` (three.js) viewer with a locally-persisted gallery.

For end users: see [`docs/getting-started.md`](../docs/getting-started.md) — you
don't need this directory unless you're developing the app.

## Architecture

```
src/            web UI (Vite + TypeScript, framework-free)
  api.ts        server capabilities, queued jobs, edit previews and downloads
  editor.ts     edit parameters, mesh uploads and saved selections
  selection.ts  source canvas, brush and connected surface selection
  viewer.ts     <model-viewer> wrapper (vendored in public/vendor)
  store.ts      IndexedDB gallery (input + GLB + thumbnail blobs)
  config.ts     resolves server host/port/models (Tauri command or localStorage)
  settings.ts   models dir / gpu / port panel
  main.ts       wires the generate flow, gallery, status polling
src-tauri/      Rust shell
  src/server.rs spawns & supervises trellis-server, forwards stdout as
                `server-log` events, kills it on exit
  src/config.rs reads/writes <config_dir>/trellis-studio/config.json
  src/main.rs   Tauri builder + commands (get_config/save_config/restart_server)
```

The app is **backend-agnostic and small**: it does *not* bundle the server or the
16.5 GB of weights. The `install/` scripts place those in a per-user data dir and
write `config.json`; the app reads it, launches the server, and connects. The same
web UI also runs in a plain browser against a manually-started server.

## Develop

```bash
npm install
npm run tauri dev      # desktop app with hot-reload
# or, browser-only UI (point it at a running trellis-server via Settings):
npm run dev
```

Requires Node 20+, a Rust toolchain, and the Tauri v2 Linux deps
(`libwebkit2gtk-4.1-dev` etc. — see `.github/workflows/release.yml`).

## Build

```bash
npm run tauri build    # produces .deb + .AppImage (Linux) / NSIS setup .exe (Windows)
```

CI (`.github/workflows/release.yml`, `studio` job) publishes these to each release
as `trellis-studio-linux-x86_64.AppImage`, `trellis-studio-linux-amd64.deb`, and
`trellis-studio-windows-x64-setup.exe`, which the installers fetch by name.


## Editing tests

See [local editing](../docs/spec/32-localized-edit.md) for the controls and API. Run `python3 tools/test_edit_server.py path/to/trellis-server` from the repository root to test CPU previews and request validation. Set `TMPDIR` to a writable scratch directory.

The browser test needs Playwright, Chromium and Node 20 or later. Start the updated server with WebP support and the TRELLIS.2 weights including the shape encoder, then run `npm run dev` in `app/`. From the repository root run `node app/tests/edit.cjs`. Set `API` and `UI` if the server and app ports differ from 8080 and 1420. Set `CHROME` to use an installed Chromium executable. The test sends real mesh previews to the server and uses a local test endpoint for jobs. It checks multipart file contents, gallery reload and output controls without running inference.

## Export a print copy

Choose [Prepare for printing…](../docs/spec/32-localized-edit.md#prepare-for-printing) beside **Save GLB…**. Use the current result or choose a GLB or OBJ. Enter the height and wall warning threshold in millimetres. For fine features, select **Reinforcement → Preserve detail**. Try 256 cells for a preview or 384 for a finer surface. Click **Prepare STL**, check the measurements and save the STL. The exporter rebuilds the whole surface, including enclosed cavities. Inspect details and supports in your slicer. The textured GLB remains available separately.

The [wall thickness heatmap](../docs/spec/32-localized-edit.md#wall-thickness-heatmap) shows the finished STL. Click **Thinnest** or a marker to zoom in. Use **Cutaway** for hidden faces. Red marks paths below 75% of the wall target and amber marks other short paths. Blue means the samples detected no short path. Changing the view leaves the saved STL untouched.

Choose **Largest** to inspect regions by flagged area in mm². Click **Select region** to mark a group in turquoise. Repeat for other regions, then choose **Reinforce selected**. Choose **Auto per region** to test nine strengths and favour the least movement for the most cleared warnings. Overlapping repairs share a setting. For manual control, adjust **Strength** from 20% to 180% to try a different movement limit. Studio rechecks the same selection when you pause. Switch between **Before**, **After** and **Displacement** without moving the camera. **Most moved** zooms to the largest vertex shift. **Save STL** saves the checked **After** mesh. **Undo reinforcement** restores the previous STL and selection.

Select **Thin areas only** to add material near weak spots. Choose **Moderate** smoothing to reduce grid steps. After smoothing, Studio measures the surface and uses any remaining warnings to thicken those spots. Check the final warning count and inspect the STL in your slicer.
