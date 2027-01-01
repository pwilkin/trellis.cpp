# Getting started with Trellis Studio

**Trellis Studio** is a desktop app that runs Microsoft TRELLIS.2 image→3D
reconstruction locally (via `trellis.cpp`) and previews the result in an
interactive 3D viewer. This guide gets a brand-new machine from zero to a
generated `.glb`.

For a source build, browser setup and a first print without weights, see the
[0.9.1 install guide](https://pwilkin.github.io/trellis.cpp/install.html).
The desktop commands below follow the latest published binary release.

## One-command install

The installer selects CUDA or Vulkan automatically (choose ROCm explicitly),
downloads the matching `trellis-server` build plus the ~16.5 GB of model weights,
installs the desktop app, and writes the config the app reads on launch.

### Linux (x86-64)

```bash
curl -fsSL https://raw.githubusercontent.com/pwilkin/trellis.cpp/main/install/install.sh | bash
```

### Windows (x64), in PowerShell

```powershell
irm https://raw.githubusercontent.com/pwilkin/trellis.cpp/main/install/install.ps1 | iex
```

That's it — launch **Trellis Studio**, drop in an image, and click **Generate 3D**.

## What gets installed where

| what | Linux | Windows |
|------|-------|---------|
| server + runtime libs | `~/.local/share/trellis-studio/runtime/` | `%LOCALAPPDATA%\trellis-studio\runtime\` |
| model weights (~16.5 GB) | `~/.local/share/trellis-studio/models/` | `%LOCALAPPDATA%\trellis-studio\models\` |
| app config | `~/.config/trellis-studio/config.json` | `%APPDATA%\trellis-studio\config.json` |
| desktop app | `.AppImage` in the install dir | installed via the setup .exe (Start menu) |

## Installer options

Both scripts accept the same flags (`--flag value` on Linux, `-Flag value` on
Windows):

| flag | effect |
|------|--------|
| `--backend cuda\|rocm\|vulkan` | force a runtime instead of auto-detecting |
| `--gpu N` | GPU index (default `0`; `<0` = CPU) |
| `--port P` | server port (default `8080`) |
| `--dest DIR` | install location |
| `--models-dir DIR` | where to store weights (e.g. a bigger drive) |
| `--quant q8\|q4` | download quantized weights: `q8` ~9.5 GB (near-lossless), `q4` ~6 GB (smaller, slight quality loss). Default is f16 (~16.5 GB). |
| `--skip-models` | don't download weights (set the folder later in Settings) |
| `--skip-app` | don't download the desktop app |
| `-y` / `-Yes` | don't prompt for confirmation |

Examples:

```bash
# reuse weights already on a fast drive; force Vulkan
./install/install.sh --backend vulkan --models-dir /mnt/ssd/trellis --skip-models
```

## Backend detection

- **NVIDIA** → CUDA (the bundle ships the CUDA runtime; nothing else needed).
- **AMD / Intel / everything else** → **Vulkan**, which is self-contained and, on
  the validated Strix Halo iGPU, actually the fastest backend. The installer
  notes when an AMD card is ROCm-capable.
- **ROCm** is opt-in with `--backend rocm`. The published ROCm bundle needs a
  matching TheRock ROCm 7.x runtime on your library path (`LD_LIBRARY_PATH` /
  `PATH`); if the server won't start, re-run with `--backend vulkan`.

## Using the app

1. **Drop or pick an image** (or paste from the clipboard).
2. Adjust **Resolution** (512 light / 1024 cascade / 1536 high), **seed**,
   **background removal**, and **UV unwrap** if you like.
3. **Generate 3D** — this takes a few minutes; the live stage line shows progress.
4. **Rotate/zoom** in the preview; **Reset view** re-frames; **Save GLB…** exports.
5. Every result is saved to a local **gallery** (IndexedDB) — click a thumbnail to
   reload it, even after restarting the app.

## Edit an existing model

Select **Edit existing mesh** or click **Edit this model** on a gallery result. Give Studio the full target image, then select the area to change. The orange area is editable. Use **Isolate part** to keep one highlighted surface, then refine the mask with **Paint** and **Erase**. Click **Apply edit**.

For small changes, **Deform** keeps the mesh's topology and images. For larger changes, **Replace part · lock outside mesh** can create new geometry while keeping the original triangles outside the selection. Leave room inside the selection for the join. Use the local material option with a single opaque GLB material. The [editing guide](spec/32-localized-edit.md) covers supported formats, source inversion, masks and examples. Editing needs a matching server build and `shape_enc.gguf` in the models directory.

## No app? Use it in a browser

The UI is a plain web bundle, so you can skip the desktop app entirely:

```bash
# start the server the installer downloaded
~/.local/share/trellis-studio/runtime/trellis-server \
  --models ~/.local/share/trellis-studio/models --port 8080
```

then open the built UI (or `npm run dev` in `app/`) and point it at
`127.0.0.1:8080` in **Settings**.

## Portable (no-install)

Prefer not to install anything? Grab the portable archive from the releases page
instead of running an installer:

- Windows: `trellis-studio-windows-x64-portable.zip`
- Linux: `trellis-studio-linux-x86_64-portable.tar.gz`

Unzip it anywhere and run the app in place — it keeps **everything inside that
folder** (config and generated GLBs go to `./data/`, and it auto-detects a
`./runtime/` server and `./models/` weights next to it), so nothing is written to
your system. Drop the `trellis-<backend>-<os>-x64` runtime into a `runtime/`
folder and the GGUFs into `models/` (or point it at existing ones in Settings),
and you're set. Delete the folder to uninstall. (Linux still needs system
`webkit2gtk-4.1`.)

## Where are the logs?

Every server launch is written to a timestamped log file (the last 20 are kept):

| | Linux | Windows |
|--|-------|---------|
| installed | `~/.local/share/trellis-studio/logs/` | `%LOCALAPPDATA%\trellis-studio\logs\` |
| portable | `./data/logs/` next to the app | `.\data\logs\` next to the app |

Open the folder straight from **Settings → Server logs → Open**. The log records
the exact `--models` path, GPU index and backend the server was launched with,
plus its full stdout/stderr — attach the newest file to a bug report.

## Troubleshooting

- **"Server is offline"** right after generating — the pipeline is still loading
  the models; large weights take a moment on the first request.
- **Blank white window / the desktop flickers on launch** (common on NVIDIA and
  some Wayland setups) — the app now disables WebKit's DMA-BUF renderer on Linux
  automatically. If you still hit it, launch with
  `WEBKIT_DISABLE_DMABUF_RENDERER=1`; to opt back in, set it to `0`.
- **"Unable to establish IDB database file" / empty gallery** — some WebKitGTK
  builds can't open IndexedDB. Generations are unaffected: every result is still
  written to your output folder; only the in-app gallery won't persist across
  restarts.
- **Settings changes (e.g. models directory) seem ignored** — an older build
  could reuse a server left running by a previous crash. Fully quit the app (or
  reboot) once after updating; the current build kills the server with the app
  and no longer reuses a stale one when you hit **Save & restart**.
- **The app can't read the server response / a CORS error appears** — the app
  needs a `trellis-server` build that sends CORS headers (v0.4.4+). The installer
  pulls the *latest* release, so update if you're on an older server bundle.
- **"setup needed" banner** — no `config.json` was found. Re-run the installer, or
  open **Settings** and point it at your models directory.
- **ROCm server won't start** — install the gfx-matched TheRock ROCm runtime, or
  switch to Vulkan (`--backend vulkan`).

## Export a print copy

Choose [Prepare for printing…](spec/32-localized-edit.md#prepare-for-printing) beside **Save GLB…**. Use the current result or choose a GLB or OBJ. Enter the height and wall warning threshold in millimetres. Click **Prepare STL**, check the measurements and save the STL. The exporter rebuilds the whole surface, including enclosed cavities. Inspect details and supports in your slicer. The textured GLB remains available separately.

Select **Thin areas only** to add material near weak spots. Choose **Moderate** smoothing to reduce grid steps. After smoothing, Studio measures the surface and uses any remaining warnings to thicken those spots. Check the final warning count and inspect the STL in your slicer.
