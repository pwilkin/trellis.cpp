import "./ui.css";
import {
  capabilities,
  generate,
  health,
  waitForJob,
  type GenerateHooks,
  type GenerateResult,
  type JobStatus,
} from "./api";
import { loadConfig } from "./config";
import { renderSettings } from "./settings";
import { all, clear as clearStore, del as removeRecord, get as getRecord, isEphemeral, newId, put } from "./store";
import { isTauri, listen, saveBytes, saveToOutputDir } from "./tauri";
import { Editor } from "./editor";
import { setupPrint } from "./print";
import { Viewer } from "./viewer";
import {
  DEFAULT_PARAMS,
  MAX_VIEWS,
  type ExtraView,
  type FrontAxis,
  type GenParams,
  type GenRecord,
  type ModelMode,
  type Resolution,
  type RetopoAtlas,
  type ServerCapabilities,
  type TexRes,
} from "./types";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

// ---- element refs ----
const dropzone = $("dropzone");
const fileInput = $<HTMLInputElement>("file-input");
const inputPreview = $<HTMLImageElement>("input-preview");
const dropHint = $("dropzone-hint");
const generateBtn = $<HTMLButtonElement>("generate-btn");
const progress = $("progress");
const progressStage = $("progress-stage");
const progressElapsed = $("progress-elapsed");
const cancelBtn = $<HTMLButtonElement>("cancel-btn");
const resetViewBtn = $<HTMLButtonElement>("reset-view");
const saveGlbBtn = $<HTMLButtonElement>("save-glb");
const viewerCaption = $("viewer-caption");
const galleryEl = $("gallery");
const clearGalleryBtn = $("clear-gallery");
const backendBadge = $("backend-badge");
const serverDot = $("server-dot");
const serverLabel = $("server-label");
const setupBanner = $("setup-banner");
const frontTag = $("front-tag");
const viewsEl = $("views");
const viewsList = $("views-list");
const addViewBtn = $<HTMLButtonElement>("add-view");
const viewInput = $<HTMLInputElement>("view-input");
const clearViewsBtn = $("clear-views");
const mvAdv = $("mv-adv");
const blendInput = $<HTMLInputElement>("ctl-blend");
const frontSelect = $<HTMLSelectElement>("ctl-front");
const modelSelect = $<HTMLSelectElement>("ctl-model");
const modelHint = $("model-hint");
const resLabel = $("ctl-res-label");
const resSelect = $<HTMLSelectElement>("ctl-res");
const texWrap = $("ctl-tex-wrap");
const texSelect = $<HTMLSelectElement>("ctl-tex");
const texOpts = $("tex-opts");
const texResSelect = $<HTMLSelectElement>("ctl-tex-res");
const targetMeshWrap = $("target-mesh-wrap");
const targetMeshBtn = $<HTMLButtonElement>("target-mesh-btn");
const targetMeshName = $("target-mesh-name");
const targetMeshClear = $<HTMLButtonElement>("target-mesh-clear");
const targetMeshInput = $<HTMLInputElement>("target-mesh-input");
const d3dWrap = $<HTMLDetailsElement>("d3d-wrap");
const coarseMeshBtn = $<HTMLButtonElement>("coarse-mesh-btn");
const coarseMeshName = $("coarse-mesh-name");
const coarseMeshClear = $<HTMLButtonElement>("coarse-mesh-clear");
const coarseMeshInput = $<HTMLInputElement>("coarse-mesh-input");
const geomImgBtn = $<HTMLButtonElement>("geom-img-btn");
const geomImgName = $("geom-img-name");
const geomImgClear = $<HTMLButtonElement>("geom-img-clear");
const geomImgInput = $<HTMLInputElement>("geom-img-input");
const d3dStepsInput = $<HTMLInputElement>("ctl-d3d-steps");
const d3dCfgInput = $<HTMLInputElement>("ctl-d3d-cfg");
const d3dMaxTokensInput = $<HTMLInputElement>("ctl-d3d-max-tokens");
const pixal3dWrap = $<HTMLDetailsElement>("pixal3d-wrap");
const fovInput = $<HTMLInputElement>("ctl-fov");
const meshScaleInput = $<HTMLInputElement>("ctl-mesh-scale");
const extendPixelInput = $<HTMLInputElement>("ctl-extend-pixel");
const retopoSection = $<HTMLDetailsElement>("retopo-section");
const retopoCheck = $<HTMLInputElement>("ctl-retopo");
const retopoHint = $("retopo-hint");
const retopoFields = $("retopo-fields");
const retopoGridSelect = $<HTMLSelectElement>("ctl-retopo-grid");
const retopoAtlasSelect = $<HTMLSelectElement>("ctl-retopo-atlas");
const retopoFirstInput = $<HTMLInputElement>("ctl-retopo-first");
const retopoFinalInput = $<HTMLInputElement>("ctl-retopo-final");
const retopoNoWeldCheck = $<HTMLInputElement>("ctl-retopo-noweld");
const retopoDualCheck = $<HTMLInputElement>("ctl-retopo-dual");

// ---- state ----
const viewer = new Viewer($("viewer-mount"));
let inputImage: Blob | null = null;
let inputName = "input.png";
let currentGlb: Blob | null = null;
let currentName = "model"; // file name stem for "Save GLB…" of the model in the viewer
// Set when the user opens a gallery item during a run: the result then goes to the
// gallery without taking over the viewer.
let browsedAway = false;
let activeId: string | null = null;
let serverOnline = false;
let generating = false;
let abort: AbortController | null = null;
let elapsedTimer: number | null = null;
let galleryUrls: string[] = [];
let warnedEphemeral = false;
let extraViews: ExtraView[] = [];
// Camera direction of the main image (sent only with extra views).
let mainAz = 0;
let mainEl = 0;
let viewUrls: string[] = [];
let targetMeshFile: File | null = null;
let coarseMeshFile: File | null = null;
let geomImageFile: File | null = null;
let serverCaps: ServerCapabilities | null = null;
const editor = new Editor(syncModeUI, msg => toast(msg,"err"));
const editCurrent = $<HTMLButtonElement>("edit-current");
let displayedInput: File | undefined;
$("return-selection").onclick = () => $("edit-preview").click();
editCurrent.onclick = () => {
  if (!currentGlb) return;
  const file = new File([currentGlb], currentName+".glb", {type:"model/gltf-binary"});
  modelSelect.value = "edit";
  syncModeUI();
  editor.open(file, undefined, displayedInput);
  $<HTMLElement>("edit-fields").scrollIntoView({block:"start"});
  toast("Loaded the model. Choose a target image and check the highlighted area.");
};

function optPositiveNum(el: HTMLInputElement): number | undefined {
  const v = parseFloat(el.value);
  return isNaN(v) || v <= 0 ? undefined : v;
}

function optNonNegInt(el: HTMLInputElement): number | undefined {
  if (!el.value.trim()) return undefined;
  const v = parseInt(el.value, 10);
  return isNaN(v) || v < 0 ? undefined : v;
}

// ---- controls -> params ----
function readParams(): GenParams {
  const model = (modelSelect.value || "trellis") as ModelMode;
  const res = parseInt(resSelect.value, 10);
  const seed = parseInt(($("ctl-seed") as HTMLInputElement).value, 10);
  const temperature = blendInput.valueAsNumber;
  const texResRaw = texResSelect.value;
  const texRes: TexRes = texResRaw === "512" ? 512 : texResRaw === "1024" ? 1024 : "auto";
  const texture = model === "edit" ? editor.textured || editor.preserve : model === "texture-mesh" || texSelect.value !== "off";
  const rGrid = parseInt(retopoGridSelect.value, 10);
  const rAtlas = parseInt(retopoAtlasSelect.value, 10);
  const rFirst = parseInt(retopoFirstInput.value, 10);
  const rFinal = parseInt(retopoFinalInput.value, 10);
  const d3dSteps = parseInt(d3dStepsInput.value, 10);
  const d3dCfg = parseFloat(d3dCfgInput.value);
  const d3dMaxTokens = parseInt(d3dMaxTokensInput.value, 10);
  return {
    model,
    edit: model === "edit" ? editor.snapshot() : undefined,
    resolution: (res === 512 || res === 1536 ? res : 1024) as Resolution,
    seed: isNaN(seed) ? DEFAULT_PARAMS.seed : seed,
    bgRemoval: ($("ctl-bg") as HTMLSelectElement).value as GenParams["bgRemoval"],
    uv: ($("ctl-uv") as HTMLSelectElement).value as GenParams["uv"],
    texture,
    texRes,
    d3dSteps: isNaN(d3dSteps) || d3dSteps <= 0 ? DEFAULT_PARAMS.d3dSteps : d3dSteps,
    d3dCfg: isNaN(d3dCfg) || d3dCfg < 0 ? DEFAULT_PARAMS.d3dCfg : d3dCfg,
    d3dMaxTokens: isNaN(d3dMaxTokens) || d3dMaxTokens <= 0 ? DEFAULT_PARAMS.d3dMaxTokens : d3dMaxTokens,
    fov: optPositiveNum(fovInput),
    meshScale: optPositiveNum(meshScaleInput),
    extendPixel: optNonNegInt(extendPixelInput),
    retopo: model !== "edit" && texture && retopoCheck.checked,
    retopoGrid: (rGrid === 1024 || rGrid === 1536 ? rGrid : 512) as Resolution,
    retopoFirstFaces: isNaN(rFirst) || rFirst < 0 ? 0 : rFirst,
    retopoFinalFaces: isNaN(rFinal) || rFinal <= 0 ? 50000 : rFinal,
    retopoAtlas: (rAtlas === 1024 || rAtlas === 2048 ? rAtlas : 4096) as RetopoAtlas,
    retopoNoWeldFill: retopoNoWeldCheck.checked,
    retopoDualPbr: retopoDualCheck.checked,
    blendTempOverride: temperature > 0 ? temperature : undefined,
    frontAxisOverride: (frontSelect.value as FrontAxis | "") || undefined,
    mainAz,
    mainEl,
  };
}

function applyParams(p: GenRecord["params"]): void {
  modelSelect.value = p.model ?? "trellis";
  resSelect.value = String(p.resolution);
  ($("ctl-seed") as HTMLInputElement).value = String(p.seed);
  ($("ctl-bg") as HTMLSelectElement).value = p.bgRemoval;
  ($("ctl-uv") as HTMLSelectElement).value = p.uv;
  // records saved before this option existed have no field: treat as textured
  texSelect.value = p.texture === false ? "off" : "on";
  texResSelect.value = p.texRes ? String(p.texRes) : "auto";
  d3dStepsInput.value = String(p.d3dSteps ?? DEFAULT_PARAMS.d3dSteps);
  d3dCfgInput.value = String(p.d3dCfg ?? DEFAULT_PARAMS.d3dCfg);
  d3dMaxTokensInput.value = String(p.d3dMaxTokens ?? DEFAULT_PARAMS.d3dMaxTokens);
  fovInput.value = p.fov !== undefined ? String(p.fov) : "";
  meshScaleInput.value = p.meshScale !== undefined ? String(p.meshScale) : "";
  extendPixelInput.value = p.extendPixel !== undefined ? String(p.extendPixel) : "";
  retopoCheck.checked = Boolean(p.retopo);
  retopoGridSelect.value = String(p.retopoGrid ?? 512);
  retopoFirstInput.value = String(p.retopoFirstFaces ?? 0);
  retopoFinalInput.value = String(p.retopoFinalFaces ?? 50000);
  retopoAtlasSelect.value = String(p.retopoAtlas ?? 4096);
  retopoNoWeldCheck.checked = Boolean(p.retopoNoWeldFill);
  retopoDualCheck.checked = Boolean(p.retopoDualPbr);
  blendInput.value = String(p.blendTempOverride ?? (p.blendTemp === 2 ? "" : p.blendTemp) ?? "");
  frontSelect.value = p.frontAxisOverride ?? (p.frontAxis === "-y" ? "" : p.frontAxis) ?? "";
  mainAz = p.mainAz ?? 0;
  mainEl = p.mainEl ?? 0;
  syncModeUI();
}

function syncModeUI(): void {
  const mode = (modelSelect.value || "trellis") as ModelMode;
  const editing = mode === "edit";
  const isTrellis = mode === "trellis" || editing;
  $("return-selection").classList.toggle("hidden", !editing || !currentGlb || $<HTMLButtonElement>("edit-preview").disabled);
  editor.sync(editing, serverCaps, +resSelect.value, !!currentGlb);
  const isD3D = mode === "direct3d";
  const isPixal = mode === "pixal3d";
  const isTexMesh = mode === "texture-mesh";
  const textured = editing ? editor.textured : isTexMesh || texSelect.value !== "off";

  viewsEl.classList.toggle("hidden", !isTrellis);
  mvAdv.classList.toggle("hidden", !isTrellis || extraViews.length === 0);
  frontTag.classList.toggle("hidden", !isTrellis || extraViews.length === 0 || !inputImage);
  targetMeshWrap.classList.toggle("hidden", !isTexMesh);
  d3dWrap.classList.toggle("hidden", !isD3D);
  pixal3dWrap.classList.toggle("hidden", !isPixal);
  texWrap.classList.toggle("hidden", isTexMesh || editing);
  texOpts.classList.toggle("hidden", !textured);
  retopoSection.classList.toggle("hidden", !textured || editing);
  resLabel.textContent = isTexMesh ? "Remesh resolution" : "Resolution";

  const retopoAvailable = serverCaps?.retopo !== false;
  retopoCheck.disabled = !textured || !retopoAvailable;
  if (!retopoAvailable && retopoCheck.checked) retopoCheck.checked = false;
  retopoFields.classList.toggle("hidden", !retopoCheck.checked || !textured);
  if (!retopoAvailable && serverCaps) {
    retopoHint.textContent = "Server built without native retopo (trellis-retopo-atlas not found).";
    retopoHint.classList.remove("hidden");
  } else {
    retopoHint.classList.add("hidden");
  }

  let hint = "";
  const m = serverCaps?.models;
  if (m) {
    const res = parseInt(resSelect.value, 10);
    if (isD3D && !m.direct3d) {
      hint = "Missing dinov3_vithplus.gguf or d3dv3_512.gguf in models directory.";
    } else if (isD3D && res >= 1024 && !m.direct3d_1024) {
      hint = "Missing d3dv3_1024.gguf for 1024 cascade (switch Resolution to 512).";
    } else if (isD3D && res >= 1536 && !m.direct3d_1536) {
      hint = "Missing d3dv3_1536.gguf for 1536 cascade (switch Resolution to 512 or 1024).";
    } else if (isD3D && textured && !m.texture_mesh) {
      hint = "Missing shape_enc.gguf or tex_* weights for textured Direct3D-V3 (or set Texture to off).";
    } else if (isPixal && !m.pixal3d) {
      hint = "Missing pixal3d_* flow weights in models directory.";
    } else if (isTexMesh && !m.texture_mesh) {
      hint = "Missing shape_enc.gguf or tex_flow/tex_dec weights in models directory.";
    }
  }
  modelHint.textContent = hint;
  modelHint.classList.toggle("hidden", !hint);

  if (editing) {
    generateBtn.textContent = "Apply edit";
  } else if (isTexMesh) {
    generateBtn.textContent = "Texture Mesh";
  } else if (isTrellis && extraViews.length > 0) {
    generateBtn.textContent = `Generate 3D · ${extraViews.length + 1} views`;
  } else {
    generateBtn.textContent = "Generate 3D";
  }
  updateGenerateEnabled();
}

// ---- toasts ----
function toast(msg: string, kind: "" | "ok" | "err" = ""): void {
  const el = document.createElement("div");
  el.className = "toast" + (kind ? " " + kind : "");
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), kind === "err" ? 8000 : 4000);
}

// ---- input image ----
function setInput(blob: Blob, name: string): void {
  inputImage = blob;
  inputName = name || "input.png";
  inputPreview.src = URL.createObjectURL(blob);
  inputPreview.classList.remove("hidden");
  dropHint.classList.add("hidden");
  renderViews(); // the main-image row shows the new thumbnail
  updateGenerateEnabled();
}

// ---- extra views (multi-view conditioning) ----
const AZIMUTHS: [number, string][] = [
  [0, "front"], [45, "front-right"], [90, "right"], [135, "back-right"],
  [180, "back"], [225, "back-left"], [270, "left"], [315, "front-left"],
];

/** Guess a view's direction from its file name, else take the next unused one. */
function guessDirection(name: string): { az: number; el: number } {
  const n = name.toLowerCase();
  if (/\btop\b|_top|top_/.test(n)) return { az: 0, el: 90 };
  if (/bottom/.test(n)) return { az: 0, el: -90 };
  const diagonal = n.match(/(front|back)[\s_.-]*(left|right)/);
  const direction = diagonal ? `${diagonal[1]}-${diagonal[2]}` : n.match(/front|back|left|right/)?.[0];
  const preset = AZIMUTHS.find(([, label]) => label === direction);
  if (preset) return { az: preset[0], el: 0 };
  const used = new Set([mainAz, ...extraViews.map((v) => v.az)]);
  const az = [180, 90, 270, 45, 135, 225, 315, 0].find((a) => !used.has(a)) ?? 180;
  return { az, el: 0 };
}

function addViews(files: File[]): void {
  for (const f of files) {
    if (!isImage(f)) {
      toast(`"${f.name}" isn't an image — skipped.`, "err");
      continue;
    }
    if (extraViews.length + 1 >= MAX_VIEWS) {
      toast(`At most ${MAX_VIEWS} images (front + ${MAX_VIEWS - 1} views) per generation.`, "err");
      break;
    }
    extraViews.push({ image: f, name: f.name || "view.png", ...guessDirection(f.name || "") });
  }
  renderViews();
}

/** Direction select + elevation input for one image; calls back with clamped values. */
function directionControls(
  az0: number,
  el0: number,
  onAz: (az: number) => void,
  onEl: (el: number) => void,
): [HTMLSelectElement, HTMLInputElement] {
  const az = document.createElement("select");
  az.title = "Azimuth: where the camera was, going around the object";
  for (const [deg, label] of AZIMUTHS) az.add(new Option(`${label} · ${deg}°`, String(deg)));
  if (!AZIMUTHS.some(([deg]) => deg === az0)) az.add(new Option(`${az0}°`, String(az0)));
  az.value = String(az0);
  az.addEventListener("change", () => onAz(parseFloat(az.value)));

  const el = document.createElement("input");
  el.type = "number";
  el.min = "-90";
  el.max = "90";
  el.step = "15";
  el.value = String(el0);
  el.title = "Elevation in degrees (90 = from above, -90 = from below)";
  el.addEventListener("change", () => {
    const e = Math.max(-90, Math.min(90, parseFloat(el.value) || 0));
    el.value = String(e);
    onEl(e);
  });
  return [az, el];
}

function azLabel(az: number): string {
  return `${AZIMUTHS.find(([deg]) => deg === az)?.[1] ?? "view"} · ${az}°`;
}

function updateFrontTag(): void {
  frontTag.textContent = `main · ${azLabel(mainAz)}${mainEl ? `, ${mainEl}° up` : ""}`;
  frontTag.classList.toggle("hidden", extraViews.length === 0 || !inputImage);
}

function renderViews(): void {
  viewUrls.forEach((u) => URL.revokeObjectURL(u));
  viewUrls = [];
  viewsList.innerHTML = "";
  if (extraViews.length) {
    viewsList.innerHTML = `<div class="vhead"><span></span><span>direction</span><span>elev °</span><span></span></div>`;
    // The main image's own direction (default front, level): the other views are
    // placed relative to the object the same way.
    const row = document.createElement("div");
    row.className = "vrow vmain";
    row.title = `${inputName} (main image)`;
    const img = document.createElement("img");
    if (inputImage) {
      const url = URL.createObjectURL(inputImage);
      viewUrls.push(url);
      img.src = url;
    }
    img.alt = "main image";
    row.appendChild(img);
    const [az, el] = directionControls(mainAz, mainEl,
      (a) => { mainAz = a; updateFrontTag(); },
      (e) => { mainEl = e; updateFrontTag(); });
    row.append(az, el);
    const tag = document.createElement("span");
    tag.className = "vmain-tag";
    tag.textContent = "main";
    row.appendChild(tag);
    viewsList.appendChild(row);
  }
  extraViews.forEach((v, i) => {
    const row = document.createElement("div");
    row.className = "vrow";
    row.title = v.name;

    const img = document.createElement("img");
    const url = URL.createObjectURL(v.image);
    viewUrls.push(url);
    img.src = url;
    img.alt = v.name;
    row.appendChild(img);

    const [az, el] = directionControls(v.az, v.el,
      (a) => (extraViews[i].az = a),
      (e) => (extraViews[i].el = e));
    row.append(az, el);

    const del = document.createElement("button");
    del.className = "vdel";
    del.type = "button";
    del.textContent = "✕";
    del.title = "Remove this view";
    del.addEventListener("click", () => {
      extraViews.splice(i, 1);
      renderViews();
    });
    row.appendChild(del);

    viewsList.appendChild(row);
  });
  const multi = extraViews.length > 0;
  updateFrontTag();
  clearViewsBtn.classList.toggle("hidden", !multi);
  addViewBtn.disabled = extraViews.length + 1 >= MAX_VIEWS;
  syncModeUI();
}

addViewBtn.addEventListener("click", () => viewInput.click());
viewInput.addEventListener("change", () => {
  addViews(Array.from(viewInput.files ?? []));
  viewInput.value = "";
});
clearViewsBtn.addEventListener("click", () => {
  extraViews = [];
  renderViews();
});
["dragenter", "dragover"].forEach((ev) =>
  viewsEl.addEventListener(ev, (e) => {
    e.preventDefault();
    viewsEl.classList.add("drag");
  }),
);
viewsEl.addEventListener("dragleave", (e) => {
  if (!viewsEl.contains((e as DragEvent).relatedTarget as Node | null)) viewsEl.classList.remove("drag");
});
viewsEl.addEventListener("drop", (e) => {
  e.preventDefault();
  viewsEl.classList.remove("drag");
  addViews(Array.from((e as DragEvent).dataTransfer?.files ?? []));
});

function setMainFiles(files: File[]): void {
  const [main, ...others] = files;
  if (!main) return;
  if (others.length) {
    extraViews = [];
    mainAz = 0;
    mainEl = 0;
  }
  setInput(main, main.name);
  if (others.length) addViews(others);
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if ((e as KeyboardEvent).key === "Enter") fileInput.click();
});
fileInput.addEventListener("change", () => {
  setMainFiles(Array.from(fileInput.files ?? []));
  fileInput.value = "";
});
// HTML5 drag-and-drop. In Tauri this needs `dragDropEnabled: false` on the
// window (tauri.conf.json): otherwise the webview's native file-drop handler
// swallows the drop on Windows/WebView2 and the page never sees the files.

// A file dropped anywhere outside the drop zone must not make the webview
// navigate to it (which would replace the whole app with the image).
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

const IMAGE_EXT = /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i;
const isImage = (f: File) => f.type.startsWith("image/") || IMAGE_EXT.test(f.name);

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  }),
);
// dragleave also fires when the pointer moves onto a child (the preview <img>),
// which made the highlight flicker; only clear it when actually leaving the zone.
dropzone.addEventListener("dragleave", (e) => {
  if (!dropzone.contains((e as DragEvent).relatedTarget as Node | null)) dropzone.classList.remove("drag");
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  const files = Array.from((e as DragEvent).dataTransfer?.files ?? []);
  const f = files[0];
  if (!f) return;
  if (isImage(f)) setMainFiles(files);
  else toast(`"${f.name}" isn't an image — drop a PNG, JPEG or WebP.`, "err");
});
window.addEventListener("paste", async (e: ClipboardEvent) => {
  for (const item of e.clipboardData?.items ?? []) {
    const image = item.type.startsWith("image/") && item.getAsFile();
    if (image) return setInput(image, image.name || "pasted.png");
  }
  // WebKitGTK can omit image data from ClipboardEvent. Since paste was
  // user-triggered, try reading the clipboard item list for an image.
  const items = await navigator.clipboard.read().catch(() => []);
  for (const item of items) {
    const type = item.types.find((type) => type.startsWith("image/"));
    if (type) {
      const image = await item.getType(type).catch(() => null);
      if (image) return setInput(image, "pasted.png");
    }
  }
});

// ---- generate ----
function fmtElapsed(ms: number): string {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function updateGenerateEnabled(): void {
  const mode = (modelSelect.value || "trellis") as ModelMode;
  const needMesh = mode === "edit" ? !editor.ready : mode === "texture-mesh" && !targetMeshFile;
  generateBtn.disabled = !(serverOnline && inputImage && !needMesh && !generating);
}

function describeJob(s: JobStatus | null): string {
  if (!s) return "server unreachable — retrying (the job keeps running on the server)…";
  if (s.status === "queued") {
    const ahead = (s.position ?? 1) - 1;
    return ahead > 0 ? `queued — ${ahead} job${ahead > 1 ? "s" : ""} ahead` : "queued — starts next";
  }
  if (s.status === "running") return "running on the server…";
  return s.status;
}

/**
 * Run one generation (new, or resumed after a reload) with the progress UI.
 * `rec` holds everything captured when it started, so browsing the gallery or
 * changing inputs meanwhile can't leak into the saved result.
 */
async function runJob(
  rec: GenRecord,
  work: (signal: AbortSignal, hooks: GenerateHooks) => Promise<GenerateResult>,
): Promise<void> {
  generating = true;
  browsedAway = false;
  updateGenerateEnabled();
  progress.classList.remove("hidden");
  progressStage.textContent = "sending…";
  const started = Date.now();
  progressElapsed.textContent = "0:00";
  elapsedTimer = window.setInterval(() => {
    progressElapsed.textContent = fmtElapsed(Date.now() - started);
  }, 1000);
  abort = new AbortController();
  let running = false;
  try {
    const { glb } = await work(abort.signal, {
      onJob: async (id) => {
        // A pending gallery entry: it survives a reload, which resumes the job.
        rec.jobId = id;
        rec.pending = true;
        await put(rec);
        await refreshGallery();
      },
      onStatus: (st) => {
        if (st?.status === "running") running = true;
        progressStage.textContent = describeJob(st);
      },
    });
    await finishRecord(rec, glb);
  } catch (e) {
    await removeRecord(rec.id);
    await refreshGallery();
    if (abort?.signal.aborted) {
      toast(running
        ? "Cancelled — the server finishes the run already in progress, but its result is discarded."
        : "Generation cancelled");
    } else toast((e as Error).message || "generation failed", "err");
  } finally {
    generating = false;
    if (elapsedTimer) window.clearInterval(elapsedTimer);
    progress.classList.add("hidden");
    updateGenerateEnabled();
  }
}

/** Store a finished generation; show it unless the user is browsing another item. */
async function finishRecord(rec: GenRecord, glb: Blob): Promise<void> {
  rec.glb = glb;
  rec.pending = false;
  delete rec.jobId;
  const nViews = rec.views?.length ?? 0;
  const stem = rec.name.replace(/\.[^.]+$/, "") || "model";

  // 1) Write the GLB to the output folder FIRST. This on-disk file is the real
  // deliverable and must survive any later failure — a dead gallery DB (some
  // WebKitGTK builds can't open IndexedDB) or a WebGL/model-viewer crash must
  // never cost the user a successful generation.
  let savedPath: string | null = null;
  if (isTauri()) {
    try {
      const bytes = new Uint8Array(await glb.arrayBuffer());
      const mv = nViews ? `_mv${nViews + 1}` : "";
      const fname = `${stem}_${rec.params.resolution}${mv}_seed${rec.params.seed}_${rec.id}.glb`;
      savedPath = await saveToOutputDir(fname, bytes);
    } catch (e) {
      toast(`Auto-save to output folder failed: ${(e as Error).message}`, "err");
    }
  }

  // 2) Add it to the gallery. The store falls back to in-memory if IndexedDB
  // is unavailable, so this never throws and never blocks the save above.
  await put(rec);
  if (isEphemeral() && !warnedEphemeral) {
    warnedEphemeral = true;
    toast(
      "Gallery won't persist across restarts (IndexedDB unavailable on this system) — " +
        "but every generation is still saved to your output folder.",
      "err",
    );
  }
  if (browsedAway) {
    toast(`"${rec.name}" finished — it's in the gallery${savedPath ? ` and saved to ${savedPath}` : ""}.`, "ok");
    await refreshGallery();
    return;
  }
  toast(savedPath ? `Saved to ${savedPath}` : "Generation complete", "ok");
  editor.show(false);
  currentGlb = glb;
  currentName = stem;
  activeId = rec.id;
  displayedInput = new File([rec.input],rec.name,{type:rec.input.type});
  setViewerTools(true);
  syncModeUI();
  viewerCaption.textContent =
    `${rec.params.resolution}${viewsLabel(nViews)} · seed ${rec.params.seed} · ${(glb.size / 1e6).toFixed(1)} MB`;
  await refreshGallery();

  // 3) Best-effort 3D preview + gallery thumbnail — never blocks the save above.
  try {
    await viewer.load(glb);
    const thumb = await viewer.thumbnail();
    if (thumb) {
      rec.thumb = thumb;
      await put(rec);
      await refreshGallery();
    }
  } catch (e) {
    toast(`3D preview couldn't render (your result is still saved): ${(e as Error).message}`, "err");
  }
}

async function doGenerate(): Promise<void> {
  if (!inputImage || generating || generateBtn.disabled) return;
  const params = readParams();
  if (params.model === "texture-mesh" && !targetMeshFile) {
    toast("Select a target mesh (.glb, .gltf, .obj, or .ply) to texture.", "err");
    return;
  }
  const views = params.model === "edit" || (params.model ?? "trellis") === "trellis" ? extraViews.map((v) => ({ ...v })) : [];
  const extra = {
    textureMesh: targetMeshFile,
    coarseMesh: coarseMeshFile,
    geomImage: geomImageFile,
  };
  const rec: GenRecord = {
    id: newId(),
    ts: Date.now(),
    name: inputName,
    params,
    input: inputImage,
    views: views.length ? views : undefined,
    glb: null,
    thumb: null,
  };
  await runJob(rec, (signal, hooks) => generate(rec.input, params, views, extra, signal, hooks));
}

/** Pick up jobs that were still running on the server when the page was closed. */
async function resumePending(): Promise<void> {
  for (const r of (await all()).filter((x) => x.pending)) {
    if (!r.jobId || generating) {
      if (!r.jobId) await removeRecord(r.id);
      continue;
    }
    toast(`Resuming "${r.name}" — still on the server`);
    const id = r.jobId;
    await runJob(r, (signal, hooks) => waitForJob(id, signal, hooks));
  }
  await refreshGallery();
}

generateBtn.addEventListener("click", doGenerate);
cancelBtn.addEventListener("click", () => abort?.abort());

modelSelect.addEventListener("change", syncModeUI);
resSelect.addEventListener("change", syncModeUI);
texSelect.addEventListener("change", syncModeUI);
retopoCheck.addEventListener("change", syncModeUI);
retopoDualCheck.addEventListener("change", () => {
  if (retopoDualCheck.checked) texResSelect.value = "512";
});

targetMeshBtn.addEventListener("click", () => targetMeshInput.click());
targetMeshInput.addEventListener("change", () => {
  const f = targetMeshInput.files?.[0] ?? null;
  targetMeshFile = f;
  targetMeshName.textContent = f ? f.name : "None selected";
  targetMeshClear.classList.toggle("hidden", !f);
  updateGenerateEnabled();
});
targetMeshClear.addEventListener("click", () => {
  targetMeshFile = null;
  targetMeshInput.value = "";
  targetMeshName.textContent = "None selected";
  targetMeshClear.classList.add("hidden");
  updateGenerateEnabled();
});

coarseMeshBtn.addEventListener("click", () => coarseMeshInput.click());
coarseMeshInput.addEventListener("change", () => {
  const f = coarseMeshInput.files?.[0] ?? null;
  coarseMeshFile = f;
  coarseMeshName.textContent = f ? f.name : "Auto (TRELLIS.2 Stage-1)";
  coarseMeshClear.classList.toggle("hidden", !f);
});
coarseMeshClear.addEventListener("click", () => {
  coarseMeshFile = null;
  coarseMeshInput.value = "";
  coarseMeshName.textContent = "Auto (TRELLIS.2 Stage-1)";
  coarseMeshClear.classList.add("hidden");
});

geomImgBtn.addEventListener("click", () => geomImgInput.click());
geomImgInput.addEventListener("change", () => {
  const f = geomImgInput.files?.[0] ?? null;
  geomImageFile = f;
  geomImgName.textContent = f ? f.name : "Same as main image";
  geomImgClear.classList.toggle("hidden", !f);
});
geomImgClear.addEventListener("click", () => {
  geomImageFile = null;
  geomImgInput.value = "";
  geomImgName.textContent = "Same as main image";
  geomImgClear.classList.add("hidden");
});

// ---- viewer tools ----
setupPrint(() => ({ glb: currentGlb, name: currentName, supported: !!serverCaps?.print_mesh }));
function setViewerTools(on: boolean): void {
  editCurrent.disabled = !on;
  resetViewBtn.disabled = !on;
  saveGlbBtn.disabled = !on;
}
resetViewBtn.addEventListener("click", () => viewer.resetView());
saveGlbBtn.addEventListener("click", async () => {
  if (!currentGlb) return;
  const bytes = new Uint8Array(await currentGlb.arrayBuffer());
  const ok = await saveBytes(`${currentName}.glb`, bytes);
  if (ok) toast("Saved", "ok");
});

/** " · N views" for a generation with extra views, "" for a single image. */
function viewsLabel(extra: number): string {
  return extra ? ` · ${extra + 1} views` : "";
}

// ---- gallery ----
async function loadRecord(id: string): Promise<void> {
  const rec = await getRecord(id);
  if (!rec) return;
  if (rec.pending || !rec.glb) {
    toast("Still generating on the server — it opens here when it's done.");
    return;
  }
  if (generating) browsedAway = true;
  editor.show(false);
  try {
    await viewer.load(rec.glb);
  } catch (e) {
    toast((e as Error).message, "err");
    return;
  }
  inputImage = rec.input;
  inputName = rec.name;
  inputPreview.src = URL.createObjectURL(rec.input);
  inputPreview.classList.remove("hidden");
  dropHint.classList.add("hidden");
  applyParams(rec.params);
  if (rec.params.edit) editor.open(rec.params.edit.mesh,rec.params.edit);
  editor.show(false);
  extraViews = (rec.views ?? []).map((v) => ({ ...v }));
  renderViews();
  currentGlb = rec.glb;
  currentName = rec.name.replace(/\.[^.]+$/, "") || "model";
  activeId = rec.id;
  displayedInput = new File([rec.input],rec.name,{type:rec.input.type});
  setViewerTools(true);
  syncModeUI();
  viewerCaption.textContent =
    `${rec.name} · ${rec.params.resolution}${viewsLabel(rec.views?.length ?? 0)} · seed ${rec.params.seed}`;
  updateGenerateEnabled();
  await refreshGallery();
}

async function refreshGallery(): Promise<void> {
  galleryUrls.forEach((u) => URL.revokeObjectURL(u));
  galleryUrls = [];
  const recs = await all();
  galleryEl.innerHTML = "";
  if (!recs.length) {
    galleryEl.innerHTML = `<div class="gallery-empty">No generations yet.</div>`;
    return;
  }
  for (const r of recs) {
    const item = document.createElement("div");
    item.className = "gitem" + (r.id === activeId ? " active" : "") + (r.pending ? " pending" : "");
    item.title = `${r.name} · ${new Date(r.ts).toLocaleString()}`;

    const img = document.createElement("img");
    const src = r.thumb ?? r.input;
    const url = URL.createObjectURL(src);
    galleryUrls.push(url);
    img.src = url;
    item.appendChild(img);

    const meta = document.createElement("div");
    meta.className = "gmeta";
    meta.textContent = r.pending
      ? "generating…"
      : `${r.params.resolution}${r.views?.length ? ` · ${r.views.length + 1}v` : ""}`;
    item.appendChild(meta);

    const delBtn = document.createElement("button");
    delBtn.className = "gdel";
    delBtn.textContent = "✕";
    delBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await removeRecord(r.id);
      if (activeId === r.id) activeId = null;
      await refreshGallery();
    });
    if (!r.pending) item.appendChild(delBtn);

    item.addEventListener("click", () => loadRecord(r.id));
    galleryEl.appendChild(item);
  }
}

clearGalleryBtn.addEventListener("click", async () => {
  if (!confirm("Delete all saved generations?")) return;
  await clearStore();
  activeId = null;
  await refreshGallery();
});

// ---- settings modal ----
const modal = $("settings-modal");
async function openSettings(): Promise<void> {
  await renderSettings($("settings-body"), () => {
    pollHealth();
    modal.classList.add("hidden");
    toast("Settings applied");
  });
  modal.classList.remove("hidden");
}
$("settings-btn").addEventListener("click", openSettings);
$("banner-settings").addEventListener("click", openSettings);
$("settings-close").addEventListener("click", () => modal.classList.add("hidden"));
modal.addEventListener("click", (e) => {
  if (e.target === modal) modal.classList.add("hidden");
});

// ---- server status ----
async function pollHealth(): Promise<void> {
  const cfg = await loadConfig(true);
  backendBadge.textContent = cfg.backend !== "unknown" ? cfg.backend : "—";
  const ok = await health();
  serverOnline = ok;
  if (ok) {
    serverCaps = await capabilities();
  } else {
    serverCaps = null;
  }
  serverDot.className = "dot " + (ok ? "ok" : "err");
  serverLabel.textContent = ok ? "ready" : cfg.configured ? "offline" : "setup needed";
  const needSetup = !ok && !cfg.configured;
  setupBanner.classList.toggle("hidden", !needSetup);
  if (needSetup) {
    (setupBanner.querySelector("span") as HTMLElement).textContent =
      "Trellis Studio isn't set up yet — run the installer or point it at your models directory.";
  } else if (!ok && cfg.configured) {
    setupBanner.classList.remove("hidden");
    (setupBanner.querySelector("span") as HTMLElement).textContent =
      "Server is offline — it may still be loading, or check the models directory in settings.";
  }
  syncModeUI();
}

// ---- server log -> progress (Tauri only) ----
listen<string>("server-log", (line) => {
  const t = String(line).trim();
  if (generating && t) progressStage.textContent = t;
});

// ---- boot ----
async function boot(): Promise<void> {
  setViewerTools(false);
  syncModeUI();
  await refreshGallery();
  await pollHealth();
  window.setInterval(pollHealth, 4000);
  if (!isTauri()) {
    // Browser mode: no shell to report a backend.
    backendBadge.textContent = "browser";
  }
  void resumePending();
}
boot();
