import { previewMesh } from "./api";
import { Selection, SelectionView, N } from "./selection";
import type { MeshEdit, ServerCapabilities } from "./types";
import { saveBytes } from "./tauri";

const el = (name: string) => document.getElementById("edit-" + name)!;
const input = (name: string) => el(name) as HTMLInputElement;
const side = el("side") as HTMLSelectElement;
const output = el("output") as HTMLSelectElement;
const canvas = el("canvas") as HTMLCanvasElement;
const instructions: Record<string, string> = {
  orbit: "Orange marks the edit. Drag to rotate, scroll to zoom, Shift-drag to pan.",
  add: "Drag across the surface to paint in 3D. Right-drag to rotate and check the back.",
  erase: "Drag to protect parts of the selection. The brush reaches nearby surfaces in 3D.",
  isolate: "Click the orange part to keep. This removes separate surfaces inside the selection.",
};

export class Editor {
  private view = new SelectionView(
    canvas,
    () => this.changed(),
    (msg) => this.warn(msg),
  );
  private mesh?: File;
  private source?: File;
  private guide?: File;
  private request?: AbortController;
  private loading = false;
  private previewError = false;
  private error = "";
  private visible = false;
  private enabled = false;
  private valid = false;
  private caps?: ServerCapabilities | null;
  private res = 512;

  constructor(
    private update: () => void,
    private notify: (msg: string) => void,
  ) {
    for (const key of ["mesh", "source", "ss"]) el("choose-" + key).onclick = () => input(key).click();
    this.filesState();
    input("mesh").onchange = () => {
      const file = input("mesh").files?.[0];
      if (file) this.open(file);
    };
    output.onchange = () => {
      input("blend").value = this.preserve ? "0" : "10";
      if (this.mesh) void this.preview(this.mesh, this.view.selection);
      this.update();
    };
    side.onchange = () => this.preset();
    input("fraction").oninput = () => this.preset();
    input("box").onchange = () => this.preset();
    input("box").oninput = () => {
      this.valid = false;
      this.validate();
    };
    el("fields").addEventListener("input", () => this.validate());
    el("preview").onclick = () => {
      // Opening the canvas while a gallery preview loads must not abort
      // the request that restores the saved mask.
      if (this.mesh && !this.loading && (!this.view.selection || this.previewError))
        void this.preview(this.mesh, this.view.selection);
      this.show(true);
    };
    el("result").onclick = () => this.show(false);
    el("reset").onclick = () => this.view.reset();
    el("undo").onclick = () => {
      const sel = this.view.selection;
      if (sel) {
        sel.undo();
        this.reflect(sel);
      }
    };
    el("clear").onclick = () => {
      const sel = this.view.selection;
      if (sel) {
        sel.checkpoint();
        sel.mask.fill(0);
        this.changed();
        this.tool("add");
      }
    };
    input("source").onchange = () => {
      this.source = input("source").files?.[0];
      this.guide = undefined;
      this.files();
    };
    input("ss").onchange = () => {
      this.guide = input("ss").files?.[0];
      this.files();
    };
    el("clear-source").onclick = () => {
      this.source = this.guide = undefined;
      this.files();
    };
    el("clear-ss").onclick = () => {
      this.guide = undefined;
      this.files();
    };
    el("load-mask").onclick = () => input("mask-file").click();
    input("mask-file").onchange = async () => {
      const file = input("mask-file").files?.[0],
        sel = this.view.selection;
      input("mask-file").value = "";
      if (!file || !sel) return;
      try {
        if (file.size !== N ** 3) throw Error("Wrong mask size. Use a Studio .mask file.");
        const data = await file.arrayBuffer();
        if (sel !== this.view.selection) return;
        sel.importMask(data);
        this.changed();
      } catch (e) {
        this.warn((e as Error).message);
      }
    };
    el("save-mask").onclick = async () => {
      const mask = this.view.selection?.mask;
      if (mask)
        try {
          await saveBytes("selection.mask", mask.slice());
        } catch (e) {
          this.warn((e as Error).message);
        }
    };
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-tool]"))
      b.onclick = () => this.tool(b.dataset.tool!);
    input("radius").oninput = () => {
      this.view.radius = input("radius").valueAsNumber;
      el("radius-label").textContent = String(this.view.radius);
    };
    canvas.addEventListener("pointermove", (e) => {
      const cursor = el("cursor");
      cursor.hidden = !["add", "erase"].includes(this.view.tool);
      cursor.style.left = e.offsetX + "px";
      cursor.style.top = e.offsetY + "px";
      cursor.style.width = cursor.style.height = this.view.diameter + "px";
    });
    canvas.onpointerleave = () => {
      el("cursor").hidden = true;
    };
    this.tool("orbit");
  }

  get preserve() {
    return output.value === "preserve";
  }
  get splice() {
    return output.value === "splice";
  }
  get textured() {
    return this.splice || output.value === "local" || output.value === "global";
  }
  get ready() {
    return !!this.mesh && !!this.view.selection && !this.loading && !this.problem();
  }
  private tool(name: string) {
    this.view.tool = name;
    el("cursor").hidden = true;
    canvas.style.cursor = name === "orbit" ? "grab" : "crosshair";
    el("instruction").textContent = instructions[name];
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-tool]"))
      b.setAttribute("aria-pressed", String(name === b.dataset.tool));
  }
  private warn(msg: string) {
    this.notify(msg);
  }
  private files() {
    input("source").value = input("ss").value = "";
    this.filesState();
    this.validate();
  }
  private filesState() {
    el("source-name").textContent = this.source?.name ?? "Off";
    el("ss-name").textContent = this.guide?.name ?? "No guide";
    input("choose-ss").disabled = input("ss").disabled = input("kv").disabled = !this.source;
  }
  private problem() {
    if (!this.caps?.editing) return "Connect to an updated trellis-server to edit a mesh.";
    if (this.splice && !this.caps.edit_splice) return "Update trellis-server to lock the outside mesh.";
    if (!this.caps.models?.editing) return "Missing TRELLIS.2 weights or shape_enc.gguf.";
    if (this.res > 512 && !this.caps.models.edit_high) return "Missing shape_flow_1024.gguf. Try 512.";
    if (this.textured && !this.caps.models.texture_mesh)
      return "Missing texture weights. Choose geometry only or deform.";
    if (this.error) return this.error;
    if (this.loading) return "Loading the source mesh…";
    if (!this.mesh) return "";
    if (!this.valid) return "Choose part of the mesh. Keep some area unselected.";
    if (this.guide && this.guide.size !== 131072) return "The .ssc guide must be 131,072 bytes.";
    for (const key of [
      "steps",
      "blend",
      ...(!this.preserve ? ["faces"] : []),
      ...(this.textured ? ["atlas"] : []),
    ]) {
      const field = input(key);
      if (!field.validity.valid || ((key === "steps" || key === "blend") && !field.value))
        return "Check " + key + " (" + field.min + "–" + (field.max || "maximum") + ").";
    }
    return "";
  }
  private validate() {
    el("message").textContent = this.problem();
    this.update();
  }
  sync(enabled: boolean, caps: ServerCapabilities | null, resolution: number, result: boolean) {
    this.caps = caps;
    this.res = resolution;
    if (enabled !== this.enabled) {
      this.enabled = enabled;
      this.show(enabled && !!this.mesh);
    }
    el("fields").classList.toggle("hidden", !enabled);
    document.querySelector(".workspace")!.classList.toggle("editing", enabled);
    document.getElementById("target-label")!.classList.toggle("hidden", !enabled);
    el("export").classList.toggle("hidden", this.preserve);
    el("textures").classList.toggle("hidden", !this.textured);
    el("result").classList.toggle("hidden", !result);
    for (const key of ["normal", "webp"])
      input(key).parentElement!.classList.toggle("hidden", this.splice);
    el("atlas-label").textContent = this.splice ? "Patch atlas size (pixels)" : "Atlas size (pixels)";
    el("help").textContent = this.splice
      ? this.caps?.edit_repair
        ? "Repairs the new part only. Use a textured GLB and leave room for the join. Check the original mesh before printing."
        : "Keeps outside triangles fixed. Update the server for automatic repair of the new part."
      : this.preserve
      ? "Static GLB only. Moves vertices without changing the UVs or textures."
      : output.value === "local"
        ? "Use one opaque GLB material. The new surface can still shift outside the selection."
        : "Use GLB, self-contained glTF, OBJ or PLY. Rebuilding the surface can change thin details.";
    el("message").textContent = this.problem();
    for (const key of ["side", "fraction", "box", "load-mask"])
      input(key).disabled = !this.view.selection || this.loading || this.previewError;
    this.sideUI();
  }
  show(visible: boolean) {
    this.visible = this.enabled && visible;
    el("panel").classList.toggle("hidden", !this.visible);
    document.getElementById("viewer-mount")!.classList.toggle("hidden", this.visible);
    document.querySelector(".viewer-toolbar")!.classList.toggle("hidden", this.visible);
    if (this.visible) this.view.redraw();
  }
  open(file: File, saved?: MeshEdit, originalImage?: File) {
    this.request?.abort();
    this.mesh = file;
    this.source = saved?.source ?? originalImage;
    this.guide = saved?.guide;
    input("mesh").value = "";
    el("name").textContent = file.name;
    output.value = saved?.output ?? (/\.glb$/i.test(file.name) ? "local" : "global");
    input("blend").value = String(saved ? +(saved.blend * 100).toFixed(4) : 10);
    input("steps").value = String(saved?.steps ?? 12);
    input("faces").value = String(saved?.faces ?? "");
    input("atlas").value = String(saved?.atlas ?? "");
    input("normal").checked = !!saved?.normal;
    input("webp").checked = !!saved?.webp;
    input("kv").checked = saved?.reuse ?? true;
    (el("context") as HTMLDetailsElement).open = !!this.source;
    side.value = "top";
    input("fraction").value = "25";
    input("preview").disabled = false;
    input("box").value = "";
    el("count").textContent = "";
    this.view.selection = undefined;
    this.view.reset();
    this.tool("orbit");
    this.files();
    void this.preview(file, undefined, saved);
  }
  private async preview(file: File, previous?: Selection, saved?: MeshEdit) {
    this.request?.abort();
    const ctrl = (this.request = new AbortController());
    this.previewError = false;
    this.loading = true;
    this.valid = false;
    this.error = "";
    for (const key of ["save-mask", "clear", "undo"]) input(key).disabled = true;
    this.show(!saved);
    el("loading").textContent = "Loading the source mesh…";
    canvas.style.visibility = "hidden";
    this.validate();
    try {
      const data = await previewMesh(file, output.value, ctrl.signal);
      const bytes = await saved?.mask?.arrayBuffer();
      if (ctrl.signal.aborted) return;
      const selection = previous ?? new Selection(data);
      this.view.selection = selection;
      if (!previous) {
        if (bytes) selection.importMask(bytes);
        else selection.preset(saved?.region ?? "top:0.25");
      }
      el("loading").textContent = "";
      canvas.style.visibility = "visible";
      this.reflect(selection);
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.previewError = true;
      this.error = (e as Error).message;
      el("loading").textContent = this.error;
    } finally {
      if (!ctrl.signal.aborted) {
        this.loading = false;
        this.validate();
      }
    }
  }
  private sideUI() {
    el("fraction-wrap").classList.toggle("hidden", ["box", "paint"].includes(side.value));
    el("box-wrap").classList.toggle("hidden", side.value !== "box");
    el("load-mask").classList.toggle("hidden", side.value !== "paint");
  }
  private reflect(sel: Selection) {
    const [name, frac] = sel.region.split(":");
    if (frac) {
      side.value = name;
      input("fraction").value = String(Math.round(+frac * 100));
    } else if (sel.region) {
      side.value = "box";
      input("box").value = sel.region;
    }
    this.changed();
  }
  private preset() {
    this.sideUI();
    const sel = this.view.selection;
    if (!sel || this.loading) return;
    this.show(true);
    if (side.value === "paint") {
      if (sel.region) sel.checkpoint();
      this.tool("add");
      this.changed();
      return;
    }
    try {
      if (side.value === "box" && !input("box").value) {
        const lo = sel.center.map((c, i) => c - sel.extent[i] * 0.25);
        const hi = sel.center.map((c, i) => c + sel.extent[i] * 0.25);
        input("box").value = [...lo, ...hi].map((x) => +x.toPrecision(6)).join(",");
      }
      if (side.value !== "box" && !input("fraction").validity.valid) throw Error("Choose a whole percent.");
      sel.preset(
        side.value === "box" ? input("box").value : side.value + ":" + input("fraction").valueAsNumber / 100,
      );
      this.changed();
    } catch (e) {
      this.error = (e as Error).message;
      this.valid = false;
      this.validate();
    }
  }
  private changed() {
    const sel = this.view.selection;
    if (!sel) return;
    if (!sel.region) side.value = "paint";
    this.sideUI();
    this.error = "";
    const count = sel.mask.reduce((sum, v) => sum + v, 0);
    this.valid = count > 0 && count < sel.mask.length;
    input("save-mask").disabled = !this.valid;
    input("clear").disabled = !count;
    el("count").textContent = ((100 * count) / sel.mask.length).toFixed(2) + "% of grid selected";
    input("undo").disabled = !sel.canUndo;
    this.view.redraw(false);
    this.validate();
  }
  snapshot(): MeshEdit {
    const sel = this.view.selection!;
    return {
      mesh: this.mesh!,
      output: output.value as MeshEdit["output"],
      region: sel.region || undefined,
      mask: sel.region ? undefined : new Blob([sel.mask]),
      steps: input("steps").valueAsNumber,
      blend: input("blend").valueAsNumber / 100,
      source: this.source,
      guide: this.guide,
      reuse: input("kv").checked,
      atlas: input("atlas").valueAsNumber || undefined,
      faces: input("faces").valueAsNumber || undefined,
      normal: !this.splice && input("normal").checked,
      webp: !this.splice && input("webp").checked,
    };
  }
}
