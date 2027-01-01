import { wallRegions } from "./wall-regions";
import { N, SurfaceView } from "./selection";

const el = (id: string) => document.getElementById("wall-" + id)!;
const button = (id: string) => el(id) as HTMLButtonElement;
const areaText = (a: number) => (a > 0 && a < 0.001 ? "<0.001" : a.toFixed(3)) + " mm²";
const mm = (value: number) => (value > 0 && value < 0.001 ? "<0.001 mm" : value.toFixed(3) + " mm");

type Mode = "before" | "after" | "motion";
type Frame = ReturnType<typeof readFrame>;

// Both surfaces use the original bounds so swapping them never moves the camera.
function readFrame(
  bytes: Uint8Array,
  paths: Float32Array<ArrayBuffer>,
  frame?: { scale: number; mid: number[] },
) {
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const v = new Float32Array(paths.length * 9);
  const lo = [Infinity, Infinity, Infinity],
    hi = [-Infinity, -Infinity, -Infinity];
  let count = 0;
  for (let f = 0; f < paths.length; ++f) {
    if (paths[f]) ++count;
    for (let j = 0; j < 3; ++j) {
      const offset = 96 + 50 * f + 12 * j;
      const i = 9 * f + 3 * j;
      v[i] = data.getFloat32(offset, true);
      v[i + 1] = data.getFloat32(offset + 8, true);
      v[i + 2] = -data.getFloat32(offset + 4, true);
      for (let k = 0; k < 3; ++k) {
        lo[k] = Math.min(lo[k], v[i + k]);
        hi[k] = Math.max(hi[k], v[i + k]);
      }
    }
  }
  const scale = frame?.scale ?? N / Math.max(...hi.map((x, k) => x - lo[k]));
  if (!(scale > 0 && Number.isFinite(scale))) throw Error("Invalid STL bounds");
  const mid = frame?.mid ?? hi.map((x, k) => (x + lo[k]) / 2);
  const ranked = new Uint32Array(count);
  for (let f = 0, j = 0; f < paths.length; ++f) if (paths[f]) ranked[j++] = f;
  ranked.sort((a, b) => paths[a] - paths[b]);
  const groups = wallRegions(v, ranked);
  for (let i = 0; i < v.length; ++i) v[i] = N / 2 + scale * (v[i] - mid[i % 3]);
  return { data, v, ranked, paths, groups, mid, scale };
}

// Face order and winding are fixed by the regional repair contract. Measure
// corresponding STL corners in millimetres before the display transform.
function movement(before: Frame, after: Frame) {
  const values = new Float32Array(before.paths.length);
  const a = before.data,
    b = after.data;
  let count = 0;
  for (let f = 0; f < values.length; ++f) {
    let peak = 0;
    for (let i = 96 + f * 50, end = i + 36; i < end; i += 12) {
      const x = a.getFloat32(i, true) - b.getFloat32(i, true);
      const y = a.getFloat32(i + 4, true) - b.getFloat32(i + 4, true);
      const z = a.getFloat32(i + 8, true) - b.getFloat32(i + 8, true);
      peak = Math.max(peak, x * x + y * y + z * z);
    }
    if (peak) {
      values[f] = Math.sqrt(peak);
      ++count;
    }
  }
  const ranked = new Uint32Array(count);
  for (let f = 0, j = 0; f < values.length; ++f) if (values[f]) ranked[j++] = f;
  ranked.sort((a, b) => values[b] - values[a]);
  return { values, ranked };
}

// The STL and readings share the same face order. Keep the print coordinates
// for the readout and rotate Z-up into the editor's Y-up frame for display.
export class WallMap extends SurfaceView {
  protected surface: { v: Float32Array } | undefined;
  private data?: DataView;
  private paths = new Float32Array(0);
  private ranked = new Uint32Array(0);
  private target = 0;
  private current = -1;
  private colors = el("colors") as HTMLInputElement;

  private pins = el("pins") as HTMLInputElement;
  private cut = el("cut") as HTMLInputElement;
  private markers: { x: number; y: number; rank: number }[] = [];

  private groups?: ReturnType<typeof wallRegions>;
  private selected = new Set<number>();
  private locked = false;
  private reviewed = false;
  private before?: Frame;
  private after?: Frame;
  private motion?: ReturnType<typeof movement>;
  private mode: Mode = "before";
  private pitchMm = 0;
  private extra = false;
  private anchor?: number;
  readonly auto = el("auto") as HTMLInputElement;
  get level() {
    return this.auto.checked ? "auto" : this.strength.value;
  }
  readonly strength = el("strength") as HTMLInputElement;

  constructor() {
    super(el("canvas") as HTMLCanvasElement, 40);
    this.auto.onchange = () => this.strength.dispatchEvent(new Event("input"));
    this.strength.addEventListener("input", () => this.updateLimit());
    button("default").onclick = () => {
      this.strength.value = "100";
      this.strength.dispatchEvent(new Event("input"));
    };
    for (const id of ["before", "after", "motion"] as const) {
      button(id).onclick = () => this.activate(id);
    }
    el("reset").onclick = () => this.overview();
    el("first").onclick = () => this.focus(0);
    el("next").onclick = () => this.focus(this.current + 1);
    el("prev").onclick = () => this.focus(this.current < 0 ? -1 : this.current - 1);
    el("largest").onclick = () => this.byArea(0);
    el("region-next").onclick = () => this.byArea(1);
    el("region-prev").onclick = () => this.byArea(-1);
    el("select").onclick = () => {
      const id = this.currentRegion();
      if (id === undefined) return;
      if (!this.selected.delete(id)) this.selected.add(id);
      this.updateSelection();
    };
    el("ten").onclick = () => {
      for (const id of this.groups!.largest.subarray(0, 10)) this.selected.add(id);
      this.updateSelection();
    };
    el("all").onclick = () => {
      for (const id of this.groups!.largest) this.selected.add(id);
      this.updateSelection();
    };
    el("clear").onclick = () => {
      this.selected.clear();
      this.updateSelection();
    };
    this.colors.onchange = () => {
      this.pins.disabled = !this.colors.checked || this.anchor !== undefined;
      this.redraw(false);
    };
    this.pins.onchange = () => this.redraw(false);
    this.cut.onchange = () => {
      this.cutaway = this.cut.checked;
      this.redraw();
    };
    let down: [number, number] | undefined;
    this.canvas.addEventListener("pointerdown", (e) => {
      down = [e.clientX, e.clientY];
      this.inspect(this.hit(e));
    });
    this.canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(down[0] - e.clientX, down[1] - e.clientY) > 4) return;
      const marker = this.markerAt(e);
      if (marker) this.focus(marker.rank);
      else {
        const f = this.hit(e);
        if (f !== undefined && this.paths[f]) this.focus(this.ranked.indexOf(f));
      }
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (e.buttons) return;
      const marker = this.markerAt(e);
      this.canvas.style.cursor = marker ? "pointer" : "";
      this.inspect(marker ? this.ranked[marker.rank] : this.hit(e));
    });
    this.canvas.addEventListener("pointerleave", () => this.inspect());
  }

  private markerAt(e: PointerEvent) {
    let nearest,
      distance = 36;
    for (const m of this.markers) {
      const d = (m.x - e.offsetX) ** 2 + (m.y - e.offsetY) ** 2;
      if (d < distance) {
        nearest = m;
        distance = d;
      }
    }
    return nearest;
  }

  private currentRegion() {
    return this.mode !== "motion" && this.current >= 0
      ? this.groups?.region[this.ranked[this.current]]
      : undefined;
  }

  private byArea(step: number) {
    const groups = this.groups!;
    const n = groups.largest.length;
    const id = this.currentRegion();
    const rank = id === undefined ? (step < 0 ? n - 1 : 0) : (groups.order[id] + step + n) % n;
    this.focus(groups.first[groups.largest[step ? rank : 0]]);
  }

  mask() {
    const mask = new Uint8Array(this.paths.length);
    for (const f of this.ranked) if (this.selected.has(this.groups!.region[f])) mask[f] = 1;
    return mask;
  }

  setRepairState(busy: boolean, reviewed: boolean, message: string) {
    this.locked = busy;
    this.reviewed = reviewed;
    el("message").textContent = message;
    el("message").hidden = !message;
    this.updateSelection();
  }

  private updateSelection() {
    const groups = this.groups;
    if (!groups) return;
    const id = this.currentRegion();
    const n = groups.largest.length;
    el("regions").hidden = !n || this.mode === "motion";
    el("strength-row").hidden = !n && !this.reviewed;
    button("undo").disabled = this.locked;
    this.updateLimit();
    el("area").textContent =
      id === undefined
        ? n.toLocaleString() + (n === 1 ? " region" : " regions") + " by area"
        : (groups.order[id] + 1).toLocaleString() +
          " / " +
          n.toLocaleString() +
          " · " +
          groups.size[id].toLocaleString() +
          (groups.size[id] === 1 ? " face · " : " faces · ") +
          areaText(groups.area[id]);
    button("select").textContent =
      id !== undefined && this.selected.has(id) ? "Deselect region" : "Select region";
    button("select").disabled = this.locked || id === undefined;
    button("select").hidden = this.reviewed;
    button("ten").hidden = button("apply").hidden = button("clear").hidden = this.reviewed || !n;
    button("all").hidden = this.reviewed || n <= 10;
    button("all").disabled = button("ten").disabled = this.locked;
    button("ten").textContent = n <= 10 ? "Select all" : "Select largest 10";
    button("apply").disabled = button("clear").disabled = this.locked || !this.selected.size;
    button("undo").hidden = !this.reviewed;
    let area = 0;
    for (const r of this.selected) area += groups.area[r];
    el("selection").textContent = this.reviewed
      ? "Save STL uses After"
      : !n
        ? ""
        : this.selected.size + " selected · " + areaText(area);
    this.redraw(false);
  }

  clear() {
    el("map").hidden = true;
    this.before = this.after = this.motion = undefined;
    this.anchor = undefined;
    this.groups = undefined;
    this.selected.clear();
    this.surface = this.data = undefined;
    this.paths = new Float32Array(0);
    this.ranked = new Uint32Array(0);
    this.markers = [];
    this.current = -1;
    this.canvas.width = 0;
    this.reset();
  }

  updateLimit() {
    this.auto.disabled = this.locked && !this.reviewed;
    button("default").disabled = this.strength.disabled = this.auto.checked || this.auto.disabled;
    const pct = Number(this.strength.value);
    const label = pct + "% · up to " + mm((this.pitchMm * pct) / 400);
    el("limit").textContent = this.auto.checked ? "20–180% · up to " + mm(this.pitchMm * 0.45) : label;
    this.strength.setAttribute("aria-valuetext", label);
  }

  show(
    bytes: Uint8Array,
    paths: Float32Array<ArrayBuffer>,
    target: number,
    extra: boolean,
    pitchMm: number,
    selection?: Uint8Array,
  ) {
    this.target = target;
    this.extra = extra;
    this.pitchMm = pitchMm;
    this.updateLimit();
    this.before = readFrame(bytes, paths);
    this.after = this.motion = undefined;
    this.selected.clear();
    if (selection)
      for (const f of this.before.ranked) {
        if (selection[f]) this.selected.add(this.before.groups.region[f]);
      }
    this.locked = this.reviewed = false;
    el("message").hidden = true;
    this.colors.checked = this.pins.checked = true;
    el("map").hidden = false;
    this.activate("before");
    this.overview();
  }

  compare(bytes: Uint8Array, paths: Float32Array<ArrayBuffer>) {
    const before = this.before!;
    if (paths.length !== before.paths.length) throw Error("The number of triangles changed.");
    const after = readFrame(bytes, paths, before);
    this.motion = movement(before, after);
    this.selected.clear();
    this.reviewed = true;
    this.after = after;
    el("delta").textContent =
      before.ranked.length.toLocaleString() +
      " → " +
      after.ranked.length.toLocaleString() +
      " flagged · Peak " +
      mm(this.motion.values[this.motion.ranked[0]] || 0);
    this.activate(this.mode === "motion" ? "motion" : "after");
  }

  private activate(mode: Mode) {
    if (mode === "motion" && !this.colors.checked) {
      this.colors.checked = true;
      this.pins.disabled = this.anchor !== undefined;
    }
    this.mode = mode;
    const frame = mode === "before" ? this.before! : this.after!;
    const motion = mode === "motion" ? this.motion : undefined;
    this.surface = frame;
    this.data = frame.data;
    this.groups = frame.groups;
    this.paths = motion?.values ?? frame.paths;
    this.ranked = motion?.ranked ?? frame.ranked;
    const count = this.ranked.length;
    this.current = this.anchor === undefined ? -1 : this.ranked.indexOf(this.anchor);
    el("compare").hidden = !this.after;
    for (const id of ["before", "after", "motion"]) {
      button(id).setAttribute("aria-pressed", String(mode === id));
    }
    el("map").classList.toggle("motion", !!motion);
    el("controls").textContent = this.after
      ? "Switch views to compare the same spot. Adjust strength to recheck the original selection."
      : "Click a marker or a thin face, then select its region. Drag to rotate, Shift-drag to pan and scroll to zoom.";
    this.canvas.setAttribute(
      "aria-label",
      motion ? "Surface displacement in millimetres" : "Prepared STL with wall thickness warnings",
    );
    el("title").textContent = motion ? "Surface displacement" : "Wall thickness";
    el("summary").textContent =
      count.toLocaleString() +
      " of " +
      this.paths.length.toLocaleString() +
      (motion
        ? " faces moved · Largest vertex shift on each face"
        : " faces below " + this.target + " mm · " + (this.extra ? "10 samples" : "1 sample") + " per face");
    const split = mm(this.pitchMm * 0.25);
    el("low").textContent = motion ? "Moved up to " + split : "Below " + mm(this.target * 0.75);
    el("near").textContent = motion ? "Moved above " + split : "75% to just below target";
    el("neutral").textContent = motion ? "Unchanged" : "No short path detected";
    el("first").textContent = motion ? "Most moved" : "Thinnest";
    for (const id of ["prev", "next", "first"]) button(id).disabled = !count;
    button("prev").setAttribute("aria-label", motion ? "Previous moved face" : "Previous thin face");
    button("next").setAttribute("aria-label", motion ? "Next moved face" : "Next thin face");
    this.markers = [];
    this.redraw();
    this.updateFocus();
  }

  protected color(id: number) {
    if (this.mode === "motion" && this.colors.checked) {
      const d = this.paths[id];
      if (!d) return 0x62778e;
      return d > this.pitchMm * 0.25 + 1e-5 ? 0xff71bc : 0x42dbe6;
    }
    if (!this.colors.checked || !this.paths[id]) return 0x9ab6d4;
    if (this.selected.has(this.groups!.region[id])) return 0x47f3ce;
    return this.paths[id] < 0.75 * this.target ? 0xff4148 : 0xffbb39;
  }

  private overview() {
    this.current = -1;
    this.anchor = undefined;
    this.pins.disabled = !this.colors.checked;
    this.cut.disabled = true;
    this.cutaway = this.cut.checked = false;
    this.reset();
    this.updateFocus();
  }

  private updateFocus() {
    el("focus").textContent =
      this.anchor !== undefined
        ? this.reading(this.anchor)
        : this.mode === "motion"
          ? this.ranked.length
            ? "Peak " + mm(this.paths[this.ranked[0]])
            : "No movement"
          : this.ranked.length
            ? "Minimum " + mm(this.paths[this.ranked[0]])
            : "No short paths detected";
    this.inspect();
    this.updateSelection();
  }

  private focus(index: number) {
    const n = this.ranked.length;
    if (!n || !this.surface || !this.data) return;
    this.pins.disabled = true;
    this.cut.disabled = false;
    this.current = (index + n) % n;
    this.reset();
    const f = this.ranked[this.current];
    this.anchor = f;
    const v = this.surface.v,
      a = 9 * f;
    for (let k = 0; k < 3; ++k) this.center[k] = (v[a + k] + v[a + 3 + k] + v[a + 6 + k]) / 3;
    const offset = 84 + 50 * f;
    this.yaw = Math.atan2(-this.data.getFloat32(offset, true), -this.data.getFloat32(offset + 4, true));
    this.pitch = Math.asin(Math.max(-1, Math.min(1, this.data.getFloat32(offset + 8, true))));
    this.updateSelection();
    this.zoom = 14;
    this.inspect(f);
  }

  protected afterDraw() {
    this.markers = [];
    const ctx = this.canvas.getContext("2d")!;
    // Keep the shortest reading in each screen tile. Include occluded
    // faces so a warning on the back remains reachable from the overview.
    if (this.colors.checked && this.pins.checked && this.anchor === undefined) {
      const w = this.canvas.width,
        h = this.canvas.height,
        columns = Math.ceil(w / 9);
      const used = new Uint8Array(columns * Math.ceil(h / 9));
      const v = this.projected;
      for (let rank = 0; rank < this.ranked.length; ++rank) {
        const f = this.ranked[rank],
          i = 9 * f;
        const x = (v[i] + v[i + 3] + v[i + 6]) / 3,
          y = (v[i + 1] + v[i + 4] + v[i + 7]) / 3;
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const tile = Math.floor(y / 9) * columns + Math.floor(x / 9);
        if (used[tile]) continue;
        used[tile] = 1;
        this.markers.push({ x, y, rank });
      }
      ctx.strokeStyle = "#191f2c";
      ctx.lineWidth = 1.2;
      for (let i = this.markers.length - 1; i >= 0; --i) {
        const { x, y, rank } = this.markers[i];
        ctx.beginPath();
        ctx.arc(x, y, 3.8, 0, 2 * Math.PI);
        ctx.fillStyle = "#" + this.color(this.ranked[rank]).toString(16);
        ctx.fill();
        ctx.stroke();
      }
    }
    if (this.anchor === undefined) return;
    const f = this.anchor;
    const pixel = this.cells.indexOf(f);
    const hidden = this.cutaway ? " · Out of view" : " · Try Cutaway";
    el("focus").textContent =
      (this.current < 0
        ? ""
        : (this.current + 1).toLocaleString() + " / " + this.ranked.length.toLocaleString() + " · ") +
      this.reading(f) +
      (pixel < 0 ? hidden : "");
    if (pixel < 0 || !this.colors.checked) return;
    ctx.beginPath();
    const i = 9 * f,
      v = this.projected;
    const x = (v[i] + v[i + 3] + v[i + 6]) / 3,
      y = (v[i + 1] + v[i + 4] + v[i + 7]) / 3;
    ctx.arc(x, y, 12, 0, 2 * Math.PI);
    ctx.strokeStyle = "#18202c";
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  private reading(face: number) {
    if (this.mode === "motion") return this.paths[face] ? mm(this.paths[face]) + " moved" : "Unchanged";
    return this.paths[face] ? mm(this.paths[face]) : "No short path";
  }

  private inspect(face = this.anchor) {
    const readout = el("readout");
    if (face === undefined || !this.data) {
      readout.textContent = "Point at the model for a reading.";
      return;
    }
    const data = this.data;
    const xyz = [0, 4, 8].map((k) => {
      const o = 96 + 50 * face + k;
      return (
        (data.getFloat32(o, true) + data.getFloat32(o + 12, true) + data.getFloat32(o + 24, true)) /
        3
      ).toFixed(2);
    });
    readout.textContent =
      this.reading(face) +
      (this.motion && this.mode !== "motion" ? " · Shift " + mm(this.motion.values[face]) : "") +
      " · Face centre XYZ (mm) " +
      xyz.join(", ");
  }
}
