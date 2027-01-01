// Fixed cube in the source frame, before the pipeline rotates Y-up to Z-up.
// Keep the layout in sync with prepare_edit_mask in edit_region.cpp.
export const N = 96;
const size = N ** 3;
const cell = (x: number) => Math.max(0, Math.min(N - 1, Math.floor(x)));
const index = (x: number, y: number, z: number) => cell(x) + N * (cell(y) + N * cell(z));
type Point = [number, number, number];

export class Selection {
  readonly v: Float32Array;
  readonly f: Uint32Array;
  readonly center: Point = [0, 0, 0];
  readonly extent: Point = [0, 0, 0];
  readonly scale: number;
  private surface?: Uint8Array;
  mask = new Uint8Array(size);
  region = "";
  private history: { mask: Uint8Array<ArrayBuffer>; region: string }[] = [];

  constructor(data: ArrayBuffer) {
    const [nv, nf] = new Uint32Array(data, 0, 2);
    if (!nv || !nf || 8 + 12 * (nv + nf) !== data.byteLength) throw Error("Invalid preview mesh");
    this.v = new Float32Array(data, 8, 3 * nv);
    this.f = new Uint32Array(data, 8 + 12 * nv);
    for (let k = 0; k < 3; k++) {
      let lo = Infinity,
        hi = -Infinity;
      for (let i = k; i < this.v.length; i += 3) {
        lo = Math.min(lo, this.v[i]);
        hi = Math.max(hi, this.v[i]);
      }
      this.center[k] = (lo + hi) / 2;
      this.extent[k] = hi - lo;
    }
    this.scale = (0.99999 * N) / Math.max(...this.extent);
    if (!Number.isFinite(this.scale)) throw Error("Empty or invalid mesh bounds");
    for (let i = 0; i < this.v.length; i++) this.v[i] = (this.v[i] - this.center[i % 3]) * this.scale + N / 2;
  }

  get canUndo() {
    return this.history.length > 0;
  }
  checkpoint() {
    this.history.push({ mask: this.mask.slice(), region: this.region });
    if (this.history.length > 16) this.history.shift();
    this.region = "";
  }
  undo() {
    const before = this.history.pop();
    if (before) {
      this.mask = before.mask;
      this.region = before.region;
    }
  }
  importMask(bytes: ArrayBuffer) {
    const mask = new Uint8Array(bytes);
    if (mask.length !== size || mask.some((x) => x > 1))
      throw Error("Choose a 96 × 96 × 96 binary Studio mask.");
    this.checkpoint();
    this.mask = mask;
  }
  // Retain the analytic region until the first brush stroke. This keeps
  // simple presets identical to CLI edits, even for sub-cell boundaries.
  preset(region: string) {
    const lo = [0, 0, 0],
      hi = [N, N, N];
    if (region.includes(",")) {
      const fields = region.split(",");
      const box = fields.map(Number);
      if (fields.length !== 6 || fields.some((v) => !v.trim()) || !box.every(Number.isFinite))
        throw Error("Enter six comma-separated coordinates.");
      for (let k = 0; k < 3; k++) {
        lo[k] = (box[k] - this.center[k]) * this.scale + N / 2;
        hi[k] = (box[k + 3] - this.center[k]) * this.scale + N / 2;
        if (hi[k] <= lo[k]) throw Error("Box maximums must exceed minimums.");
      }
    } else {
      const [side, amount] = region.split(":");
      const dir = ["left", "right", "bottom", "top", "back", "front"].indexOf(side);
      const axis = dir >> 1;
      if (dir < 0 || !(+amount > 0 && +amount <= 1)) throw Error("Choose a size from 1 to 100%.");
      const offset = this.extent[axis] * this.scale * (0.5 - Number(amount));
      if (dir & 1) lo[axis] = N / 2 + offset;
      else hi[axis] = N / 2 - offset;
    }
    this.checkpoint();
    this.region = region;
    let i = 0;
    for (let z = 0.5; z < N; z++)
      for (let y = 0.5; y < N; y++)
        for (let x = 0.5; x < N; x++)
          this.mask[i++] = +(
            x >= lo[0] &&
            y >= lo[1] &&
            z >= lo[2] &&
            x <= hi[0] &&
            y <= hi[1] &&
            z <= hi[2]
          );
  }

  paint([x, y, z]: Point, r: number, erase: boolean) {
    for (let k = cell(z - r); k <= cell(z + r); k++)
      for (let j = cell(y - r); j <= cell(y + r); j++)
        for (let i = cell(x - r); i <= cell(x + r); i++)
          if ((i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2 + (k + 0.5 - z) ** 2 <= r * r)
            this.mask[i + N * (j + N * k)] = +!erase;
  }

  // Sample the surface on the mask grid so coincident UV seams stay connected.
  // Limit subdivision on pathological inputs that repeat large triangles.
  private shell() {
    if (this.surface) return this.surface;
    const shell = new Uint8Array(size),
      { v, f } = this;
    let samples = 0;
    for (let i = 0; i < f.length; i += 3) {
      const a = 3 * f[i],
        b = 3 * f[i + 1],
        c = 3 * f[i + 2];
      let edge = 1;
      for (let k = 0; k < 3; k++) {
        const u = v[b + k] - v[a + k],
          w = v[c + k] - v[a + k];
        edge = Math.max(edge, Math.abs(u), Math.abs(w), Math.abs(u - w));
      }
      const n = Math.ceil(edge * 1.5);
      if ((samples += ((n + 1) * (n + 2)) / 2) > 50000000)
        throw Error("Mesh too dense to isolate. Use the brush.");
      for (let u = 0; u <= n; u++)
        for (let w = 0; w <= n - u; w++) {
          let t = 0;
          for (let k = 2; k >= 0; k--)
            t = t * N + cell(((n - u - w) * v[a + k] + u * v[b + k] + w * v[c + k]) / n);
          shell[t] = 1;
        }
    }
    return (this.surface = shell);
  }

  isolate(p: Point) {
    const surface = this.shell(),
      labels = new Uint8Array(size),
      queue = new Int32Array(size);
    let seed = -1,
      best = 4;
    for (let i = 0; i < size; i++)
      if (surface[i] && this.mask[i]) {
        labels[i] = 1;
        const d =
          ((i % N) + 0.5 - p[0]) ** 2 +
          ((Math.floor(i / N) % N) + 0.5 - p[1]) ** 2 +
          (Math.floor(i / (N * N)) + 0.5 - p[2]) ** 2;
        if (d < best) {
          best = d;
          seed = i;
        }
      }
    if (seed < 0 || !this.mask[index(...p)]) throw Error("Click a highlighted part to keep it.");
    let head = 0,
      tail = 0;
    queue[tail++] = seed;
    labels[seed] = 2;
    // Flood only through selected surface cells. A hand touching a sword
    // below the selection must not link the helmet to the blade.
    while (head < tail) {
      const i = queue[head++],
        x = i % N,
        y = Math.floor(i / N) % N,
        z = Math.floor(i / (N * N));
      for (let k = z - 1; k <= z + 1; k++)
        for (let j = y - 1; j <= y + 1; j++)
          for (let l = x - 1; l <= x + 1; l++) {
            const t = index(l, j, k);
            if (labels[t] === 1) {
              labels[t] = 2;
              queue[tail++] = t;
            }
          }
    }
    if (!labels.includes(1)) throw Error("Only one connected part here. Erase a gap first.");
    // Split the selected empty space between competing components so the
    // replacement can grow beyond the original shell.
    head = tail = 0;
    for (let i = 0; i < size; i++) if (labels[i]) queue[tail++] = i;
    while (head < tail) {
      const i = queue[head++];
      for (let stride = 1; stride <= N * N; stride *= N) {
        const x = Math.floor(i / stride) % N;
        for (let sign = -1; sign <= 1; sign += 2) {
          const t = i + sign * stride;
          if (x + sign >= 0 && x + sign < N && this.mask[t] && !labels[t]) {
            labels[t] = labels[i];
            queue[tail++] = t;
          }
        }
      }
    }
    this.checkpoint();
    for (let i = 0; i < size; i++) this.mask[i] = +(labels[i] === 2);
  }
}

// Both canvases use the same orthographic depth buffer. The editor picks
// grid cells in an indexed mesh. The print viewer picks STL faces directly.
export abstract class SurfaceView {
  protected abstract get surface(): { v: Float32Array; f?: Uint32Array } | undefined;
  protected abstract color(id: number): number;
  protected center: Point = [N / 2, N / 2, N / 2];
  protected tool = "orbit";
  protected begin(_tool: string, _e: PointerEvent) {
    return true;
  }
  protected stroke(_tool: string, _e: PointerEvent, _dx: number, _dy: number) {}
  protected finish() {}
  protected afterDraw() {}
  protected cutaway = false;
  protected yaw = 0;
  protected pitch = 0;
  protected zoom = 1;
  private sx = 0;
  private sy = 0;
  private light = new Float32Array(0);
  protected cells = new Int32Array(0);
  protected projected = new Float32Array(0);
  private frame = 0;
  private dirty = true;
  private active?: { id: number; x: number; y: number; tool: string };
  constructor(
    protected canvas: HTMLCanvasElement,
    private maxZoom = 8,
  ) {
    new ResizeObserver(() => this.redraw()).observe(canvas);
    canvas.oncontextmenu = (e) => e.preventDefault();
    canvas.onwheel = (e) => {
      e.preventDefault();
      const ratio =
        Math.max(0.6, Math.min(this.maxZoom, this.zoom * Math.exp(-e.deltaY * 0.0015))) / this.zoom;
      const r = canvas.getBoundingClientRect();
      this.sx = (this.sx - (e.clientX - r.left - r.width / 2)) * ratio + (e.clientX - r.left - r.width / 2);
      this.sy = (this.sy - (e.clientY - r.top - r.height / 2)) * ratio + (e.clientY - r.top - r.height / 2);
      this.zoom *= ratio;
      this.redraw();
    };
    canvas.onpointerdown = (e) => {
      if (!this.surface || this.active) return;
      const tool = e.shiftKey || e.button === 1 ? "pan" : e.button === 2 ? "orbit" : this.tool;
      if (!this.begin(tool, e)) return;
      canvas.setPointerCapture(e.pointerId);
      this.active = { id: e.pointerId, x: e.clientX, y: e.clientY, tool };
    };
    canvas.onlostpointercapture = () => {
      this.active = undefined;
    };
    canvas.onpointermove = (e) => {
      const a = this.active;
      if (!a || a.id !== e.pointerId) return;
      const dx = e.clientX - a.x,
        dy = e.clientY - a.y;
      if (a.tool === "orbit") {
        this.yaw += dx * 0.009;
        this.pitch = Math.min(1.57, Math.max(-1.57, this.pitch + dy * 0.009));
      } else if (a.tool === "pan") {
        this.sx += dx;
        this.sy += dy;
      } else {
        this.stroke(a.tool, e, dx, dy);
      }
      a.x = e.clientX;
      a.y = e.clientY;
      this.redraw(a.tool === "orbit" || a.tool === "pan");
    };
    canvas.onpointerup = canvas.onpointercancel = () => {
      this.active = undefined;
      this.finish();
    };
  }
  reset() {
    if (!this.surface) this.projected = new Float32Array(0);
    this.yaw = this.pitch = this.sx = this.sy = 0;
    this.center = [N / 2, N / 2, N / 2];
    this.zoom = 1;
    this.redraw();
  }
  protected hit(e: { clientX: number; clientY: number }) {
    if (this.dirty) this.render();
    const r = this.canvas.getBoundingClientRect();
    const x = Math.floor(e.clientX - r.left),
      y = Math.floor(e.clientY - r.top);
    if (x < 0 || x >= this.canvas.width || y < 0 || y >= this.canvas.height) return;
    const i = this.cells[x + y * this.canvas.width];
    if (i >= 0) return i;
  }
  redraw(geometry = true) {
    this.dirty ||= geometry;
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        this.render();
      });
  }
  private render() {
    const sel = this.surface,
      c = this.canvas,
      w = c.clientWidth,
      h = c.clientHeight;
    if (!sel || !w || !h) return;
    if (this.dirty || w !== c.width || h !== c.height) {
      this.dirty = false;
      c.width = w;
      c.height = h;
      const { v, f } = sel;
      const depth = new Float32Array(w * h).fill(-Infinity);
      const light = (this.light = new Float32Array(w * h));
      const cells = (this.cells = new Int32Array(w * h).fill(-1));
      const ca = Math.cos(this.yaw),
        sa = Math.sin(this.yaw),
        cp = Math.cos(this.pitch),
        sp = Math.sin(this.pitch);
      const scale = (this.zoom * 0.9 * Math.min(w, h)) / N;
      if (this.projected.length !== v.length) this.projected = new Float32Array(v.length);
      const proj = this.projected;
      for (let i = 0; i < v.length; i += 3) {
        const x = v[i] - this.center[0],
          y = v[i + 1] - this.center[1],
          z = v[i + 2] - this.center[2],
          d = ca * z - sa * x;
        proj[i] = w / 2 + this.sx + scale * (ca * x + sa * z);
        proj[i + 1] = h / 2 + this.sy - scale * (cp * y - sp * d);
        proj[i + 2] = scale * (cp * d + sp * y);
      }
      const count = f ? f.length : v.length / 3;
      for (let i = 0; i < count; i += 3) {
        const a = 3 * (f ? f[i] : i),
          b = 3 * (f ? f[i + 1] : i + 1),
          d = 3 * (f ? f[i + 2] : i + 2),
          x = proj[a],
          y = proj[a + 1];
        const bx = proj[b] - x,
          by = proj[b + 1] - y,
          bz = proj[b + 2] - proj[a + 2];
        const dx = proj[d] - x,
          dy = proj[d + 1] - y,
          dz = proj[d + 2] - proj[a + 2];
        const det = bx * dy - by * dx;
        if (Math.abs(det) < 1e-8) continue;
        const nx = by * dz - bz * dy,
          ny = bz * dx - bx * dz;
        const l =
          0.4 +
          0.6 *
            Math.max(
              0,
              (Math.sign(det) * (0.78 * det - 0.4 * nx - 0.48 * ny)) /
                Math.sqrt(nx * nx + ny * ny + det * det),
            );
        const x0 = Math.max(0, Math.ceil(Math.min(x, proj[b], proj[d]))),
          x1 = Math.min(w - 1, Math.max(x, proj[b], proj[d]));
        const y0 = Math.max(0, Math.ceil(Math.min(y, proj[b + 1], proj[d + 1]))),
          y1 = Math.min(h - 1, Math.max(y, proj[b + 1], proj[d + 1]));
        for (let j = y0; j <= y1; j++)
          for (let k = x0; k <= x1; k++) {
            const u = ((k - x) * dy - (j - y) * dx) / det,
              t = (bx * (j - y) - by * (k - x)) / det;
            if (u < 0 || t < 0 || u + t > 1) continue;
            const z = proj[a + 2] + u * bz + t * dz,
              q = j * w + k;
            if (z <= depth[q] || (this.cutaway && z > 0.1)) continue;
            depth[q] = z;
            light[q] = l;
            if (!f) {
              cells[q] = i / 3;
              continue;
            }
            let m = 0;
            for (let s = 2; s >= 0; s--)
              m = m * N + cell((1 - u - t) * v[a + s] + u * v[b + s] + t * v[d + s]);
            cells[q] = m;
          }
      }
    }
    const ctx = c.getContext("2d")!,
      img = ctx.createImageData(w, h);
    for (let i = 0; i < this.cells.length; i++) {
      if (this.cells[i] < 0) continue;
      const rgb = this.color(this.cells[i]),
        l = this.light[i];
      img.data[4 * i] = (rgb >> 16) * l;
      img.data[4 * i + 1] = ((rgb >> 8) & 255) * l;
      img.data[4 * i + 2] = (rgb & 255) * l;
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    this.afterDraw();
  }
}

export class SelectionView extends SurfaceView {
  selection?: Selection;
  override tool = "orbit";
  radius = 6;
  constructor(
    canvas: HTMLCanvasElement,
    private change: () => void,
    private error: (msg: string) => void,
  ) {
    super(canvas);
  }
  protected get surface() {
    return this.selection;
  }
  protected color(id: number) {
    return this.selection!.mask[id] ? 0xffa640 : 0x9ab6d4;
  }
  protected begin(tool: string, e: PointerEvent) {
    const sel = this.selection!;
    const p = this.pick(e);
    if (tool === "isolate") {
      if (p)
        try {
          sel.isolate(p);
          this.redraw(false);
          this.change();
        } catch (err) {
          this.error((err as Error).message);
        }
      return false;
    }
    if (tool === "add" || tool === "erase") {
      if (!p) return false;
      sel.checkpoint();
      sel.paint(p, this.radius, tool === "erase");
      this.redraw(false);
      this.change();
    }
    return true;
  }
  protected stroke(tool: string, e: PointerEvent, dx: number, dy: number) {
    const n = Math.min(128, Math.ceil(Math.hypot(dx, dy) / Math.max(1, Math.min(3, this.diameter * 0.4))));
    for (let i = 1; i <= n; i++) {
      const p = this.pick({ clientX: e.clientX - dx + (dx * i) / n, clientY: e.clientY - dy + (dy * i) / n });
      if (p) this.selection?.paint(p, this.radius, tool === "erase");
    }
  }
  protected finish() {
    this.change();
  }
  get diameter() {
    return (2 * this.radius * this.zoom * 0.9 * Math.min(this.canvas.width, this.canvas.height)) / N;
  }
  private pick(e: { clientX: number; clientY: number }): Point | undefined {
    const i = this.hit(e);
    if (i === undefined) return;
    return [(i % N) + 0.5, (Math.floor(i / N) % N) + 0.5, Math.floor(i / (N * N)) + 0.5];
  }
}
