import { WallMap } from "./heatmap";
import { preparePrint } from "./api";
import { saveBytes } from "./tauri";

export function setupPrint(current: () => { glb: Blob | null; name: string; supported: boolean }) {
  const dialog = document.querySelector<HTMLDialogElement>("#print-dialog")!;
  const form = document.querySelector<HTMLFormElement>("#print-form")!;
  const file = document.querySelector<HTMLInputElement>("#print-file")!;
  const prepare = document.querySelector<HTMLButtonElement>("#print-prepare")!;
  const save = document.querySelector<HTMLButtonElement>("#print-save")!;
  const reinforce = form.querySelector<HTMLSelectElement>('[name="reinforce"]')!;
  const smooth = form.querySelector<HTMLSelectElement>('[name="smooth"]')!;
  const hint = document.getElementById("print-hint")!;
  const status = document.getElementById("print-status")!;
  const map = new WallMap();
  let source: File | null = null;
  let timer: number | undefined;
  let request: AbortController | undefined;
  type Preview = Awaited<ReturnType<typeof preparePrint>> & { name: string; wall: number };
  let result: Preview | undefined;
  let undo: { preview: Preview; mask: Uint8Array<ArrayBuffer> } | undefined;

  // Use Moderate for detail recovery unless the user chose a smoothing level.
  let previousMode = reinforce.value;
  let smoothingChosen = false;
  function reset() {
    if (previousMode !== reinforce.value && !smoothingChosen) {
      smooth.value = reinforce.value === "detail" ? "3" : "0";
    }
    previousMode = reinforce.value;
    clearTimeout(timer);
    request?.abort();
    request = undefined;
    result = undefined;
    undo = undefined;
    map.clear();
    save.disabled = true;
    const mesh = file.files?.[0] ?? source;
    document.getElementById("print-source")!.textContent = mesh
      ? "Source · " + mesh.name
      : "Choose a file to begin.";
    hint.textContent =
      reinforce.value === "detail"
        ? "Strengthen thin walls, then recover edges and grooves where the walls allow it. This takes longer and can close small gaps."
        : reinforce.value === "thin"
          ? "Thicken thin grid regions, then adjust the surface where walls still fall short. Small gaps can close."
          : reinforce.value === "on"
            ? "Add one layer everywhere and rescale to height."
            : "";
    hint.hidden = !hint.textContent;
    const supported = current().supported;
    prepare.disabled = !mesh || !supported;
    status.className = supported ? "" : "error";
    status.textContent = supported ? "" : "Connect to a Studio server with print export support.";
  }

  document.getElementById("print-open")!.onclick = () => {
    const { glb, name } = current();
    source = glb ? new File([glb], name + ".glb") : null;
    file.value = "";
    reset();
    dialog.showModal();
  };
  document.getElementById("print-close")!.onclick = () => dialog.close();
  dialog.onclose = () => {
    source = null;
    file.value = "";
    reset();
  };
  form.oninput = (event) => {
    if (event.target === smooth) smoothingChosen = true;
    reset();
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    void run();
  };
  document.getElementById("wall-apply")!.onclick = () => {
    if (result && !undo) void run(result);
  };
  document.getElementById("wall-undo")!.onclick = () => {
    if (!undo) return;
    display(undo.preview, undo.mask);
    undo = undefined;
    map.setRepairState(false, false, "Restored the original preview and selection.");
  };

  // The server accepts one print job at a time. Coalesce slider changes
  // and always retry from the original mesh, never from a previous repair.
  function scheduleRepair() {
    if (!undo || !result) return;
    clearTimeout(timer);
    save.disabled = prepare.disabled = true;
    map.setRepairState(
      true,
      true,
      map.auto.checked ? "Checking nine strengths per region…" : "Checking the new strength…",
    );
    if (request) return;
    timer = window.setTimeout(() => {
      if (undo) void run(undo.preview);
    }, 350);
  }
  map.strength.addEventListener("input", scheduleRepair);

  async function run(base?: Preview) {
    const mesh = file.files?.[0] ?? source;
    if (!mesh || request || (!base && prepare.disabled)) return;
    if (!base) reset();
    const active = (request = new AbortController());
    const data = new FormData(form);
    data.set("mesh", mesh);
    const detail = reinforce.value === "detail";
    if (!detail && smooth.value === "0") data.delete("smooth");
    let strength = map.level;
    const mask = base ? (undo?.mask ?? map.mask()) : undefined;
    const superseded = () => !!base && !!undo && strength !== map.level;
    if (base && mask) {
      data.set("region_strength", strength);
      data.set("region_base", new Blob([base.bytes]), "preview.stl");
      data.set("region_mask", new Blob([mask]), "selection.bin");
      if (!undo)
        map.setRepairState(
          true,
          false,
          strength === "auto"
            ? "Checking nine strengths per region…"
            : "Checking the selected areas at " + strength + "%…",
        );
    }
    prepare.disabled = save.disabled = true;
    if (!base)
      status.textContent = detail
        ? "Rebuilding the surface, strengthening walls and checking fine details…"
        : "Closing gaps and checking wall thickness…";
    try {
      const response = await preparePrint(data, active.signal);
      const s = response.stats;
      if (active.signal.aborted || superseded()) return;
      if (
        (detail && (!s.detail || !s.surface_probes || s.smooth !== Number(smooth.value))) ||
        (reinforce.value === "thin" && s.thin_before === undefined) ||
        (smooth.value !== "0" && s.smooth !== Number(smooth.value))
      ) {
        throw Error("Update the Studio server to use these print settings.");
      }
      if (base && mask) {
        if (
          !response.paths ||
          String(s.region_strength) !== strength ||
          (strength === "auto" && s.strength_counts?.length !== 10) ||
          response.paths.length !== mask.length ||
          s.region_selected !== mask.reduce((a, b) => a + b, 0) ||
          s.region_changed === undefined ||
          s.region_resolved === undefined ||
          s.region_improved === undefined
        )
          throw Error("Update the Studio server to reinforce regions.");
        map.compare(response.bytes, response.paths);
        undo = { preview: base, mask };
        display({ ...response, wall: base.wall, name: base.name.replace(/\.stl$/, "-regions.stl") });
        map.setRepairState(
          false,
          true,
          (s.strength_counts
            ? "Auto per region · " +
              s.strength_counts
                .map((n, i) => (n ? (i ? i * 20 + "% × " + n : n + " skipped") : ""))
                .filter(Boolean)
                .join(", ") +
              ". "
            : "") +
            (s.region_changed
              ? `${s.region_improved} of ${s.region_selected} selected faces improved. ${s.region_resolved} cleared the target. ` +
                `${s.region_changed.toLocaleString()} faces moved, including neighbours.`
              : "No safe improvement at this strength. The STL is unchanged."),
        );
      } else {
        const name =
          mesh.name.replace(/\.[^.]+$/, "") +
          (detail
            ? "-detail"
            : reinforce.value === "thin"
              ? "-thin"
              : reinforce.value === "on"
                ? "-reinforced"
                : "-print") +
          (smooth.value !== "0" ? "-smooth" : "") +
          ".stl";
        display({ ...response, name, wall: Number(data.get("wall_mm")) });
      }
    } catch (e) {
      if (!active.signal.aborted && !superseded()) {
        if (base) {
          if (undo) {
            strength = String(result!.stats.region_strength);
            map.auto.checked = strength === "auto";
            if (!map.auto.checked) map.strength.value = strength;
            map.updateLimit();
          }
          map.setRepairState(false, !!undo, "Kept the previous preview. " + String(e));
        } else {
          status.className = "error";
          status.textContent = String(e);
        }
      }
    } finally {
      if (!active.signal.aborted) {
        request = undefined;
        if (superseded()) scheduleRepair();
        else {
          prepare.disabled = false;
          save.disabled = !result;
        }
      }
    }
  }

  function display(preview: Preview, mask?: Uint8Array) {
    const { stats: s, bytes, paths, wall } = preview;
    const detail = s.detail;
    const coarse = wall < 2 * s.pitch_mm;
    const lines = [
      `${s.triangles.toLocaleString()} triangles · ${s.parts} connected part${s.parts === 1 ? "" : "s"} · ${s.pitch_mm.toFixed(3)} mm per cell`,
    ];
    if (detail) {
      lines.push(
        s.detail_fitted
          ? "Restored surface detail where wall thickness allowed."
          : "Kept the reinforced surface. No detail adjustments passed the checks.",
      );
    } else {
      lines.push(
        `${s.thin.toLocaleString()} of ${s.probes.toLocaleString()} grid wall samples below ${wall} mm.`,
      );
    }
    if (reinforce.value === "thin") {
      lines.splice(
        1,
        0,
        `Before reinforcement · ${s.thin_before!.toLocaleString()} of ${s.probes_before!.toLocaleString()} below target. Added ${s.layers_added} layer${s.layers_added === 1 ? "" : "s"}.`,
      );
    }
    if (s.smooth && !detail) lines.push("Grid measurements come before smoothing.");
    if (s.surface_probes) {
      if (
        reinforce.value === "thin" &&
        s.surface_passes !== undefined &&
        s.surface_thin_before !== undefined
      ) {
        const passes = s.surface_passes;
        lines.push(
          `Surface repair · ${s.surface_thin_before.toLocaleString()} below target before repair. Kept ${passes} pass${passes === 1 ? "" : "es"}.`,
        );
      }
      lines.push(
        `Finished surface · ${s.surface_thin!.toLocaleString()} of ${s.surface_probes.toLocaleString()} inward probes below target.`,
      );
    } else if (s.smooth || reinforce.value === "thin") {
      lines.push("Surface check and repair unavailable for this size or wall target.");
    }
    if (detail && s.detail_thin !== undefined) {
      lines.push(
        `Below ${wall} mm · ${s.detail_thin.toLocaleString()} of ${(9 * s.triangles).toLocaleString()} additional off-centre samples.`,
      );
    }
    const example = s.surface_thin ? s.surface_xyz : s.thin ? s.thin_xyz : null;
    if (example) lines.push("Example XYZ (mm) · " + example.map((x) => x.toFixed(2)).join(", "));
    if (coarse) lines.push("The wall limit spans fewer than two cells. Use a finer grid.");
    if (s.removed) lines.push(`Removed ${s.removed} disconnected part${s.removed === 1 ? "" : "s"}.`);
    if (s.parts > 1) lines.push("Separate parts can move or print unsupported.");
    lines.push("Estimates can miss thin features. Inspect layers and supports in your slicer.");
    if (!paths) lines.push("No heatmap available. Check the grid size, wall target and server version.");
    status.className = coarse || s.thin || s.surface_thin || s.detail_thin || s.parts > 1 ? "warn" : "";
    status.textContent = lines.join("\n");
    result = preview;
    save.disabled = false;
    if (paths && !s.region_selected) {
      try {
        map.show(bytes, paths, wall, s.detail_thin !== undefined, s.pitch_mm, mask);
        dialog.scrollTop = 0;
      } catch {
        map.clear();
        status.textContent += "\nCould not display the heatmap. You can still save the STL.";
      }
    }
  }
  save.onclick = async () => {
    if (!result) return;
    try {
      await saveBytes(result.name, result.bytes);
    } catch (e) {
      status.className = "error";
      status.textContent = String(e);
    }
  };
}
