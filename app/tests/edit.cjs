const { chromium } = require("playwright"),
  fs = require("fs"),
  assert = require("node:assert/strict");
// Run against a local build from the repository root. See app/README.md.
// Only mesh previews and print exports reach the server. Consume multipart jobs in a loopback
// proxy so the browser sends real file bytes without running a model.
const { API = "8080", UI = "1420", CHROME, TMPDIR } = process.env;
const mode = "workflow";
const scratch = TMPDIR || "app/test-output";
fs.mkdirSync(scratch, { recursive: true });
const A = fs.mkdtempSync(require("node:path").join(scratch, "studio-"));
const S = A;
(async () => {
  const seen = [];
  let rejectNextRepair = false;
  const http = require("node:http");
  const proxy = http.createServer(async (req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS");
    if (req.method === "OPTIONS") {
      res.end();
      return;
    }
    const bufs = [];
    for await (const d of req) bufs.push(d);
    const bytes = Buffer.concat(bufs);
    if (req.url === "/print" && rejectNextRepair) {
      rejectNextRepair = false;
      res.writeHead(429, {"Content-Type": "application/json"});
      res.end(JSON.stringify({error:"Print busy"}));
      return;
    }
    if (req.url.startsWith("/jobs")) {
      if (req.method === "POST") {
        const form = await new Response(bytes, {
          headers: { "content-type": req.headers["content-type"] },
        }).formData();
        seen.push(form);
        res.writeHead(202, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ id: "test-" + seen.length, status: "queued" }));
      } else if (req.url.endsWith("/result")) {
        res.writeHead(200, { "Content-Type": "model/gltf-binary" });
        res.end(fs.readFileSync("assets/showcase/knight/knight.glb"));
      } else res.end(JSON.stringify({ status: "done" }));
      return;
    }
    if (!["/print", "/edit/preview", "/health", "/capabilities"].includes(req.url)) {
      res.writeHead(400);
      res.end();
      return;
    }
    const r = await fetch(
      "http://127.0.0.1:" + API + req.url,
      bytes.length
        ? { method: "POST", headers: { "Content-Type": req.headers["content-type"], Accept: req.headers.accept }, body: bytes }
        : {},
    );
    if (r.headers.has("x-print-stats")) {
      res.setHeader("Access-Control-Expose-Headers", "X-Print-Stats");
      res.setHeader("X-Print-Stats", r.headers.get("x-print-stats"));
    }
    res.writeHead(r.status, { "Content-Type": r.headers.get("content-type") });
    res.end(Buffer.from(await r.arrayBuffer()));
  });
  await new Promise((r) => proxy.listen(0, "127.0.0.1", r));
  const port = proxy.address().port;
  const base = "http://127.0.0.1:" + port;
  const browser = await chromium.launch({
    executablePath: CHROME,
    args: [
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--disable-features=Vulkan",
      "--enable-unsafe-swiftshader",
      "--no-first-run",
      "--disable-background-networking",
    ],
    downloadsPath: S,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 820 } });
    const errors = [];
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    page.on("console", (m) => {
      if (m.type() === "error") console.log("console", m.text().slice(0, 200));
    });
    page.on("response", (r) => {
      if (r.status() >= 400) console.log(r.status(), r.url());
    });
    await page.addInitScript(
      (port) => localStorage.setItem("trellis.config", JSON.stringify({ port: +port })),
      port,
    );
    await page.goto("http://127.0.0.1:" + UI);
    await page.waitForFunction(() => document.querySelector("#server-label").textContent === "ready");
    const loc = (x) => page.locator("#" + x),
      click = (x) => loc(x).click(),
      file = (x, f) => loc(x).setInputFiles(f),
      fill = (x, v) => loc(x).fill(String(v)),
      select = (x, v) => loc(x).selectOption(String(v));

    const status = async () =>
      console.log(
        "selection",
        await loc("edit-count").innerText(),
        "error",
        await loc("edit-message").innerText(),
      );
    const tool = (t) => page.locator('[data-tool="' + t + '"]').click();
    const paint = async (x, y) => {
      const box = await loc("edit-canvas").boundingBox();
      await page.mouse.click(
        box.x + box.width / 2 + x * 0.9 * Math.min(box.width, box.height),
        box.y + box.height / 2 - y * 0.9 * Math.min(box.width, box.height),
      );
      await page.waitForTimeout(120);
    };
    await select("ctl-model", "edit");
    await file("file-input", "assets/showcase/golem/golem.png");
    await file("edit-mesh", "assets/showcase/knight/knight.glb");
    await page.waitForFunction(
      () => !document.querySelector("#edit-loading").textContent.includes("Loading"),
    );
    await status();
    assert.equal(await loc("edit-message").innerText(), "");
    await tool("isolate");
    await paint(0, 0.29);
    await status();
    assert.equal(await loc("edit-side").inputValue(), "paint");
    const save = async (name) => {
      const d = page.waitForEvent("download");
      await click("edit-save-mask");
      await (await d).saveAs(A + "/" + name + ".mask");
      return fs.readFileSync(A + "/" + name + ".mask");
    };
    const mask = await save(mode);
    console.log(
      "mask",
      mask.length,
      mask.reduce((x, y) => x + y, 0),
    );
    assert.equal(mask.length, 96 ** 3);
    assert.equal(mask[48 + 96 * (76 + 96 * 48)], 1);
    // The entire blade above the cut lies forward of the helmet.
    assert(!mask.slice(96 * 96 * 60).includes(1));
    await select("ctl-res", "512");
    await select("ctl-bg", "threshold");
    await fill("edit-steps", 6);
    await loc("edit-context").locator("summary").click();
    await file("edit-source", "assets/showcase/knight/knight.png");
    await file("edit-ss", {
      name: "knight.ssc",
      mimeType: "application/octet-stream",
      buffer: Buffer.alloc(131072),
    });
    await loc("edit-export").locator("summary").click();
    await fill("edit-atlas", 512);
    await fill("edit-faces", 20000);
    await select("ctl-tex-res", 512);
    await status();
    assert(await loc("generate-btn").isEnabled());

    const download = async () => await save("roundtrip");
    await click("edit-clear");
    assert(await loc("generate-btn").isDisabled());
    await tool("add");
    await paint(0, 0.29);
    const dot = await download();
    assert(dot.includes(1));
    assert(dot.reduce((a, b) => a + b, 0) < 2000);
    await tool("erase");
    await paint(0, 0.29);
    assert(await loc("generate-btn").isDisabled());
    await click("edit-undo");
    assert((await download()).equals(dot));
    await file("edit-mask-file", A + "/" + mode + ".mask");
    await page.waitForTimeout(300);
    assert((await download()).equals(mask));
    console.log("PASS brush, erase, undo, mask roundtrip");
    await select("edit-side", "box");
    await fill("edit-box", "0,0,0,0,0,0");
    await loc("edit-box").blur();
    assert(await loc("generate-btn").isDisabled());
    await fill("edit-box", "-0.1,0.2,-0.1,0.1,0.49,0.1");
    await loc("edit-box").blur();
    assert(await loc("generate-btn").isEnabled());
    for (const name of ["top", "bottom", "left", "right", "back", "front"]) {
      await select("edit-side", name);
      assert(await loc("generate-btn").isEnabled());
    }
    await select("edit-side", "paint");
    await file("edit-mask-file", A + "/" + mode + ".mask");
    await page.waitForTimeout(300);
    assert((await download()).equals(mask));
    console.log("PASS box validation, named sides");
    const cors = { "access-control-allow-origin": "*" };
    const generate = async () => {
      const before = seen.length;
      const r = page.waitForResponse((r) => r.url().endsWith("/result"));
      await click("generate-btn");
      await r;
      await page.waitForSelector("#progress.hidden", { state: "attached", timeout: 45000 });
      assert.equal(seen.length, before + 1);
      return seen.at(-1);
    };
    const checkOutput = async (value) => {
      const done = page.waitForResponse((r) => r.url().endsWith("/edit/preview"));
      await select("edit-output", value);
      assert.equal((await done).status(), 200);
      await page.waitForSelector("#generate-btn:enabled");
    };
    const form = await generate();
    assert.equal(form.get("task"), "edit");
    assert.equal(form.get("edit_local_texture"), "on");
    assert(Buffer.from(await form.get("edit_mask").arrayBuffer()).equals(mask));
    assert.equal(form.get("edit_source_ss").size, 131072);
    assert.equal(form.get("atlas"), "512");
    assert.equal(form.get("steps"), "6");
    assert.equal(form.get("edit_no_kv"), null);

    console.log("PASS local texture request and job result");
    await page.reload();
    let releasePreview;
    const holdPreview = new Promise((resolve) => { releasePreview = resolve; });
    await page.route(base + "/edit/preview", async (route) => {
      await holdPreview;
      await route.continue();
    }, { times: 1 });
    await page.locator(".gitem").first().click();
    await page.waitForSelector("#edit-preview:enabled");
    await click("edit-preview");
    releasePreview();
    await page.waitForSelector("#generate-btn:enabled");
    assert((await download()).equals(mask));
    assert.equal(await loc("edit-steps").inputValue(), "6");
    assert.equal(await loc("edit-ss-name").innerText(), "knight.ssc");
    console.log("PASS gallery reload restores mesh, mask, steps and guide");
    await checkOutput("splice");
    assert.match(await loc("edit-help").innerText(), /Repairs the new part only/);
    const joined = await generate();
    assert.equal(joined.get("edit_splice"), "on");
    assert.equal(joined.get("edit_local_texture"), null);
    assert.equal(joined.get("normal_map"), "off");
    assert.equal(joined.get("webp"), "off");
    assert.equal(joined.get("atlas"), "512");
    assert(Buffer.from(await joined.get("edit_mask").arrayBuffer()).equals(mask));
    console.log("PASS exact replacement with painted mask");
    await checkOutput("preserve");
    await select("ctl-res", 1536);
    await loc("edit-kv").uncheck();
    const preserved = await generate();
    assert.equal(preserved.get("edit_preserve"), "on");
    assert.equal(preserved.get("resolution"), "1536");
    assert.equal(preserved.get("edit_no_kv"), "on");
    assert.equal(preserved.get("edit_blend"), "0");
    for (const x of ["edit_local_texture", "atlas", "faces", "tex_res", "webp", "normal_map"])
      assert(!preserved.has(x));
    await checkOutput("clay");
    await click("edit-clear-source");
    await select("ctl-res", 1024);
    await select("edit-side", "right");
    const clay = await generate();
    assert.equal(clay.get("texture"), "off");
    assert(!clay.has("edit_source_image"));
    assert(!clay.has("edit_mask"));
    assert.equal(clay.get("edit_region"), "right:0.25");
    assert(!clay.has("edit_source_ss"));
    await checkOutput("global");
    await file("view-input", "assets/showcase/golem/golem.png");
    const global = await generate();
    assert.equal(global.getAll("image").length, 2);
    assert(global.has("azimuths"));
    assert.equal(global.get("texture"), "on");
    assert(!global.has("edit_local_texture"));
    console.log("PASS preserve, inversion without attention, clay and multiview global forms");
    await click("print-open");
    assert.match(await loc("print-source").innerText(), /golem.glb/);
    await click("print-prepare");
    await page.waitForSelector("#print-save:enabled");
    assert.match(await loc("print-status").innerText(), /wall samples/);
    assert(await loc("wall-map").isVisible());
    assert.match(await loc("wall-summary").innerText(), /1 sample per face/);
    const stlDownload = page.waitForEvent("download");
    await click("print-save");
    const stl = await stlDownload;
    assert.equal(stl.suggestedFilename(), "golem-print.stl");
    const data = fs.readFileSync(await stl.path());
    assert.equal(data.length, 84 + 50 * data.readUInt32LE(80));
    await page.locator('[name="height_mm"]').fill("90");
    assert(await loc("print-save").isDisabled());
    await page.locator('[name="reinforce"]').selectOption("on");
    await click("print-prepare");
    await page.waitForSelector("#print-save:enabled");
    await page.locator('[name="smooth"]').selectOption("3");
    assert(await loc("print-save").isDisabled());
    await page.locator('[name="reinforce"]').selectOption("thin");
    await file("print-file", "assets/showcase/knight/knight.glb");
    await click("print-prepare");
    await page.waitForSelector("#print-save:enabled");
    assert.match(await loc("print-source").innerText(), /knight.glb/);
    assert.match(await loc("print-status").innerText(), /Before reinforcement/);
    assert.match(await loc("print-status").innerText(), /before smoothing/);
    assert.match(await loc("print-status").innerText(), /Surface repair .*Kept [123] pass/);
    assert.match(await loc("print-status").innerText(), /Finished surface/);
    const smoothDownload = page.waitForEvent("download");
    await click("print-save");
    assert.equal((await smoothDownload).suggestedFilename(), "knight-thin-smooth.stl");
    await page.locator('[name="reinforce"]').selectOption("detail");
    assert(await loc("print-save").isDisabled());
    await page.locator('[name="grid"]').selectOption("128");
    await click("print-prepare");
    await page.waitForSelector("#print-save:enabled", { timeout: 90000 });
    const details = await loc("print-status").innerText();
    assert.match(details, /Restored surface detail/);
    assert.match(details, /off-centre samples/);
    assert.doesNotMatch(details, /grid wall samples/);
    const detailDownload = page.waitForEvent("download");
    await click("print-save");
    const detail = await detailDownload;
    assert.equal(detail.suggestedFilename(), "knight-detail-smooth.stl");
    const detailBytes = fs.readFileSync(await detail.path());
    assert.equal(detailBytes.length, 84 + 50 * detailBytes.readUInt32LE(80));
    assert.match(await loc("wall-summary").innerText(), /10 samples per face/);
    const canvas = loc("wall-canvas");
    const pixels = () => canvas.evaluate(c => c.toDataURL());
    const painted = () => page.evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    await painted();
    const full = await pixels();
    await click("wall-pins");
    await painted();
    assert.notEqual(await pixels(), full);
    await click("wall-pins");
    await click("wall-first");
    await page.waitForFunction(() => document.getElementById("wall-focus").textContent.startsWith("1 /"));
    const focus = await pixels();
    assert.notEqual(focus, full);
    await click("wall-cut");
    await painted();
    assert.notEqual(await pixels(), focus);
    await click("wall-next");
    await page.waitForFunction(() => document.getElementById("wall-focus").textContent.startsWith("2 /"));
    await click("wall-prev");
    await page.waitForFunction(() => document.getElementById("wall-focus").textContent.startsWith("1 /"));
    await click("wall-reset");
    await page.waitForFunction(() => document.getElementById("wall-focus").textContent.startsWith("Minimum"));
    assert(await loc("wall-cut").isDisabled());
    await click("wall-colors");
    await painted();
    assert.notEqual(await pixels(), full);
    assert(await loc("print-save").isEnabled());
    await click("wall-colors");
    assert(await loc("wall-apply").isDisabled());
    await click("wall-largest");
    assert.match(await loc("wall-area").innerText(), /^1 \/ .*mm²$/);
    await click("wall-select");
    await click("wall-region-next");
    await click("wall-select");
    assert.match(await loc("wall-selection").innerText(), /^2 selected/);
    await click("wall-region-prev");
    await click("wall-select");
    assert.match(await loc("wall-selection").innerText(), /^1 selected/);
    await click("wall-clear");
    await click("wall-reset");
    await click("wall-ten");
    const chosen = await loc("wall-selection").innerText();
    assert.match(chosen, /^10 selected/);
    if (process.env.PRINT_SCREENSHOT) await loc("print-dialog").screenshot({ path: process.env.PRINT_SCREENSHOT });
    await click("wall-apply");
    await page.waitForSelector("#wall-undo:visible", {timeout: 90000});
    assert.match(await loc("wall-message").innerText(), /selected faces improved/);
    const regionalDownload = page.waitForEvent("download");
    await click("print-save");
    const changed = await regionalDownload;
    assert.equal(changed.suggestedFilename(), "knight-detail-smooth-regions.stl");
    const repaired = fs.readFileSync(await changed.path());
    assert.equal(repaired.length, detailBytes.length);
    assert(!repaired.equals(detailBytes));
    const slider = loc("wall-strength");
    assert.equal(await slider.inputValue(), "100");
    assert.match(await loc("wall-delta").innerText(), /flagged · Peak/);
    const afterCount = await loc("wall-summary").innerText();
    await click("wall-before");
    assert.equal(await loc("wall-before").getAttribute("aria-pressed"), "true");
    await click("wall-after");
    assert.equal(await loc("wall-summary").innerText(), afterCount);
    await click("wall-motion");
    await click("wall-first");
    await painted();
    assert.match(await loc("wall-summary").innerText(), /faces moved/);
    assert.match(await loc("wall-focus").innerText(), /mm moved/);
    const peek = await pixels();
    await click("wall-before");
    await painted();
    assert.notEqual(await pixels(), peek);
    await click("wall-motion");
    await painted();
    assert.equal(await pixels(), peek);
    const checkPeak = async bytes => {
      let peak = 0;
      for (let i=84; i<bytes.length; i+=50) for (let j=i+12; j<i+48; j+=12) {
        const d = k => bytes.readFloatLE(j+k) - detailBytes.readFloatLE(j+k);
        peak = Math.max(peak, Math.hypot(d(0),d(4),d(8)));
      }
      assert((await loc("wall-delta").innerText()).includes("Peak " + peak.toFixed(3) + " mm"));
    };
    await checkPeak(repaired);
    const strength = value => slider.evaluate((e, n) => {
      e.value = n;
      e.dispatchEvent(new Event("input"));
    }, value);
    const firstRepair = page.waitForRequest(r => r.url().endsWith("/print") && r.method() === "POST");
    await strength("20");
    assert(await loc("print-save").isDisabled());
    await firstRepair;
    await strength("140");
    await strength("180");
    await page.waitForSelector("#print-save:enabled", {timeout: 90000});
    assert.equal(await slider.inputValue(), "180");
    assert.match(await loc("wall-limit").innerText(), /^180%/);
    assert.equal(await loc("wall-motion").getAttribute("aria-pressed"), "true");
    await click("wall-before");
    const finalDownload = page.waitForEvent("download");
    await click("print-save");
    const stronger = fs.readFileSync(await (await finalDownload).path());
    assert(!stronger.equals(repaired));
    await checkPeak(stronger);
    await click("wall-motion");
    if (process.env.PRINT_SCREENSHOT) await loc("print-dialog").screenshot({path: process.env.PRINT_SCREENSHOT + ".motion.png"});
    await click("wall-default");
    await page.waitForSelector("#print-save:enabled", {timeout: 90000});
    const resetDownload = page.waitForEvent("download");
    await click("print-save");
    assert(fs.readFileSync(await (await resetDownload).path()).equals(repaired));
    rejectNextRepair = true;
    await strength("60");
    await page.waitForSelector("#print-save:enabled");
    assert.equal(await slider.inputValue(), "100");
    assert.match(await loc("wall-message").innerText(), /Kept the previous preview/);
    await checkPeak(repaired);
    console.log("PASS strength changes during repair, same-camera comparison, measured shift and reset");
    await click("wall-auto");
    assert(await slider.isDisabled());
    assert(await loc("print-save").isDisabled());
    await page.waitForSelector("#print-save:enabled", {timeout: 90000});
    assert.match(await loc("wall-message").innerText(), /Auto per region/);
    const autoDownload = page.waitForEvent("download");
    await click("print-save");
    await checkPeak(fs.readFileSync(await (await autoDownload).path()));
    assert.equal(await loc("wall-motion").getAttribute("aria-pressed"), "true");
    rejectNextRepair = true;
    await click("wall-auto");
    await page.waitForSelector("#print-save:enabled");
    assert(await loc("wall-auto").isChecked());
    assert(await slider.isDisabled());
    console.log("PASS automatic strengths, movement, download and failed manual retry");
    await click("wall-undo");
    assert(await loc("wall-compare").isHidden());
    assert.equal(await loc("wall-selection").innerText(), chosen);
    const undoDownload = page.waitForEvent("download");
    await click("print-save");
    assert(fs.readFileSync(await (await undoDownload).path()).equals(detailBytes));
    console.log("PASS multi-region selection, repair, download and exact undo");
    await page.locator('[name="wall_mm"]').fill("1.8");
    assert(await loc("wall-map").isHidden());
    assert(await loc("print-save").isDisabled());
    await click("print-close");
    assert(await loc("save-glb").isEnabled());
    console.log("PASS print from viewer, wall report, STL download and stale setting invalidation");
    await click("edit-current");
    await page.waitForSelector("#generate-btn:enabled");
    assert.equal(await loc("edit-name").innerText(), "golem.glb");
    assert.equal(await loc("edit-source-name").innerText(), "golem.png");
    await select("ctl-model", "trellis");
    const plain = await generate();
    assert(!plain.has("task"));
    assert(!plain.has("mesh"));
    assert(!plain.has("edit_region"));
    console.log("PASS edit gallery model, standard generate");
    await page.route(base + "/capabilities", (r) => r.fulfill({ headers: cors, json: { multiview: true } }));
    await page.reload();
    await page.waitForFunction(() => document.querySelector("#server-label").textContent === "ready");
    await select("ctl-model", "edit");
    assert.match(await loc("edit-message").innerText(), /updated/);
    assert(await loc("generate-btn").isDisabled());
    await click("print-open");
    assert(await loc("print-prepare").isDisabled());
    assert.match(await loc("print-status").innerText(), /server/);
    await click("print-close");
    console.log("PASS incompatible server does not silently generate");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    proxy.closeAllConnections();
    proxy.close();
    fs.rmSync(A, { recursive: true, force: true });
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
