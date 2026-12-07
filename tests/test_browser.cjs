const assert = require("node:assert/strict");
const {spawn, spawnSync} = require("node:child_process");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const {test} = require("node:test");

const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

async function eventually(callback) {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    const result = await callback();
    if (result) return result;
    await sleep(50);
  }
  throw new Error("Browser test timed out waiting for application state");
}

test("annotation, review, export, training and workbench efficiency workflows", {timeout:120000}, async context => {
  const root = path.resolve(__dirname, "..");
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "labelpilot-browser-test-"));
  const images = path.join(home, "images");
  const profile = path.join(home, "chrome");
  const python = process.env.LABELPILOT_PYTHON || "python";
  const chrome = process.env.LABELPILOT_CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
  fs.mkdirSync(images);
  fs.mkdirSync(profile);
  const modelFolder = path.join(home, "模型目录");
  const weightFolder = path.join(modelFolder, "run", "weights");
  fs.mkdirSync(weightFolder, {recursive:true});
  const firstModel = path.join(modelFolder, "best.pt");
  const secondModel = path.join(weightFolder, "final.pt");
  fs.writeFileSync(firstModel, "test fixture; browsing must not deserialize weights");
  fs.writeFileSync(secondModel, "nested test fixture; do not execute");
  fs.writeFileSync(path.join(modelFolder, "ignore.json"), "not a model");
  const fixture = spawnSync(python, ["-c", "from PIL import Image; import sys; from pathlib import Path; [Image.new('RGB',(640,480),color).save(Path(sys.argv[1])/f'image_{index}.png') for index,color in enumerate(('#555577','#555578','#555579','#555579'))]", images], {windowsHide:true, encoding:"utf8"});
  assert.equal(fixture.status, 0, fixture.stderr || fixture.error?.message);
  const selectionHome = fs.mkdtempSync(path.join(os.tmpdir(), "labelpilot-image-selection-"));
  const selectionFolder = path.join(selectionHome, "待标注图片");
  fs.cpSync(images, selectionFolder, {recursive:true});
  fs.mkdirSync(path.join(selectionFolder, "子目录"));
  fs.copyFileSync(path.join(images,"image_0.png"), path.join(selectionFolder,"子目录","嵌套.PNG"));
  fs.writeFileSync(path.join(selectionFolder,"ignore.txt"), "not an image");
  const efficiencyFrames = path.join(selectionHome, "连续帧");
  fs.mkdirSync(efficiencyFrames);
  const efficiencyFixture = spawnSync(python, ["-c", `
from PIL import Image, ImageDraw
from pathlib import Path
import sys
directory = Path(sys.argv[1])
for index in range(6):
    image = Image.new("RGB", (320, 220), "#13202f" if index < 4 else "#5c2178")
    x = 35 + min(index, 4)*22
    ImageDraw.Draw(image).rectangle((x, 50, x+79, 116), fill="#edc13b")
    image.save(directory / f"part_{index:03}.png", "PNG" if index < 5 else "JPEG")
`, efficiencyFrames], {windowsHide:true, encoding:"utf8"});
  assert.equal(efficiencyFixture.status, 0, efficiencyFixture.stderr || efficiencyFixture.error?.message);
  const manifestPath = path.join(home, "capture-manifest.json");
  fs.writeFileSync(manifestPath, JSON.stringify({tasks:["capture-a", "capture-a", "capture-b", "capture-c"].map((group, index) => ({
    package_image:`image_${index}.png`, source_group:group
  }))}));
  fs.writeFileSync(path.join(home, "projects.json"), JSON.stringify([{id:"test", name:"Browser test", image_root:images,
    classes:["class_a", "class_b"], model_path:firstModel, manifest_path:manifestPath}]));
  const listener = net.createServer();
  await new Promise(resolve => listener.listen(0, "127.0.0.1", resolve));
  const port = listener.address().port;
  await new Promise(resolve => listener.close(resolve));
  const url = `http://127.0.0.1:${port}`;
  const serverCode = `
import sys
import uvicorn
from fastapi.responses import HTMLResponse, Response
from labelpilot import evaluation
from labelpilot.blindsets import read_snapshot, verified_manifest
from labelpilot.comparison_details import record_frame, write_details
from labelpilot.evaluation_worker import frozen_frames
from labelpilot.server import create_app
from labelpilot.store import atomic_json, read_json
from labelpilot import export_jobs, exporting
import time

original_export_writer = export_jobs.write_members
def export_progress_fixture(*args, **kwargs):
    report = kwargs["progress"]
    def progress(completed, total, image):
        report(completed, total, image)
        time.sleep(.3)
    return original_export_writer(*args, **{**kwargs, "progress": progress})
export_jobs.write_members = export_progress_fixture

def comparison_fixture(run, stop, module, directory, copies):
    snapshot = read_snapshot(directory)
    manifest = verified_manifest(directory, snapshot)
    setup = read_json(run / "compare.json")
    frames = frozen_frames(directory, snapshot, manifest)
    negative = next(i for i, (_, _, labels, _) in enumerate(frames) if not labels)
    results = {}
    with write_details(run) as detail:
        for role in ("old", "new"):
            counts = {name: dict.fromkeys(("ground_truth", "matched", "missed", "false_positives"), 0)
                      for name in manifest["classes"]}
            for i, (_, item, labels, size) in enumerate(frames):
                raw = [(name, .85, box) for name, box in labels if (name == "class_a") == (role == "old")]
                if role == "old" and i == negative:
                    raw.append(("class_b", .65, (10, 10, 100, 100)))
                predictions = evaluation.count_detections(counts, labels, raw, .5)
                record_frame(detail, role, i, item, labels, size, predictions)
            for row in counts.values():
                row["recall"] = row["matched"] / row["ground_truth"] if row["ground_truth"] else None
            results[role] = counts
    rows = [{"name": name, "old": results["old"][name], "new": results["new"][name]} for name in manifest["classes"]]
    atomic_json(run / "report.json", {"snapshot": snapshot, "classes": rows, "has_details": True, **setup})

evaluation.has_training_dependencies = lambda: True
evaluation.run_local_worker = comparison_fixture
app = create_app()
app.state.slow_preview = False
original_export_prepare = exporting.prepare_export
def slow_preview_fixture(*args, **kwargs):
    if app.state.slow_preview and kwargs.get("progress"):
        for index in range(50):
            kwargs["checkpoint"]()
            kwargs["progress"]("核验历史图片与增强文件", index, 50, "slow-preview-fixture")
            time.sleep(.1)
    return original_export_prepare(*args, **kwargs)
exporting.prepare_export = slow_preview_fixture
@app.post("/__preview-delay")
def preview_delay(payload: dict):
    app.state.slow_preview = payload["enabled"]
    return {"enabled": app.state.slow_preview}

def audit_prediction_fixture(project_id, item_id, options, **kwargs):
    current = app.state.store.detail(project_id, item_id)
    shapes = current["document"]["shapes"]
    predictions = [{**shapes[0], "label": "another", "score": .92}] if current["item"]["photo_id"] == "part_002" and shapes else []
    return {"base_version": current["version"], "image_sha256": current["image_sha256"], "shapes": predictions,
            "provenance": {"confidence": options["confidence"]}}

app.state.inference.predict = audit_prediction_fixture
@app.middleware("http")
async def legacy_assets(request, call_next):
    if request.url.path == "/__legacy_cache_test":
        return HTMLResponse('<link rel="stylesheet" href="/static/style.css"><script src="/static/app.js" defer></script><body>Legacy assets</body>', headers={"Cache-Control": "no-store"})
    if not request.url.query and request.url.path in ("/static/app.js", "/static/style.css"):
        script = request.url.path.endswith(".js")
        return Response("window.legacyAssetLoaded=true;" if script else "body{--legacy-style-loaded:1}",
                        media_type="application/javascript" if script else "text/css",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
    return await call_next(request)
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
`;
  const server = spawn(python, ["-c", serverCode, String(port)], {
    cwd:root, windowsHide:true, env:{...process.env, LABELPILOT_HOME:home, YOLO_CONFIG_DIR:path.join(home,"ultralytics"), MPLCONFIGDIR:path.join(home,"matplotlib")}, stdio:"ignore"
  });
  let browser;
  let socket;
  let cdp;
  const errors = [];
  try {
    await eventually(async () => {try {return (await fetch(`${url}/api/health`)).ok;} catch {return false;}});
    browser = spawn(chrome, ["--headless=new", "--disable-gpu", "--disable-extensions", "--disable-component-update", "--disable-background-networking", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--window-size=1600,1000", `${url}/__legacy_cache_test`], {windowsHide:true, stdio:"ignore"});
    const activePort = path.join(profile, "DevToolsActivePort");
    await eventually(() => fs.existsSync(activePort));
    const debugPort = fs.readFileSync(activePort, "utf8").split("\n")[0];
    const targets = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
    socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {socket.onopen=resolve; socket.onerror=reject;});
    let sequence = 0;
    const thumbnailRequests = [];
    const downloadEvents = [];
    let labelFileChooser = null;
    let acceptLabelDeletion = false;
    let lastLabelDeletionPrompt = "";
    const pending = new Map();
    cdp = (method, params={}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      const timeout = setTimeout(() => {pending.delete(id); reject(new Error(`CDP timeout: ${method}`));}, 7000);
      pending.set(id, {resolve, reject, timeout});
      socket.send(JSON.stringify({id, method, params}));
    });
    socket.onmessage = message => {
      const data = JSON.parse(message.data);
      const request = pending.get(data.id);
      if (request) {
        clearTimeout(request.timeout);
        pending.delete(data.id);
        data.error ? request.reject(new Error(JSON.stringify(data.error))) : request.resolve(data.result);
      }
      if (data.method === "Runtime.exceptionThrown") errors.push(data.params);
      if (data.method === "Browser.downloadWillBegin") downloadEvents.push(data.params);
      if (data.method === "Network.requestWillBeSent" && data.params.request.url.includes("thumbnail=true")) thumbnailRequests.push(data.params.request.url);
      if (data.method === "Page.fileChooserOpened") labelFileChooser = data.params;
      if (data.method === "Page.javascriptDialogOpening") {
        const deleting = data.params.type === "confirm" && data.params.message.startsWith("确认删除标签");
        if (deleting) lastLabelDeletionPrompt = data.params.message;
        cdp("Page.handleJavaScriptDialog", {accept:deleting && acceptLabelDeletion});
      }
    };
    const evaluate = async expression => {
      const output = await cdp("Runtime.evaluate", {expression, awaitPromise:true, returnByValue:true});
      assert.equal(output.exceptionDetails, undefined, JSON.stringify(output.exceptionDetails));
      return output.result.value;
    };
    const check = async (expression, message) => {assert.equal(await evaluate(expression), true, message); context.diagnostic(message);};
    const waitFor = async expression => {
      try {return await eventually(() => evaluate(expression));}
      catch (error) {throw new Error(`${error.message}: ${expression}\n${JSON.stringify(await evaluate('({picker:element("labelPicker").open,error:element("pickerLabelError").textContent,input:element("pickerLabelInput").value,busy:state.busy,saving:state.labelPickerSaving})'))}`);}
    };
    const press = async (key, code, options={}) => {
      const windowsVirtualKeyCode = {Escape:27, Enter:13, Tab:9}[key] || key.toUpperCase().charCodeAt(0);
      await cdp("Input.dispatchKeyEvent", {type:"keyDown", key, code, windowsVirtualKeyCode, ...(key === "Enter" ? {text:"\r"} : {}), ...options});
      await cdp("Input.dispatchKeyEvent", {type:"keyUp", key, code, windowsVirtualKeyCode});
    };
    const mouseClick = async position => {
      await cdp("Input.dispatchMouseEvent", {type:"mousePressed", button:"left", clickCount:1, ...position});
      await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", button:"left", clickCount:1, ...position});
    };
    const click = async selector => mouseClick(await evaluate(`(()=>{const node=document.querySelector(${JSON.stringify(selector)});node.scrollIntoView({block:"center"});const rect=node.getBoundingClientRect();return {x:rect.x+rect.width/2,y:rect.y+rect.height/2};})()`));
    const point = coordinates => evaluate(`(()=>{const position=screenPoint(${JSON.stringify(coordinates)});const rect=canvas.getBoundingClientRect();return {x:rect.left+position[0],y:rect.top+position[1]};})()`);
    const checkCrosshair = async (position, message) => check(`(()=>{
      const guide=element("canvasCrosshair"),rect=guide.getBoundingClientRect(),bounds=canvas.getBoundingClientRect();
      const horizontal=getComputedStyle(guide,"::before"),vertical=getComputedStyle(guide,"::after");
      return !guide.hidden && Math.abs(rect.left-bounds.left)<1 && Math.abs(rect.top-bounds.top)<1 &&
        Math.abs(rect.right-bounds.right)<1 && Math.abs(rect.bottom-bounds.bottom)<1 &&
        horizontal.borderTopStyle==="dashed" && vertical.borderLeftStyle==="dashed" &&
        Math.abs(parseFloat(horizontal.left))<1 && Math.abs(parseFloat(horizontal.width)-bounds.width)<1 &&
        Math.abs(parseFloat(vertical.top))<1 && Math.abs(parseFloat(vertical.height)-bounds.height)<1 &&
        Math.abs(rect.top+parseFloat(horizontal.top)-${position.y})<1 &&
        Math.abs(rect.left+parseFloat(vertical.left)-${position.x})<1 &&
        getComputedStyle(guide).pointerEvents==="none" && document.elementFromPoint(${position.x},${position.y})===canvas;
    })()`, message);
    const box = async (start=[100,100], end=[350,300]) => {
      await press("r", "KeyR");
      await mouseClick(await point(start));
      const endPosition = await point(end);
      await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...endPosition});
      await mouseClick(endPosition);
      await waitFor('element("labelPicker").open');
    };
    await cdp("Page.enable");
    await cdp("Runtime.enable");
    await cdp("Network.enable");
    await eventually(()=>evaluate('window.legacyAssetLoaded===true && getComputedStyle(document.body).getPropertyValue("--legacy-style-loaded").trim()==="1"'));
    context.diagnostic("Browser starts with long-lived cached legacy JavaScript and CSS on the same origin");
    await cdp("Page.navigate", {url});
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:1, mobile:false});
    await waitFor('typeof state!=="undefined" && state.current && !state.busy');
    await evaluate('element("autoDraft").checked=false; element("autoDraft").dispatchEvent(new Event("change"));');
    if (process.env.LABELPILOT_YOLO_CROSS_CHECK_ONLY === "1") {
      const targetDirectory = path.join(home, "cross-target");
      const incomingDirectory = path.join(selectionHome, "cross-incoming");
      fs.mkdirSync(targetDirectory);
      fs.mkdirSync(incomingDirectory);
      fs.copyFileSync(path.join(images, "image_0.png"), path.join(incomingDirectory, "shared.png"));
      fs.copyFileSync(path.join(images, "image_2.png"), path.join(incomingDirectory, "added.png"));
      await evaluate(`(async()=>{
        window.crossSave=async(project,item,label)=>{
          const route="/api/projects/"+project+"/items/"+item;
          const current=await api(route);
          current.document.shapes=[{label,shape_type:"rectangle",points:[[10,10],[80,35]],attributes:{occlusion:"partial"}}];
          return api(route,"PUT",{...current,expected_version:current.version,status:"reviewed"});
        };
        for(const item of state.items.filter(item=>["image_0","image_1"].includes(item.photo_id)))await crossSave("test",item.id,"class_a");
        const options={format:"yolo",output_task:"detect",destination:${JSON.stringify(targetDirectory)},split:{train:100,val:0,test:0,unit:"image",seed:42}};
        const preview=await api("/api/projects/test/export/preview","POST",options);
        window.crossInitial=await api("/api/projects/test/export","POST",{...options,preview_token:preview.preview_token});
      })()`);
      await waitFor('(async()=>{window.crossInitial=await api("/api/projects/test/export/jobs/"+crossInitial.id);return crossInitial.status==="completed";})()');
      const target = await evaluate("crossInitial.result.directory");
      const retained = new Map();
      const initialManifest = JSON.parse(fs.readFileSync(path.join(target, "export_manifest.json"), "utf8"));
      for (const entry of initialManifest.items) {
        for (const name of Object.keys(entry.files)) retained.set(name, fs.readFileSync(path.join(target, name)));
      }
      await evaluate(`(async()=>{
        const project=await api("/api/projects","POST",{name:"Cross-project browser",task_type:"detect",image_root:${JSON.stringify(incomingDirectory)},classes:["new_target","class_a","class_b"]});
        state.projects.push(project);element("projectSelect").add(new Option(project.name,project.id));
        await selectProject(project.id);
        for(const item of state.items)await crossSave(project.id,item.id,item.photo_id==="shared"?"class_a":"new_target");
      })()`);
      await click("#exportButton");
      await waitFor('element("exportDialog").open && exportAugmentation.loaded');
      await check('element("exportMergeProjects").disabled', "Cross-project export remains opt-in and requires incremental mode");
      await click("#exportIncremental");
      await check('!element("exportMergeProjects").disabled && element("exportFormat").value==="yolo" && element("exportOutputTask").value==="detect"', "YOLO detection enables the real cross-project checkbox");
      await click("#includeImages");
      await click("#exportMergeProjects");
      await check('element("includeImages").checked && element("includeImages").disabled && element("reviewedOnly").checked && element("reviewedOnly").disabled && element("exportUpdateAugmentation").disabled', "Cross-project merge enforces reviewed sources, image copies and inherited augmentation");
      for (const [control, unsupported, supported] of [["exportOutputTask", "segment", "detect"], ["exportFormat", "labelme", "yolo"]]) {
        await evaluate(`element(${JSON.stringify(control)}).value=${JSON.stringify(unsupported)};element(${JSON.stringify(control)}).dispatchEvent(new Event("input",{bubbles:true}));`);
        await check('element("exportMergeProjects").disabled && !element("exportMergeProjects").checked && !element("includeImages").disabled', "Unsupported export settings clear cross-project opt-in and restore image controls");
        await evaluate(`element(${JSON.stringify(control)}).value=${JSON.stringify(supported)};element(${JSON.stringify(control)}).dispatchEvent(new Event("input",{bubbles:true}));`);
        await click("#exportMergeProjects");
      }
      await evaluate('window.crossPickerApi=api;api=async(route,method,body)=>route==="/api/exports/select"?{cancelled:false,directory:'+JSON.stringify(target)+'}:crossPickerApi(route,method,body);');
      await click("#chooseExportFolder");
      await waitFor('exportPreview.plan?.data.incremental?.cross_project && exportPreview.plan.data.incremental.added===1 && !element("createExport").disabled');
      await check('exportPreview.plan.data.incremental.deduplicated===1 && exportPreview.plan.data.incremental.settings_preserved', "Real preflight reports one new image, one deduplicated source and preserved target rules");
      await evaluate('window.crossOriginalConfirm=window.confirm;window.crossConfirmations=[];window.confirm=message=>{crossConfirmations.push(message);return true;};');
      await click("#createExport");
      await waitFor('!exportPreview.running && exportPreview.job?.result?.original_images===3 && element("exportProgress").value===100');
      await check('crossConfirmations.some(message=>message.includes("另一个项目")) && exportPreview.job.result.integrity_check.passed && exportPreview.job.result.directory===crossInitial.result.directory', "Confirmed cross-project merge completes in the existing root with integrity validation");
      const merged = JSON.parse(fs.readFileSync(path.join(target, "export_manifest.json"), "utf8"));
      assert.deepEqual(merged.classes, ["class_a", "class_b", "new_target"]);
      assert.equal(merged.original_images, 3);
      assert.equal(merged.source_projects.length, 2);
      for (const [name, contents] of retained) assert.deepEqual(fs.readFileSync(path.join(target, name)), contents);
      await evaluate("updateExportPreview()");
      await waitFor('exportPreview.plan?.data.incremental?.skipped===2 && !element("createExport").disabled');
      await click("#createExport");
      await waitFor('!exportPreview.running && exportPreview.job?.result?.incremental?.skipped===2');
      const beforeConflict = fs.readFileSync(path.join(target, "export_manifest.json"));
      await evaluate(`(async()=>{
        const item=state.items.find(item=>item.photo_id==="shared");const route=projectUrl("/items/"+item.id);
        const current=await api(route);current.document.shapes[0].points[0][0]+=1;
        await api(route,"PUT",{...current,expected_version:current.version,status:"reviewed"});updateExportPreview();
      })()`);
      await waitFor('element("exportPreviewStatus").textContent.includes("同图标注冲突") && element("createExport").disabled');
      assert.deepEqual(fs.readFileSync(path.join(target, "export_manifest.json")), beforeConflict);
      for (const [name, contents] of retained) assert.deepEqual(fs.readFileSync(path.join(target, name)), contents);
      fs.writeFileSync(path.join(home, "yolo-cross-project.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data, "base64"));
      assert.deepEqual(errors, [], "No browser runtime errors in YOLO cross-project merge");
      context.diagnostic("Focused YOLO cross-project UI, folder merge, class remapping, repeat export and conflict protection passed");
      return;
    }
    await check('window.legacyAssetLoaded!==true && getComputedStyle(document.body).getPropertyValue("--legacy-style-loaded").trim()!=="1" && /[?&]v=[a-f0-9]{16}/.test(document.querySelector("script[src]").src) && /[?&]v=[a-f0-9]{16}/.test(document.querySelector("link[rel=stylesheet]").href)', "A normal navigation bypasses cached legacy assets and loads a matching versioned script and stylesheet");
    await waitFor('Array.from(element("imageList").querySelectorAll("img")).every(image=>image.complete && image.naturalWidth>0)');
    await evaluate('window.queueRowsBeforeRefresh=Array.from(element("imageList").querySelectorAll(".image-row")); window.queueImagesBeforeRefresh=queueRowsBeforeRefresh.map(row=>row.querySelector("img"));');
    const initialThumbnailRequests = thumbnailRequests.length;
    await evaluate('(async()=>{await refreshList(); renderQueue(); await refreshList();})()');
    await sleep(100);
    await check('Array.from(element("imageList").querySelectorAll(".image-row")).every((row,index)=>row===queueRowsBeforeRefresh[index] && row.querySelector("img")===queueImagesBeforeRefresh[index])', "Repeated queue refreshes reuse the existing rows and thumbnail nodes");
    assert.equal(thumbnailRequests.length, initialThumbnailRequests, "Refreshing an unchanged queue does not reload its thumbnails");
    await click("#refreshButton");
    await waitFor('!state.busy && element("imageList").querySelector(".image-row")!==queueRowsBeforeRefresh[0]');
    await check('Array.from(element("imageList").querySelectorAll("img")).every(image=>!queueImagesBeforeRefresh.includes(image))', "Explicit rescanning invalidates reused thumbnails so changed source files can be reread");
    let cursor=await point([320,240]);
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...cursor});
    await check('element("canvasCrosshair").hidden', "Selection mode does not show rectangle crosshair guides");
    await press("r", "KeyR");
    await checkCrosshair(cursor, "R immediately draws four dashed arms to the canvas edges without moving the mouse");
    for (const pixelRatio of [1,2]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:pixelRatio, mobile:false});
      await sleep(100);
      cursor=await point([290,210]);
      await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...cursor});
      await cdp("Input.dispatchMouseEvent", {type:"mouseWheel", deltaX:0, deltaY:-120, ...cursor});
      await checkCrosshair(cursor, `Guides stay aligned and reach the canvas edges after zooming at pixel ratio ${pixelRatio}`);
    }
    const previousPan=await evaluate('({x:state.panX,y:state.panY})');
    await cdp("Input.dispatchKeyEvent", {type:"keyDown", key:" ", code:"Space", windowsVirtualKeyCode:32});
    await check('element("canvasCrosshair").hidden', "Holding Space hides rectangle guides while panning");
    await cdp("Input.dispatchMouseEvent", {type:"mousePressed", button:"left", clickCount:1, ...cursor});
    cursor={x:cursor.x+24,y:cursor.y+18};
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:1, ...cursor});
    await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", button:"left", clickCount:1, ...cursor});
    await cdp("Input.dispatchKeyEvent", {type:"keyUp", key:" ", code:"Space", windowsVirtualKeyCode:32});
    await check(`Math.abs(state.panX-(${previousPan.x})-24)<1 && Math.abs(state.panY-(${previousPan.y})-18)<1`, "Space-drag still pans the image");
    await checkCrosshair(cursor, "Guides resume at the cursor after image panning");
    await evaluate('setBusy(true);');
    await check('element("canvasCrosshair").hidden', "Busy operations hide the visual-only guides");
    await evaluate('setBusy(false);');
    await checkCrosshair(cursor, "Guides resume after a busy operation without editing annotations");
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, x:5, y:5});
    await check('element("canvasCrosshair").hidden', "Leaving the canvas removes the guides");
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...cursor});
    await checkCrosshair(cursor, "Re-entering the canvas restores the guides");
    await press("v", "KeyV");
    await check('element("canvasCrosshair").hidden', "Switching to V hides the guides immediately");
    await press("p", "KeyP");
    await check('element("canvasCrosshair").hidden', "Polygon mode is not affected by the rectangle guides");
    await press("r", "KeyR");
    await evaluate('canvas.dispatchEvent(new PointerEvent("pointercancel",{pointerId:1}));');
    await check('element("canvasCrosshair").hidden', "Cancelled pointer interactions clear the guides");
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...cursor});
    await evaluate('window.dispatchEvent(new Event("blur"));');
    await check('element("canvasCrosshair").hidden', "Window blur does not leave a stale crosshair");
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:1, mobile:false});
    await sleep(100);
    await press("f", "KeyF");
    cursor=await point([320,240]);
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...cursor});
    await checkCrosshair(cursor, "Guide geometry remains correct after restoring the image view");
    await check('!state.dirty && state.current.version===0 && state.current.document.shapes.length===0 && !state.rectangle', "Guide movements never create annotations or change the saved version");
    const crosshairScreenshot=await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"rectangle-crosshair.png"),Buffer.from(crosshairScreenshot.data,"base64"));
    await mouseClick(await point([100,100]));
    await checkCrosshair(await point([100,100]), "Guides stay visible after the first rectangle click");
    await check('!!state.rectangle && !state.dirty && state.current.document.shapes.length===0', "First click remains active after releasing the mouse");
    await mouseClick(await point([100,100]));
    await check('!!state.rectangle && !element("labelPicker").open', "Repeated clicks at the same point do not create an empty rectangle");
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", buttons:0, ...await point([350,300])});
    await check('Math.abs(state.rectangle.end[0]-350)<1', "Rectangle follows the pointer without holding a button");
    await press("e", "KeyE");
    await check('!!state.rectangle && state.current.version===0', "E cannot review an unfinished rectangle");
    await mouseClick(await point([350,300]));
    await waitFor('element("labelPicker").open');
    await check('element("canvasCrosshair").hidden', "The completed rectangle label picker hides the guides");
    await check('state.current.document.shapes.length===0 && !state.dirty', "Pending rectangle is not saved before a label is chosen");
    await click('[data-label="class_a"]');
    await waitFor('!element("labelPicker").open');
    await check('state.current.document.shapes.length===1 && state.current.document.shapes[0].label==="class_a"', "Existing original label applies on click");
    await check('element("canvasCrosshair").hidden && !JSON.stringify(state.current.document).includes("canvasPointer")', "Crosshair guides are not part of the annotation document");
    await click("#undoButton");
    await check('state.current.document.shapes.length===0', "New rectangle is one undo operation");
    await click("#redoButton");
    await box();
    await check('document.activeElement.id==="confirmPickedLabel"', "Rectangle picker initially focuses confirmation so Q is immediately available");
    await press("q", "KeyQ", {modifiers:2});
    await press("q", "KeyQ", {autoRepeat:true});
    await evaluate('document.activeElement.dispatchEvent(new KeyboardEvent("keydown",{key:"q",code:"KeyQ",bubbles:true,isComposing:true}));');
    await check('element("labelPicker").open && state.current.document.shapes.length===1', "Modified, held and composing Q do not confirm the picker");
    await press("q", "KeyQ");
    await waitFor('!element("labelPicker").open');
    await check('state.current.document.shapes.length===2 && state.current.document.shapes.at(-1).label==="class_a" && state.current.version===0', "Q confirms the current label without saving, reviewing or advancing");
    await click("#undoButton");
    await box();
    await evaluate('document.querySelector("[data-label=class_b]").focus();');
    await press("Q", "KeyQ", {modifiers:8});
    await waitFor('!element("labelPicker").open');
    await check('state.current.document.shapes.length===2 && state.current.document.shapes.at(-1).label==="class_b"', "Uppercase Q activates the focused label button just like Enter");
    await click("#undoButton");
    await box();
    await evaluate('element("cancelPickedLabel").focus();');
    await press("q", "KeyQ");
    await check('!element("labelPicker").open && !state.pendingShape && state.current.document.shapes.length===1', "Q respects a focused cancel button instead of confirming another label");
    for (const key of ["q", "Enter"]) {
      await press("p", "KeyP");
      for (const coordinates of [[100,100],[350,100],[350,300]]) await mouseClick(await point(coordinates));
      await press("q", "KeyQ", {modifiers:2});
      await press("q", "KeyQ", {autoRepeat:true});
      await evaluate('canvas.dispatchEvent(new KeyboardEvent("keydown",{key:"q",code:"KeyQ",bubbles:true,isComposing:true}));');
      await check('state.polygon.length===3 && state.current.document.shapes.length===1', "Modified, held and composing Q leave the polygon unfinished");
      await press(key, key === "q" ? "KeyQ" : "Enter");
      await check('element("labelPicker").open && state.pendingShape?.kind==="polygon" && state.polygon.length===0 && state.current.document.shapes.length===1 && state.current.version===0', String(key) + " opens the polygon label picker before adding an object");
      await press(key, key === "q" ? "KeyQ" : "Enter");
      await check('state.polygon.length===0 && state.current.document.shapes.length===2 && state.current.document.shapes.at(-1).shape_type==="polygon" && state.current.version===0', `${key} finishes the polygon without saving or reviewing`);
      await click("#undoButton");
    }
    for (const factor of [0.5,1.5]) {
      await evaluate("fitImage(); zoom(" + factor + ");");
      await press("p", "KeyP");
      for (const coordinates of [[100,100],[350,100],[350,300]]) await mouseClick(await point(coordinates));
      const firstVertex = await point([100,100]);
      await mouseClick({...firstVertex, x:firstVertex.x+5});
      await check('element("labelPicker").open && state.pendingShape?.kind==="polygon" && state.pendingShape.points.length===3 && state.polygon.length===0 && state.current.document.shapes.length===1 && state.current.version===0', "Clicking within five screen pixels of the first vertex closes a polygon at zoom factor " + factor);
      await check('JSON.stringify(state.pendingShape.points.map(position=>position.map(Math.round)))==="[[100,100],[350,100],[350,300]]"', "Closing near the first vertex preserves the original vertices without adding a duplicate");
      await click('[data-label="class_b"]');
      await waitFor('!element("labelPicker").open && state.current.document.shapes.length===2');
      await check('state.current.document.shapes.at(-1).shape_type==="polygon" && state.current.document.shapes.at(-1).label==="class_b"', "Closed polygons use the selected existing label");
      await click("#undoButton");
      await check('state.current.document.shapes.length===1', "A confirmed polygon is a single undo operation");
    }
    await evaluate("fitImage()");
    await press("p", "KeyP");
    for (const coordinates of [[100,100],[350,100],[350,300],[100,100]]) await mouseClick(await point(coordinates));
    await check('element("labelPicker").open && state.current.document.shapes.length===1', "A closed polygon remains pending until its label is confirmed");
    await press("Escape", "Escape");
    await check('!element("labelPicker").open && !state.pendingShape && state.polygon.length===0 && state.current.document.shapes.length===1', "Cancelling the polygon label picker leaves existing objects untouched");
    await press("p", "KeyP");
    for (const coordinates of [[100,100],[350,100],[350,300]]) await mouseClick(await point(coordinates));
    const finalVertex = await point([350,300]);
    await cdp("Input.dispatchMouseEvent", {type:"mousePressed", button:"left", clickCount:2, ...finalVertex});
    await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", button:"left", clickCount:2, ...finalVertex});
    await check('element("labelPicker").open && state.pendingShape?.points.length===3 && state.current.document.shapes.length===1', "Double-click completion opens the picker without duplicating the final vertex");
    await press("Escape", "Escape");
    await press("p", "KeyP");
    for (const coordinates of [[100,100],[200,100],[300,100],[100,100]]) await mouseClick(await point(coordinates));
    await check('!element("labelPicker").open && state.polygon.length===3 && state.current.document.shapes.length===1', "A zero-area polygon cannot open the label picker or create an object");
    await press("Escape", "Escape");
    await press("p", "KeyP");
    await mouseClick(await point([100,100]));
    await mouseClick(await point([350,100]));
    await press("q", "KeyQ");
    await check('state.polygon.length===2 && state.current.document.shapes.length===1', "Q cannot finish a polygon with fewer than three vertices");
    await mouseClick(await point([100,100]));
    await check('state.polygon.length===2 && !element("labelPicker").open && state.current.document.shapes.length===1', "Clicking the first vertex cannot close a polygon with fewer than three vertices");
    await press("Escape", "Escape");
    await box([350,300], [100,100]);
    await press("Escape", "Escape");
    await check('!state.pendingShape && !element("labelPicker").open && state.current.document.shapes.length===1', "Escape cancels the pending rectangle without changing existing objects");
    await box([350,300], [100,100]);
    await click("#pickerLabelInput");
    await press("q", "KeyQ", {text:"q"});
    await cdp("Input.insertText", {text:"rade_custom"});
    await press("Q", "KeyQ", {text:"Q",modifiers:8});
    await check('element("labelPicker").open && element("pickerLabelInput").value==="qrade_customQ" && state.current.document.shapes.length===1', "Lowercase and uppercase Q type literal label text without confirming");
    await press("e", "KeyE");
    await check('element("labelPicker").open && state.current.version===0', "E does not review while entering a label");
    await evaluate('window.testApi=api;api=async(path,method,...args)=>{if(method==="POST")throw new Error("simulated label failure");return testApi(path,method,...args);};');
    await evaluate('element("confirmPickedLabel").focus();');
    await press("q", "KeyQ");
    await check('!!state.pendingShape && element("labelPicker").open && element("pickerLabelError").textContent.includes("simulated label failure") && state.current.document.shapes.length===1', "Failed label creation preserves the pending rectangle for retry");
    await evaluate('api=testApi;');
    await press("Enter", "Enter");
    await waitFor('!element("labelPicker").open');
    await check('state.project.classes.length===3 && state.project.classes[2].name==="qrade_customQ" && state.current.document.shapes.at(-1).label==="qrade_customQ"', "Enter creates an append-only original-name label including literal q and Q");
    await check('JSON.stringify(state.current.document.shapes.at(-1).points.map(position=>position.map(Math.round)))==="[[100,100],[350,100],[350,300],[100,300]]"', "Reverse clicks normalize rectangle corners");
    await box();
    await click("#pickerLabelInput");
    await cdp("Input.insertText", {text:"qrade_customQ"});
    await evaluate('element("confirmPickedLabel").focus();');
    await press("q", "KeyQ");
    await waitFor('!element("labelPicker").open');
    await check('state.project.classes.length===3 && state.current.document.shapes.length===3', "Reusing a name does not duplicate class IDs");
    const first = await evaluate("state.current.item.id");
    await evaluate('window.rowBeforeSave=element("imageList").querySelector(".image-row.selected"); window.thumbnailBeforeSave=rowBeforeSave.querySelector("img");');
    await evaluate('window.testApi=api;api=async(path,method,...args)=>{if(method==="PUT")throw new Error("simulated save failure");return testApi(path,method,...args);};');
    await press("e", "KeyE");
    await waitFor('!state.busy');
    await check(`state.current.item.id===${JSON.stringify(first)} && state.dirty`, "Failed E save leaves the current image and edits in place");
    await evaluate('api=testApi;');
    await press("e", "KeyE");
    await waitFor(`state.current.item.id!==${JSON.stringify(first)} && !state.busy`);
    await check(`(async()=>{const saved=await api(projectUrl("/items/${first}"));return saved.status==="reviewed" && saved.document.shapes.length===3;})()`, "E persists annotations as reviewed and advances");
    const second = await evaluate("state.current.item.id");
    await check('rowBeforeSave.isConnected && rowBeforeSave.querySelector("img")===thumbnailBeforeSave && rowBeforeSave.querySelector("small").textContent.includes("已审核") && rowBeforeSave.querySelector("small").textContent.includes("3 对象")', "Successful E save updates review state and object count without recreating the thumbnail");
    await cdp("Input.dispatchKeyEvent", {type:"keyDown", key:"e", code:"KeyE", autoRepeat:true});
    await check(`state.current.item.id===${JSON.stringify(second)} && state.current.version===0`, "Held E does not repeatedly review images");
    await press("e", "KeyE");
    await check(`state.current.item.id===${JSON.stringify(second)} && state.current.version===0`, "Empty-image review still requires explicit confirmation");
    await press("d", "KeyD");
    await waitFor(`state.current.item.id!==${JSON.stringify(second)} && !state.busy`);
    await check(`(async()=>{const saved=await api(projectUrl("/items/${second}"));return saved.status!=="reviewed";})()`, "D navigates without review");
    await press("a", "KeyA");
    await waitFor(`state.current.item.id===${JSON.stringify(second)} && !state.busy`);
    await press("a", "KeyA");
    await waitFor(`state.current.item.id===${JSON.stringify(first)} && !state.busy`);
    await check('state.current.document.shapes.length===3 && state.current.document.shapes.at(-1).label==="qrade_customQ"', "Saved rectangles and custom labels survive returning to the image");
    for (const width of [1600,1024,760]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width, height:1000, deviceScaleFactor:1, mobile:false});
      await sleep(100);
      await box([580,420], [630,470]);
      await check('(()=>{const rect=element("labelPicker").getBoundingClientRect();return rect.left>=0 && rect.top>=0 && rect.right<=innerWidth && rect.bottom<=innerHeight;})()', `Label picker stays on screen at width ${width}`);
      await click("#cancelPickedLabel");
      await waitFor('!element("labelPicker").open');
    }
    await click("#focusButton");
    await sleep(100);
    await box();
    await check('document.body.classList.contains("focus-mode") && element("labelPicker").open', "Label picker also works in the large-canvas workspace");
    await click("#cancelPickedLabel");
    await click("#focusButton");
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:1, mobile:false});
    await sleep(100);
    const annotationBefore = await evaluate('JSON.stringify(state.current)');
    await click("#modelSettingsSmall");
    await click("#browseModelFile");
    await waitFor('modelBrowser.listing && !modelBrowser.loading');
    await check('document.querySelectorAll("[data-model-file]").length===1 && document.querySelectorAll("[data-model-directory]").length===1', "File browser lists folders and .pt files only");
    await click("#cancelModelBrowser");
    await check(`element("modelPath").value===${JSON.stringify(firstModel)} && state.project.model_path===${JSON.stringify(firstModel)}`, "Cancel leaves the saved model unchanged");
    await click("#browseModelFolder");
    await waitFor('modelBrowser.listing && !modelBrowser.loading');
    await click("#searchModelFolder");
    await waitFor('modelBrowser.listing.search && !modelBrowser.loading');
    await check('document.querySelectorAll("[data-model-file]").length===2', "Folder selection finds nested model candidates");
    const modelBrowserScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"model-browser.png"), Buffer.from(modelBrowserScreenshot.data,"base64"));
    const secondSelector = '[data-model-file='+JSON.stringify(secondModel)+']';
    await click(secondSelector);
    await check(`!element("modelBrowserDialog").open && element("modelPath").value===${JSON.stringify(secondModel)} && state.project.model_path===${JSON.stringify(firstModel)}`, "Selecting a candidate fills its absolute path without saving or loading it");
    await click("#saveModel");
    await waitFor(`state.project.model_path===${JSON.stringify(secondModel)}`);
    assert.equal(JSON.parse(fs.readFileSync(path.join(home,"projects.json"),"utf8"))[0].model_path, secondModel);
    context.diagnostic("Chosen model path persists in the isolated project configuration");
    await click("#browseModelFile");
    await waitFor('modelBrowser.listing && !modelBrowser.loading');
    await check(`modelBrowser.listing.path===${JSON.stringify(weightFolder)}`, "Reopening starts in the saved model's folder");
    await click("#modelBrowserUp");
    await waitFor(`modelBrowser.listing.path===${JSON.stringify(path.dirname(weightFolder))} && !modelBrowser.loading`);
    await click("#modelBrowserUp");
    await waitFor(`modelBrowser.listing.path===${JSON.stringify(modelFolder)} && !modelBrowser.loading`);
    await evaluate('element("modelBrowserPath").value='+JSON.stringify(path.join(home,"missing")));
    await click("#modelBrowserGo");
    await waitFor('!modelBrowser.loading && !!element("modelBrowserError").textContent');
    await check(`state.project.model_path===${JSON.stringify(secondModel)}`, "Invalid folders show an error and do not change the selected model");
    await evaluate('element("modelBrowserPath").value='+JSON.stringify(modelFolder));
    await click("#modelBrowserGo");
    await waitFor('!modelBrowser.loading && !element("modelBrowserError").textContent');
    await click('[data-model-file='+JSON.stringify(firstModel)+']');
    await click("#saveModel");
    await waitFor(`state.project.model_path===${JSON.stringify(firstModel)}`);
    await check(`JSON.stringify(state.current)===${JSON.stringify(annotationBefore)}`, "Switching models never replaces or edits the current annotations");
    await click("#browseModelFolder");
    await waitFor('modelBrowser.listing && !modelBrowser.loading');
    for (const width of [1024,760]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width, height:1000, deviceScaleFactor:1, mobile:false});
      await sleep(100);
      await check('(()=>{const rect=element("modelBrowserDialog").getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight;})()', `Model browser fits the viewport at width ${width}`);
    }
    await click("#cancelModelBrowser");
    await evaluate('element("modelDialog").close();');
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:1, mobile:false});
    await evaluate(`(async()=>{
      for(const item of state.items.slice(0,2)){
        const url=projectUrl("/items/"+item.id);
        const current=await api(url);
        await api(url,"PUT",{...current,expected_version:current.version,status:"draft"});
      }
    })()`);
    await click("#reviewQueueButton");
    await waitFor('state.current?.item.photo_id==="image_1" && !state.busy');
    await check('state.items.length===2 && element("imageList").textContent.includes("待确认空图")', "Priority review puts an unconfirmed empty draft ahead of a populated draft");
    await press("d", "KeyD");
    await waitFor('state.current?.item.photo_id==="image_0" && !state.busy');
    await press("e", "KeyE");
    await waitFor('state.items.length===1 && state.current?.item.photo_id==="image_1" && !state.busy');
    await click("#reviewQueueButton");
    await waitFor('state.items.length===4 && state.current?.item.photo_id==="image_0" && !state.busy');
    const downloads = path.join(home, "downloads");
    fs.mkdirSync(downloads);
    await cdp("Browser.setDownloadBehavior", {behavior:"allow", downloadPath:downloads, eventsEnabled:true});
    await click("#exportButton");
    await waitFor('element("exportDialog").open && element("exportPreviewStatus").textContent.includes("可用分组")');
    await check('element("splitDataset").checked && element("splitTrain").value==="80" && element("splitVal").value==="10" && element("splitTest").value==="10" && element("exportSplitUnit").value==="source_group"', "Projects with capture groups default to grouped 80/10/10 splitting");
    await waitFor('exportAugmentation.loaded');
    await check('element("exportDestination").readOnly && element("createExport").disabled', "Dataset export requires a native directory selection rather than typed paths");
    await evaluate('window.pickerApi=api;window.exportPickerCalls=[];api=async(url,method,body)=>{if(url!=="/api/exports/select")return pickerApi(url,method,body);exportPickerCalls.push(body);return new Promise(resolve=>window.finishExportPicker=resolve);};');
    await click("#chooseExportFolder");
    await waitFor('exportPreview.selecting && exportPickerCalls.length===1');
    await check('element("chooseExportFolder").disabled && element("createExport").disabled', "An open native picker prevents duplicate dialogs and exports");
    await evaluate('selectExportFolder();finishExportPicker({cancelled:true});');
    await waitFor('!exportPreview.selecting');
    await check('exportPickerCalls.length===1 && element("exportDestination").value===""', "Cancelling the native dialog preserves the previous destination");
    await click("#chooseExportFolder");
    await waitFor('exportPreview.selecting && exportPickerCalls.length===2');
    await evaluate('finishExportPicker({cancelled:false,directory:'+JSON.stringify(downloads)+'});');
    await waitFor('!exportPreview.selecting');
    await check('element("exportDestination").value==='+JSON.stringify(downloads), "The chosen local folder is displayed without manual path entry");
    await evaluate('api=pickerApi;');
    await check('element("augmentationPreset").value==="none" && element("augmentationPreset").options.length===10 && element("augmentationCopies").disabled', "Export defaults to no augmentation and offers eight presets plus all-presets mode");
    await check('element("exportWorkers").value==="0" && element("exportReuseCache").checked', "Export acceleration defaults to bounded automatic parallelism and safe reusable cache");
    await check('!element("exportUpdateAugmentation").checked && element("exportUpdateAugmentation").disabled', "Independent folder export never opts into rebuilding existing augmentation");
    const setExportValue = (id, value) => evaluate(`element(${JSON.stringify(id)}).value=${JSON.stringify(String(value))};element(${JSON.stringify(id)}).dispatchEvent(new Event(element(${JSON.stringify(id)}).tagName==="SELECT" ? "change" : "input",{bubbles:true}));`);
    await evaluate('window.exportApi=api;window.exportRequests=[];api=async(path,method,body)=>{if(path.endsWith("/export"))exportRequests.push(body);const result=await exportApi(path,method,body);if(path.includes("/export/jobs/") && result.status==="completed")window.lastExportResult=result.result;return result;};');
    await setExportValue("splitTrain", 70);
    await check('element("createExport").disabled && element("exportSplitSummary").textContent.includes("90%")', "Invalid total disables export and shows the actual percentage");
    await evaluate('exportDataset()');
    await check('exportRequests.length===0', "Invalid ratios never reach the export API");
    await setExportValue("splitTrain", "");
    await check('element("createExport").disabled', "Empty percentage is rejected instead of silently becoming zero");
    await setExportValue("splitTrain", 50);
    await setExportValue("splitVal", 25);
    await setExportValue("splitTest", 25);
    await setExportValue("splitSeed", 1.5);
    await check('element("createExport").disabled', "Fractional seeds are rejected");
    await setExportValue("splitSeed", 42);
    await waitFor('element("exportPreviewStatus").textContent.includes("可用分组") && element("createExport").disabled');
    await check('exportRequests.length===0', "Too few capture groups block export before creating a ZIP");
    await evaluate('(async()=>{for(const row of state.items){const current=await api(projectUrl("/items/"+row.id));if(current.status!=="reviewed")await api(projectUrl("/items/"+row.id),"PUT",{...current,expected_version:current.version,status:"reviewed",confirmed_empty:true});}})()');
    await evaluate('api("/__preview-delay","POST",{enabled:true})');
    await click("#refreshExportPreview");
    await waitFor('exportPreview.request && !element("exportPreviewProgress").hidden && element("exportPreviewProgress").value>0');
    await check('!element("cancelExportPreview").hidden && element("createExport").disabled && element("exportPreviewDetail").textContent.includes("当前阶段") && element("exportPreviewDetail").textContent.includes("已用")', "Slow previews display measured stage progress, elapsed time and a stop control");
    const supersededPreview = await evaluate('exportPreview.request.id');
    await setExportValue("augmentationPreset", "all");
    await waitFor('exportPreview.request && exportPreview.request.id!=='+JSON.stringify(supersededPreview));
    await sleep(250);
    assert.equal(await evaluate('api(projectUrl("/export/preview/jobs/"+'+JSON.stringify(supersededPreview)+')).then(job=>job.status)'), "cancelled");
    await click("#cancelExportPreview");
    await waitFor('element("exportPreviewStatus").textContent.includes("预检已停止") && element("exportPreviewProgress").hidden');
    await click("#refreshExportPreview");
    await waitFor('exportPreview.request && !element("exportPreviewProgress").hidden');
    const closedPreview = await evaluate('exportPreview.request.id');
    await evaluate('element("exportDialog").close()');
    const saveDuringPreview = Date.now();
    await evaluate('(async()=>{const url=itemUrl();const current=await api(url);await api(url,"PUT",{...current,expected_version:current.version,status:"reviewed",confirmed_empty:true});await loadItem(state.current.item.id);})()');
    assert.ok(Date.now()-saveDuringPreview<3000, "Closing a slow preview leaves annotation saving responsive");
    await sleep(250);
    assert.equal(await evaluate('api(projectUrl("/export/preview/jobs/"+'+JSON.stringify(closedPreview)+')).then(job=>job.status)'), "cancelled");
    await evaluate('api("/__preview-delay","POST",{enabled:false})');
    await setExportValue("augmentationPreset", "none");
    await click("#exportButton");
    await click("#refreshExportPreview");
    await waitFor('!element("createExport").disabled && element("exportImageCount").textContent==="4"');
    await check('exportPreview.plan.data.capacity.output_images===4 && element("exportPreviewStatus").textContent.includes("无固定张数上限")', "Folder preflight displays actual planned output count and capacity without a fixed image limit");
    await check('element("exportEmptyCount").textContent==="3" && element("exportObjectCount").textContent==="3" && element("exportClassRows").textContent.includes("qrade_customQ") && element("exportPreviewIssues").textContent.includes("训练集中没有标注")', "Preview reports confirmed negatives, class counts and missing training classes");
    const beforeExport = await evaluate('JSON.stringify(state.current)');
    await evaluate('(async()=>{const route=projectUrl("/items/"+state.items.at(-1).id);const row=await api(route);await api(route,"PUT",{...row,expected_version:row.version,status:"reviewed",confirmed_empty:true});})()');
    await click("#createExport");
    await waitFor('element("exportResult").textContent.includes("数据已变化") && !element("createExport").disabled');
    const applicationOutputs = fs.readdirSync(downloads).filter(name => {
      const file = path.join(downloads, name);
      if (!fs.statSync(file).isFile()) return true;
      const handle = fs.openSync(file, "r"), signature = Buffer.alloc(4);
      try { fs.readSync(handle, signature, 0, 4, 0); } finally { fs.closeSync(handle); }
      // Chrome can write signed component CRX downloads without a page download event.
      // A LabelPilot ZIP (including a partial ZIP), dataset folder or other file still fails.
      return signature.toString("ascii") !== "Cr24";
    });
    assert.equal(applicationOutputs.length, 0, "A stale preview never downloads a ZIP: " + JSON.stringify(downloadEvents));
    assert.equal(downloadEvents.filter(event => event.url.startsWith(url)).length, 0);
    await click("#createExport");
    await waitFor('exportPreview.running && element("exportProgress").value>0 && element("exportProgress").value<100');
    await check('!element("exportProgress").hidden && element("exportProgressDetail").textContent.includes("/ 4 张") && element("exportControls").disabled', "The browser displays live measured progress while the export worker is still running");
    await evaluate('element("exportDialog").close()');
    await click("#exportButton");
    await check('element("exportDialog").open && exportPreview.running && element("createExport").disabled', "Closing and reopening the dialog preserves the running task and prevents duplicate exports");
    await waitFor('element("exportResult").textContent.includes("训练 2 张 / 验证 1 张 / 测试 1 张") && !element("createExport").disabled');
    await check('element("exportProgress").value===100 && element("exportProgressDetail").textContent.includes("保存位置")', "Completed exports show 100 percent and the absolute output directory without triggering a download");
    await check('JSON.stringify(exportRequests.at(-1).split)===JSON.stringify({train:50,val:25,test:25,seed:42,unit:"source_group"}) && lastExportResult.images===4', "The refreshed preview supplies its exact grouped split to the export API");
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 1);
    const splitExport = path.join(downloads, fs.readdirSync(downloads).find(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")));
    const exportCheck = spawnSync(python, ["-c", `
import json, sys, contextlib
from pathlib import Path; root=Path(sys.argv[1]); archive=type('Folder',(),{'read':lambda self,name:(root/name).read_bytes(),'namelist':lambda self:[p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()]})()
with contextlib.nullcontext(archive) as archive:
    manifest = json.loads(archive.read('export_manifest.json'))
    assert manifest['split_counts'] == {'train': 2, 'val': 1, 'test': 1}
    assert manifest['split'] == 'grouped_by_source'
    assert all(entry['image'] in archive.namelist() for entry in manifest['items'])
    assert {entry['split'] for entry in manifest['items'] if entry['split_group'] == 'capture-a'} == {'train'}
    assert 'val: images/val' in archive.read('dataset.yaml').decode()
`, splitExport], {windowsHide:true, encoding:"utf8"});
    assert.equal(exportCheck.status, 0, exportCheck.stderr || exportCheck.error?.message);
    await check('!element("exportIncremental").checked', "Incremental merge is opt-in and preserves the default independent export");
    await click("#exportIncremental");
    await evaluate('window.incrementalPickerApi=api;api=async(route,method,body)=>route==="/api/exports/select" ? {cancelled:false,directory:'+JSON.stringify(splitExport)+'} : incrementalPickerApi(route,method,body);');
    await click("#chooseExportFolder");
    await waitFor('exportPreview.plan?.data.incremental?.skipped===4 && !element("createExport").disabled');
    await check('exportPreview.plan.data.incremental.augmentation_preserved && !element("exportUpdateAugmentation").disabled && !element("exportUpdateAugmentation").checked', "Incremental export preserves the exact previous augmentation unless explicitly updated");
    await check('element("exportImageCount").textContent==="0" && element("exportPreviewStatus").textContent.includes("跳过 4 张") && element("exportDestinationHint").textContent.includes("保持旧编号")', "A native-picker selection previews only newly added or changed files in the existing dataset");
    await click("#createExport");
    await waitFor('!exportPreview.running && lastExportResult.incremental?.skipped===4 && element("exportResult").textContent.includes("增量完成")');
    assert.equal(await evaluate('lastExportResult.directory'), splitExport, "Incremental export updates the selected root without nesting another dataset");
    assert.equal(fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length, 1);
    await evaluate('api=incrementalPickerApi;');
    await click("#exportIncremental");
    await evaluate('window.restorePickerApi=api;api=async(route,method,body)=>route==="/api/exports/select" ? {cancelled:false,directory:'+JSON.stringify(downloads)+'} : restorePickerApi(route,method,body);');
    await click("#chooseExportFolder");
    await evaluate('api=restorePickerApi;');
    await waitFor('!element("createExport").disabled && !exportPreview.plan.options.incremental');
    for (const [width, height] of [[1600,1000], [760,800], [480,740], [360,640]]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width, height, deviceScaleFactor:1, mobile:false});
      await sleep(100);
      await check('(()=>{const dialog=element("exportDialog"),rect=dialog.getBoundingClientRect(),button=element("createExport").getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth && button.bottom<=rect.bottom;})()', `Split export dialog and download action fit the viewport at ${width} by ${height}`);
      if (width === 1600 || width === 360) {
        const screenshot = await cdp("Page.captureScreenshot", {format:"png"});
        fs.writeFileSync(path.join(home, width === 1600 ? "split-export.png" : "split-export-mobile.png"), Buffer.from(screenshot.data, "base64"));
      }
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600, height:1000, deviceScaleFactor:1, mobile:false});
    await click("#splitDataset");
    await waitFor('!element("createExport").disabled');
    await check('element("exportSplitSettings").disabled && !element("createExport").disabled', "Users can keep the original unsplit export behavior");
    await click("#createExport");
    await waitFor('element("exportResult").textContent.includes("未划分数据集") && !element("createExport").disabled');
    await check(`exportRequests.at(-1).split===null && JSON.stringify(state.current)===${JSON.stringify(beforeExport)}`, "Exports never change current annotations or their review state");
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 2);
    context.diagnostic("Custom ratios, validation, actual dataset-folder output and unsplit export passed");
    await setExportValue("augmentationPreset", "gentle");
    await evaluate('element("augmentationPreset").dispatchEvent(new Event("change",{bubbles:true}));');
    await check('element("createExport").disabled && element("augmentationSummary").textContent.includes("先划分")', "Augmentation cannot export an unsplit dataset");
    const requestsBeforeInvalidAugmentation = await evaluate('exportRequests.length');
    await evaluate('exportDataset()');
    await check(`exportRequests.length===${requestsBeforeInvalidAugmentation}`, "Invalid augmentation settings never reach the export API");
    await click("#splitDataset");
    await click("#includeImages");
    await check('element("createExport").disabled && element("augmentationSummary").textContent.includes("包含图片")', "Augmentation requires matching image files");
    await click("#includeImages");
    await click("#reviewedOnly");
    await check('element("createExport").disabled && element("augmentationSummary").textContent.includes("已人工确认")', "Augmentation cannot amplify unreviewed annotations");
    await click("#reviewedOnly");
    for (const value of ["",0,4,1.5]) {
      await setExportValue("augmentationCopies", value);
      await check('element("createExport").disabled', `Invalid augmentation copy count ${JSON.stringify(value)} disables export`);
    }
    await setExportValue("augmentationCopies", 2);
    await setExportValue("augmentationSeed", 1.5);
    await check('element("createExport").disabled', "Fractional augmentation seed disables export");
    await setExportValue("augmentationSeed", 43);
    for (const preset of ["gentle","lighting","quality","rotation","horizontal"]) {
      await setExportValue("augmentationPreset", preset);
      await evaluate('element("augmentationPreset").dispatchEvent(new Event("change",{bubbles:true}));');
      await waitFor('!element("createExport").disabled');
      await check('element("augmentationDescription").textContent.length>20 && element("augmentationSummary").textContent.includes("3 倍")', `${preset} displays its limitations and added-copy summary`);
    }
    const previousDownloads = fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith("."));
    await setExportValue("exportWorkers", 2);
    await click("#exportReuseCache");
    await click("#createExport");
    await waitFor('element("exportResult").textContent.includes("训练增强 4 张") && !element("createExport").disabled');
    await check('lastExportResult.images===8 && lastExportResult.original_images===4 && lastExportResult.augmented_images===4 && JSON.stringify(exportRequests.at(-1).augmentation)===JSON.stringify({preset:"horizontal",copies:2,seed:43})', "Chosen augmentation reaches the backend and reports original plus augmented counts");
    await check('exportRequests.at(-1).workers===2 && exportRequests.at(-1).reuse_cache===false && lastExportResult.acceleration.workers===2 && !lastExportResult.acceleration.cache_enabled && element("exportProgressDetail").textContent.includes("用时")', "Chosen parallelism and disabled cache reach the real export, with elapsed time displayed");
    await setExportValue("exportWorkers", 4);
    await click("#exportReuseCache");
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 3);
    const augmentedExport = path.join(downloads, fs.readdirSync(downloads).find(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".") && !previousDownloads.includes(name)));
    const augmentationCheck = spawnSync(python, ["-c", "import io,json,sys,zipfile; from PIL import Image; from pathlib import Path; root=Path(sys.argv[1]); archive=type('Folder',(),{'read':lambda self,name:(root/name).read_bytes(),'namelist':lambda self:[p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()]})(); manifest=json.loads(archive.read('export_manifest.json')); assert manifest['split_counts']=={'train':6,'val':1,'test':1}; assert manifest['integrity_check']['passed'] and manifest['integrity_check']['augmented_images_checked']==4; assert manifest['integrity_check']['annotations_checked']==sum(item['annotation_count'] for item in manifest['items']); originals={item['id']:item for item in manifest['items'] if 'augmentation' not in item}; variants=[item for item in manifest['items'] if 'augmentation' in item]; assert len(originals)==len(variants)==4; assert len({item['image'] for item in manifest['items']})==8; assert all(item['split']==originals[item['source_id']]['split']=='train' and item['annotation_count']==originals[item['source_id']]['annotation_count'] for item in variants); assert all(not item['human_reviewed'] for item in variants); [Image.open(io.BytesIO(archive.read(item['image']))).load() for item in variants]; assert all(len(archive.read(item['image'].replace('images/','labels/',1).rsplit('.',1)[0]+'.txt').decode().splitlines())==item['annotation_count'] for item in manifest['items']); print('Augmented YOLO ZIP decoded; every image has verified box counts and matching provenance')", augmentedExport], {windowsHide:true, encoding:"utf8"});
    assert.equal(augmentationCheck.status, 0, augmentationCheck.stderr || augmentationCheck.error?.message);
    await check('element("exportResult").textContent.includes("标注完整性校验通过")', "Export displays the completed runtime image and object integrity checks");
    await check(`JSON.stringify(state.current)===${JSON.stringify(beforeExport)}`, "Augmented export never alters the current annotation or review state");
    await setExportValue("augmentationPreset", "all");
    await check('element("augmentationCopiesLabel").textContent.includes("每种方案") && element("augmentationSummary").textContent.includes("额外生成 16 张") && element("augmentationSummary").textContent.includes("17 倍")', "All-presets mode counts copies per preset and displays the true total");
    await setExportValue("augmentationCopies", 3);
    await check('element("augmentationSummary").textContent.includes("额外生成 24 张") && element("augmentationSummary").textContent.includes("25 倍")', "All-presets mode correctly counts the maximum copy setting");
    await setExportValue("augmentationCopies", 1);
    await check('element("augmentationSummary").textContent.includes("每方案 1 张") && element("augmentationSummary").textContent.includes("含原图共 9 张") && element("augmentationDescription").textContent.includes("不连续叠加")', "All-presets mode explains independent generation and the recommended count");
    await waitFor('!element("createExport").disabled');
    const downloadsBeforeAll = fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith("."));
    await click("#createExport");
    await waitFor('element("exportResult").textContent.includes("训练增强 16 张") && !element("createExport").disabled');
    await check('lastExportResult.images===20 && lastExportResult.augmented_images===16 && lastExportResult.split_counts.train===18 && JSON.stringify(exportRequests.at(-1).augmentation)===JSON.stringify({preset:"all",copies:1,seed:43})', "All-presets selection reaches the backend with correct train-only totals");
    await check('lastExportResult.acceleration.workers===4 && lastExportResult.acceleration.cache_enabled && lastExportResult.acceleration.cache_misses===16', "All-presets export builds its verified local cache without changing output counts");
    await evaluate('window.savedExportProgress=element("exportProgressDetail").textContent;window.savedExportResult=element("exportResult").textContent;renderExportJob({status:"writing",percent:40,completed:40,total:100,images_per_second:12.5,remaining_seconds:5,workers:4,cache_hits:15,cache_errors:1,reused_export_images:20});');
    await check('element("exportProgressDetail").textContent.includes("12.5 张/秒") && element("exportProgressDetail").textContent.includes("预计剩余") && element("exportProgressDetail").textContent.includes("4 路并行") && element("exportProgressDetail").textContent.includes("15 张增强缓存") && element("exportProgressDetail").textContent.includes("已复用旧增强 20 张") && element("exportProgressDetail").textContent.includes("已重新生成")', "Live progress renders speed, ETA, parallelism, export reuse, cache reuse and fallback status");
    await evaluate('element("exportProgressDetail").textContent=savedExportProgress;element("exportResult").textContent=savedExportResult;');
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 4);
    const allExport = path.join(downloads, fs.readdirSync(downloads).find(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".") && !downloadsBeforeAll.includes(name)));
    const allCheck = spawnSync(python, ["-c", "import io,json,sys,zipfile; from PIL import Image; from pathlib import Path; root=Path(sys.argv[1]); archive=type('Folder',(),{'read':lambda self,name:(root/name).read_bytes(),'namelist':lambda self:[p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()]})(); manifest=json.loads(archive.read('export_manifest.json')); assert manifest['split_counts']=={'train':18,'val':1,'test':1}; assert manifest['augmentation']['preset']=='all' and manifest['augmentation']['variants_per_image']==8; assert manifest['integrity_check']['passed'] and manifest['integrity_check']['augmented_images_checked']==16; originals={item['id']:item for item in manifest['items'] if 'augmentation' not in item}; variants=[item for item in manifest['items'] if 'augmentation' in item]; assert len(originals)==4 and len(variants)==16; assert len({item['image'] for item in manifest['items']})==20; assert len(archive.namelist())==len(set(archive.namelist())); assert all({entry['augmentation']['preset'] for entry in variants if entry['source_id']==item['id']}==({'gentle','lighting','quality','horizontal','rotation','mosaic','stitch','fold'} if item['split']=='train' else set()) for item in originals.values()); assert all(item['split']==originals[item['source_id']]['split']=='train' and item['annotation_count']==(sum(originals[slot['id']]['annotation_count'] for slot in item['augmentation']['operations']['placements'])-len(item['augmentation']['hidden_shapes']) if 'geometry_version' in item['augmentation'] else originals[item['source_id']]['annotation_count']) for item in variants); [Image.open(io.BytesIO(archive.read(item['image']))).load() for item in variants]; assert all(len(archive.read(item['image'].replace('images/','labels/',1).rsplit('.',1)[0]+'.txt').decode().splitlines())==item['annotation_count'] for item in manifest['items']); print('All eight presets independently written with matching boxes and unique paths')", allExport], {windowsHide:true, encoding:"utf8"});
    assert.equal(allCheck.status, 0, allCheck.stderr || allCheck.error?.message);
    await check(`JSON.stringify(state.current)===${JSON.stringify(beforeExport)}`, "All-presets export preserves the current annotation and review state");
    await setExportValue("augmentationPreset", "rotation");
    await setExportValue("augmentationCopies", 3);
    await check('element("augmentationDescription").textContent.includes("90°") && element("augmentationDescription").textContent.includes("交换宽高") && element("augmentationSummary").textContent.includes("含原图共 4 张")', "Rotation explains its three angles, changed dimensions and independent copy count");
    const downloadsBeforeRotation = fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith("."));
    await waitFor('!element("createExport").disabled');
    await click("#createExport");
    await waitFor('element("exportResult").textContent.includes("训练增强 6 张") && !element("createExport").disabled');
    await check('lastExportResult.images===10 && lastExportResult.split_counts.train===8 && JSON.stringify(exportRequests.at(-1).augmentation)===JSON.stringify({preset:"rotation",copies:3,seed:43})', "Rotation exports three different angles for every training original without changing validation or test images");
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 5);
    const rotationExport = path.join(downloads, fs.readdirSync(downloads).find(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".") && !downloadsBeforeRotation.includes(name)));
    const rotationCheck = spawnSync(python, ["-c", `
import io,json,math,sys,zipfile
from PIL import Image
from pathlib import Path; root=Path(sys.argv[1]); archive=type('Folder',(),{'read':lambda self,name:(root/name).read_bytes(),'namelist':lambda self:[p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()]})()
manifest=json.loads(archive.read('export_manifest.json'))
assert manifest['split_counts']=={'train':8,'val':1,'test':1}
assert manifest['integrity_check']['passed'] and manifest['integrity_check']['augmented_images_checked']==6
originals={entry['id']:entry for entry in manifest['items'] if 'augmentation' not in entry}
variants=[entry for entry in manifest['items'] if 'augmentation' in entry]
assert len(variants)==6 and all(entry['split']=='train' for entry in variants)
def labels(entry):
    name=entry['image'].replace('images/','labels/',1).rsplit('.',1)[0]+'.txt'
    return [line.split() for line in archive.read(name).decode().splitlines()]
for original in originals.values():
    angles={entry['augmentation']['operations']['rotation_degrees'] for entry in variants if entry['source_id']==original['id']}
    assert angles==({90,180,270} if original['split']=='train' else set())
for entry in variants:
    original=originals[entry['source_id']]
    angle=entry['augmentation']['operations']['rotation_degrees']
    with Image.open(io.BytesIO(archive.read(entry['image']))) as image:
        image.load()
        assert image.size==((480,640) if angle in (90,270) else (640,480))
    old,new=labels(original),labels(entry)
    assert len(old)==len(new)==entry['annotation_count']==original['annotation_count']
    for source,target in zip(old,new):
        assert source[0]==target[0]
        center_x,center_y,width,height=map(float,source[1:])
        expected=([center_y,1-center_x,height,width] if angle==90 else
                  [1-center_x,1-center_y,width,height] if angle==180 else [1-center_y,center_x,height,width])
        assert all(math.isclose(actual,wanted,abs_tol=1e-10) for actual,wanted in zip(map(float,target[1:]),expected))
print('Rotation ZIP: all angles, dimensions, exact normalized boxes and train-only scope verified')
`, rotationExport], {windowsHide:true, encoding:"utf8"});
    assert.equal(rotationCheck.status, 0, rotationCheck.stderr || rotationCheck.error?.message);
    await check(`JSON.stringify(state.current)===${JSON.stringify(beforeExport)}`, "Rotating export copies never edits the original image annotations or review state");
    await setExportValue("augmentationCopies", 1);
    await setExportValue("augmentationPreset", "gentle");
    await check('!element("augmentationCopiesLabel").textContent.includes("每种方案") && element("augmentationSummary").textContent.includes("含原图共 2 张")', "Returning to a single preset restores its original count unit");
    await setExportValue("augmentationPreset", "all");
    for (const width of [1600,760,480]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:1000,deviceScaleFactor:1,mobile:false});
      await sleep(100);
      await evaluate('element("augmentationPreset").scrollIntoView({block:"center"});');
      await check('(()=>{const dialog=element("exportDialog");const rect=dialog.getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth && element("augmentationPreset").clientWidth>100;})()', `Augmentation controls fit and remain scroll-accessible at width ${width}`);
    }
    const augmentationScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"augmentation-export.png"), Buffer.from(augmentationScreenshot.data,"base64"));
    context.diagnostic("Five augmentation presets and all-presets mode, copy totals, safety validation, downloaded YOLO ZIPs and annotation preservation passed");
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    if (process.env.LABELPILOT_EXPORT_CHECK_ONLY === "1") {
      await waitFor('exportPreview.plan?.data.capacity && !element("createExport").disabled');
      await evaluate('element("exportDialog").querySelector(".dialog-body").scrollTop=0');
      fs.writeFileSync(path.join(home, "export-capacity.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data, "base64"));
      assert.deepEqual(errors, [], "No browser runtime errors in the focused folder-export workflow");
      context.diagnostic("Focused folder export, incremental preservation, capacity, augmentation geometry and cache workflow passed");
      return;
    }
    await evaluate('element("exportDialog").close();');
    await click("#cleanButton");
    await waitFor('!element("exportCleaning").hidden && !element("createExport").disabled');
    await check('element("exportImageCount").textContent==="3" && element("exportCleaningSummary").textContent.includes("重复副本 1 张")', "One-click cleaning previews identical duplicate removal");
    await click("#createExport");
    await waitFor('exportRequests.at(-1).clean===true && lastExportResult.images===3');
    await eventually(() => fs.readdirSync(downloads).filter(name => fs.statSync(path.join(downloads,name)).isDirectory() && !name.startsWith(".")).length === 6);
    const cleaningScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"cleaning.png"), Buffer.from(cleaningScreenshot.data,"base64"));
    await evaluate('element("exportDialog").close();');

    await evaluate(`window.requestedTraining=null;
      api=async (route,method,body)=>{
        if(!route.endsWith("/trainings"))return exportApi(route,method,body);
        if(method==="POST"){window.requestedTraining=body;return {};}
        return window.requestedTraining ? [{id:"demo",status:"completed",created_at:"2026-11-18T08:00:00Z",
          progress:{epoch:1,epochs:1,device:"CPU",metrics:{map50_95:0.51,recall:0.62}},options:window.requestedTraining,
          split_counts:{train:2,val:1},cleaned_out:1,weights:${JSON.stringify(secondModel)},has_log:true,has_dataset:true}] : [];
      };`);
    await click("#trainingButton");
    await waitFor('element("trainingDialog").open && element("trainingRuns").textContent.includes("暂无")');
    await check('element("trainingUnit").value==="source_group" && element("trainingMode").value==="fine_tune"', "Training uses capture groups and the local project model by default");
    await evaluate('element("trainingMode").value="scratch"; element("trainingEpochs").value="1";');
    await click("#startTraining");
    await waitFor('element("trainingRuns").textContent.includes("mAP50–95 0.510")');
    await check('requestedTraining.epochs===1 && requestedTraining.mode==="scratch" && !!element("trainingRuns").querySelector("a[download][href$=weights]")', "Training controls submit settings and show metrics and the checkpoint link");
    const trainingScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"training.png"), Buffer.from(trainingScreenshot.data,"base64"));
    await click('[data-use-training="demo"]');
    await waitFor(`state.project.model_path===${JSON.stringify(secondModel)}`);
    await evaluate('element("trainingDialog").close(); api=exportApi;');
    await click("#comparisonButton");
    await waitFor('element("comparisonDialog").open && element("comparisonSet").options[0]?.text==="暂无盲测集" && element("comparisonModels").options.length===1');
    await check(`element("startComparison").disabled && element("comparisonOldPath").value===${JSON.stringify(secondModel)}`, "Model comparison suggests the current weight and waits for a frozen set");
    await click("#openBlindset");
    await waitFor('element("blindsetDialog").open');
    await check('element("blindsetUnit").value==="source_group"', "The blind set defaults to the same capture grouping as training");
    await setExportValue("blindsetName", "月度盲测");
    await setExportValue("blindsetPercent", 100);
    await click("#freezeBlindset");
    await waitFor('!element("blindsetDialog").open && element("comparisonSet").options[0].text.includes("月度盲测")');
    await check('element("comparisonSetInfo").textContent.includes("3 张图") && !element("startComparison").disabled', "A real frozen snapshot is selectable and displays the cleaned image count");
    await click("#browseComparisonOld");
    await waitFor('modelBrowser.listing && !modelBrowser.loading');
    await setExportValue("modelBrowserPath", modelFolder);
    await click("#modelBrowserGo");
    await waitFor(`!modelBrowser.loading && modelBrowser.listing.path===${JSON.stringify(modelFolder)}`);
    await click('[data-model-file='+JSON.stringify(firstModel)+']');
    await check(`element("comparisonOldPath").value===${JSON.stringify(firstModel)} && element("modelPath").value===${JSON.stringify(secondModel)}`, "Selecting a comparison weight leaves the saved preannotation weight intact");
    await setExportValue("comparisonNewPath", secondModel);
    await click("#startComparison");
    await waitFor('!element("comparisonReport").hidden && element("comparisonClassRows").rows.length>1');
    await check('(()=>{const rows=[...element("comparisonClassRows").rows];return rows.some(row=>row.cells[1].textContent!=="0" && row.cells[2].textContent==="0%" && row.cells[5].textContent==="100%" && row.cells[7].textContent==="0") && rows.some(row=>row.cells[1].textContent==="0" && row.cells[2].textContent==="—" && row.cells[4].textContent==="1");})()', "The table shows both models' per-class recall, misses and false positives, plus the no-ground-truth case");
    await click("#downloadComparison");
    const comparisonDownload = await eventually(() => fs.readdirSync(downloads).find(name => /^labelpilot-compare-.+\.json$/.test(name)));
    const comparisonReport = JSON.parse(fs.readFileSync(path.join(downloads, comparisonDownload)));
    assert.equal(comparisonReport.snapshot.name, "月度盲测");
    assert.equal(comparisonReport.options.match_iou, .5);
    const comparisonScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"comparison.png"), Buffer.from(comparisonScreenshot.data,"base64"));
    const setReviewValue = (id, value) => evaluate(`(()=>{const field=element(${JSON.stringify(id)});field.value=${JSON.stringify(value)};field.dispatchEvent(new Event("change",{bubbles:true}));})()`);
    await click('[data-review-label="class_a"][data-review-kind="new_missed"]');
    await waitFor('element("comparisonReviewDialog").open && !element("comparisonFrame").hidden && element("comparisonFrameNewImage").querySelector("img")?.naturalWidth');
    await check('element("comparisonReviewKind").value==="new_missed" && element("comparisonReviewClass").value==="class_a" && element("comparisonFrameOldImage").querySelectorAll(".comparison-frame-box.matched").length===1 && element("comparisonFrameNewImage").querySelector(".comparison-frame-box.truth").textContent.includes("漏检")', "A missed count opens the exact class and image with frozen truth and old/new predictions");
    await setReviewValue("comparisonReviewKind", "newly_missed");
    await waitFor('element("comparisonFrameNewImage").querySelector(".focused")?.textContent.includes("新增漏检")');
    await check('element("comparisonReviewStatus").textContent.includes("1 张图 · 1 个漏检")', "The regression filter highlights the specific newly missed target");
    const reviewScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"comparison-review.png"), Buffer.from(reviewScreenshot.data,"base64"));
    for (const width of [1024, 760, 400]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:850,deviceScaleFactor:1,mobile:false});
      await sleep(100);
      await check('(()=>{const dialog=element("comparisonReviewDialog");const rect=dialog.getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth && element("comparisonFrameNewImage").querySelector("img").clientWidth>100;})()', `Per-image review stays usable at width ${width}`);
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await setReviewValue("comparisonReviewKind", "fixed_missed");
    await waitFor('element("comparisonFrame").hidden && element("comparisonReviewStatus").textContent.includes("0 张图")');
    const fixedClass = await evaluate('comparisonUi.reportData.classes.find(row=>row.old.missed>0 && row.new.matched>0).name');
    await setReviewValue("comparisonReviewClass", fixedClass);
    await waitFor('element("comparisonFrameNewImage").querySelector(".focused")?.textContent.includes("修复漏检")');
    await evaluate('element("comparisonReviewDialog").close();');
    await click('[data-review-label="class_b"][data-review-kind="old_false_positives"]');
    await waitFor('element("comparisonFrameOldImage").querySelector(".comparison-frame-box.false-positive") && !element("comparisonFrame").hidden');
    await check('element("comparisonReviewKind").value==="old_false_positives" && element("comparisonReviewStatus").textContent.includes("1 个误检") && !element("comparisonFrameOldImage").querySelector(".comparison-frame-box.truth")', "The false-positive count opens the negative image and renders its unmatched prediction");
    await evaluate('element("comparisonReviewDialog").close();');
    for (const width of [1024, 760, 400]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:850,deviceScaleFactor:1,mobile:false});
      await sleep(100);
      await check('(()=>{const dialog=element("comparisonDialog");const rect=dialog.getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth && element("comparisonOldPath").clientWidth>100;})()', `Model comparison remains usable at width ${width}`);
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await evaluate('element("comparisonDialog").close();');
    await click("#comparisonButton");
    await waitFor('!element("comparisonReport").hidden && element("comparisonRunStatus").textContent==="对比完成"');
    await evaluate('element("comparisonDialog").close();');
    const originalItemId = await evaluate('state.current.item.id');
    const originalStoredAnnotation = await evaluate('(async()=>JSON.stringify(await api(projectUrl("/items/"+state.current.item.id))))()');
    await click("#newProjectButton");
    await evaluate(`window.imageSelectionApi=api;window.nativeSelectionRequests=[];api=async(url,method,body)=>{
      if(url!=="/api/images/select")return imageSelectionApi(url,method,body);
      nativeSelectionRequests.push(body);
      return new Promise((resolve,reject)=>{window.finishNativeSelection=resolve;window.failNativeSelection=reject;});
    };`);
    await click("#chooseImageFiles");
    await waitFor('projectImages.selecting && nativeSelectionRequests.length===1');
    await check('nativeSelectionRequests[0].mode==="file" && element("chooseImageFiles").disabled && element("chooseImageFolder").disabled && element("newImageRoot").disabled && element("createProject").disabled && element("newImageSelection").textContent.includes("Windows")', "The button requests the native file picker and prevents repeat selection or import while it is open");
    await evaluate('selectLocalImages("folder");finishNativeSelection({cancelled:true});');
    await waitFor('!projectImages.selecting');
    await check(`nativeSelectionRequests.length===1 && state.project.id==="test" && JSON.stringify(state.current)===${JSON.stringify(beforeExport)} && projectImages.files.length===0 && element("newImageRoot").value===""`, "Cancelling the native picker leaves the project, annotation and previous paths unchanged");
    await click("#chooseImageFiles");
    await waitFor('projectImages.selecting && nativeSelectionRequests.length===2');
    await evaluate('failNativeSelection(new Error("Native picker fixture failure"));');
    await waitFor('!projectImages.selecting && [...document.querySelectorAll(".toast")].some(node=>node.textContent.includes("Native picker fixture failure"))');
    await check('projectImages.files.length===0 && !element("chooseImageFiles").disabled && !element("createProject").disabled', "Native window failures preserve selection and restore the controls with a visible error");
    await click("#chooseImageFiles");
    await waitFor('projectImages.selecting && nativeSelectionRequests.length===3');
    await evaluate(`finishNativeSelection({cancelled:false,image_root:${JSON.stringify(selectionFolder)},image_files:["image_0.png","image_1.png"]});`);
    await waitFor('!projectImages.selecting && projectImages.files.length===2');
    await check(`element("newImageRoot").value===${JSON.stringify(selectionFolder)} && element("newImageSelection").textContent.includes("仅导入已选 2 张") && !element("useEntireImageFolder").hidden`, "Native selection automatically fills the full Chinese path and explicit file subset without typing an address");
    await click("#chooseImageFolder");
    await waitFor('projectImages.selecting && nativeSelectionRequests.length===4');
    await check(`nativeSelectionRequests[3].mode==="folder" && nativeSelectionRequests[3].path===${JSON.stringify(selectionFolder)}`, "Folder selection starts at the previously selected local folder");
    await evaluate('finishNativeSelection({cancelled:true});');
    await waitFor('!projectImages.selecting');
    await check('projectImages.files.length===2', "Cancelling a later folder pick preserves the already confirmed file subset");
    for (const width of [1600,760,480]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:1000,deviceScaleFactor:1,mobile:false});
      await sleep(100);
      await check('(()=>{const dialog=element("projectDialog"),rect=dialog.getBoundingClientRect();return rect.left>=0 && rect.right<=innerWidth && rect.top>=0 && rect.bottom<=innerHeight && dialog.scrollWidth<=dialog.clientWidth;})()', `The project selection form fits the viewport at width ${width}`);
    }
    fs.writeFileSync(path.join(home,"image-picker.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));
    await evaluate('api=imageSelectionApi;');
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await setExportValue("newProjectName", "Selected images");
    await setExportValue("newClasses", "Raw_Label-v1\nclass_b");
    await click("#createProject");
    await waitFor('state.project.id!=="test" && state.project.total===2 && state.current && !state.busy && !element("projectDialog").open');
    const selectedProjectId = await evaluate('state.project.id');
    await check('state.items.length===2 && state.project.classes[0].name==="Raw_Label-v1" && state.current.width===640 && state.current.height===480', "Selected image files open in the annotation canvas with original custom labels");
    await press("r","KeyR");
    await mouseClick(await point([100,100]));
    await mouseClick(await point([240,240]));
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('!element("labelPicker").open && state.current.document.shapes.length===1');
    const selectedItemId = await evaluate('state.current.item.id');
    await press("e","KeyE");
    await waitFor(`state.current.item.id!==${JSON.stringify(selectedItemId)} && !state.busy`);
    await check(`(async()=>(await api(projectUrl("/items/"+${JSON.stringify(selectedItemId)}))).status==="reviewed")()`, "R, Q and E annotate, save and review newly chosen images through the real backend");
    fs.copyFileSync(path.join(images,"image_0.png"), path.join(selectionFolder,"later_added.png"));
    await click("#refreshButton");
    await waitFor('!state.busy && state.items.length===2');
    await evaluate('window.beforeImportReload=true;');
    await cdp("Page.reload");
    await waitFor(`window.beforeImportReload!==true && typeof state!=="undefined" && state.project?.id===${JSON.stringify(selectedProjectId)} && state.current && !state.busy`);
    await check(`(async()=>state.items.length===2 && (await api(projectUrl("/items/"+${JSON.stringify(selectedItemId)}))).status==="reviewed")()`, "Reload and rescan preserve the selected subset and saved annotations without adding other images");
    await click("#newProjectButton");
    await evaluate(`window.imageSelectionApi=api;api=async(url,method,body)=>url==="/api/images/select" ? {cancelled:false,image_root:${JSON.stringify(selectionFolder)},image_files:[]} : imageSelectionApi(url,method,body);`);
    await click("#chooseImageFolder");
    await waitFor('!projectImages.selecting && projectImages.files.length===0');
    await evaluate('api=imageSelectionApi;');
    await check('projectImages.files.length===0 && element("useEntireImageFolder").hidden', "Folder selection exits file-subset mode instead of retaining a hidden filter");
    await setExportValue("newProjectName", "Whole folder");
    await setExportValue("newClasses", "Raw_Label-v1\nclass_b");
    await click("#createProject");
    await waitFor(`state.project.id!==${JSON.stringify(selectedProjectId)} && state.project.total===6 && state.current && !state.busy`);
    await check('state.items.length===6 && state.items.some(item=>item.photo_id==="嵌套")', "Folder import includes nested images while excluding unsupported files");
    await check(`(async()=>JSON.stringify(await api("/api/projects/test/items/"+${JSON.stringify(originalItemId)}))===${JSON.stringify(originalStoredAnnotation)})()`, "Choosing new datasets never overwrites annotations in the original project");
    context.diagnostic("Stubbed native-picker responses verify button requests, cancellation, errors and automatic paths; real backend imports, persistence and annotation saving passed");
    const labelDownloads = path.join(home, "label-downloads");
    fs.mkdirSync(labelDownloads);
    await cdp("Browser.setDownloadBehavior", {behavior:"allow", downloadPath:labelDownloads});
    await check('!element("exportLabelsButton").disabled && element("exportLabelsButton").closest(".inspector")!==null', "A standalone label export button is available in the right inspector");
    await evaluate('setBusy(true);exportLabels();');
    await check('element("exportLabelsButton").disabled', "Label export is disabled while an operation is busy");
    await evaluate('setBusy(false);(()=>{const project=state.project;state.project=null;try{exportLabels();}finally{state.project=project;}})();');
    assert.equal(fs.readdirSync(labelDownloads).length, 0, "Busy or missing-project states cannot download labels");
    await click("#newLabelInput");
    await cdp("Input.insertText", {text:"Unused_Label-v2_样本"});
    await evaluate('window.beforeLabelExportApi=api;api=async(url,method,body)=>{if(method==="POST" && url.endsWith("/labels"))await new Promise(resolve=>{window.continueLabelCreation=resolve;});return beforeLabelExportApi(url,method,body);};');
    await click("#addLabelButton");
    await waitFor('element("addLabelButton").disabled && typeof continueLabelCreation==="function"');
    await evaluate('exportLabels();');
    await check('element("exportLabelsButton").disabled', "Pending label creation cannot export a stale class list");
    assert.equal(fs.readdirSync(labelDownloads).length, 0);
    await evaluate('continueLabelCreation();');
    await waitFor('state.project.classes.at(-1).name==="Unused_Label-v2_样本" && !element("exportLabelsButton").disabled');
    await evaluate('api=beforeLabelExportApi;');
    const labelExportState = await evaluate('JSON.stringify({current:state.current,dirty:state.dirty,activeClass:state.activeClass,classes:state.project.classes})');
    const labelProjectId = await evaluate('state.project.id');
    const expectedLabelText = await evaluate('state.project.classes.map(item=>item.name).join("\\n")+"\\n"');
    await click("#newLabelInput");
    await cdp("Input.insertText", {text:"not_submitted"});
    await click("#classesTab");
    for (const width of [1600,1024,760]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:1000,deviceScaleFactor:1,mobile:false});
      await sleep(100);
      await check('(()=>{const button=element("exportLabelsButton"),rect=button.getBoundingClientRect(),panel=button.closest(".inspector").getBoundingClientRect();return getComputedStyle(button).display!=="none" && rect.width>0 && rect.left>=panel.left && rect.right<=panel.right && !button.disabled;})()', `The label export button stays visible and fits the inspector at width ${width}`);
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await click("#exportLabelsButton");
    const downloadedLabels = path.join(labelDownloads, "classes.txt");
    await eventually(() => fs.existsSync(downloadedLabels));
    assert.equal(fs.readFileSync(downloadedLabels, "utf8"), expectedLabelText, "Downloaded classes preserve exact UTF-8 names, appended unused labels and class ID order, excluding unsubmitted input");
    await check(`JSON.stringify({current:state.current,dirty:state.dirty,activeClass:state.activeClass,classes:state.project.classes})===${JSON.stringify(labelExportState)} && !element("exportDialog").open`, "Standalone label export never saves, reviews or changes image annotations or opens dataset export");
    assert.deepEqual(fs.readdirSync(labelDownloads), ["classes.txt"], "Standalone export downloads no image, annotation or ZIP files");
    const reusedLabels = await evaluate(`(async()=>await api("/api/projects","POST",{name:"Reuse exported labels",image_root:${JSON.stringify(selectionFolder)},class_map_path:${JSON.stringify(downloadedLabels)}}))()`);
    assert.equal(reusedLabels.classes.map(label=>label.name).join("\n")+"\n", expectedLabelText, "The downloaded classes.txt imports into a new project with identical names and IDs");
    const labelDownloadsAfterReload = path.join(home, "label-downloads-after-reload");
    fs.mkdirSync(labelDownloadsAfterReload);
    await cdp("Browser.setDownloadBehavior", {behavior:"allow", downloadPath:labelDownloadsAfterReload});
    await evaluate('window.beforeLabelExportReload=true;');
    await cdp("Page.reload");
    await waitFor(`window.beforeLabelExportReload!==true && typeof state!=="undefined" && state.project?.id===${JSON.stringify(labelProjectId)} && state.current && !state.busy && !element("exportLabelsButton").disabled`);
    await click("#exportLabelsButton");
    const labelsAfterReload = path.join(labelDownloadsAfterReload, "classes.txt");
    await eventually(() => fs.existsSync(labelsAfterReload));
    assert.equal(fs.readFileSync(labelsAfterReload, "utf8"), expectedLabelText, "Standalone label export still includes persisted new classes after a reload");
    assert.equal(fs.readFileSync(downloadedLabels, "utf8"), expectedLabelText, "Reuse and later exports never overwrite the original class file");
    context.diagnostic("Standalone classes.txt download, unused custom classes, Unicode, ID order, pending input, busy guards, annotation preservation, real reimport and reload passed");

    await check('!element("importLabelsButton").disabled && element("importLabelsButton").parentElement===element("exportLabelsButton").parentElement', "Label import is available beside label export in the right inspector");
    await evaluate('setBusy(true);');
    await check('element("importLabelsButton").disabled', "Label import is disabled while the workbench is busy");
    await evaluate('setBusy(false);addShape([[20,20],[80,20],[80,80],[20,80]],"rectangle");');
    const beforeLabelImport = await evaluate('JSON.stringify({current:state.current,dirty:state.dirty,selected:state.selected,activeClass:state.activeClass,undo:state.undo,redo:state.redo})');
    const beforeLabelImportSaved = await evaluate('(async()=>JSON.stringify(await api(itemUrl())))()');
    const labelImportOriginalNames = await evaluate('state.project.classes.map(label=>label.name)');
    const labelImportFile = path.join(home, "import-classes.txt");
    const labelImportText = "\ufeffImported_Raw-v3\r\n" + labelImportOriginalNames[0] + "\r\nImported_Raw-v3\r\nImported_样本\r\n";
    fs.writeFileSync(labelImportFile, labelImportText, "utf8");
    await cdp("Page.setInterceptFileChooserDialog", {enabled:true});
    await click("#importLabelsButton");
    await eventually(() => labelFileChooser);
    assert.equal(labelFileChooser.mode, "selectSingle", "The import button opens a real single-file chooser rather than asking for a path");
    await cdp("DOM.setFileInputFiles", {backendNodeId:labelFileChooser.backendNodeId, files:[labelImportFile]});
    await cdp("Page.setInterceptFileChooserDialog", {enabled:false});
    await waitFor('state.project.classes.at(-1).name==="Imported_样本" && !state.busy');
    const labelImportNames = [...labelImportOriginalNames, "Imported_Raw-v3", "Imported_样本"];
    await check('JSON.stringify(state.project.classes.map(label=>label.name))===' + JSON.stringify(JSON.stringify(labelImportNames)), "File import appends new names in file order and skips existing and duplicate names without translating");
    await check('JSON.stringify({current:state.current,dirty:state.dirty,selected:state.selected,activeClass:state.activeClass,undo:state.undo,redo:state.redo})===' + JSON.stringify(beforeLabelImport), "Import preserves unsaved boxes, selection, active class and undo history");
    await check('(async()=>JSON.stringify(await api(itemUrl()))===' + JSON.stringify(beforeLabelImportSaved) + ')()', "Import does not save or review the current image");
    const setLabelFile = async filename => {
      const document = await cdp("DOM.getDocument");
      const input = await cdp("DOM.querySelector", {nodeId:document.root.nodeId, selector:"#importLabelsFile"});
      await cdp("DOM.setFileInputFiles", {nodeId:input.nodeId, files:[filename]});
    };
    await evaluate('document.querySelectorAll(".toast").forEach(node=>node.remove());');
    await setLabelFile(labelImportFile);
    await waitFor('!state.busy && Array.from(document.querySelectorAll(".toast")).some(node=>node.textContent.includes("新增 0 个"))');
    await check('element("importLabelsFile").value==="" && state.project.classes.length===' + labelImportNames.length, "Reselecting the same file is supported and never duplicates labels");
    const invalidLabelFile = path.join(home, "invalid-labels.json");
    fs.writeFileSync(invalidLabelFile, '["Should_Not_Be_Added", 12]', "utf8");
    await setLabelFile(invalidLabelFile);
    await waitFor('!state.busy && !!document.querySelector(".toast.error")');
    await check('JSON.stringify(state.project.classes.map(label=>label.name))===' + JSON.stringify(JSON.stringify(labelImportNames)), "An invalid label file reports an error without partial imports");
    const unicodeLabelFile = path.join(home, "invalid-encoding.txt");
    fs.writeFileSync(unicodeLabelFile, Buffer.from([0xff, 0xfe, 0x41]));
    await setLabelFile(unicodeLabelFile);
    await waitFor('!state.busy && Array.from(document.querySelectorAll(".toast.error")).some(node=>node.textContent.includes("UTF-8"))');
    for (const width of [1600,1024,760]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:1000,deviceScaleFactor:1,mobile:false});
      await check('(()=>{const imported=element("importLabelsButton").getBoundingClientRect(),exported=element("exportLabelsButton").getBoundingClientRect(),panel=element("importLabelsButton").closest(".inspector").getBoundingClientRect();return imported.width>0 && imported.left>=exported.right && Math.abs(imported.top-exported.top)<2 && imported.right<=panel.right;})()', "Import and export buttons remain side by side within the inspector at width " + width);
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await click("#saveButton");
    await waitFor('!state.dirty && !state.busy');
    await evaluate('window.beforeLabelImportReload=true;');
    await cdp("Page.reload");
    await waitFor('window.beforeLabelImportReload!==true && typeof state!=="undefined" && state.current && !state.busy && state.project.classes.at(-1).name==="Imported_样本"');
    await check('JSON.stringify(state.project.classes.map(label=>label.name))===' + JSON.stringify(JSON.stringify(labelImportNames)), "Imported labels persist after a real browser reload");
    assert.equal(fs.readFileSync(labelImportFile, "utf8"), labelImportText, "Import never overwrites the selected source label file");
    context.diagnostic("Real file chooser, UTF-8 file upload, append-only labels, duplicate and invalid files, annotation preservation, responsive layout and reload persistence passed");

    await click("#classesTab");
    await check('element("classList").querySelectorAll("[data-delete-label]").length===state.project.classes.length', "Every class has a standalone accessible delete button in the label list");
    const removedLabel = "Imported_Raw-v3";
    const deleteSelector = '[data-delete-label="' + removedLabel + '"]';
    const retainedActive = "Imported_样本";
    await evaluate('state.activeClass=state.project.classes.findIndex(label=>label.name===' + JSON.stringify(retainedActive) + ');renderClasses();');
    const deletionSnapshot = await evaluate('JSON.stringify({current:state.current,dirty:state.dirty,selected:state.selected,undo:state.undo,redo:state.redo})');
    const storedBeforeDeletion = await evaluate('(async()=>JSON.stringify(await api(itemUrl())))()');
    await click(deleteSelector);
    await eventually(() => lastLabelDeletionPrompt);
    assert.ok(lastLabelDeletionPrompt.includes("ID") && lastLabelDeletionPrompt.includes("模型"), "Deletion confirmation explains ID shifts and old model compatibility");
    await check('state.project.classes.some(label=>label.name===' + JSON.stringify(removedLabel) + ') && !state.busy', "Cancelling deletion preserves the complete class table");
    await evaluate('setBusy(true);');
    await check('Array.from(element("classList").querySelectorAll("[data-delete-label]")).every(button=>button.disabled)', "All label deletion buttons are disabled while busy");
    await evaluate('setBusy(false);');
    acceptLabelDeletion = true;
    await click(deleteSelector);
    await waitFor('!state.busy && !state.project.classes.some(label=>label.name===' + JSON.stringify(removedLabel) + ')');
    await check('state.project.classes[state.activeClass].name===' + JSON.stringify(retainedActive) + ' && state.project.classes.every((label,index)=>label.id===index)', "Deleting a preceding unused class preserves the active label name and rebuilds contiguous IDs");
    await check('JSON.stringify({current:state.current,dirty:state.dirty,selected:state.selected,undo:state.undo,redo:state.redo})===' + JSON.stringify(deletionSnapshot), "Deleting an unused label never edits boxes, saved versions or undo history");
    await check('(async()=>JSON.stringify(await api(itemUrl()))===' + JSON.stringify(storedBeforeDeletion) + ')()', "Deletion leaves the stored image annotations unchanged");
    await evaluate('document.querySelectorAll(".toast").forEach(node=>node.remove());');
    const usedName = await evaluate('state.current.document.shapes[0].label');
    await click('[data-delete-label="' + usedName + '"]');
    await waitFor('Array.from(document.querySelectorAll(".toast.error")).some(node=>node.textContent.includes("引用"))');
    await check('state.project.classes.some(label=>label.name===' + JSON.stringify(usedName) + ')', "A label referenced by current boxes cannot be deleted");
    await evaluate('window.deletionApi=api;api=async(url,method,body)=>{if(url.endsWith("/labels/delete"))throw new Error("simulated delete failure");return deletionApi(url,method,body);};');
    await click('[data-delete-label="' + retainedActive + '"]');
    await waitFor('!state.busy && Array.from(document.querySelectorAll(".toast.error")).some(node=>node.textContent.includes("simulated delete failure"))');
    await check('state.project.classes.some(label=>label.name===' + JSON.stringify(retainedActive) + ') && !element("importLabelsButton").disabled', "A failed deletion preserves classes and restores controls");
    await evaluate('api=deletionApi;');
    await evaluate('document.querySelectorAll(".toast").forEach(node=>node.remove());');
    await evaluate('(async()=>{state.undo.push({shapes:[{label:' + JSON.stringify(retainedActive) + '}]});try{await deleteLabel(' + JSON.stringify(retainedActive) + ');}finally{state.undo.pop();}})()');
    await check('state.project.classes.some(label=>label.name===' + JSON.stringify(retainedActive) + ') && Array.from(document.querySelectorAll(".toast.error")).some(node=>node.textContent.includes("撤销记录"))', "A label referenced only by local undo history is protected from deletion");
    acceptLabelDeletion = false;
    for (const width of [1600,1024,760]) {
      await cdp("Emulation.setDeviceMetricsOverride", {width,height:1000,deviceScaleFactor:1,mobile:false});
      await check('Array.from(element("classList").querySelectorAll("[data-delete-label]")).every(button=>{const rect=button.getBoundingClientRect(),panel=button.closest(".inspector").getBoundingClientRect();return rect.width>0 && rect.left>=panel.left && rect.right<=panel.right;})', "Label delete buttons fit the inspector at width " + width);
    }
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    fs.writeFileSync(path.join(home,"label-delete-workspace.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));
    await evaluate('window.beforeLabelDeleteReload=true;');
    await cdp("Page.reload");
    await waitFor('window.beforeLabelDeleteReload!==true && typeof state!=="undefined" && state.current && !state.busy');
    await check('!state.project.classes.some(label=>label.name===' + JSON.stringify(removedLabel) + ') && state.project.classes.some(label=>label.name===' + JSON.stringify(retainedActive) + ')', "Deleted labels stay removed after a real reload while retained labels remain available");
    context.diagnostic("Label deletion confirmation, cancellation, busy guards, data preservation, active label stability, failed requests, responsive layout and reload persistence passed");
    await click("#classesTab");
    await evaluate('state.activeClass=state.project.classes.findIndex(label=>label.name===' + JSON.stringify(retainedActive) + ');state.selected=-1;renderClasses();element("shapeClass").value=' + JSON.stringify(retainedActive) + ';');
    acceptLabelDeletion = true;
    await click('[data-delete-label="' + retainedActive + '"]');
    await waitFor('!state.busy && !state.project.classes.some(label=>label.name===' + JSON.stringify(retainedActive) + ')');
    await check('state.activeClass>=0 && state.activeClass<state.project.classes.length && state.project.classes.some(label=>label.name===element("shapeClass").value)', "Deleting the active unused label selects a valid replacement in both class controls");
    acceptLabelDeletion = false;
    await click("#objectsTab");

    await evaluate(`(async()=>{
      const project=await api("/api/projects","POST",{name:"Efficiency modes",image_root:${JSON.stringify(efficiencyFrames)},
        classes:["part","another"],model_path:${JSON.stringify(firstModel)}});
      state.projects.push(project);
      element("projectSelect").add(new Option(project.name,project.id));
      await selectProject(project.id);
    })()`);
    await waitFor('state.current?.item.photo_id==="part_000" && !state.busy');
    const changeMode = mode => setReviewValue("efficiencyMode", mode);
    await changeMode("fourpoint");
    await waitFor('state.tool==="fourpoint"');
    for (const xy of [[75,50],[75,117],[35,80],[115,80]]) await mouseClick(await point(xy));
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('!element("labelPicker").open && state.current.document.shapes.length===1');
    await check('state.tool==="fourpoint" && Math.abs(bounds(state.current.document.shapes[0])[0]-35)<1 && Math.abs(bounds(state.current.document.shapes[0])[3]-117)<1', "Four edge clicks yield a labeled rectangle, and the mode stays ready for the next object");
    for (const xy of [[217,150],[217,186],[198,168],[236,168]]) await mouseClick(await point(xy));
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('!element("labelPicker").open && state.current.document.shapes.length===2');
    await evaluate('selectShape(0)');
    await changeMode("fast");
    await waitFor('element("fastControls").hidden===false && state.selected===0');
    await press("]","BracketRight");
    await waitFor('state.selected===1');
    await press("2","Digit2");
    await check('(()=>{const [l,t,r,b]=bounds(state.current.document.shapes[1]),[x,y]=screenPoint([(l+r)/2,(t+b)/2]);return state.current.document.shapes[1].label==="another" && Math.abs(x-viewport().width/2)<2 && Math.abs(y-viewport().height/2)<2;})()', "Fast review centers the next box and reassigns its class from the keyboard");
    await click("#fastFull");
    await check('state.selected===-1 && state.dirty', "Returning to the whole frame preserves edits for its human review");
    await changeMode("sequence");
    await click('[data-shape="0"]');
    await click("#markFirstFrame");
    await waitFor('!state.busy && element("efficiencyHint").textContent.includes("起点 part_000")');
    await click("#inheritNext");
    await waitFor('state.current?.item.photo_id==="part_001" && !state.busy && state.current.status==="draft"');
    await check('state.current.document.shapes.length===1 && state.current.document.shapes[0].annotation_origin==="inherit_previous"', "Inheriting the selected box lands on the next same-sequence frame with a draft");

    const endpointFrame = await evaluate('state.items.find(item=>item.photo_id==="part_003").id');
    await click(`[data-item="${endpointFrame}"]`);
    await waitFor('state.current?.item.photo_id==="part_003" && !state.busy');
    await changeMode("prompt");
    await waitFor('state.tool==="prompt"');
    await mouseClick(await point([125,78]));
    await waitFor('!element("acceptPrompt").disabled');
    await click("#promptNegative");
    await mouseClick(await point([258,166]));
    await waitFor('!element("acceptPrompt").disabled');
    await click("#acceptPrompt");
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('!element("labelPicker").open && state.current.document.shapes.length===1');
    await check('bounds(state.current.document.shapes[0]).every((coord,index)=>Math.abs(coord-[101,50,181,117][index])<1)', "Real local point prompting proposes the target box and accepts it through the standard label picker");
    await changeMode("sequence");
    await click('[data-shape="0"]');
    await click("#previewLastFrame");
    await waitFor('element("sequenceDialog").open && element("sequenceTarget").options[0]?.text==="part_002"');
    await check('element("sequenceSummary").textContent.includes("1 张草稿") && element("sequencePreview").querySelector(".comparison-frame-box")!==null', "Keyframe interpolation previews the intermediate box and skips the already inherited draft");
    await click("#sequenceApply");
    await waitFor('!element("sequenceDialog").open && state.items.find(item=>item.photo_id==="part_002")?.status==="draft"');

    await click("#similarityButton");
    await click("#scanSimilarity");
    await waitFor('!element("similarityResults").hidden && element("similarityCards").querySelectorAll("input").length===2');
    await click("#similarityKeepRecommended");
    await check('element("similaritySelectionInfo").textContent.includes("队列保留 1 张") && element("similarityCards").querySelectorAll("input:checked").length===1', "Visual screening groups a PNG and its re-encoded JPEG and allows retaining the representative");
    const similarityScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"similarity-review.png"), Buffer.from(similarityScreenshot.data,"base64"));
    await click("#applySimilarity");
    await waitFor('!element("similarityDialog").open && !state.busy && element("statusSelect").value==="curated" && state.items.length===1');

    await click("#auditButton");
    await click("#startAudit");
    await waitFor('element("auditStatus").textContent.includes("扫描完成") && element("auditStatus").textContent.includes("疑点 1 张")');
    await click("#openAuditQueue");
    await waitFor('!element("auditFrameBar").hidden && state.current?.item.photo_id==="part_002"');
    await check('element("auditFrameReasons").textContent.includes("类别冲突 1") && state.current.document.shapes[0].label==="part"', "Suspicion review opens the flagged frame next to its unchanged manual label");
    await click("#toggleAuditOverlay");
    await check('element("toggleAuditOverlay").getAttribute("aria-pressed")==="false"', "The audit hint overlay can be toggled while the frame stays editable");
    await click("#dismissAuditFrame");
    await waitFor('state.items.length===0 && element("auditFrameBar").hidden && !state.current');

    await setReviewValue("statusSelect", "");
    await waitFor('!state.busy && state.items.length===6 && state.current?.item.photo_id==="part_000"');
    const resumeItem = await evaluate('state.items.find(item=>item.photo_id==="part_003").id');
    const prefetchItem = await evaluate('state.items.find(item=>item.photo_id==="part_004").id');
    await click(`[data-item="${resumeItem}"]`);
    await waitFor('state.current?.item.photo_id==="part_003" && !state.busy');
    await waitFor(`performance.getEntriesByType("resource").some(entry=>entry.name.endsWith("/items/${prefetchItem}/image"))`);
    await check('!element("autoDraft").checked', "The draft preference survives workspace navigation");
    await click("#autoDraft");
    await box([21,158],[55,185]);
    await press("q","KeyQ");
    await waitFor('state.current.document.shapes.length===2 && !state.dirty && element("autoSaveStatus").textContent.includes("自动保存")');
    const savedVersion = await evaluate('state.current.version');
    await evaluate('zoom(1.35); window.beforeResumeReload=true;');
    const savedZoom = await evaluate('state.scale');
    await waitFor(`(()=>{const remembered=JSON.parse(localStorage.getItem("labelpilot-position-"+state.project.id));return remembered?.version===${savedVersion} && remembered.selected===1 && Math.abs(remembered.scale-${savedZoom})<.001;})()`);
    await cdp("Page.reload");
    await waitFor(`window.beforeResumeReload!==true && typeof state!=="undefined" && !state.busy && state.current?.item.id===${JSON.stringify(resumeItem)}`);
    const resumedView = await evaluate('({version:state.current.version,status:state.current.status,selected:state.selected,scale:state.scale,remembered:JSON.parse(localStorage.getItem("labelpilot-position-"+state.project.id))})');
    await check(`state.current.version===${savedVersion} && state.current.status==="draft" && state.selected===1 && Math.abs(state.scale-${savedZoom})<.001`, "Idle editing saves a draft and a reload restores the image, box selection and zoom: " + JSON.stringify({savedVersion,savedZoom,...resumedView}));

    await click("#automationButton");
    await waitFor('element("automationDialog").open && !element("runIntake").disabled');
    const originalWorkflowFolder = await evaluate('element("workflowFolder").value');
    await click("#browseWorkflowFolder");
    await waitFor('element("imageBrowserDialog").open && imageBrowser.valid && !imageBrowser.loading');
    await check('imageBrowser.target==="workflowFolder" && imageBrowser.mode==="folder"', "Automation retains its local folder browser alongside native project image selection");
    await click("#cancelImageBrowser");
    await check(`element("workflowFolder").value===${JSON.stringify(originalWorkflowFolder)} && element("automationDialog").open`, "Cancelling the automation folder browser preserves its recipe and open dialog");
    await click("#workflowRepresentatives");
    await click("#runIntake");
    await waitFor('document.querySelector("[data-workflow-run]")?.textContent.includes("待审核 1 张")');
    await check('element("workflowRuns").textContent.includes("暂缓 1 张") && !!element("workflowRuns").querySelector("[data-workflow-action=triage]")', "The new batch pipeline groups similar images, prelabels the representative and exposes its review queue");
    const workflowScreenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(home,"automation.png"), Buffer.from(workflowScreenshot.data,"base64"));
    await click('[data-workflow-action="triage"]');
    await waitFor('!element("automationDialog").open && element("statusSelect").value==="triage" && state.items.length===1 && !state.busy');
    await check('state.current.status==="predicted" && element("imageList").textContent.includes("无候选框")', "Automated routing keeps empty outputs pending for human review");

    const createTask = async (task, label) => {
      await click("#newProjectButton");
      await waitFor('element("projectDialog").open');
      await click(`.task-option:has(input[value="${task}"])`);
      await setExportValue("newProjectName", task);
      await setExportValue("newClasses", label);
      await evaluate(`element("newImageRoot").value=${JSON.stringify(efficiencyFrames)}; element("newImageRoot").dispatchEvent(new Event("input"));`);
      await click("#createProject");
      await waitFor(`state.project.task_type==="${task}" && state.current && !state.busy && !element("projectDialog").open`);
    };
    if (await evaluate('element("autoDraft").checked')) await click("#autoDraft");
    await click("#newProjectButton");
    await check('document.querySelector(".logo img").naturalWidth>0 && document.querySelectorAll(".task-option").length===6 && !!document.querySelector(".task-option input[value=multitask]")',
      "The RealityLoop logo loads and the project dialog offers six task types including same-image multitask");
    const taskNamesFit = `Array.from(document.querySelectorAll(".task-option")).every(tile =>
      tile.querySelector("span").getBoundingClientRect().right <= tile.getBoundingClientRect().right)`;
    await check(taskNamesFit, "Task names and descriptions fit inside the desktop choices");
    fs.writeFileSync(path.join(home,"task-selection.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));
    await cdp("Emulation.setDeviceMetricsOverride", {width:420,height:850,deviceScaleFactor:1,mobile:false});
    await sleep(80);
    await check(taskNamesFit, "Task names and descriptions also fit on a narrow screen");
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await evaluate('element("projectDialog").close()');
    await createTask("segment", "part");
    await check(`element("projectTask").textContent==="实例分割" && !document.querySelector('[data-tool="rectangle"]').hidden`,
      "Instance projects expose both box prompts and contour tools with a task-specific header");
    await check('!element("sam3Button").hidden', "Instance projects expose the local SAM3 assistant");
    await click("#sam3Button");
    await waitFor('element("sam3Dialog").open && element("sam3Status").textContent.includes("选择 SAM3")');
    await check('element("sam3Generate").disabled && element("sam3Label").value==="part"',
      "SAM3 stays idle without local weights and preserves the project label name");
    await evaluate('element("sam3Dialog").close()');
    await evaluate(`window.sam3BaseApi=api;window.sam3Calls=[];window.sam3Saved={configured:false,installed:true,running:false,ready:false,device:"cuda",backend:"pytorch",python_executable:"C:/isolated/python.exe",message:"SAM3 test ready"};api=async(path,method,body)=>{
      if(path==="/api/sam3")return sam3Saved;
      if(path==="/api/sam3/select"){sam3Calls.push(body);return{cancelled:false,path:"C:/local/sam3-onnx"};}
      if(path==="/api/sam3/config"){sam3Calls.push(body);sam3Saved={...sam3Saved,...body,configured:true};return sam3Saved;}
      if(path.endsWith("/sam3")){sam3Calls.push(body);return{label:body.label,candidates:[{score:.91,points:[[150,140],[200,140],[200,190],[150,190]]}]};}
      return sam3BaseApi(path,method,body);
    };`);
    await click("#sam3Button");
    await waitFor('element("sam3Dialog").open && element("sam3PythonPath").value.includes("isolated")');
    await evaluate('element("sam3Backend").value="onnx";element("sam3Backend").dispatchEvent(new Event("change",{bubbles:true}))');
    await check('element("sam3Generate").disabled && !element("sam3CheckpointPath").value',
      "Switching SAM3 formats clears stale weights and blocks inference until saved");
    await click("#sam3BrowseCheckpoint");
    await waitFor('element("sam3CheckpointPath").value==="C:/local/sam3-onnx"');
    await check('sam3Calls.some(call=>call.mode==="sam3_onnx")', "ONNX selection requests a native model folder picker");
    await click("#sam3SaveConfig");
    await waitFor('!element("sam3Generate").disabled');
    await check('sam3Saved.backend==="onnx" && sam3Saved.checkpoint_path==="C:/local/sam3-onnx"',
      "SAM3 configuration persists the ONNX backend and selected local folder");
    await click("#sam3Generate");
    await waitFor('state.sam3Candidates.length===1 && !element("sam3Generate").disabled');
    await evaluate('element("sam3Prompt").value="changed after prediction"');
    await click(".sam3-candidate .button.primary");
    await check('state.current.document.shapes.length===1 && state.current.document.shapes[0].label==="part" && state.current.document.labelpilot.sam3_suggestions[0].applied_count===1 && state.current.document.labelpilot.sam3_suggestions[0].prompt==="part" && state.current.document.labelpilot.sam3_suggestions[0].backend==="onnx"',
      "Applying a SAM3 proposal adds a polygon and records its prompt provenance");
    await evaluate('element("sam3Dialog").close()');
    await click('[data-tool="polygon"]');
    for (const coords of [[35,50],[114,50],[114,116],[35,116]]) await mouseClick(await point(coords));
    await mouseClick(await point([35,50]));
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('state.current.document.shapes.length===2');
    await changeMode("prompt");
    await mouseClick(await point([60,73]));
    await waitFor('!element("acceptPrompt").disabled');
    await click("#acceptPrompt");
    await waitFor('element("labelPicker").open');
    await press("q","KeyQ");
    await waitFor('state.current.document.shapes.length===3');
    await check('state.current.document.shapes.every(shape=>shape.shape_type==="polygon")',
      "Manual contours and point-assisted proposals both create independent instance polygons");
    await click("#saveButton");
    await waitFor('!state.busy && !state.dirty');

    await evaluate(`addShape([[220,140],[300,200]],"rectangle",{label:"part",score:.8,prediction_origin:"model_prediction"})`);
    await evaluate(`state.prediction={base_version:state.current.version,image_sha256:state.current.image_sha256,
      shapes:[copy(state.current.document.shapes[3])],provenance:{duplicate_filter:{iou:.65}}};applyPrediction(true)`);
    await check('state.current.document.shapes.length===4 && state.current.document.shapes[3].shape_type==="rectangle"',
      "Appending a second model prediction does not duplicate an existing same-class box");
    await click("#saveButton");
    await waitFor('!state.busy && !state.dirty');
    await evaluate(`window.contourBaseApi=api;window.contourCalls=[];api=async(path,method,body)=>{
      if(path.endsWith("/contours/jobs")){contourCalls.push(body);return{id:"browser-contours",status:"queued"};}
      if(path.endsWith("/contours")){
        contourCalls.push(body);
        const index=state.current.document.shapes.findIndex(shape=>shape.shape_type==="rectangle");
        return{base_version:state.current.version,image_sha256:state.current.image_sha256,backend:"onnx",unmatched:0,
          candidates:index<0?[]:[{source_index:index,source_shape:copy(state.current.document.shapes[index]),source_key:"test",label:"part",score:.94,
          prompt:"part",box_iou:.9,points:[[222,142],[298,142],[298,198],[222,198]]}]};
      }
      return contourBaseApi(path,method,body);
    };`);
    await click("#sam3Button");
    await waitFor('element("sam3Dialog").open && !element("sam3Generate").disabled');
    await setExportValue("sam3Mode", "boxes");
    await click("#sam3Generate");
    await waitFor('state.sam3Candidates.length===1 && !element("sam3Generate").disabled');
    await check('contourCalls.some(call=>call?.expected_version===state.current.version && call.all_labels===true)',
      "Box-to-contour generation pins the annotation version and selected scope");
    await click("#sam3LoadCandidates");
    await waitFor('state.sam3Candidates.length===1 && element("sam3Status").textContent.includes("读取到")');
    await check('element("sam3Dialog").scrollWidth<=element("sam3Dialog").clientWidth',
      "The expanded SAM3 controls and wrapped action buttons fit the dialog");
    fs.writeFileSync(path.join(home,"sam3-contours.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));
    await click(".sam3-candidate .button:not(.primary)");
    await waitFor('!element("sam3Dialog").open && !element("sam3PreviewBar").hidden && state.sam3PreviewIndex===0');
    await check('!!state.sam3Candidates[state.sam3PreviewIndex]',
      "Contour preview uses the unobstructed full canvas rather than the blurred modal backdrop");
    await click("#sam3PreviewReturn");
    await waitFor('element("sam3Dialog").open && element("sam3PreviewBar").hidden');
    await evaluate('state.current.document.shapes[3].points[0][0] += 1');
    await click(".sam3-candidate .button.primary");
    await check('state.current.document.shapes[3].shape_type==="rectangle" && element("sam3Status").textContent.includes("已被修改")',
      "A contour cannot overwrite a box changed after inference");
    await evaluate('state.current.document.shapes[3].points[0][0] -= 1');
    await click(".sam3-candidate .button.primary");
    await check('state.current.document.shapes.length===4 && state.current.document.shapes[3].shape_type==="polygon" && state.current.document.shapes[3].contour_source.shape.shape_type==="rectangle" && state.current.document.shapes[3].prediction_origin==="sam3_prediction"',
      "Accepting a box-linked contour replaces only its source box and retains its provenance");
    await evaluate('element("sam3Dialog").close()');
    await click("#saveButton");
    await waitFor('!state.busy && !state.dirty');
    await check('api(itemUrl()).then(value=>value.document.shapes[3].contour_source.shape.shape_type==="rectangle")',
      "The contour-box link survives saving and reloading from the backend");
    await click("#sam3Button");
    await waitFor('element("sam3Dialog").open && !element("sam3Batch").disabled');
    await evaluate('window.contourConfirm=window.confirm;window.confirm=()=>true');
    await click("#sam3Batch");
    await waitFor('contourCalls.some(call=>call?.limit===100 && call.all_labels===true)');
    await evaluate('window.confirm=window.contourConfirm');
    await evaluate('element("sam3Dialog").close()');
    await check('Promise.all(["detect","segment"].map(output_task=>api(projectUrl("/export/preview"),"POST",{format:"yolo",output_task,reviewed_only:false}))).then(values=>values.every(value=>value.blocking_issue===null))',
      "One contour project can preview either bounding-box or instance-segmentation exports");

    await createTask("semantic", "region");
    await press("p", "KeyP");
    for (const coordinates of [[35,50],[114,50],[114,116],[35,50]]) await mouseClick(await point(coordinates));
    await check('element("labelPicker").open && state.pendingShape?.kind==="polygon" && state.current.document.shapes.length===0', "Semantic polygons also choose a label after closing the first vertex");
    await press("Escape", "Escape");
    await click('[data-tool="brush"]');
    await mouseClick(await point([61,80]));
    await waitFor('!state.busy && state.current.document.shapes.length===1 && state.current.document.shapes[0].shape_type==="mask"');
    await click('[data-tool="erase"]');
    await setExportValue("brushRadius", "6");
    await mouseClick(await point([61,80]));
    await waitFor('!state.busy');
    await check('(async()=>{const shapes=state.current.document.shapes;if(shapes.length!==1 || shapes[0].shape_type!=="mask")return false;const shape=shapes[0],image=new Image();image.src="data:image/png;base64,"+shape.mask;await image.decode();const c=document.createElement("canvas");c.width=image.width;c.height=image.height;const ctx=c.getContext("2d");ctx.drawImage(image,0,0);return ctx.getImageData(61-shape.points[0][0],80-shape.points[0][1],1,1).data[0]===0 && ctx.getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===0 && v===255);})()',
      "Semantic erasing edits the existing mask pixels, preserving foreground and clearing the stroke center");
    await press("e","KeyE");
    await waitFor('state.items.some(item=>item.status==="reviewed") && !state.busy');
    await click("#exportButton");
    await waitFor('element("exportDialog").open');
    if (await evaluate('element("splitDataset").checked')) await click("#splitDataset");
    await waitFor('element("exportDialog").open && exportPreview.plan');
    await check('element("exportFormat").value==="mask" && !exportPreview.plan.data.blocking_issue',
      "Semantic export is ready with a per-pixel PNG mask");
    await evaluate('element("exportDialog").close()');

    await createTask("ocr", "");
    await check('state.project.classes[0].name==="text" && element("projectTask").textContent==="OCR 文字与读数" && !element("predictButton").hidden && element("predictButton").textContent.includes("OCR") && element("trainingButton").hidden',
      "OCR defaults to text, offers its PaddleOCR preannotation entry and hides unsupported YOLO training");
    await box([10,10], await evaluate('[state.current.width-15,state.current.height-15]'));
    await check('!element("ocrPickerFields").hidden && document.activeElement.id==="pickerOcrText" && element("pickerOcrPreview").width>0',
      "Drawing a text region opens transcription with a local enlarged preview");
    await cdp("Emulation.setDeviceMetricsOverride", {width:420,height:850,deviceScaleFactor:1,mobile:false});
    await sleep(80);
    await check('(()=>{const rect=element("labelPicker").getBoundingClientRect();return rect.left>=0 && rect.top>=0 && rect.right<=innerWidth && rect.bottom<=innerHeight;})()',
      "OCR transcription and its preview remain within a narrow viewport");
    await cdp("Emulation.setDeviceMetricsOverride", {width:1600,height:1000,deviceScaleFactor:1,mobile:false});
    await click("#confirmPickedLabel");
    await check('element("labelPicker").open && state.current.document.shapes.length===0 && element("pickerLabelError").textContent.includes("原文")',
      "A readable OCR region cannot be silently accepted without its transcription");
    await click("#pickerOcrText");
    await cdp("Input.insertText", {text:"00.250 g"});
    await click("#confirmPickedLabel");
    await waitFor('!element("labelPicker").open && state.current.document.shapes.length===1');
    await setReviewValue("shapeOcrValue", "00.250");
    await setReviewValue("shapeOcrUnit", "g");
    await setReviewValue("shapeOcrRole", "process_value");
    await check('state.current.document.shapes[0].text_raw==="00.250 g" && state.current.document.shapes[0].value_decimal==="00.250" && element("objectList").textContent.includes("00.250 g")',
      "Original text and precision-preserving decimal values are separate editable fields");
    await click('[data-tool="select"]');
    await evaluate('window.ocrBeforeRotation=structuredClone(state.current.document.shapes[0]);');
    await press("z", "KeyZ");
    await check('(()=>{const shape=state.current.document.shapes[0];return shape.shape_type==="rectangle" && handles(shape).length===8 && shape.points.length===4 && shape.points[1][1]<shape.points[0][1] && shape.text_raw===ocrBeforeRotation.text_raw && shape.unit==="g";})()',
      "Z rotates the selected R box left and preserves OCR transcription and attributes");
    await press("z", "KeyZ", {modifiers:2});
    await check('state.current.document.shapes[0].shape_type==="rectangle" && JSON.stringify(state.current.document.shapes[0].points)===JSON.stringify(ocrBeforeRotation.points)',
      "Ctrl+Z undoes rotation and restores the original rectangle");
    await press("Z", "KeyZ", {modifiers:10});
    await check('state.current.document.shapes[0].shape_type==="rectangle" && state.current.document.shapes[0].rotation===-1', "Ctrl+Shift+Z redoes rotation without changing the rectangle type");
    await click('[data-shape="0"]');
    await press("X", "KeyX", {modifiers:8});
    await check('(()=>{const points=state.current.document.shapes[0].points;return Math.abs(Math.atan2(points[1][1]-points[0][1],points[1][0]-points[0][0])*180/Math.PI-4)<1e-8 && points.some(([horizontal,vertical])=>horizontal<0 || vertical<0 || horizontal>state.current.width || vertical>state.current.height);})()',
      "Shift+X rotates the selected four-corner box right by five degrees, even beyond the image boundary");
    await evaluate('window.ocrRotatedPoints=structuredClone(state.current.document.shapes[0].points);');
    await click("#shapeOcrText");
    await press("x", "KeyX");
    await check('JSON.stringify(state.current.document.shapes[0].points)===JSON.stringify(ocrRotatedPoints)',
      "Typing X in OCR transcription never rotates the selected annotation");
    await click('[data-tool="select"]');
    await press("e", "KeyE");
    await waitFor('state.items.some(item=>item.status==="reviewed") && !state.busy');
    await press("a", "KeyA");
    await waitFor('state.current?.status==="reviewed" && !state.busy');
    await check('state.current.document.shapes[0].text_raw==="00.250 g" && state.current.document.shapes[0].unit==="g" && state.current.document.shapes[0].shape_type==="rectangle" && JSON.stringify(state.current.document.shapes[0].points)===JSON.stringify(ocrRotatedPoints)',
      "E reviews OCR annotations and reload preserves their rotation, text, unit and metadata");
    await click('[data-shape="0"]');
    await evaluate('element("toasts").replaceChildren()');
    fs.writeFileSync(path.join(home,"ocr-workspace.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));
    await press("p", "KeyP");
    for (const coordinate of [[190,50],[235,48],[280,55],[282,72],[275,90],[190,85]]) await mouseClick(await point(coordinate));
    await mouseClick(await point([190,50]));
    await waitFor('element("labelPicker").open');
    await setReviewValue("pickerOcrReadability", "unreadable");
    await click("#confirmPickedLabel");
    await waitFor('state.current.document.shapes.length===2 && !element("labelPicker").open');
    await check('state.current.document.shapes[1].shape_type==="polygon" && state.current.document.shapes[1].points.length===6 && state.current.document.shapes[1].readability==="unreadable" && state.current.document.shapes[1].text_raw===""',
      "Six-point OCR polygons close at the first vertex and record unreadable text without inventing zero");
    await click("#saveButton");
    await waitFor('state.current.status==="draft" && !state.dirty && !state.busy');
    await click("#reviewButton");
    await waitFor('state.items.some(item=>item.status==="reviewed") && !state.busy');
    await click("#exportButton");
    await waitFor('element("exportDialog").open && exportPreview.plan');
    await waitFor('exportAugmentation.loaded && exportAugmentation.task==="ocr"');
    await check('element("exportFormat").value==="paddleocr" && !exportPreview.plan.data.blocking_issue && exportAugmentation.presets.find(value=>value.id==="all").preset_count===8',
      "OCR export selects PaddleOCR and offers all eight augmentations");
    await evaluate('element("exportDialog").close()');
    await createTask("hand_pose", "");
    await click('[data-tool="hand"]');
    await mouseClick(await point([130,147]));
    await click("#skipHandPoint");
    await mouseClick(await point([105,113]));
    await click("#finishHand");
    await waitFor('state.current.document.shapes[0]?.keypoints.length===21');
    await check('state.project.classes[0].name==="hand" && state.current.document.shapes[0].keypoints[1][2]===0',
      "Hand annotation stores the 21-point template with skipped keypoints");
    await setReviewValue("jointSelect", "2");
    await setReviewValue("jointVisibility", "1");
    await click("#placeJoint");
    await mouseClick(await point([112,105]));
    await check('state.current.document.shapes[0].keypoints[2][2]===1 && Math.abs(state.current.document.shapes[0].keypoints[2][0]-112)<2',
      "Hand keypoints can be relocated and marked occluded");
    await click("#saveButton");
    await waitFor('state.current.status==="draft" && !state.dirty && !state.busy');
    fs.writeFileSync(path.join(home,"hand-workspace.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data,"base64"));

    assert.deepEqual(errors, [], "No browser runtime errors");
  } finally {
    if (socket?.readyState === WebSocket.OPEN && cdp) await cdp("Browser.close").catch(() => {});
    socket?.close();
    browser?.kill();
    server.kill();
    context.diagnostic(`Isolated fixtures: ${home}`);
  }
});
