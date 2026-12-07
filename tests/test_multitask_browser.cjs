const assert = require("node:assert/strict");
const {spawn, spawnSync} = require("node:child_process");
const fs = require("node:fs");
const net = require("node:net");
const path = require("node:path");
const {test} = require("node:test");

const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

async function eventually(callback) {
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    const result = await callback();
    if (result) return result;
    await sleep(80);
  }
  throw new Error("Multitask browser check timed out");
}

test("same-image five-task authoring, autosave, review, history and folder export", {timeout:150000}, async context => {
  const root = path.resolve(__dirname, "..");
  const fixture = fs.mkdtempSync("D:/LP_browser_");
  const home = path.join(fixture, "tool");
  const images = path.join(fixture, "images");
  const profile = path.join(fixture, "chrome");
  const python = process.env.LABELPILOT_PYTHON || "python";
  const setup = spawnSync(python, ["-c", "import sys; from pathlib import Path; from PIL import Image; root=Path(sys.argv[1]); root.mkdir(); Image.new('RGB',(320,200),'#ddeeff').save(root/'frame.png')", images],
    {cwd:root, windowsHide:true, encoding:"utf8"});
  assert.equal(setup.status, 0, setup.stderr || setup.error?.message);
  const nativeSetup = spawnSync(python, ["-c", "import sys; from pathlib import Path; sys.path.insert(0,'tests'); from test_multitask_adaptation import native_fixture; native_fixture(Path(sys.argv[1]))", fixture],
    {cwd:root, windowsHide:true, encoding:"utf8"});
  assert.equal(nativeSetup.status, 0, nativeSetup.stderr || nativeSetup.error?.message);
  const listener = net.createServer();
  await new Promise(resolve => listener.listen(0, "127.0.0.1", resolve));
  const port = listener.address().port;
  await new Promise(resolve => listener.close(resolve));
  const url = `http://127.0.0.1:${port}`;
  const serverFixture = `
import sys
import math
import uvicorn
from PIL import Image, ImageDraw
from labelpilot.server import create_app
from labelpilot.tasks import mask_shape

app = create_app(sys.argv[1])
app.state.sam3.status = lambda: {"configured": True, "installed": True, "backend": "onnx", "message": "Test SAM3"}
app.state.sam3.config = lambda: {"backend": "onnx"}

def predict(path, options, **kwargs):
    with Image.open(path) as source:
        width, height = source.size
    candidates = []
    for target in options["targets"]:
        left, top, right, bottom = map(math.ceil, target["box"])
        if target.get("semantic"):
            mask = Image.new("L", (width, height))
            ImageDraw.Draw(mask).rectangle((left, top, right - 1, bottom - 1), fill=255)
            shape = mask_shape(mask)
        else:
            shape = {"points": [[left, top], [right, top], [right, bottom], [left, bottom]]}
        candidates.append({**shape, "source_index": target["source_index"], "score": .9})
    return {"width": width, "height": height, "candidates": candidates}

app.state.sam3.predict = predict
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
`;
  const server = spawn(python, ["-c", serverFixture, home, String(port)],
    {cwd:root, windowsHide:true, env:{...process.env, YOLO_CONFIG_DIR:path.join(fixture,"ultralytics"), MPLCONFIGDIR:path.join(fixture,"matplotlib")}, stdio:"ignore"});
  let browser, socket, cdp;
  const errors = [];
  try {
    await eventually(async () => {try {return (await fetch(`${url}/api/health`)).ok;} catch {return false;}});
    browser = spawn(process.env.LABELPILOT_CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe",
      ["--headless=new", "--disable-gpu", "--disable-background-networking", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--window-size=1600,1100", "about:blank"],
      {windowsHide:true, stdio:"ignore"});
    await eventually(() => fs.existsSync(path.join(profile, "DevToolsActivePort")));
    const debugPort = fs.readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n")[0];
    const targets = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
    socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {socket.onopen = resolve; socket.onerror = reject;});
    let sequence = 0;
    const pending = new Map();
    cdp = (method, params={}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      const timer = setTimeout(() => {pending.delete(id); reject(new Error(`CDP timeout: ${method}`));}, 15000);
      pending.set(id, {resolve, reject, timer});
      socket.send(JSON.stringify({id, method, params}));
    });
    socket.onmessage = message => {
      const data = JSON.parse(message.data);
      const request = pending.get(data.id);
      if (request) {
        clearTimeout(request.timer);
        pending.delete(data.id);
        data.error ? request.reject(new Error(JSON.stringify(data.error))) : request.resolve(data.result);
      }
      if (data.method === "Runtime.exceptionThrown") errors.push(data.params);
      if (data.method === "Page.javascriptDialogOpening") cdp("Page.handleJavaScriptDialog", {accept:true}).catch(() => {});
    };
    const evaluate = async expression => {
      const result = await cdp("Runtime.evaluate", {expression, awaitPromise:true, returnByValue:true});
      assert.equal(result.exceptionDetails, undefined, JSON.stringify(result.exceptionDetails));
      return result.result.value;
    };
    const waitFor = async expression => {
      try { return await eventually(() => evaluate(`typeof state!=="undefined" && (${expression})`)); }
      catch (error) {
        const detail = await evaluate('({task:element("exportTask").value,format:element("exportFormat").value,status:element("exportPreviewStatus").textContent,plan:exportPreview.plan,errors:element("exportResult").textContent,sam3:element("sam3Status").textContent})');
        throw new Error(`${error.message}: ${expression}\n${JSON.stringify(detail)}`);
      }
    };
    const click = id => evaluate(`element(${JSON.stringify(id)}).click()`);
    const task = name => evaluate(`document.querySelector('[data-annotation-task="${name}"]').click()`);
    const tool = name => evaluate(`document.querySelector('[data-tool="${name}"]').click()`);
    const key = async value => {
      await cdp("Input.dispatchKeyEvent", {type:"keyDown", key:value, code:"Key" + value.toUpperCase(), windowsVirtualKeyCode:value.toUpperCase().charCodeAt(0)});
      await cdp("Input.dispatchKeyEvent", {type:"keyUp", key:value});
    };
    const imagePoint = (horizontal, vertical) => evaluate(`(() => {const bounds=canvas.getBoundingClientRect();return {x:bounds.left+state.panX+${horizontal}*state.scale,y:bounds.top+state.panY+${vertical}*state.scale};})()`);
    const imageClick = async (horizontal, vertical, modifiers=0) => {
      const point = await imagePoint(horizontal, vertical);
      await cdp("Input.dispatchMouseEvent", {type:"mousePressed", ...point, button:"left", clickCount:1, modifiers});
      await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", ...point, button:"left", clickCount:1, modifiers});
    };
    const pick = async (label, text) => {
      await waitFor('element("labelPicker").open');
      await evaluate(`element("pickerLabelInput").value=${JSON.stringify(label)};` + (text ? `element("pickerOcrText").value=${JSON.stringify(text)};` : ""));
      await click("confirmPickedLabel");
      await waitFor('!element("labelPicker").open && !state.labelPickerSaving');
    };
    await cdp("Page.enable");
    await cdp("Runtime.enable");
    await cdp("Page.navigate", {url});
    await waitFor('typeof state!=="undefined" && element("projectDialog").open');
    await evaluate(`document.querySelector('[name="projectTask"][value="multitask"]').click();element("newProjectName").value="Five tasks";element("newImageRoot").value=${JSON.stringify(images)};element("newClasses").value="part";`);
    await click("createProject");
    await waitFor('state.current && !state.busy && multiTaskUi.enabled()');
    assert.equal(await evaluate('document.querySelectorAll("[data-annotation-task]").length'), 5);
    assert.equal(await evaluate('getComputedStyle(element("predictButton")).display!=="none" && getComputedStyle(element("sam3Button")).display!=="none"'), true);
    assert.equal(await evaluate('element("batchPredictShortcut").getClientRects().length > 0'), true);
    await waitFor('!element("detectionPromptBar").hidden && !element("canvasBatchPredict").disabled');
    await click("canvasBatchPredict");
    await waitFor('element("modelDialog").open && document.activeElement.id==="batchPredict"');
    assert.match(await evaluate('element("batchScope").textContent'), /未审核图片，优先处理未开始图片/);
    await evaluate('element("modelDialog").close()');
    await tool("rectangle");
    await imageClick(20, 25); await imageClick(120, 100);
    await pick("part");
    await tool("rectangle");
    await imageClick(160, 70); await imageClick(225, 125);
    await pick("part");
    await evaluate('state.current.document.detection_only_provenance={source:"detect manual"}');
    await key("e");
    await waitFor('multiTaskUi.active()==="ocr" && !state.busy');
    assert.equal(await evaluate('state.current.document.tasks.detect.status'), "reviewed");
    assert.equal(await evaluate('state.current.document.detection_only_provenance===undefined && state.current.document.labelpilot===undefined'), true);
    await tool("rectangle");
    await imageClick(35, 35); await imageClick(230, 80);
    await pick("text", "25.6 g");
    await waitFor('!state.dirty && state.current.version>=2');
    await evaluate('window.multitaskReloadMarker=true');
    await cdp("Page.reload");
    await waitFor('!window.multitaskReloadMarker && state.current && !state.busy && multiTaskUi.active()==="ocr"');
    assert.equal(await evaluate('state.current.document.shapes[0].text_raw'), "25.6 g");
    await task("detect");
    await waitFor('multiTaskUi.active()==="detect" && !state.busy');
    assert.equal(await evaluate('state.current.document.shapes[0].label'), "part");
    assert.equal(await evaluate('element("statusBadge").textContent'), "已审核");
    await task("ocr");
    await waitFor('multiTaskUi.active()==="ocr" && !state.busy');
    await click("reviewButton");
    await waitFor('multiTaskUi.active()==="hand_pose" && !state.busy');
    const startJoint = index => evaluate(`element("handStartJoint").value="${index}"; element("handStartJoint").dispatchEvent(new Event("change"))`);
    await startJoint(17);
    await imageClick(150, 65); await imageClick(171, 58);
    assert.equal(await evaluate('element("handStartJoint").value'), "19");
    await click("finishHandLine");
    assert.equal(await evaluate('element("handStartJoint").value'), "");
    await click("undoHandPoint");
    assert.equal(await evaluate('element("handStartJoint").value'), "19");
    await click("finishHandLine");
    await imageClick(150, 65);
    assert.equal(await evaluate('element("handStartJoint").value'), "13");
    await imageClick(143, 47);
    await click("finishHandLine");
    await startJoint(0);
    await imageClick(100, 80); await imageClick(120, 90);
    await click("finishHand");
    const keypoints = await evaluate('state.current.document.shapes[0].keypoints');
    assert.equal(keypoints.length, 21);
    assert.deepEqual(keypoints.map((point, index) => point[2] ? index : null).filter(index => index !== null), [0, 1, 13, 17, 18]);
    assert.deepEqual(keypoints[19], [0, 0, 0]);
    await tool("select");
    await imageClick(100, 80);
    await imageClick(120, 90, 8);
    await waitFor('element("handJointMap").querySelectorAll("[aria-pressed=true]").length===2');
    await evaluate('element("jointVisibility").value="1"; element("jointVisibility").dispatchEvent(new Event("change"))');
    await waitFor('state.current.document.shapes[0].keypoints.slice(0,2).every(point=>point[2]===1)');
    const dragStart = await imagePoint(100, 80), dragEnd = await imagePoint(110, 90);
    await cdp("Input.dispatchMouseEvent", {type:"mousePressed", ...dragStart, button:"left", clickCount:1});
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", ...dragEnd, button:"left", buttons:1});
    await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", ...dragEnd, button:"left", clickCount:1});
    assert.equal(await evaluate('state.current.document.shapes[0].keypoints[0][0] > 108 && state.current.document.shapes[0].keypoints[1][0] > 128'), true);
    await evaluate(`element("handJointMap").querySelector('[data-joint="1"]').click()`);
    await waitFor('element("handJointMap").querySelectorAll("[aria-pressed=true]").length===1');
    await click("reviewButton");
    await waitFor('multiTaskUi.active()==="segment" && !state.busy');
    await waitFor('!element("detectionPromptBar").hidden && element("detectionPromptStatus").textContent.includes("2 个框")');
    await waitFor('!element("segmentBoth").hidden && !element("segmentBoth").disabled');
    await click("toggleDetectionPrompts");
    assert.equal(await evaluate('element("toggleDetectionPrompts").getAttribute("aria-pressed")'), "false");
    await click("toggleDetectionPrompts");
    await waitFor('!element("segmentFromDetection").disabled && !element("semanticFromDetection").disabled');
    await click("canvasBatchPredict");
    await waitFor('api(projectUrl("/jobs")).then(jobs => jobs.some(job => job.status==="completed" && !job.options.both && job.task_results?.segment?.candidates===2))');
    assert.equal(await evaluate('element("sam3Dialog").open'), false);
    await click("batchPredictShortcut");
    await waitFor('element("sam3Dialog").open && !element("sam3Batch").disabled');
    assert.equal(await evaluate('element("sam3BatchTasks").value'), "both");
    await click("sam3Batch");
    await waitFor('api(projectUrl("/jobs")).then(jobs => jobs.some(job => job.kind==="sam3_contours" && job.options.both && job.status==="completed" && job.task_results.segment.candidates===0 && job.task_results.semantic.candidates===1))');
    await waitFor('element("sam3Jobs").textContent.includes("实例分割 0 个候选") && element("sam3Jobs").textContent.includes("语义分割 1 个候选")');
    await evaluate('element("sam3Dialog").close()');
    await waitFor('element("sam3Button").textContent.includes("2 个待核对")');
    await task("semantic");
    await waitFor('multiTaskUi.active()==="semantic" && element("sam3Button").textContent.includes("1 个待核对")');
    await task("segment");
    await waitFor('multiTaskUi.active()==="segment" && element("sam3Button").textContent.includes("2 个待核对")');
    assert.equal(await evaluate('state.current.document.shapes.length'), 0);
    await click("segmentBoth");
    await waitFor('state.sam3Candidates.length===2 && element("sam3Status").textContent.includes("实例 2/2")');
    assert.equal(await evaluate('element("sam3Status").textContent.includes("实例 2/2") && element("sam3Status").textContent.includes("语义 1/1")'), true);
    assert.equal(await evaluate('state.current.document.shapes.length'), 0);
    await tool("polygon");
    await imageClick(20, 30); await imageClick(130, 30); await imageClick(130, 120); await imageClick(20, 120);
    await key("q");
    await pick("part");
    await click("segmentFromDetection");
    await waitFor('!state.busy && state.sam3PreviewIndex===0 && !element("sam3PreviewBar").hidden');
    assert.equal(await evaluate('element("sam3Dialog").open'), false);
    await evaluate('selectShape(0)');
    await click("sam3PreviewReplace");
    await waitFor('state.current.document.shapes.length===1 && state.current.document.shapes[0].contour_source?.task==="detect"');
    await click("undoButton");
    await waitFor('state.current.document.shapes.length===1 && !state.current.document.shapes[0].contour_source');
    await click("segmentFromDetection");
    await waitFor('!state.busy && state.sam3Candidates.filter(Boolean).length===2');
    await click("canvasContourCandidates");
    await waitFor('element("sam3Dialog").open && !element("sam3ReplaceAll").hidden');
    await click("sam3ReplaceAll");
    await waitFor('state.current.document.shapes.length===2');
    await evaluate('element("sam3Dialog").close()');
    await click("undoButton");
    await waitFor('state.current.document.shapes.length===1 && !state.current.document.shapes[0].contour_source');
    await click("reviewButton");
    await waitFor('multiTaskUi.active()==="semantic" && !state.busy');
    await waitFor('state.sam3Candidates.length===1 && state.sam3Candidates[0].source_task==="detect" && state.sam3Candidates[0].shape_type==="mask"');
    assert.equal(await evaluate('element("sam3Status").textContent.includes("读取到 1 个待核对轮廓")'), true);
    await waitFor('element("detectionPromptStatus").textContent.includes("2 个框 · 合成 1 个类别框")');
    assert.equal(await evaluate('state.sam3Candidates[0].sources.length'), 2);
    assert.deepEqual(await evaluate('state.sam3Candidates[0].box.map(Math.round)'), [20, 25, 225, 125]);
    assert.equal(await evaluate('state.current.document.shapes.length'), 0);
    await click("generateSemanticFromInstances");
    await waitFor('!state.busy && !element("applyInstanceSemantic").hidden');
    assert.equal(await evaluate('state.current.document.shapes.length'), 0);
    await click("applyInstanceSemantic");
    await waitFor('state.current.document.shapes[0]?.instance_source?.revision > 0');
    assert.equal(await evaluate('state.current.document.shapes[0].shape_type'), "mask");
    await click("undoButton");
    await waitFor('state.current.document.shapes.length===0');
    await click("semanticFromDetection");
    await waitFor('!state.busy && state.sam3PreviewIndex===0 && state.sam3Candidates[0]?.shape_type==="mask"');
    assert.equal(await evaluate('element("sam3Dialog").open'), false);
    await click("sam3PreviewCancel");
    await tool("rectangle");
    await imageClick(40, 42); await imageClick(165, 115);
    await pick("part");
    assert.equal(await evaluate('state.current.document.shapes[0].shape_type'), "rectangle");
    await click("sam3Button");
    await waitFor('element("sam3Dialog").open && !element("sam3Generate").disabled');
    assert.equal(await evaluate('element("sam3Mode").querySelector(\'[value="text"]\').disabled'), true);
    await evaluate('element("sam3BoxSource").value="current"');
    await click("sam3Generate");
    await waitFor('state.sam3Candidates[0]?.shape_type==="mask" && state.sam3Candidates[0].source_task==="semantic"');
    assert.equal(await evaluate('state.sam3Candidates[0].source_task'), "semantic");
    await evaluate('element("sam3CandidateList").querySelector(".sam3-candidate .primary").click()');
    await waitFor('state.current.document.shapes.length===1 && state.current.document.shapes[0].shape_type==="mask"');
    assert.equal(await evaluate('state.current.document.tasks.detect.document.shapes[0].shape_type'), "rectangle");
    await evaluate('element("sam3Dialog").close()');
    const priorSemantic = await evaluate('copy(state.current.document.shapes[0])');
    await click("replaceSemanticFromInstances");
    await waitFor('!state.busy && element("applyInstanceSemantic").textContent==="替换当前语义层"');
    await click("applyInstanceSemantic");
    await waitFor('state.current.document.shapes.length===1 && state.current.document.shapes[0]?.instance_source');
    await click("undoButton");
    assert.deepEqual(await evaluate('state.current.document.shapes[0]'), priorSemantic);
    await evaluate('selectShape(0)');
    const beforeEdit = await evaluate('copy(state.current.document.shapes[0])');
    const originalMask = JSON.stringify(beforeEdit.mask);
    await tool("brush");
    const start = await imagePoint(150, 60), end = await imagePoint(185, 60);
    await cdp("Input.dispatchMouseEvent", {type:"mousePressed", ...start, button:"left", clickCount:1});
    await cdp("Input.dispatchMouseEvent", {type:"mouseMoved", ...end, button:"left", buttons:1});
    await cdp("Input.dispatchMouseEvent", {type:"mouseReleased", ...end, button:"left", clickCount:1});
    await waitFor(`!state.busy && state.current.document.shapes[0]?.mask !== ${originalMask}`);
    assert.equal(await evaluate('state.current.document.shapes.length'), 1);
    assert.equal(await evaluate('state.current.document.shapes[0].prediction_id'), beforeEdit.prediction_id);
    const pixel = (x,y) => evaluate(`(async()=>{
      const shape=state.current.document.shapes[0], image=new Image();
      image.src="data:image/png;base64,"+shape.mask;
      await image.decode();
      const sample=document.createElement("canvas").getContext("2d");
      sample.drawImage(image,0,0);
      return sample.getImageData(${x}-shape.points[0][0],${y}-shape.points[0][1],1,1).data[0];
    })()`);
    assert.equal(await pixel(184,60), 255);
    assert.equal(await pixel(80,60), 255);
    await tool("erase");
    await imageClick(80, 60);
    await waitFor('!state.busy');
    assert.equal(await pixel(80,60), 0);
    assert.equal(await pixel(184,60), 255);
    assert.equal(await evaluate('element("objectList").querySelectorAll("[data-shape]").length'), 1);
    assert.equal(await evaluate('state.current.document.shapes.some(shape=>shape.erase)'), false);
    await click("undoButton");
    assert.equal(await pixel(80,60), 255);
    await click("redoButton");
    assert.equal(await pixel(80,60), 0);
    await click("reviewButton");
    await waitFor('state.current.status==="reviewed" && !state.busy');
    assert.equal(await evaluate('Object.values(state.current.document.tasks).filter(layer=>layer.status==="reviewed").length'), 5);
    fs.writeFileSync(path.join(fixture, "five-tasks.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data, "base64"));
    await task("detect");
    await waitFor('multiTaskUi.active()==="detect"');
    await click("historyButton");
    await waitFor(`element("historyDialog").open && element("historyList").querySelector("[data-restore='1']")`);
    await evaluate(`element("historyList").querySelector("[data-restore='1']").click()`);
    await waitFor('!element("historyDialog").open && !state.busy && state.current.document.tasks.detect.status==="draft"');
    assert.equal(await evaluate('Object.values(state.current.document.tasks).filter(layer=>layer.status==="reviewed").length'), 4);
    await click("reviewButton");
    await waitFor('state.current.status==="reviewed" && !state.busy');
    await click("exportButton");
    await waitFor('element("exportDialog").open');
    await waitFor('exportAugmentation.loaded && exportAugmentation.task==="multitask"');
    assert.equal(await evaluate('element("exportIncremental").disabled'), false);
    assert.equal(await evaluate('element("augmentationSettings").hidden'), false);
    assert.equal(await evaluate('exportAugmentation.presets.find(value=>value.id==="all").preset_count'), 8);
    assert.equal(await evaluate('element("exportTaskLabel").hidden'), false);
    await evaluate(`element("exportDestination").value=${JSON.stringify(fixture)};element("splitDataset").checked=false;updateExportPreview()`);
    for (const [exportTask, formats] of [["detect",["yolo","labelme","coco"]], ["ocr",["paddleocr","labelme"]],
      ["hand_pose",["yolo","coco"]], ["segment",["yolo","labelme","coco"]], ["semantic",["mask"]]]) {
      await evaluate(`element("exportTask").value=${JSON.stringify(exportTask)};element("exportTask").dispatchEvent(new Event("change"))`);
      await waitFor(`exportPreview.plan?.options.export_task===${JSON.stringify(exportTask)} && !element("createExport").disabled`);
      const available = await evaluate('Array.from(element("exportFormat").options).filter(option=>!option.disabled&&!option.hidden).map(option=>option.value)');
      assert.deepEqual(available.sort(), [...formats].sort());
      for (const format of formats) {
        await evaluate(`element("exportFormat").value=${JSON.stringify(format)};element("exportFormat").dispatchEvent(new Event("input"))`);
        await waitFor(`exportPreview.plan?.options.format===${JSON.stringify(format)} && exportPreview.plan?.options.export_task===${JSON.stringify(exportTask)} && !element("createExport").disabled`);
        assert.equal(await evaluate('exportPreview.plan.data.annotations'), exportTask === "hand_pose" ? 1 : await evaluate('state.current.document.tasks[element("exportTask").value].document.shapes.length'));
      }
      await waitFor(`exportAugmentation.loaded && exportAugmentation.task===${JSON.stringify(exportTask)}`);
      assert.equal(await evaluate('exportAugmentation.presets.find(value=>value.id==="all").preset_count'), 8);
    }
    await evaluate('element("exportTask").value="multitask";element("exportTask").dispatchEvent(new Event("change"))');
    await waitFor('exportAugmentation.loaded && exportAugmentation.task==="multitask"');
    await evaluate(`element("exportDestination").value=${JSON.stringify(fixture)};element("splitDataset").checked=true;element("splitTrain").value=100;element("splitVal").value=0;element("splitTest").value=0;element("augmentationPreset").value="all";updateExportPreview()`);
    await waitFor('exportPreview.plan?.data.augmented_images===8 && !element("createExport").disabled');
    assert.equal(await evaluate('exportPreview.plan.options.format'), "multitask");
    await click("createExport");
    await waitFor('exportPreview.job?.status==="completed" && !exportPreview.running');
    const exported = fs.readdirSync(fixture, {withFileTypes:true}).filter(entry => entry.isDirectory()).map(entry => path.join(fixture, entry.name)).find(directory => fs.existsSync(path.join(directory, "export_manifest.json")));
    assert.ok(exported);
    const manifest = JSON.parse(fs.readFileSync(path.join(exported, "export_manifest.json"), "utf8"));
    assert.equal(manifest.integrity_check.passed, true);
    assert.equal(manifest.augmented_images, 8);
    assert.equal(manifest.items[0].annotation_count, 6);
    const native = JSON.parse(fs.readFileSync(path.join(exported, manifest.items[0].annotation), "utf8"));
    assert.deepEqual(native.tasks.detect.document.detection_only_provenance, {source:"detect manual"});
    assert.equal(native.tasks.ocr.document.detection_only_provenance, undefined);
    await evaluate('element("exportTask").value="detect";element("exportTask").dispatchEvent(new Event("change"))');
    await waitFor('exportPreview.plan?.options.export_task==="detect" && exportPreview.plan?.options.format==="yolo" && !element("createExport").disabled');
    await click("createExport");
    await waitFor('exportPreview.job?.status==="completed" && exportPreview.job.result?.directory && !exportPreview.running');
    const layerRoot = await evaluate('exportPreview.job.result.directory');
    const layerManifest = JSON.parse(fs.readFileSync(path.join(layerRoot, "export_manifest.json"), "utf8"));
    assert.equal(layerManifest.format, "yolo");
    assert.equal(layerManifest.export_task, "detect");
    assert.equal(layerManifest.integrity_check.passed, true);
    assert.notEqual(layerRoot, exported);
    fs.writeFileSync(path.join(fixture, "export-layer-options.png"), Buffer.from((await cdp("Page.captureScreenshot", {format:"png"})).data, "base64"));
    await evaluate('element("exportDialog").close()');
    await click("newProjectButton");
    await evaluate(`element("newSourceFormat").value="labprism";element("newProjectName").value="LabPrism imported";element("newImageRoot").value=${JSON.stringify(path.join(fixture, "dataset"))};`);
    await click("createProject");
    await waitFor('state.project?.name==="LabPrism imported" && state.current && !state.busy');
    for (const name of ["detect", "ocr", "hand_pose", "segment", "semantic"]) {
      await task(name);
      await waitFor(`multiTaskUi.active()===${JSON.stringify(name)} && !state.busy`);
      assert.equal(await evaluate('state.current.document.shapes.length'), 1);
      assert.equal(await evaluate('multiTaskUi.status()'), "imported");
      if (["segment", "semantic"].includes(name)) {
        assert.equal(await evaluate('state.current.document.shapes[0].shape_type'), "mask");
        await waitFor('element("detectionPromptStatus").textContent.includes("1 个框")');
      }
    }
    await sleep(200);
    const screenshot = await cdp("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(path.join(fixture, "labprism-adapted.png"), Buffer.from(screenshot.data, "base64"));
    await click("newProjectButton");
    await evaluate(`element("newSourceFormat").value="native";element("newSourceFormat").dispatchEvent(new Event("change"));document.querySelector('[name="projectTask"][value="detect"]').click();element("newProjectName").value="Legacy detection";element("newImageRoot").value=${JSON.stringify(images)};element("newClasses").value="part";`);
    await click("createProject");
    await waitFor('state.project?.name==="Legacy detection" && state.current && !state.busy');
    await click("exportButton");
    assert.equal(await evaluate('element("exportTaskLabel").hidden'), true);
    assert.deepEqual(await evaluate('Array.from(element("exportFormat").options).filter(option=>!option.disabled&&!option.hidden).map(option=>option.value)'), ["yolo","labelme","coco"]);
    await evaluate('element("exportDialog").close()');
    await evaluate('element("newLabelInput").value="History only";addCustomLabel()');
    await tool("rectangle");
    await imageClick(25, 35); await imageClick(130, 110);
    await pick("History only");
    await waitFor('!state.dirty && state.current.version>0');
    const historicalVersion = await evaluate('state.current.version');
    await click("deleteShape");
    await waitFor('!state.dirty && state.current.document.shapes.length===0');
    const currentBeforeDeletion = await evaluate('(async()=>JSON.stringify(await api(itemUrl())))()');
    const historyBeforeDeletion = await evaluate('(async()=>JSON.stringify(await api(itemUrl("/history"))))()');
    await evaluate('window.beforeLabelReload=true');
    await cdp("Page.reload");
    await waitFor('!window.beforeLabelReload && state.project?.name==="Legacy detection" && state.current && !state.busy');
    await click("classesTab");
    await evaluate('element("classList").querySelector(\'[data-delete-label="History only"]\').click()');
    await waitFor('!state.busy && !state.project.classes.some(label=>label.name==="History only")');
    assert.equal(await evaluate('(async()=>JSON.stringify(await api(itemUrl())))()'), currentBeforeDeletion);
    assert.equal(await evaluate('(async()=>JSON.stringify(await api(itemUrl("/history"))))()'), historyBeforeDeletion);
    const restoreError = await evaluate(`(async()=>{try{await api(itemUrl("/restore"),"POST",{revision:${historicalVersion},expected_version:state.current.version});return null;}catch(error){return error.message;}})()`);
    assert.ok(restoreError.includes("请先添加") && restoreError.includes("History only"));
    assert.deepEqual(errors, [], "No browser runtime errors");
    context.diagnostic("Five real canvas tools, autosave/reload, independent history and folder export passed");
  } finally {
    if (socket?.readyState === WebSocket.OPEN && cdp) await cdp("Browser.close").catch(() => {});
    socket?.close();
    browser?.kill();
    server.kill();
    context.diagnostic(`Isolated fixtures: ${fixture}`);
  }
});
