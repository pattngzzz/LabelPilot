"use strict";

const taskUi = (() => {
  const names = {detect:"目标检测", segment:"实例分割", semantic:"语义分割", hand_pose:"手部姿态", ocr:"OCR 文字与读数"};
  const instructions = {
    ocr:"R 矩形 · Z / X 旋转 · P 多边形（至少三点），点首点 / Q 完成 · E 审核下一张",
    detect:"R 两次点击画框 · Z / X 左右旋转选中框 · Esc 取消 · A / D 翻页",
    segment:"R 画定位框 · Z / X 左右旋转选中框 · SAM3 生成轮廓 · P 描轮廓、Q 完成",
    semantic:"R 画 SAM3 类别提示框 · P 圈区域 · B 画笔 · X 橡皮",
    hand_pose:"K 添加手部 · 可任选关键点开始 · 选择工具中按 Shift / Ctrl 复选",
  };
  const maskLayer = document.createElement("canvas");
  const maskContext = maskLayer.getContext("2d");
  const eraseLayer = document.createElement("canvas");
  const eraseContext = eraseLayer.getContext("2d");
  const decodedMasks = new Map();
  let stroke = null;
  let newHand = null;
  let handTarget = {index:0, direction:1};
  let joint = 0;
  const selectedJoints = new Set();
  let placing = null;
  let instanceSemanticPreview = null;
  const jointLayout = [[43,91],[24,82],[17,71],[12,59],[6,49],[31,49],[26,36],[24,23],[21,10],
    [44,43],[44,32],[44,20],[43,7],[57,47],[60,36],[61,24],[62,13],[66,56],[73,49],[80,42],[88,35]];

  function type() { return multiTaskUi.enabled() ? multiTaskUi.active() : state.project?.task_type || "detect"; }
  function name() { return names[type()]; }
  function isMaskTask() { return type() === "segment" || type() === "semantic"; }
  function selectedHand() {
    const shape = state.current?.document.shapes[state.selected];
    return shape?.shape_type === "hand" ? shape : null;
  }
  function projectTask() { return document.querySelector('input[name="projectTask"]:checked').value; }
  function projectSubtitle() {
    element("projectSubtitle").textContent = state.project.batches.length + " 个批次 · " + state.project.classes.length + " 个类别";
  }

  function projectChanged() {
    const task = type();
    if (multiTaskUi.enabled()) {
      state.project.model_path = state.project.task_models?.[task] || "";
      element("modelPath").value = state.project.model_path;
    }
    document.body.dataset.task = task;
    const chip = element("projectTask");
    chip.textContent = name();
    chip.hidden = false;
    projectSubtitle();
    element("reviewButton").firstChild.textContent = multiTaskUi.enabled() ? "审核当前任务并继续 " : "确认并下一张 ";
    document.querySelectorAll("[data-tasks]").forEach(node => {
      if (node.closest("#exportFormat")) return;
      const available = node.dataset.tasks.split(" ").includes(task);
      node.hidden = !available;
      if (node.tagName === "OPTION") node.disabled = !available;
    });
    element("canvasHint").textContent = instructions[task];
    element("classesHint").textContent = instructions[task] + " · 右侧 × 删除未使用标签";
    element("modelTaskHint").textContent = {
      detect:"选择类别顺序一致的目标检测权重。",
      segment:"可用检测权重先定位，再由 SAM3 按框生成轮廓；也可直接使用实例分割权重。矩形框可存草稿，补全轮廓后才能审核。",
      semantic:"使用语义分割权重。背景 ID 为 0，前景类别按项目顺序从 1 开始。",
      hand_pose:"默认使用本地 MediaPipe Hand Landmarker，可选择其他 .task 或 21 点 YOLO .pt。关键点编号为 0–20。",
      ocr:"使用本地 PaddleOCR 检测 + 识别生成文字区域和原文建议，可分别选择本机模型；每个结果都需核对。",
    }[task];
    element("predictButton").textContent = task === "ocr" ? "✦ OCR 预标注" : "✦ 模型预标注";
    element("singlePredict").textContent = task === "ocr" ? "✦ OCR 预标注当前图片" : "✦ 预标注当前图片";
    element("batchPredict").textContent = task === "ocr" ? "批量 OCR 预标注" : "批量预标注";
    element("batchPredictShortcut").textContent = isMaskTask() ? "SAM3 批量预标注" : element("batchPredict").textContent;
    element("modelPathLabel").textContent = task === "hand_pose" ? "本地模型路径（.task / .pt）" : "本地模型路径 (.pt)";
    element("modelPath").placeholder = task === "hand_pose" ? "留空使用本地 MediaPipe" : "D:\\models\\best.pt";
    element("acceptPrompt").textContent = isMaskTask() ? "采用分割建议" : "采用候选框";
    element("jointSelect").replaceChildren(...(state.project.keypoints || []).map((point, index) =>
      new Option(String(index) + " · " + point.label, index)));
    element("handStartJoint").replaceChildren(new Option("选择起点", ""), ...[...element("jointSelect").options].map(option => option.cloneNode(true)));
    buildJointMap();
    itemChanged();
    multiTaskUi.exportSettings();
  }

  function itemChanged() {
    instanceSemanticPreview = null;
    stroke = newHand = placing = null;
    handTarget = {index:0, direction:1};
    selectionChanged();
    state.sam3Candidates = [];
    state.sam3PreviewIndex = -1;
    document.dispatchEvent(new Event("labelpilot-item-changed"));
    decodedMasks.clear();
    render();
  }

  function toolAllowed(tool) {
    const node = document.querySelector('[data-tool="' + tool + '"]');
    return !node || !node.hidden;
  }

  function toolChanged() {
    stroke = newHand = placing = null;
    handTarget = {index:0, direction:1};
    render();
  }

  function selectionChanged() {
    placing = null;
    joint = 0;
    selectedJoints.clear();
  }

  function buildJointMap() {
    const map = element("handJointMap");
    const namespace = "http://www.w3.org/2000/svg";
    const skeleton = document.createElementNS(namespace, "svg");
    skeleton.setAttribute("viewBox", "0 0 100 100");
    skeleton.setAttribute("preserveAspectRatio", "none");
    skeleton.setAttribute("aria-hidden", "true");
    for (const [start, end] of state.project.skeleton || []) {
      const line = document.createElementNS(namespace, "line");
      const [firstX, firstY] = jointLayout[start];
      const [lastX, lastY] = jointLayout[end];
      for (const [key, value] of Object.entries({x1:firstX, y1:firstY, x2:lastX, y2:lastY})) line.setAttribute(key, value);
      skeleton.append(line);
    }
    map.replaceChildren(skeleton, ...(state.project.keypoints || []).map((point, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = index;
      button.title = index + " · " + point.label;
      button.setAttribute("aria-label", button.title);
      button.dataset.joint = index;
      button.style.left = jointLayout[index][0] + "%";
      button.style.top = jointLayout[index][1] + "%";
      return button;
    }));
  }

  function selectJoint(index, toggle = false) {
    if (!toggle) selectedJoints.clear();
    if (toggle && selectedJoints.has(index)) {
      selectedJoints.delete(index);
      joint = [...selectedJoints].at(-1) ?? index;
    } else {
      selectedJoints.add(index);
      joint = index;
    }
    placing = null;
    render();
    draw();
  }

  function render() {
    ocrUi.render();
    multiTaskUi.render();
    renderInstanceSemantic();
    const hand = newHand ? null : selectedHand();
    const handTool = type() === "hand_pose" && state.tool === "hand";
    const next = handTarget?.index;
    const ready = Boolean(state.current) && !state.busy;
    element("brushControls").hidden = type() !== "semantic" || !["brush", "erase"].includes(state.tool);
    element("handTools").hidden = type() !== "hand_pose";
    if (type() === "hand_pose") {
      const hint = handTool ? (next == null ? "选择下一条线的起点，或点击已画节点继续"
        : "点击画布定位 · " + next + " " + state.project.keypoints[next].label + (newHand ? " · Shift 点击已画节点切换线" : ""))
        : "选中手后，在骨架图或按 Shift / Ctrl 在画布复选";
      element("handStep").textContent = placing ? "点击画布定位 " + state.project.keypoints[joint].label : hint;
    }
    element("handStartControl").hidden = element("skipHandPoint").hidden = element("undoHandPoint").hidden
      = element("finishHandLine").hidden = element("finishHand").hidden = !handTool;
    element("handStartJoint").value = next ?? "";
    element("handStartJoint").disabled = !ready;
    element("skipHandPoint").disabled = !ready || next == null;
    element("undoHandPoint").disabled = !ready || !newHand;
    element("finishHandLine").disabled = !ready || !newHand || next == null || next === 0;
    element("finishHand").disabled = !ready || !newHand?.points.some(point => point?.[2]);
    element("handPointEditor").hidden = !hand;
    if (hand) {
      const indices = selectedJoints.size ? [...selectedJoints] : [joint];
      const values = new Set(indices.map(index => hand.keypoints[index][2]));
      for (const button of element("handJointMap").querySelectorAll("[data-joint]")) {
        const index = Number(button.dataset.joint);
        button.setAttribute("aria-pressed", selectedJoints.has(index));
        button.dataset.visibility = hand.keypoints[index][2];
        button.disabled = !ready;
      }
      element("jointSelectionCount").textContent = selectedJoints.size ? "已选 " + selectedJoints.size + " 点" : "点击编号复选关键点";
      element("jointSelect").value = joint;
      element("jointVisibility").value = placing || (values.size === 1 ? values.values().next().value : "");
      element("placeJoint").textContent = placing ? "取消定位" : "在画布定位";
      element("jointSelect").disabled = element("jointVisibility").disabled = !ready;
      element("placeJoint").disabled = !ready || selectedJoints.size > 1;
    }
  }

  function handBounds(points) {
    const present = points.filter(point => point[2]);
    const xs = present.map(point => point[0]);
    const ys = present.map(point => point[1]);
    const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
    const pad = Math.max(3, .08 * Math.max(right - left, bottom - top));
    return [[Math.max(0, left - pad), Math.max(0, top - pad)],
      [Math.min(state.current.width, right + pad), Math.min(state.current.height, bottom + pad)]];
  }

  function completeHand() {
    if (!newHand || state.busy) return;
    const {label} = newHand;
    const points = newHand.points.map(point => point || [0, 0, 0]);
    if (!points.some(point => point[2])) return toast("请至少标注一个关键点");
    newHand = null;
    handTarget = {index:0, direction:1};
    selectionChanged();
    addShape(handBounds(points), "hand", {label, keypoints:points});
  }

  const finger = index => index === 0 ? -1 : Math.floor((index - 1) / 4);

  function updateHandDraft(indices, point, next) {
    newHand ||= {points:Array(state.project.keypoints.length).fill(null), history:[],
      label:state.project.classes[state.activeClass].name};
    newHand.history.push({target:handTarget, before:indices.map(index => [index, newHand.points[index]])});
    for (const index of indices) newHand.points[index] = point;
    handTarget = next;
    render();
    draw();
  }

  function nextJoint(point) {
    if (!handTarget || state.tool !== "hand" || !state.current || state.busy) return;
    const {index, direction} = handTarget;
    const next = index + direction;
    const continues = next > 0 && next < state.project.keypoints.length && (index === 0 || finger(next) === finger(index))
      && !newHand?.points[next]?.[2];
    updateHandDraft([index], point, continues ? {index:next, direction, anchor:point[2] ? index : null} : null);
    if (newHand.points.every(value => value?.[2])) completeHand();
  }

  function finishHandLine() {
    if (!newHand || !handTarget?.index || state.busy) return;
    const {index, direction} = handTarget;
    const remaining = [];
    for (let point = index; point > 0 && finger(point) === finger(index); point += direction) {
      if (!newHand.points[point]?.[2]) remaining.push(point);
    }
    updateHandDraft(remaining, [0, 0, 0], null);
  }

  function previousJoint() {
    if (!newHand) return;
    const {target, before} = newHand.history.pop();
    for (const [index, point] of before) newHand.points[index] = point;
    handTarget = target;
    if (!newHand.history.length) newHand = null;
    render();
    draw();
  }

  function branchHandLine(point) {
    if (!newHand) return false;
    let distance = 8;
    let anchor = null;
    newHand.points.forEach((value, index) => {
      if (!value?.[2]) return;
      const offset = Math.hypot(value[0] - point[0], value[1] - point[1]) * state.scale;
      if (offset < distance) { distance = offset; anchor = index; }
    });
    if (anchor === null) return false;
    const available = state.project.skeleton.filter(edge => edge.includes(anchor))
      .map(edge => edge.find(index => index !== anchor)).filter(index => !newHand.points[index]?.[2]);
    const index = available.find(index => finger(index) === finger(anchor) && index > anchor)
      ?? available.find(index => finger(index) === finger(anchor)) ?? available[0];
    if (index == null) {
      toast("该节点相连的点已标，可从定位关键点中选择其他起点");
      return true;
    }
    handTarget = {index, anchor, direction:finger(index) === finger(anchor) && index < anchor ? -1 : 1};
    render();
    draw();
    return true;
  }

  function setJoint(hand, index, point) {
    hand.keypoints[index] = point;
    hand.points = handBounds(hand.keypoints);
  }

  function pointerDown(event, point) {
    if (state.tool === "brush" || state.tool === "erase") {
      const shapes = state.current.document.shapes;
      const label = state.project.classes[state.activeClass].name;
      const erase = state.tool === "erase";
      const current = shapes[state.selected];
      const canEdit = shape => shape && !shape.erase && shape.shape_type !== "rectangle";
      const selected = canEdit(current) && (erase || current.label === label) ? state.selected
        : erase ? -1 : shapes.findLastIndex(shape => canEdit(shape) && shape.label === label);
      stroke = {
        shape_type:"brush", label, points:[point], erase, radius:Number(element("brushRadius").value),
        pointer:event.pointerId, selected,
      };
      canvas.setPointerCapture(event.pointerId);
      draw();
      return true;
    }
    if (state.tool === "hand") {
      if ((!handTarget || event.shiftKey) && branchHandLine(point)) return true;
      if (handTarget) nextJoint([...point, 2]);
      else toast("请选择下一条线的起点，或点击一个已画节点");
      return true;
    }
    if (state.tool !== "select" || type() !== "hand_pose") return false;
    const hand = selectedHand();
    if (hand && placing) {
      checkpoint();
      setJoint(hand, joint, [...point, placing]);
      placing = null;
      changed();
      return true;
    }
    let nearest = null;
    for (const [shapeIndex, shape] of state.current.document.shapes.entries()) {
      if (shape.shape_type !== "hand") continue;
      for (const [index, [x, y, visible]] of shape.keypoints.entries()) {
        const distance = Math.hypot(x - point[0], y - point[1]) * state.scale;
        if (visible && distance < (nearest?.distance ?? 9)) nearest = {shapeIndex, index, distance};
      }
    }
    if (!nearest) return false;
    if (state.selected !== nearest.shapeIndex) selectShape(nearest.shapeIndex);
    const toggle = event.shiftKey || event.ctrlKey || event.metaKey;
    if (toggle || !selectedJoints.has(nearest.index)) selectJoint(nearest.index, toggle);
    if (toggle) return true;
    joint = nearest.index;
    canvas.setPointerCapture(event.pointerId);
    const starts = [...selectedJoints].filter(index => selectedHand().keypoints[index][2])
      .map(index => [index, [...selectedHand().keypoints[index]]]);
    state.drag = {type:"hand-point", pointer:event.pointerId, start:point, starts, before:snapshot()};
    render();
    draw();
    return true;
  }

  function pointerMove(event, point) {
    if (state.tool === "hand" && handTarget?.anchor != null && !state.drag && !state.space) {
      draw();
      return true;
    }
    if (stroke && stroke.pointer === event.pointerId) {
      const prior = stroke.points.at(-1);
      if (Math.hypot(prior[0] - point[0], prior[1] - point[1]) < 1) return true;
      if (stroke.points.length === 4096) stroke.points = stroke.points.filter((_, index) => index % 2 === 0);
      stroke.points.push(point);
      draw();
      return true;
    }
    const drag = state.drag;
    if (drag?.type !== "hand-point" || drag.pointer !== event.pointerId) return false;
    const hand = selectedHand();
    const xs = drag.starts.map(([, [x]]) => x);
    const ys = drag.starts.map(([, [, y]]) => y);
    const dx = Math.max(-Math.min(...xs), Math.min(state.current.width - Math.max(...xs), point[0] - drag.start[0]));
    const dy = Math.max(-Math.min(...ys), Math.min(state.current.height - Math.max(...ys), point[1] - drag.start[1]));
    for (const [index, [x, y, visibility]] of drag.starts) hand.keypoints[index] = [x + dx, y + dy, visibility];
    hand.points = handBounds(hand.keypoints);
    draw();
    return true;
  }

  function pointerUp(event) {
    if (!stroke || stroke.pointer !== event.pointerId) return false;
    commitStroke(stroke);
    return true;
  }

  async function commitStroke(active) {
    const {pointer, selected, ...operation} = active;
    setBusy(true, "正在修补掩膜…");
    try {
      await workspaceResume.wait();
      const {version, image_sha256, source_fingerprint, document} = state.current;
      const result = await api(itemUrl("/mask-edit"), "POST", {...multiTaskUi.payload(), version,
        image_sha256, source_fingerprint, shapes:document.shapes, selected:selected < 0 ? null : selected, stroke:operation});
      if (!result.changed) return;
      checkpoint();
      document.shapes = result.shapes;
      state.selected = result.selected ?? -1;
      changed();
    } catch (error) {
      toast(error.message, true);
    } finally {
      stroke = null;
      setBusy(false);
      draw();
    }
  }

  function renderInstanceSemantic() {
    const source = state.current?.document.tasks?.segment;
    const visible = type() === "semantic" && Boolean(source);
    const reviewed = multiTaskUi.status() === "reviewed";
    if (instanceSemanticPreview?.version !== state.current?.version || !visible) instanceSemanticPreview = null;
    const preview = instanceSemanticPreview;
    element("instanceSemanticTools").hidden = !visible;
    element("generateSemanticFromInstances").disabled = state.busy || reviewed || source?.status !== "reviewed";
    element("replaceSemanticFromInstances").hidden = !state.current?.document.shapes.length;
    element("replaceSemanticFromInstances").disabled = element("generateSemanticFromInstances").disabled;
    element("applyInstanceSemantic").hidden = !preview?.shapes.length;
    element("applyInstanceSemantic").disabled = state.busy || reviewed;
    element("applyInstanceSemantic").textContent = preview?.replace ? "替换当前语义层" : "采用候选";
    element("cancelInstanceSemantic").hidden = !preview;
    element("cancelInstanceSemantic").disabled = state.busy;
    element("instanceSemanticStatus").textContent = preview
      ? `${preview.shapes.length} 个类别候选${preview.conflict_pixels ? ` · 橙色为类别重叠，共 ${preview.conflict_pixels} 像素` : ""}`
      : reviewed ? "语义层已审核" : visible && source.status !== "reviewed" ? "先审核同图实例分割" : "";
  }

  function clearInstanceSemantic() {
    if (!instanceSemanticPreview) return;
    instanceSemanticPreview = null;
    renderInstanceSemantic();
  }

  async function generateSemanticFromInstances(replace=false) {
    if (state.busy || !state.current) return;
    if (state.drag || state.rectangle || state.polygon.length || state.pendingShape || blocksReview()) {
      return toast("请先完成或取消当前绘制", true);
    }
    setBusy(true, "正在按类别合并实例掩膜…");
    try {
      await workspaceResume.wait();
      const {version, image_sha256, source_fingerprint, document} = state.current;
      const result = await api(itemUrl("/semantic-from-instances"), "POST", {version, image_sha256,
        source_fingerprint, shapes:replace ? [] : document.shapes, replace_existing:replace});
      instanceSemanticPreview = result.shapes.length || result.conflict_pixels ? {...result, version, replace} : null;
      if (!instanceSemanticPreview) toast("当前没有可补充的实例前景");
    } finally {
      setBusy(false);
      draw();
    }
  }

  function applyInstanceSemantic() {
    if (state.busy || !instanceSemanticPreview?.shapes.length ||
        instanceSemanticPreview.version !== state.current?.version) return;
    if (state.drag || state.rectangle || state.polygon.length || state.pendingShape || blocksReview()) {
      return toast("请先完成或取消当前绘制", true);
    }
    const {shapes, replace} = instanceSemanticPreview;
    if (replace && !window.confirm("用预览中的类别掩膜替换当前语义层全部标注？可撤销。")) return;
    checkpoint();
    state.current.document.shapes = replace ? shapes : state.current.document.shapes.concat(shapes);
    state.selected = -1;
    changed();
    toast(replace ? "已替换当前语义草稿，可撤销" : "候选已加入语义草稿，请核对后审核");
  }

  function cancelPointer() { stroke = null; }
  function blocksReview() { return Boolean(stroke || newHand || placing || state.drag?.type === "hand-point"); }

  function keydown(key, event) {
    const tool = {b:"brush", x:"erase", k:"hand"}[key];
    if (tool && toolAllowed(tool)) { setTool(tool); return true; }
    if (key === "backspace" && newHand) { previousJoint(); return true; }
    if (key === "enter" && newHand) { event.shiftKey ? finishHandLine() : completeHand(); return true; }
    if (key === "escape" && (stroke || newHand || placing)) {
      stroke = newHand = placing = null;
      handTarget = {index:0, direction:1};
      render();
      draw();
      return true;
    }
    return false;
  }

  function opacity() { return Number(element("maskOpacity").value) / 100; }

  function coloredMask(source, color) {
    let stored = decodedMasks.get(source);
    if (!stored) {
      stored = {mask:null, tint:new Map()};
      decodedMasks.set(source, stored);
      const image = new Image();
      image.onload = () => {
        if (decodedMasks.get(source) !== stored) return;
        const surface = document.createElement("canvas");
        surface.width = image.width;
        surface.height = image.height;
        const painter = surface.getContext("2d", {willReadFrequently:true});
        painter.drawImage(image, 0, 0);
        stored.mask = painter.getImageData(0, 0, image.width, image.height);
        draw();
      };
      image.src = "data:image/png;base64," + source;
    }
    if (!stored.mask) return null;
    if (stored.tint.has(color)) return stored.tint.get(color);
    const surface = document.createElement("canvas");
    surface.width = stored.mask.width;
    surface.height = stored.mask.height;
    const painter = surface.getContext("2d");
    const tint = painter.createImageData(surface.width, surface.height);
    const rgb = [1, 3, 5].map(start => parseInt(color.slice(start, start + 2), 16));
    for (let i = 0; i < tint.data.length; i += 4) {
      tint.data[i] = rgb[0];
      tint.data[i + 1] = rgb[1];
      tint.data[i + 2] = rgb[2];
      tint.data[i + 3] = stored.mask.data[i];
    }
    painter.putImageData(tint, 0, 0);
    stored.tint.set(color, surface);
    return surface;
  }

  function drawMask(ctx, shape, color) {
    const source = coloredMask(shape.mask, color);
    if (source) ctx.drawImage(source, ...shape.points[0]);
  }

  function paintRegion(ctx, shape, color) {
    ctx.fillStyle = ctx.strokeStyle = color;
    if (shape.shape_type === "mask") { drawMask(ctx, shape, color); return; }
    ctx.beginPath();
    ctx.moveTo(...shape.points[0]);
    for (const point of shape.points.slice(1)) ctx.lineTo(...point);
    if (shape.shape_type === "polygon") {
      ctx.closePath();
      ctx.fill();
      return;
    }
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.lineWidth = 2 * shape.radius + 1;
    if (shape.points.length > 1) ctx.stroke();
    else {
      ctx.beginPath();
      ctx.arc(...shape.points[0], shape.radius, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawRegions() {
    if (type() !== "semantic") return;
    if (instanceSemanticPreview?.replace) return;
    const ratio = devicePixelRatio;
    if (maskLayer.width !== canvas.width || maskLayer.height !== canvas.height) {
      maskLayer.width = canvas.width;
      maskLayer.height = canvas.height;
    }
    maskContext.setTransform(1, 0, 0, 1, 0, 0);
    maskContext.clearRect(0, 0, maskLayer.width, maskLayer.height);
    maskContext.save();
    const scale = ratio * state.scale;
    maskContext.setTransform(scale, 0, 0, scale, ratio * state.panX, ratio * state.panY);
    maskContext.beginPath();
    maskContext.rect(0, 0, state.current.width, state.current.height);
    maskContext.clip();
    maskContext.imageSmoothingEnabled = false;
    for (const [index, shape] of state.current.document.shapes.entries()) {
      if (shape.shape_type === "rectangle") continue;
      const color = classInfo(shape.label).color;
      if (stroke?.erase && stroke.selected === index) {
        if (eraseLayer.width !== maskLayer.width || eraseLayer.height !== maskLayer.height) {
          eraseLayer.width = maskLayer.width;
          eraseLayer.height = maskLayer.height;
        }
        eraseContext.setTransform(1, 0, 0, 1, 0, 0);
        eraseContext.clearRect(0, 0, eraseLayer.width, eraseLayer.height);
        eraseContext.setTransform(maskContext.getTransform());
        eraseContext.imageSmoothingEnabled = false;
        eraseContext.globalCompositeOperation = "source-over";
        paintRegion(eraseContext, shape, color);
        eraseContext.globalCompositeOperation = "destination-out";
        paintRegion(eraseContext, stroke, color);
        maskContext.save();
        maskContext.setTransform(1, 0, 0, 1, 0, 0);
        maskContext.globalCompositeOperation = "source-over";
        maskContext.drawImage(eraseLayer, 0, 0);
        maskContext.restore();
      } else {
        maskContext.globalCompositeOperation = shape.erase ? "destination-out" : "source-over";
        paintRegion(maskContext, shape, color);
        if (stroke?.selected === index) paintRegion(maskContext, stroke, color);
      }
    }
    if (stroke?.selected === -1) {
      maskContext.globalCompositeOperation = stroke.erase ? "destination-out" : "source-over";
      paintRegion(maskContext, stroke, classInfo(stroke.label).color);
    }
    maskContext.restore();
    context.save();
    context.globalAlpha = opacity();
    context.drawImage(maskLayer, 0, 0, canvas.width / ratio, canvas.height / ratio);
    context.restore();
  }

  function drawMaskPreview(shape, color) {
    context.save();
    context.translate(state.panX, state.panY);
    context.scale(state.scale, state.scale);
    context.globalAlpha = .55;
    context.imageSmoothingEnabled = false;
    drawMask(context, shape, color);
    context.restore();
  }

  function drawInstanceSemantic() {
    if (!instanceSemanticPreview || instanceSemanticPreview.version !== state.current.version) return;
    for (const shape of instanceSemanticPreview.shapes) drawMaskPreview(shape, classInfo(shape.label).color);
    if (instanceSemanticPreview.conflicts) drawMaskPreview(instanceSemanticPreview.conflicts, "#f59e0b");
  }

  function drawHand(keypoints, color, selected=false) {
    context.save();
    context.strokeStyle = "#61cf86";
    context.lineWidth = selected ? 2.5 : 1.7;
    for (const [start, end] of state.project.skeleton) {
      const a = keypoints[start], b = keypoints[end];
      if (!a?.[2] || !b?.[2]) continue;
      context.setLineDash(a[2] === 1 || b[2] === 1 ? [3, 3] : []);
      pathPoints([a, b], false);
      context.stroke();
    }
    context.setLineDash([]);
    keypoints.forEach((point, index) => {
      if (!point?.[2]) return;
      const active = selected && selectedJoints.has(index);
      const [x, y] = screenPoint(point);
      context.strokeStyle = context.fillStyle = active ? "#f9d86a" : color;
      context.beginPath();
      context.arc(x, y, active ? 5 : 3.3, 0, Math.PI * 2);
      if (point[2] === 2) context.fill();
      else context.stroke();
      if (active) {
        context.strokeStyle = "#fff";
        context.stroke();
      }
      if (selected || newHand?.points === keypoints) {
        context.font = "bold 11px sans-serif";
        context.lineWidth = 3;
        context.strokeStyle = "#10202a";
        context.strokeText(String(index), x + 5, y - 5);
        context.fillText(String(index), x + 5, y - 5);
      }
    });
    context.restore();
  }

  function drawDraft() {
    if (!newHand) return;
    drawHand(newHand.points, classInfo(newHand.label).color);
    if (handTarget?.anchor == null || !state.canvasPointer || state.space || state.drag) return;
    const point = imagePoint(state.canvasPointer);
    if (point[0] < 0 || point[1] < 0 || point[0] > state.current.width || point[1] > state.current.height) return;
    context.save();
    context.setLineDash([4, 3]);
    context.strokeStyle = "#61cf86";
    pathPoints([newHand.points[handTarget.anchor], point], false);
    context.stroke();
    context.restore();
  }

  function install() {
    ocrUi.install();
    listen("newSourceFormat", "change", () => {
      const labprism = element("newSourceFormat").value === "labprism";
      for (const id of ["newClasses", "newClassMap", "newAnnotationRoot", "newPreannotationRoot", "newManifest", "newModelPath", "chooseImageFiles"]) element(id).disabled = labprism;
      if (labprism) {
        const task = document.querySelector('[name="projectTask"][value="multitask"]');
        task.checked = true;
        task.dispatchEvent(new Event("change"));
      }
    });
    document.querySelectorAll('[name="projectTask"]').forEach(node => node.addEventListener("change", () => {
      element("newReuseAnnotations").disabled = projectTask() === "multitask";
      if (projectTask() === "multitask") element("newReuseAnnotations").checked = false;
      element("newClasses").placeholder = projectTask() === "hand_pose" ? "hand（留空也会使用此类别）"
        : projectTask() === "ocr" ? "text（留空也会使用此类别）" : "class_a\nclass_b";
    }));
    listen("maskOpacity", "input", draw);
    listen("generateSemanticFromInstances", "click", () => generateSemanticFromInstances());
    listen("replaceSemanticFromInstances", "click", () => generateSemanticFromInstances(true));
    listen("applyInstanceSemantic", "click", applyInstanceSemantic);
    listen("cancelInstanceSemantic", "click", () => { clearInstanceSemantic(); draw(); });
    listen("brushRadius", "input", () => { element("brushRadiusValue").textContent = element("brushRadius").value + " px"; });
    listen("skipHandPoint", "click", () => nextJoint([0, 0, 0]));
    listen("undoHandPoint", "click", previousJoint);
    listen("finishHandLine", "click", finishHandLine);
    listen("finishHand", "click", completeHand);
    listen("handStartJoint", "change", event => {
      const index = Number(event.target.value);
      handTarget = event.target.value === "" ? null : {index, direction:1};
      render();
      draw();
    });
    listen("jointSelect", "change", event => selectJoint(Number(event.target.value)));
    listen("handJointMap", "click", event => {
      const button = event.target.closest("[data-joint]");
      if (button && selectedHand() && !state.busy) selectJoint(Number(button.dataset.joint), true);
    });
    listen("placeJoint", "click", () => {
      const hand = selectedHand();
      if (!hand || state.busy || selectedJoints.size > 1) return;
      const value = placing ? null : hand.keypoints[joint][2] || 2;
      if (state.tool !== "select") setTool("select");
      placing = value;
      render();
    });
    listen("jointVisibility", "change", event => {
      const hand = selectedHand();
      if (!hand || state.busy) return;
      const next = Number(event.target.value);
      const indices = selectedJoints.size ? [...selectedJoints] : [joint];
      const present = indices.filter(index => hand.keypoints[index][2]);
      if (next && indices.length === 1 && !present.length) {
        if (state.tool !== "select") setTool("select");
        placing = next;
        return render();
      }
      if (!next && !hand.keypoints.some((point, index) => !indices.includes(index) && point[2])) {
        render();
        return toast("每只手至少保留一个已标关键点");
      }
      if (present.some(index => hand.keypoints[index][2] !== next)) {
        checkpoint();
        for (const index of present) {
          const [x, y] = hand.keypoints[index];
          hand.keypoints[index] = next ? [x, y, next] : [0, 0, 0];
        }
        hand.points = handBounds(hand.keypoints);
        changed();
      }
      placing = null;
      render();
      if (next && present.length < indices.length) toast("未定位的点请逐个定位后再修改可见性");
    });
  }

  return {type, name, isMaskTask, projectTask, projectSubtitle, projectChanged, itemChanged, toolAllowed,
    toolChanged, selectionChanged, render, pointerDown, pointerMove, pointerUp, cancelPointer, blocksReview, keydown,
    drawRegions, drawMaskPreview, drawInstanceSemantic, clearInstanceSemantic, drawHand, drawDraft, opacity, instructions, install};
})();
