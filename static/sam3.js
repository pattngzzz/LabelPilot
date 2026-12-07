"use strict";

const sam3Ui = (() => {
  let resultItemId = null;
  let resultLabel = "";
  let resultPrompt = "";
  let resultBackend = "";
  let generating = false;
  let resultVersion = null;
  let resultImageHash = null;
  let resultProjectId = null;
  let resultTask = null;
  let config = null;
  let detectionPrompts = null;
  let promptRequest = 0;
  let showDetectionPrompts = true;
  let candidateRequest = 0;
  let lastBatchProgress = "";

  function canBatchBoth() {
    return taskUi.isMaskTask() && multiTaskUi.enabled() &&
      ["segment", "semantic"].every(task => state.project.task_types.includes(task));
  }

  const batchBoth = () => canBatchBoth() && element("sam3BatchTasks").value === "both";
  function hasDetectionSource() {
    return taskUi.isMaskTask() && Boolean(state.current?.document.tasks?.detect);
  }

  function promptSummary(targets) {
    const count = targets.reduce((sum, target) => sum + target.count, 0);
    if (!count) return "同图目标检测层没有匹配的框";
    return "同图目标检测 · " + count + " 个框" +
      (taskUi.type() === "semantic" ? " · 合成 " + targets.length + " 个类别框" : "");
  }

  function renderPromptBar(message) {
    const bothTasks = canBatchBoth();
    const detectionAvailable = hasDetectionSource();
    const maskTask = taskUi.isMaskTask();
    const ready = Boolean(config?.configured && config?.installed);
    const localBoxes = task => (state.current?.document.tasks?.[task]?.document.shapes
      ?? (task === taskUi.type() ? state.current?.document.shapes : []))?.some(shape => shape.shape_type === "rectangle");
    element("detectionPromptBar").hidden = !state.current;
    element("detectionPromptStatus").textContent = message || (detectionAvailable
      ? promptSummary(detectionPrompts || []) : maskTask ? "提示框优先使用同图检测标注" : "");
    element("detectionPromptStatus").hidden = !maskTask;
    element("toggleDetectionPrompts").hidden = !detectionAvailable;
    element("toggleDetectionPrompts").disabled = !detectionPrompts?.length;
    for (const [id, task] of [["segmentFromDetection", "segment"], ["semanticFromDetection", "semantic"]]) {
      element(id).hidden = !bothTasks && taskUi.type() !== task;
      element(id).disabled = state.busy || generating || !ready || !(detectionPrompts?.length || localBoxes(task));
    }
    element("canvasBatchPredict").textContent = maskTask ? "SAM3 批量生成当前分割层" : "批量预标注当前任务";
    element("canvasBatchPredict").disabled = state.busy || generating || maskTask && !ready;
    element("segmentBoth").hidden = !bothTasks;
    element("segmentBoth").disabled = generating || state.busy || !ready;
    const count = state.sam3Candidates.filter(Boolean).length;
    element("canvasContourCandidates").hidden = !count || !maskTask;
    element("canvasContourCandidates").textContent = `查看候选 · ${count}`;
  }

  async function loadDetectionPrompts() {
    const request = ++promptRequest;
    detectionPrompts = null;
    const available = hasDetectionSource();
    renderPromptBar(available ? "正在读取同图目标检测框…" : "");
    if (!available) return;
    try {
      const active = taskUi.type();
      const result = await api(itemUrl("/contour-prompts") + "?active_task=" + encodeURIComponent(active));
      if (request !== promptRequest) return;
      if (result.version > state.current.version) {
        renderPromptBar("同图标注已更新，请重新打开当前图片");
        return;
      }
      detectionPrompts = result.targets;
      renderPromptBar();
      updateBoxControls();
      draw();
    } catch (error) {
      if (request === promptRequest) renderPromptBar("同图检测框读取失败 · " + error.message);
    }
  }

  function drawDetectionPrompts() {
    if (!showDetectionPrompts || !detectionPrompts?.length) return;
    context.save();
    context.font = "11px 'Segoe UI','Microsoft YaHei',sans-serif";
    context.lineWidth = 1.5;
    context.setLineDash([5, 4]);
    for (const {box, label} of detectionPrompts) {
      const [x, y] = screenPoint(box.slice(0, 2));
      context.strokeStyle = classInfo(label).color;
      pathPoints(rectanglePoints(...box));
      context.stroke();
      if (!state.showLabels) continue;
      const text = "检测 · " + label;
      const top = Math.max(y, state.panY);
      context.fillStyle = "#111b25";
      context.fillRect(x, top, context.measureText(text).width + 8, 16);
      context.fillStyle = context.strokeStyle;
      context.fillText(text, x + 4, top + 12);
    }
    context.restore();
  }

  function fillLabels() {
    const select = element("sam3Label");
    const prior = select.value;
    select.replaceChildren(...(state.project?.classes || []).map(item => new Option(item.name, item.name)));
    if ((state.project?.classes || []).some(item => item.name === prior)) select.value = prior;
    else if (state.project?.classes?.[state.activeClass]) select.value = state.project.classes[state.activeClass].name;
    if (!element("sam3Prompt").dataset.edited && select.value) element("sam3Prompt").value = select.value.replace(/_/g, " ");
  }

  async function refresh(showStatus=true) {
    config = await api("/api/sam3");
    element("sam3PythonPath").value = config.python_executable || "";
    element("sam3CheckpointPath").value = config.checkpoint_path || "";
    element("sam3Device").value = config.device || "cuda";
    element("sam3Backend").value = config.backend || "pytorch";
    if (showStatus) element("sam3Status").textContent = config.message;
    element("sam3Release").disabled = !config.running;
    element("sam3Generate").disabled = !state.current || !config.configured || !config.installed;
    element("sam3Batch").disabled = !config.configured || !config.installed;
    const bothTasks = multiTaskUi.enabled() && state.project.task_types.includes("segment")
      && state.project.task_types.includes("semantic");
    element("sam3GenerateBoth").hidden = !bothTasks;
    element("sam3GenerateBoth").disabled = !config.configured || !config.installed || generating;
    renderPromptBar();
    return config;
  }

  async function open() {
    if (!state.project || !["detect", "segment", "semantic"].includes(taskUi.type())) return;
    fillLabels();
    const task = taskUi.type();
    const mode = element("sam3Mode");
    const semantic = task === "semantic";
    const hasDetectionLayer = Boolean(state.current?.document.tasks?.detect);
    const hasLocalBoxes = state.current?.document.shapes.some(shape => shape.shape_type === "rectangle");
    mode.querySelector('[value="text"]').disabled = semantic;
    mode.value = semantic || (task === "segment" && (hasDetectionLayer || hasLocalBoxes)) ? "boxes" : "text";
    if (semantic && element("sam3BoxScope").value === "selected") element("sam3BoxScope").value = "all";
    if (resultItemId !== state.current?.item.id || resultTask !== task) element("sam3BoxSource").value = "auto";
    updateBoxControls();
    renderCandidates();
    element("sam3Dialog").returnValue = "";
    element("sam3Dialog").showModal();
    renderPreview();
    try {
      let saved;
      if (state.current && !state.dirty && !state.busy && !state.sam3Candidates.some(Boolean)) {
        saved = await loadCandidates(false, true, true);
      }
      await refresh(!(saved?.target_count || saved?.stale));
    }
    catch (error) { element("sam3Status").textContent = error.message; }
  }

  function updateBoxControls() {
    const task = taskUi.type();
    const semantic = task === "semantic";
    const boxes = element("sam3Mode").value === "boxes";
    const selected = element("sam3BoxScope").value === "selected";
    element("sam3BoxSourceRow").hidden = !boxes || task === "detect" || !multiTaskUi.enabled()
      || !state.project.task_types.includes("detect") || selected;
    element("sam3BoxScope").querySelector('[value="selected"]').disabled = semantic;
    element("sam3BoxHint").hidden = !boxes;
    const guidance = semantic
      ? "每类使用一个外接框。按 R 可在语义画布画提示框。"
      : "每个对象框生成一个实例候选。";
    const useDetection = !element("sam3BoxSourceRow").hidden && element("sam3BoxSource").value === "auto";
    const targets = element("sam3BoxScope").value === "label"
      ? detectionPrompts?.filter(target => target.label === element("sam3Label").value) : detectionPrompts;
    element("sam3BoxHint").textContent = guidance + (useDetection && targets
      ? " " + promptSummary(targets) + (targets.length ? "。" : "，会尝试当前分割层的手绘框。") : "");
    element("sam3Generate").textContent = boxes ? (semantic ? "当前图按类别合框分割" : "当前图按框生成轮廓") : "生成当前图候选";
    element("sam3BatchTasksRow").hidden = !canBatchBoth();
    element("sam3Batch").textContent = batchBoth() ? "批量生成实例和语义" :
      semantic ? "批量生成语义候选" : "批量按框生成轮廓";
  }

  async function browse(mode, field) {
    const selected = await api("/api/sam3/select", "POST", {mode, path:element(field).value});
    if (!selected.cancelled) {
      element(field).value = selected.path;
      configDirty();
    }
  }

  function configDirty() {
    element("sam3Generate").disabled = true;
    element("sam3Batch").disabled = true;
    element("sam3Status").textContent = "配置尚未保存，请先保存配置再生成候选。";
  }

  async function saveConfig() {
    const python = element("sam3PythonPath").value.trim();
    const checkpoint = element("sam3CheckpointPath").value.trim();
    if (!python || !checkpoint) throw new Error("请先选择 SAM3 独立 Python 环境和本地权重文件");
    config = await api("/api/sam3/config", "POST", {
      python_executable:python, checkpoint_path:checkpoint, device:element("sam3Device").value,
      backend:element("sam3Backend").value,
    });
    await refresh();
    return config;
  }

  function renderCandidates() {
    const count = state.sam3Candidates.filter(Boolean).length;
    element("sam3Button").textContent = count ? `✦ SAM3 · ${count} 个待核对` : "✦ SAM3 辅助";
    renderPromptBar();
    renderPreview();
    const list = element("sam3CandidateList");
    list.replaceChildren();
    const candidates = state.sam3Candidates || [];
    if (!candidates.some(Boolean)) {
      const empty = document.createElement("p");
      empty.className = "empty-list";
      empty.textContent = "尚无候选；选择对象描述后生成。";
      list.append(empty);
      return;
    }
    candidates.forEach((candidate, index) => {
      if (!candidate) return;
      const row = document.createElement("div");
      row.className = "sam3-candidate";
      const select = document.createElement("button");
      select.type = "button";
      select.className = "button";
      const source = candidate.sources ? " · 合并 " + candidate.sources.length + " 个框" :
        candidate.source_index == null ? "" : " · 对应框 " + (candidate.source_index + 1);
      select.textContent = `预览 · ${candidate.label || resultLabel} · ${Math.round(candidate.score * 100)}%${source}`;
      select.addEventListener("click", () => {
        state.sam3PreviewIndex = index;
        element("sam3Dialog").close("preview");
        renderPreview();
        draw();
      });
      const apply = document.createElement("button");
      apply.type = "button";
      apply.className = "button primary";
      apply.textContent = candidate.shape_type === "mask" ? "采用此掩膜" : "采用此轮廓";
      apply.addEventListener("click", () => {
        try { applyCandidate(index); } catch (error) { element("sam3Status").textContent = error.message; }
      });
      const replace = document.createElement("button");
      replace.type = "button";
      replace.className = "button";
      replace.textContent = "替换选中轮廓 / 掩膜";
      replace.hidden = !taskUi.isMaskTask() || !state.current?.document.shapes.some(shape => isRegion(shape) && shape.label === (candidate.label || resultLabel));
      replace.addEventListener("click", () => {
        try { applyCandidate(index, true); } catch (error) { element("sam3Status").textContent = error.message; }
      });
      row.append(select, apply, replace);
      list.append(row);
    });
    const applyAll = document.createElement("button");
    applyAll.type = "button";
    applyAll.className = "button";
    applyAll.textContent = "采用全部候选";
    applyAll.addEventListener("click", () => {
      try { applyAllCandidates(); } catch (error) { element("sam3Status").textContent = error.message; }
    });
    list.append(applyAll);
    if (state.current?.document.shapes.length) {
      const replaceAll = document.createElement("button");
      replaceAll.type = "button";
      replaceAll.className = "button";
      replaceAll.id = "sam3ReplaceAll";
      replaceAll.textContent = "用全部候选替换当前层";
      replaceAll.addEventListener("click", () => {
        try { applyAllCandidates(true); } catch (error) { element("sam3Status").textContent = error.message; }
      });
      list.append(replaceAll);
    }
  }

  function renderPreview() {
    const candidate = state.sam3Candidates[state.sam3PreviewIndex];
    element("sam3PreviewBar").hidden = !candidate || element("sam3Dialog").open;
    element("sam3PreviewDescription").textContent = candidate ? `SAM3 候选 · ${candidate.label || resultLabel} · ${Math.round(candidate.score * 100)}% · 请检查轮廓后采用` : "";
    element("sam3PreviewReplace").hidden = !taskUi.isMaskTask()
      || !candidate || !state.current?.document.shapes.some(shape => isRegion(shape) && shape.label === (candidate.label || resultLabel));
  }

  async function generate(direct=false) {
    if (generating || !state.current || state.busy || !state.project || !["detect", "segment", "semantic"].includes(taskUi.type())) return;
    const boxes = direct || element("sam3Mode").value === "boxes";
    if (boxes && !await ensureSaved()) return;
    const label = element("sam3Label").value;
    const prompt = element("sam3Prompt").value.trim();
    if (!boxes && (!label || !prompt)) throw new Error("请选择项目标签并输入对象描述");
    const itemId = state.current.item.id;
    resultItemId = itemId;
    resultLabel = label;
    resultPrompt = prompt;
    resultBackend = config?.backend || "pytorch";
    resultProjectId = state.project.id;
    resultTask = taskUi.type();
    resultVersion = state.current.version;
    resultImageHash = state.current.image_sha256;
    generating = true;
    if (direct) setBusy(true, "SAM3 正在按框生成当前层候选…");
    state.sam3Candidates = [];
    state.sam3PreviewIndex = -1;
    renderCandidates();
    element("sam3Generate").disabled = true;
    element("sam3Status").textContent = "SAM3 正在加载模型并分析当前图片；期间 YOLO 推理和训练会暂停…";
    draw();
    try {
      const result = await api(boxes ? itemUrl("/contours") : itemUrl("/sam3"), "POST", direct ? {
        ...directBoxOptions(), expected_version:resultVersion,
      } : boxes ? boxOptions(false) : {
        ...multiTaskUi.payload(), prompt, label, threshold:Number(element("sam3Threshold").value),
      });
      if (!state.current || state.current.item.id !== itemId || state.project.id !== resultProjectId || taskUi.type() !== resultTask) {
        element("sam3Status").textContent = "推理已完成，可回到原图片和任务读取候选。";
        return;
      }
      resultLabel = result.label || label;
      state.sam3Candidates = result.candidates || [];
      state.sam3PreviewIndex = state.sam3Candidates.length ? 0 : -1;
      element("sam3Status").textContent = `SAM3 返回 ${state.sam3Candidates.length} 个候选${result.unmatched ? "，另有 " + result.unmatched + " 个提示框未匹配" : ""}。请预览后采用。`;
      if (direct) toast(`当前层生成 ${state.sam3Candidates.length} 个候选`);
      renderCandidates();
      draw();
    } finally {
      generating = false;
      if (direct) setBusy(false);
      element("sam3Generate").disabled = false;
      try { config = await api("/api/sam3"); element("sam3Release").disabled = !config.running; } catch {}
      renderPromptBar();
    }
  }

  async function generateFromBoxes(task) {
    if (state.busy || generating) return;
    if (state.drag || state.rectangle || state.polygon.length || state.pendingShape || taskUi.blocksReview()) {
      return toast("请先完成或取消当前绘制", true);
    }
    if (taskUi.type() !== task && !await multiTaskUi.choose(task)) return;
    await generate(true);
  }

  async function generateBoth() {
    if (generating || state.busy || !state.current || !multiTaskUi.enabled()
        || !state.project.task_types.includes("segment") || !state.project.task_types.includes("semantic")
        || !await ensureSaved()) return;
    const itemId = state.current.item.id;
    const projectId = state.project.id;
    const version = state.current.version;
    generating = true;
    element("segmentBoth").disabled = element("sam3GenerateBoth").disabled = true;
    setBusy(true, "SAM3 正在为实例和语义任务生成候选…");
    try {
      const result = await api(itemUrl("/contours/both"), "POST", {
        expected_version:version, threshold:Number(element("sam3Threshold").value),
      });
      if (state.current?.item.id !== itemId || state.project.id !== projectId || state.current.version !== version) return;
      const counts = result.tasks || {};
      const summary = ["segment", "semantic"].map(task => {
        const value = counts[task] || {candidate_count:0, target_count:0};
        return `${task === "segment" ? "实例" : "语义"} ${value.candidate_count}/${value.target_count}`;
      }).join(" · ");
      await loadCandidates(true, true);
      element("sam3Status").textContent = `${summary}。可切换分割任务查看对应候选。`;
    } finally {
      generating = false;
      setBusy(false);
      try { config = await api("/api/sam3"); } catch {}
      renderPromptBar();
      element("sam3GenerateBoth").disabled = !config?.configured || !config?.installed;
    }
  }

  const isRegion = shape => !shape.erase && ["mask", "polygon", "brush"].includes(shape.shape_type);

  function applyCandidate(index, replaceSelected=false) {
    checkResult();
    const candidate = state.sam3Candidates[index];
    if (!validCandidate(candidate)) return;
    const label = candidate.label || resultLabel;
    const selected = state.current.document.shapes[state.selected];
    if (replaceSelected && (!selected || !isRegion(selected) || selected.label !== label)) {
      throw new Error("请在画布选中与候选同类别的旧轮廓或掩膜，再点击替换");
    }
    const classIndex = state.project.classes.findIndex(item => item.name === label);
    if (classIndex < 0) throw new Error("候选标签已不存在，请重新选择");
    state.activeClass = classIndex;
    renderClasses();
    const sources = checkSource(candidate);
    checkpoint();
    applyShape(candidate, sources, replaceSelected ? selected : null);
    recordApplication(1);
    state.sam3Candidates[index] = null;
    state.sam3PreviewIndex = -1;
    renderCandidates();
    changed();
    element("sam3Status").textContent = replaceSelected ? "已替换选中轮廓或掩膜，可撤销。" : "候选已加入当前标注草稿；仍需检查并保存 / 审核。";
    if (!element("sam3Dialog").open && replaceSelected) toast(element("sam3Status").textContent);
  }

  function applyAllCandidates(replace=false) {
    checkResult();
    const candidates = state.sam3Candidates.filter(validCandidate);
    if (!candidates.length) return;
    const sources = candidates.map(checkSource);
    if (replace && !window.confirm(`用这 ${candidates.length} 个候选替换当前任务的全部 ${state.current.document.shapes.length} 个标注？未生成候选的对象也会从这一层移除。可撤销。`)) return;
    checkpoint();
    if (replace) {
      state.current.document.shapes = candidates.map(candidate => candidateShape(candidate));
      state.selected = -1;
    } else {
      for (const [index, candidate] of candidates.entries()) applyShape(candidate, sources[index]);
    }
    recordApplication(candidates.length);
    state.sam3Candidates = [];
    state.sam3PreviewIndex = -1;
    selectShape(state.selected);
    changed();
    renderCandidates();
    element("sam3Status").textContent = replace ? `已用 ${candidates.length} 个候选替换当前层，可撤销。`
      : `已加入 ${candidates.length} 个候选到草稿，请检查并审核。`;
  }

  function recordApplication(count) {
    const metadata = state.current.document.labelpilot || {};
    const history = Array.isArray(metadata.sam3_suggestions) ? [...metadata.sam3_suggestions] : [];
    history.push({prompt:resultPrompt, backend:resultBackend, label:resultLabel, applied_count:count,
      applied_at:new Date().toISOString()});
    state.current.document.labelpilot = {...metadata, sam3_suggestions:history.slice(-50)};
  }

  function checkResult() {
    if (state.busy) throw new Error("请等待当前操作完成");
    if (state.drag || state.rectangle || state.polygon.length || state.pendingShape || taskUi.blocksReview()) {
      throw new Error("请先完成或取消当前绘制");
    }
    if (resultTask !== taskUi.type()) throw new Error("任务已切换，请重新生成当前任务候选");
    if (state.current?.version !== resultVersion) throw new Error("标注版本已变化，请重新生成 / 读取候选");
    if (!state.current || state.current.item.id !== resultItemId || state.project.id !== resultProjectId) throw new Error("图片已切换，请重新读取候选");
    if (state.current.image_sha256 !== resultImageHash) throw new Error("图片已变化，请重新生成 / 读取候选");
  }

  function canonical(value) {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === "object") return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
    return value;
  }

  function checkSource(candidate) {
    const label = candidate.label || resultLabel;
    if (!state.project.classes.some(item => item.name === label)) throw new Error("候选标签已不存在");
    const shapes = candidate.source_task === "detect" ? state.current.document.tasks?.detect?.document.shapes :
      state.current.document.shapes;
    const sources = candidate.sources || (candidate.source_shape ? [{index:candidate.source_index, shape:candidate.source_shape}] : []);
    const used = new Set();
    return sources.map(({index, shape}) => {
      const expected = JSON.stringify(canonical(shape));
      const matches = value => value && !used.has(value) && JSON.stringify(canonical(value)) === expected;
      const found = matches(shapes?.[index]) ? shapes[index] : shapes?.find(matches);
      if (!found) throw new Error("提示框已被修改或删除，请重新生成候选");
      used.add(found);
      return found;
    });
  }

  function validCandidate(candidate) {
    return candidate?.shape_type === "mask" ? candidate.points?.length === 2 && !!candidate.mask : candidate?.points?.length >= 3;
  }

  function candidateShape(candidate, previous=candidate.source_task ? null : candidate.source_shape) {
    const source = candidate.source_shape;
    const isMask = candidate.shape_type === "mask";
    const {mask, radius, erase, rotation, rotation_shape_type, contour_source, detection_source,
      ...attributes} = previous ? copy(previous) : {};
    const shape = {group_id:null,description:"",flags:{},attributes:{},difficult:false,...attributes,
      label:candidate.label || resultLabel, points:copy(candidate.points), shape_type:isMask ? "mask" : "polygon", score:candidate.score,
      ...(isMask ? {mask:candidate.mask} : {}),
      prediction_origin:"sam3_prediction", prediction_id:crypto.randomUUID(),
      sam3:{prompt:candidate.prompt || resultPrompt,backend:resultBackend,created_at:new Date().toISOString()}};
    if (candidate.source_task || source) {
      shape.contour_source = {source_index:candidate.source_index, image_sha256:resultImageHash, base_version:resultVersion,
        ...(source ? {shape:copy(source), source_key:candidate.source_key, box_iou:candidate.box_iou} : {}),
        ...(candidate.source_task ? {task:candidate.source_task, box:copy(candidate.box)} : {}),
        ...(candidate.sources ? {sources:copy(candidate.sources)} : {})};
    }
    return shape;
  }

  function samePromptSource(value, source) {
    return value && (value.id && source.id ? value.id === source.id :
      JSON.stringify(canonical(value)) === JSON.stringify(canonical(source)));
  }

  function applyShape(candidate, sources, selected=null) {
    const source = candidate.source_shape;
    if (candidate.source_task === "semantic") {
      const used = new Set(sources);
      state.current.document.shapes = state.current.document.shapes.filter(value => !used.has(value));
    }
    let index = state.current.document.shapes.indexOf(selected || (source && !candidate.source_task ? sources[0] : null));
    if (index < 0 && source && candidate.source_task === "detect" && taskUi.type() === "segment") {
      const matches = state.current.document.shapes.filter(value => value.label === (candidate.label || resultLabel)
        && (value.shape_type === "rectangle" && value.detection_source?.task === "detect"
          && samePromptSource(value.detection_source.shape, source)
          || value.contour_source?.task === "detect" && samePromptSource(value.contour_source.shape, source)));
      if (matches.length === 1) index = state.current.document.shapes.indexOf(matches[0]);
    }
    const shape = candidateShape(candidate, index >= 0 ? state.current.document.shapes[index] : undefined);
    if (index >= 0) {
      state.current.document.shapes[index] = shape;
      state.selected = index;
    } else {
      state.current.document.shapes.push(shape);
      state.selected = state.current.document.shapes.length - 1;
    }
  }

  function directBoxOptions() {
    return {...multiTaskUi.payload(), threshold:Number(element("sam3Threshold").value), all_labels:true, box_source:"auto"};
  }

  function boxOptions(batch) {
    const scope = element("sam3BoxScope").value;
    if (batch && scope === "selected") throw new Error("批量任务请选择所有类别或当前标签，不能使用单张选中框");
    if (scope === "selected" && state.current?.document.shapes[state.selected]?.shape_type !== "rectangle") throw new Error("请先在画布选中一个矩形框");
    return {...multiTaskUi.payload(),label:element("sam3Label").value,prompt:element("sam3Prompt").value.trim(),
      threshold:Number(element("sam3Threshold").value),all_labels:scope !== "label",
      box_source:element("sam3BoxSourceRow").hidden ? "auto" : element("sam3BoxSource").value,
      ...(batch ? {regenerate:element("sam3Regenerate").checked} : {}),
      ...(scope === "selected" ? {indices:[state.selected]} : {}),
      ...(!batch ? {expected_version:state.current.version} : {})};
  }

  async function startBatch(currentOnly=false) {
    if (state.busy || generating || !await ensureSaved()) return;
    const settings = currentOnly ? {...directBoxOptions(), regenerate:element("sam3Regenerate").checked} : boxOptions(true);
    const options = {...settings,...filters(),both:!currentOnly && batchBoth(),limit:Number(element("sam3BatchLimit").value)};
    const target = options.both ? "实例分割和语义分割" : taskUi.name();
    if (!window.confirm(`按当前队列筛选，为最多 ${options.limit} 张有提示框的图片生成${target}候选。已审核的任务层会跳过。继续？`)) return;
    await api(projectUrl("/contours/jobs"), "POST", options);
    element("sam3Status").textContent = "批量轮廓任务已启动。打开图片的 SAM3 面板可查看并采用已生成的候选。";
    if (currentOnly) toast(`${target}批量任务已启动`);
    await pollJobs();
  }

  async function loadCandidates(jointOnly=false, internal=false, quietIfEmpty=false) {
    if ((!internal && (state.busy || generating)) || !state.current || (!internal && !await ensureSaved())) return null;
    const itemId = state.current.item.id;
    const projectId = state.project.id;
    const task = taskUi.type();
    const version = state.current.version;
    const request = ++candidateRequest;
    const params = new URLSearchParams();
    if (multiTaskUi.enabled()) params.set("active_task", multiTaskUi.active());
    if (multiTaskUi.enabled() && jointOnly) params.set("joint_only", "true");
    const result = await api(itemUrl("/contours") + (params.size ? "?" + params.toString() : ""));
    if (request !== candidateRequest || state.current?.item.id !== itemId || state.project?.id !== projectId
        || taskUi.type() !== task || state.current.version !== version || state.dirty) return null;
    if (result.base_version != null && result.base_version !== state.current.version) {
      element("sam3Status").textContent = "图片标注已更新，请重新打开当前图片后读取候选。";
      return {stale:true};
    }
    if (quietIfEmpty && !result.stale && !result.candidates?.length && !result.target_count) return result;
    resultItemId = itemId;
    resultProjectId = projectId;
    resultTask = taskUi.type();
    resultVersion = state.current.version;
    resultImageHash = state.current.image_sha256;
    resultBackend = result.backend || config?.backend || "onnx";
    resultPrompt = "检测框提示";
    resultLabel = "";
    state.sam3Candidates = result.candidates || [];
    state.sam3PreviewIndex = state.sam3Candidates.length && !quietIfEmpty ? 0 : -1;
    renderCandidates();
    draw();
    element("sam3Status").textContent = result.stale ? "候选对应已变更的任务层或检测框，已隐藏，请重新生成。"
      : `读取到 ${state.sam3Candidates.length} 个待核对轮廓，${result.unmatched || 0} 个框未匹配。采用后需保存 / 审核。`;
    return result;
  }

  function loadAvailable() {
    if (!state.current || state.dirty || generating || !["detect", "segment", "semantic"].includes(taskUi.type())) return;
    return loadCandidates(false, true, true).catch(error => {
      element("sam3Status").textContent = error.message;
    });
  }

  function updateBatchProgress(job) {
    const key = job ? `${job.id}:${job.done}:${job.status}` : "";
    if (key === lastBatchProgress) return;
    lastBatchProgress = key;
    if (job?.done && !state.busy && !state.sam3Candidates.some(Boolean)) loadAvailable();
  }

  async function cancelBatch() {
    const jobs = await api(projectUrl("/jobs"));
    const job = jobs.find(job => job.kind === "sam3_contours" && ["queued", "running"].includes(job.status));
    if (!job) return toast("当前没有运行中的批量轮廓任务");
    await api(`/api/jobs/${job.id}/cancel`, "POST", {});
    element("sam3Status").textContent = "已请求取消；当前图片推理结束后停止，已完成候选保留。";
    await pollJobs();
  }

  async function release() {
    element("sam3Release").disabled = true;
    try {
      const result = await api("/api/sam3/release", "POST", {});
      element("sam3Status").textContent = result.message;
    } finally {
      await refresh().catch(() => {});
    }
  }

  element("sam3Button").addEventListener("click", () => open().catch(error => toast(error.message, true)));
  listen("segmentFromDetection", "click", () => generateFromBoxes("segment"));
  listen("semanticFromDetection", "click", () => generateFromBoxes("semantic"));
  listen("canvasContourCandidates", "click", () => open());
  const runBoth = () => generateBoth().catch(error => {
    element("sam3Status").textContent = error.message;
    toast(error.message, true);
  });
  element("segmentBoth").addEventListener("click", runBoth);
  element("sam3GenerateBoth").addEventListener("click", runBoth);
  element("toggleDetectionPrompts").addEventListener("click", () => {
    showDetectionPrompts = !showDetectionPrompts;
    element("toggleDetectionPrompts").setAttribute("aria-pressed", String(showDetectionPrompts));
    draw();
  });
  element("sam3BrowsePython").addEventListener("click", () => browse("sam3_python", "sam3PythonPath").catch(error => toast(error.message, true)));
  element("sam3BrowseCheckpoint").addEventListener("click", () => browse(element("sam3Backend").value === "onnx" ? "sam3_onnx" : "sam3_checkpoint", "sam3CheckpointPath").catch(error => toast(error.message, true)));
  element("sam3SaveConfig").addEventListener("click", () => saveConfig().catch(error => toast(error.message, true)));
  element("sam3Generate").addEventListener("click", () => generate().catch(error => {
    element("sam3Status").textContent = error.message;
    toast(error.message, true);
  }));
  element("sam3GenerateBoth").hidden = true;
  element("sam3Release").addEventListener("click", () => release().catch(error => toast(error.message, true)));
  element("sam3Batch").addEventListener("click", () => startBatch().catch(error => toast(error.message, true)));
  element("sam3LoadCandidates").addEventListener("click", () => loadCandidates().catch(error => toast(error.message, true)));
  element("sam3CancelBatch").addEventListener("click", () => cancelBatch().catch(error => toast(error.message, true)));
  element("sam3PreviewApply").addEventListener("click", () => {
    try { applyCandidate(state.sam3PreviewIndex); } catch (error) { toast(error.message, true); }
  });
  listen("sam3PreviewReplace", "click", () => applyCandidate(state.sam3PreviewIndex, true));
  element("sam3PreviewReturn").addEventListener("click", () => open().catch(error => toast(error.message, true)));
  element("sam3PreviewCancel").addEventListener("click", () => {
    state.sam3PreviewIndex = -1;
    renderPreview();
    draw();
  });
  element("sam3Mode").addEventListener("change", updateBoxControls);
  element("sam3BatchTasks").addEventListener("change", updateBoxControls);
  element("sam3BoxScope").addEventListener("change", updateBoxControls);
  element("sam3BoxSource").addEventListener("change", updateBoxControls);
  element("sam3Backend").addEventListener("change", () => {
    element("sam3CheckpointPath").value = "";
    configDirty();
  });
  element("sam3Device").addEventListener("change", configDirty);
  element("sam3Prompt").addEventListener("input", event => { event.target.dataset.edited = "true"; });
  element("sam3Label").addEventListener("change", event => {
    if (!element("sam3Prompt").dataset.edited) element("sam3Prompt").value = event.target.value.replace(/_/g, " ");
    updateBoxControls();
  });
  element("sam3Threshold").addEventListener("input", event => {
    element("sam3ThresholdValue").textContent = Number(event.target.value).toFixed(2);
  });
  element("sam3Dialog").addEventListener("close", () => {
    if (element("sam3Dialog").returnValue !== "preview") state.sam3PreviewIndex = -1;
    renderPreview();
    draw();
  });
  document.addEventListener("labelpilot-item-changed", () => {
    state.sam3Candidates = [];
    state.sam3PreviewIndex = -1;
    renderCandidates();
    loadDetectionPrompts();
    loadAvailable();
  });
  refresh().catch(error => { element("sam3Status").textContent = error.message; });
  return {open, refresh, renderCandidates, renderPromptBar, drawDetectionPrompts, updateBatchProgress, startBatch};
})();
