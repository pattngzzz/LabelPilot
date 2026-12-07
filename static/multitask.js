"use strict";

const multiTaskUi = (() => {
  const names = {detect:"目标检测", ocr:"OCR", hand_pose:"手部姿态", segment:"实例分割", semantic:"语义分割"};
  const enabled = () => state.project?.task_type === "multitask";
  const tasks = () => state.project?.task_types || [];
  const active = () => tasks().includes(state.activeTask) ? state.activeTask : tasks()[0];
  const status = () => enabled() ? state.current?.document.tasks?.[active()]?.status || "unstarted" : state.current?.status;
  const payload = () => enabled() ? {active_task:active()} : {};

  function reset() {
    state.activeTask = enabled() ? localStorage.getItem(`labelpilot-task-${state.project.id}`) : null;
    document.body.dataset.multitask = String(enabled());
    element("exportTask").replaceChildren(new Option("全部任务 · 联合导出", "multitask"),
      ...(enabled() ? tasks().map(task => new Option(names[task] + " · 单独导出", task)) : []));
  }

  function hydrate(current, task=active()) {
    if (!enabled() || !current?.document.tasks) return;
    state.activeTask = tasks().includes(task) ? task : tasks()[0];
    const document = current.document;
    if (document.active_task !== state.activeTask) {
      current.document = {...copy(document.tasks[state.activeTask].document),
        schema:document.schema, tasks:document.tasks, task_types:document.task_types, active_task:state.activeTask};
    }
    localStorage.setItem(`labelpilot-task-${state.project.id}`, state.activeTask);
  }

  function render() {
    const bar = element("multitaskBar");
    bar.hidden = !enabled();
    if (!enabled()) return;
    const task = active();
    const reviewed = tasks().filter(value => state.current?.document.tasks?.[value]?.status === "reviewed").length;
    element("multitaskTabs").replaceChildren(...tasks().map(value => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button" + (value === task ? " primary" : "");
      button.dataset.annotationTask = value;
      button.setAttribute("aria-pressed", String(value === task));
      const layerStatus = value === task && state.dirty ? "draft" : state.current?.document.tasks?.[value]?.status || "unstarted";
      button.textContent = names[value] + " · " + (statusNames[layerStatus] || layerStatus);
      button.disabled = state.busy || !state.current;
      button.addEventListener("click", () => choose(value).catch(error => toast(error.message, true)));
      return button;
    }));
    const source = state.current?.document.labprism || state.current?.document.tasks?.[task]?.document.labprism;
    element("multitaskProgress").textContent = `整图 ${reviewed} / ${tasks().length} 项已审核 · 仅显示当前任务层，E 审核并转到下一未完成任务` + (source ? " · 原项目导入：来源审核仅供参考，仍需复核当前层" : "");
    element("projectTask").textContent = "同图多任务 · " + names[task];
  }

  async function choose(task) {
    await workspaceResume.wait();
    if (!enabled() || !state.current || state.busy || task === active() || !tasks().includes(task)) return false;
    if (state.rectangle || state.polygon.length || state.pendingShape || taskUi.blocksReview() || efficiency.blocksReview()) {
      toast("请先完成或取消当前绘制，再切换任务", true);
      return false;
    }
    if (state.dirty && !await saveCurrent("draft")) return false;
    hydrate(state.current, task);
    state.selected = -1;
    state.undo = [];
    state.redo = [];
    const defaultClass = state.project.classes.findIndex(value => value.name === (task === "ocr" ? "text" : "hand"));
    if (["ocr", "hand_pose"].includes(task) && defaultClass >= 0) state.activeClass = defaultClass;
    taskUi.projectChanged();
    setTool(task === "hand_pose" ? "hand" : "select");
    setStatus(status());
    renderClasses();
    renderObjects();
    draw();
    workspaceResume.observe();
    document.dispatchEvent(new Event("labelpilot-task-changed"));
    return true;
  }

  async function nextPending() {
    if (!enabled()) return false;
    const remaining = tasks().find(task => state.current.document.tasks[task].status !== "reviewed");
    return remaining ? choose(remaining) : false;
  }

  const exportTask = () => enabled() ? element("exportTask").value || "multitask" : taskUi.type();
  const exportPayload = () => enabled() && exportTask() !== "multitask" ? {export_task:exportTask()} : {};

  function exportSettings() {
    const task = exportTask();
    const bundle = task === "multitask";
    element("exportTaskLabel").hidden = !enabled();
    const formats = element("exportFormat");
    for (const option of formats.options) {
      option.hidden = option.disabled = !option.dataset.tasks.split(" ").includes(task);
    }
    if (!formats.selectedOptions.length || formats.selectedOptions[0].disabled) {
      formats.value = Array.from(formats.options).find(option => !option.disabled).value;
    }
    formats.querySelector('[value="yolo"]').textContent = task === "hand_pose" ? "YOLO Pose · 21 关键点" : "YOLO · 按标注用途导出";
    formats.querySelector('[value="coco"]').textContent = task === "hand_pose" ? "COCO Keypoints" : "COCO";
    const output = element("exportOutputTask");
    output.closest("label").hidden = !["detect", "segment"].includes(task);
    if (output.dataset.sourceTask !== task && task === "ocr") formats.value = "paddleocr";
    if (output.dataset.sourceTask !== task) output.value = task === "segment" ? "segment" : "detect";
    output.dataset.sourceTask = task;
    element("cleanDataset").disabled = bundle;
    if (bundle) element("cleanDataset").checked = false;
    element("includeImages").disabled = bundle;
    if (bundle) element("includeImages").checked = true;
    element("exportIncremental").disabled = false;
    if (exportAugmentation.task !== task) element("augmentationPreset").value = "none";
  }

  return {enabled, active, status, payload, reset, hydrate, render, choose, nextPending,
    exportTask, exportPayload, exportSettings};
})();
