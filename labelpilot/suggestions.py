import copy
import hashlib
import json
import math
import threading
import time
import uuid

from .duplicates import bounds, box_iou, duplicate_threshold, filter_duplicates
from .store import PREANNOTATABLE, STATUSES, Problem, atomic_json, now, read_annotation_snapshot
from .multitask import enabled_tasks, initialize_document, task_context, task_project


SEGMENTATION_TASKS = ("segment", "semantic")


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def box_targets(project, current, options, detection=None):
    if project.task_type not in ("detect", "segment", "semantic"):
        raise Problem("按框分割仅用于目标检测、实例分割和语义分割项目", 422)
    indices = options.get("indices")
    if indices is not None and (not isinstance(indices, list) or not indices or len(indices) > 1000
                                or any(type(index) is not int or index < 0 for index in indices)):
        raise Problem("请选择有效的检测框", 422)
    label = options.get("label")
    all_labels = options.get("all_labels", True)
    if type(all_labels) is not bool or label is not None and label not in project.names:
        raise Problem("请选择当前项目已有标签", 422)
    prompt = options.get("prompt", "")
    if not isinstance(prompt, str) or len(prompt.strip()) > 160:
        raise Problem("对象描述最多 160 个字符", 422)
    source = options.get("box_source", "auto")
    if source not in ("auto", "current"):
        raise Problem("请选择有效的提示框来源", 422)
    use_detection = (source == "auto" and indices is None and project.task_type in ("segment", "semantic")
                     and detection is not None and any(shape.get("shape_type") in ("rectangle", "polygon")
                                                       and (all_labels or shape["label"] == label)
                                                       for shape in detection["shapes"]))
    shapes = (detection if use_detection else current["document"])["shapes"]
    if indices is not None and any(index >= len(shapes) or shapes[index].get("shape_type") != "rectangle" for index in indices):
        raise Problem("检测框已变化，请重新选择", 409)
    targets = []
    for index, shape in enumerate(shapes):
        if shape.get("shape_type") != "rectangle" and not (use_detection and shape.get("shape_type") == "polygon"):
            continue
        if indices is not None and index not in indices:
            continue
        if not all_labels and shape["label"] != label:
            continue
        description = prompt.strip() if shape["label"] == label and prompt.strip() else shape["label"].replace("_", " ")
        left, top, right, bottom = bounds(shape)
        if "width" in current:
            left, top = max(0, left), max(0, top)
            right, bottom = min(current["width"], right), min(current["height"], bottom)
        if right <= left or bottom <= top:
            continue
        targets.append({"source_index": index, "source_key": signature(shape), "label": shape["label"],
                        "box": [left, top, right, bottom], "prompt": description, "source_shape": copy.deepcopy(shape),
                        **({"source_task": "detect"} if use_detection else {})})
    if len(targets) > 1000:
        raise Problem("每张图片最多处理 1000 个检测框", 422)
    if project.task_type != "semantic":
        return targets
    grouped = {}
    for target in targets:
        label = target["label"]
        if label not in grouped:
            grouped[label] = {"source_index": len(grouped), "label": label, "prompt": target["prompt"],
                              "box": target["box"], "semantic": True, "sources": [],
                              "source_task": "detect" if use_detection else "semantic"}
        group = grouped[label]
        left, top, right, bottom = group["box"]
        next_left, next_top, next_right, next_bottom = target["box"]
        group["box"] = [min(left, next_left), min(top, next_top), max(right, next_right), max(bottom, next_bottom)]
        group["sources"].append({"index": target["source_index"], "shape": target["source_shape"]})
    return list(grouped.values())


def item_box_targets(project, current, options):
    detection = current["document"].get("tasks", {}).get("detect") if project.task_type == "multitask" else None
    view, layer = task_context(project, current, options)
    return view, layer, box_targets(view, layer, options, detection["document"] if detection else None)


def detection_prompts(store, project_id, item_id, active_task):
    project = store.project(project_id)
    if project.task_type != "multitask" or active_task not in ("segment", "semantic"):
        raise Problem("同图检测提示框仅用于多任务项目的分割层", 422)
    current = store.detail(project_id, item_id)
    _, _, targets = item_box_targets(project, current, {"active_task": active_task})
    return {"version": current["version"], "targets": [
        {"label": target["label"], "box": target["box"], "count": len(target["sources"]) if "sources" in target else 1}
        for target in targets if target.get("source_task") == "detect"
    ]}


def predict_contours(store, sam3, project_id, item_id, options, *, job_id=None):
    project = store.project(project_id)
    current = store.detail(project_id, item_id)
    snapshot = signature(current["document"])
    if options.get("expected_version", current["version"]) != current["version"]:
        raise Problem("标注版本已变化，请重新载入", 409)
    project, layer, targets = item_box_targets(project, current, options)
    result = predict_layer_contours(store, sam3, project, item_id, layer, targets, options, snapshot, job_id=job_id)
    check_contour_snapshot(store.detail(project_id, item_id), result,
                           "推理期间图片或标注已变化，已拒绝轮廓候选")
    return result


def predict_layer_contours(store, sam3, project, item_id, current, targets, options, snapshot, *, job_id=None):
    store.validate(project, current["document"], current["width"], current["height"], "draft", False)
    if not targets:
        raise Problem("所选范围没有尚待生成轮廓的矩形框", 422)
    arguments = {"targets": [{key: target[key] for key in ("box", "prompt", "source_index", "semantic") if key in target}
                             for target in targets],
                 "threshold": options.get("threshold", 0.35)}
    if job_id:
        result = sam3.predict(project.item(item_id)["path"], arguments, owner_job_id=job_id)
    else:
        result = sam3.predict(project.item(item_id)["path"], arguments)
    if (result.get("width"), result.get("height")) != (current["width"], current["height"]):
        raise Problem("SAM3 返回尺寸与原图不一致，已拒绝轮廓候选", 422)
    matches = {}
    target_by_index = {target["source_index"]: target for target in targets}
    for candidate in result.get("candidates", []):
        source_index = candidate.get("source_index")
        target = target_by_index.get(source_index)
        if target is None:
            raise Problem("SAM3 返回未知检测框的候选，已拒绝应用", 422)
        semantic = target.get("semantic")
        shape = {"label": target["label"], "shape_type": "mask" if semantic else "polygon", "points": candidate.get("points")}
        if semantic:
            shape["mask"] = candidate.get("mask")
        store.validate(project, {**current["document"], "shapes": [shape]}, current["width"], current["height"], "draft", False)
        score = candidate.get("score")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise Problem("SAM3 返回无效置信度", 422)
        if semantic:
            left, top, right, bottom = bounds(shape)
            box_left, box_top, box_right, box_bottom = map(math.ceil, target["box"])
            if not (box_left <= left < right <= box_right and box_top <= top < bottom <= box_bottom):
                raise Problem("SAM3 语义掩膜超出提示框，已拒绝应用", 422)
            matches[source_index] = ((score,), {**shape, **target, "score": score})
            continue
        overlap = box_iou(bounds(shape), target["box"])
        if overlap < 0.2:
            continue
        if source_index not in matches or (overlap, score) > matches[source_index][0]:
            matches[source_index] = ((overlap, score), {**candidate, **target, "box_iou": overlap})
    candidates = [value[1] for _, value in sorted(matches.items())]
    return {"candidates": candidates, "base_version": current["version"], "image_sha256": current["image_sha256"],
            "source_fingerprint": current["source_fingerprint"],
            "snapshot": snapshot, "width": current["width"], "height": current["height"], "active_task": options.get("active_task"),
            "target_count": len(targets), "unmatched": len(targets) - len(candidates),
            "backend": sam3.config().get("backend", "pytorch"), "created_at": now()}


def check_contour_snapshot(current, result, message="图片或标注已变化，未保存过期轮廓候选"):
    if (current["version"] != result["base_version"] or current["image_sha256"] != result["image_sha256"]
            or current["source_fingerprint"] != result.get("source_fingerprint", current["source_fingerprint"])
            or signature(current["document"]) != result["snapshot"]):
        raise Problem(message, 409)


def contour_layer_snapshot(current, task):
    layers = current["document"]["tasks"]
    detection = layers.get("detect", {}).get("document", {})
    return signature({"layer": layers[task], "detection_shapes": detection.get("shapes", [])})


def generate_both_contours(store, sam3, project_id, item_id, options):
    project = store.project(project_id)
    if project.task_type != "multitask" or not set(SEGMENTATION_TASKS) <= set(enabled_tasks(project.config)):
        raise Problem("请在同时启用实例分割和语义分割的多任务项目使用", 422)
    current = store.detail(project_id, item_id)
    if options.get("expected_version") != current["version"]:
        raise Problem("标注版本已变化，请重新载入", 409)
    snapshot = signature(current["document"])
    results, summary = [], {}
    for task in SEGMENTATION_TASKS:
        task_options = {"active_task": task, "threshold": options.get("threshold", .35)}
        view, layer, targets = item_box_targets(project, current, task_options)
        if not targets:
            summary[task] = {"target_count": 0, "candidate_count": 0, "unmatched": 0}
            continue
        result = predict_layer_contours(store, sam3, view, item_id, layer, targets, task_options, snapshot)
        result["layer_snapshot"] = contour_layer_snapshot(current, task)
        results.append(result)
        summary[task] = {"target_count": result["target_count"], "candidate_count": len(result["candidates"]),
                         "unmatched": result["unmatched"]}
    if not results:
        raise Problem("本图没有检测框或分割层手绘提示框，请先添加提示框", 422)
    save_contour_results(store, project_id, item_id, results)
    return {"tasks": summary, "base_version": current["version"], "image_sha256": current["image_sha256"]}


def save_contours(store, project_id, item_id, result):
    save_contour_results(store, project_id, item_id, [result])


def save_contour_results(store, project_id, item_id, results):
    with store.lock:
        current = store.detail(project_id, item_id)
        for result in results:
            check_contour_snapshot(current, result)
        multitask = store.project(project_id).task_type == "multitask"
        with store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT version FROM annotations WHERE project=? AND item=?", (project_id, item_id)).fetchone()
            if (row["version"] if row else 0) != current["version"]:
                raise Problem("标注已在其他进程更新", 409)
            for result in results:
                values = (current["version"], result["snapshot"], current["image_sha256"],
                          json.dumps(result, ensure_ascii=False, allow_nan=False))
                if multitask:
                    connection.execute("INSERT OR REPLACE INTO task_contour_suggestions VALUES (?, ?, ?, ?, ?, ?, ?)",
                                       (project_id, item_id, result["active_task"], *values))
                else:
                    connection.execute("INSERT OR REPLACE INTO contour_suggestions VALUES (?, ?, ?, ?, ?, ?)",
                                       (project_id, item_id, *values))


def load_contours(store, project_id, item_id, *, active_task=None, joint_only=False):
    current = store.detail(project_id, item_id)
    project = store.project(project_id)
    if project.task_type == "multitask":
        task_project(project, active_task)
    with store.connect() as connection:
        row = None
        if project.task_type == "multitask":
            row = connection.execute("SELECT * FROM task_contour_suggestions WHERE project=? AND item=? AND task=?",
                                     (project_id, item_id, active_task)).fetchone()
        if row is None:
            row = connection.execute("SELECT * FROM contour_suggestions WHERE project=? AND item=?", (project_id, item_id)).fetchone()
    result = json.loads(row["result"]) if row else {}
    layer_snapshot = result.get("layer_snapshot")
    if not result or joint_only and not layer_snapshot:
        return {"candidates": [], "stale": False}
    if layer_snapshot and project.task_type == "multitask" and result.get("active_task") == active_task:
        valid = (result["source_fingerprint"] == current["source_fingerprint"]
                 and layer_snapshot == contour_layer_snapshot(current, active_task))
    else:
        valid = row["version"] == current["version"] and row["snapshot"] == signature(current["document"])
    if not valid or row["image_sha256"] != current["image_sha256"] or result.get("active_task") != active_task:
        return {"candidates": [], "stale": True}
    if layer_snapshot and project.task_type == "multitask":
        result.update(base_version=current["version"], snapshot=signature(current["document"]),
                      source_fingerprint=current["source_fingerprint"])
    return result


class AssistanceJobs:
    def __init__(self, store, jobs, sam3):
        self.store, self.jobs, self.sam3 = store, jobs, sam3

    def contour_cache(self, project_id, tasks, multitask):
        with self.store.connect() as connection:
            if not multitask:
                return {tasks[0]: {row["item"]: dict(row) for row in connection.execute(
                    "SELECT item,version,snapshot FROM contour_suggestions WHERE project=?", (project_id,))}}
            cached = {task: {} for task in tasks}
            for row in connection.execute("""
                SELECT item,version,snapshot,json_extract(result,'$.active_task') AS task,
                       NULL AS layer_snapshot FROM contour_suggestions WHERE project=?
                UNION ALL
                SELECT item,version,snapshot,task,json_extract(result,'$.layer_snapshot') AS layer_snapshot
                FROM task_contour_suggestions WHERE project=?
            """, (project_id, project_id)):
                if row["task"] in cached:
                    cached[row["task"]][row["item"]] = dict(row)
            return cached

    def start(self, project_id, options, *, cleanup=False):
        project = self.store.project(project_id)
        root_project = project
        multitask = project.task_type == "multitask"
        if multitask:
            if cleanup:
                raise Problem("多任务项目暂不支持批量重复框清理", 422)
            project = task_project(project, options.get("active_task"))
        if project.task_type not in (("detect", "segment") if cleanup else ("detect", "segment", "semantic")):
            raise Problem("当前任务不支持此操作", 422)
        both = options.get("both", False)
        if type(both) is not bool or (both and (cleanup or not multitask or project.task_type not in SEGMENTATION_TASKS
                                              or not set(SEGMENTATION_TASKS) <= set(enabled_tasks(root_project.config)))):
            raise Problem("批量同时生成仅适用于同时启用实例和语义分割的项目", 422)
        tasks = SEGMENTATION_TASKS if both else (project.task_type,)
        task_options = {task: {**options, "active_task": task} if multitask else options for task in tasks}
        limit = options.get("limit", 100)
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise Problem("每批数量必须为 1 到 10000", 422)
        if any(not isinstance(options.get(key, ""), str) for key in ("query", "batch", "status")):
            raise Problem("队列筛选必须为文本", 422)
        if cleanup:
            duplicate_threshold(options)
        else:
            if options.get("indices") is not None:
                raise Problem("批量分割任务不接受单张图片的框序号", 422)
            if type(options.get("regenerate", False)) is not bool:
                raise Problem("重新生成开关必须为布尔值", 422)
            box_targets(project, {"document": {"shapes": []}}, options)
            threshold = options.get("threshold", .35)
            if type(threshold) not in (int, float) or not .05 <= threshold <= .95:
                raise Problem("置信度阈值必须在 0.05 到 0.95 之间", 422)
        requested_status = options.get("status", "")
        if not cleanup and requested_status == "reviewed":
            raise Problem("批量分割跳过已审核图片，请切换到未审核图片的筛选范围", 422)
        layer_filter = multitask and requested_status in STATUSES
        listing = self.store.listing(project_id, query=options.get("query", ""), batch=options.get("batch", ""),
                                     status="predicted" if cleanup else "" if layer_filter else requested_status,
                                     limit=len(project.items),
                                     include_documents=not cleanup)
        cached = self.contour_cache(project_id, tasks, multitask) if not cleanup and not options.get("regenerate") else {}
        selected = {}
        for item in listing["items"]:
            if not multitask and not item.get("count", 0):
                continue
            pending = []
            if not cleanup:
                if item.get("error"):
                    continue
                eligible = []
                for task in tasks:
                    status = item.get("task_statuses", {}).get(task, item["status"])
                    if status in PREANNOTATABLE and (not layer_filter or status == requested_status):
                        eligible.append(task)
                if not eligible:
                    continue
                document = item.get("document")
                if document is None:
                    source = project.item(item["id"])["source"]
                    if multitask:
                        if not source:
                            continue
                        document = root_project.normalize_labels(read_annotation_snapshot(source)[0])
                        document = initialize_document(root_project, document, imported=True)
                    else:
                        document = project.normalize_labels(read_annotation_snapshot(source)[0]) if source else {"shapes": []}
                scope = {"document": document, "status": item["status"]}
                snapshot = None
                for task in eligible:
                    previous = cached.get(task, {}).get(item["id"])
                    if previous:
                        if previous.get("layer_snapshot") and previous["layer_snapshot"] == contour_layer_snapshot(scope, task):
                            continue
                        snapshot = snapshot or signature(document)
                        if previous["version"] == item.get("version", 0) and previous["snapshot"] == snapshot:
                            continue
                    if item_box_targets(root_project, scope, task_options[task])[2]:
                        pending.append(task)
                if not pending:
                    continue
            selected[item["id"]] = pending
            if len(selected) == limit:
                break
        if not selected:
            raise Problem("当前范围没有模型待审核标注" if cleanup else
                          "当前范围没有待生成轮廓的未审核图片；可查看已有候选，或勾选重新生成", 422)
        job_id = uuid.uuid4().hex
        with self.jobs.lock:
            if any(record["status"] in ("queued", "running") for record in self.jobs.records.values()):
                raise Problem("已有批量任务运行中，请先完成或取消", 409)
            if not cleanup and self.jobs.inference.exclusive.is_set() and not self.sam3.slot_reserved:
                raise Problem("模型运行环境正在使用", 409)
            record = {"id": job_id, "project": project_id, "kind": "duplicate_cleanup" if cleanup else "sam3_contours",
                      "status": "queued", "total": len(selected), "done": 0, "skipped": 0, "failed": 0,
                      "removed": 0, "candidates": 0, "unmatched": 0, "errors": [], "created_at": now(), "options": copy.deepcopy(options)}
            if not cleanup:
                record["task_results"] = {task: {"images": 0, "candidates": 0, "unmatched": 0} for task in tasks}
            self.jobs.records[job_id] = record
            self.jobs.cancel_events[job_id] = threading.Event()
            atomic_json(self.jobs.directory / f"{job_id}.json", record)
        threading.Thread(target=self.run, args=(job_id, selected, task_options), daemon=True).start()
        return copy.deepcopy(record)

    def run(self, job_id, selected, task_options):
        record = self.jobs.records[job_id]
        project_id, options = record["project"], record["options"]
        cleanup = record["kind"] == "duplicate_cleanup"
        event = self.jobs.cancel_events[job_id]
        self.jobs.update(job_id, status="running")
        progress = dict.fromkeys(("done", "skipped", "failed", "removed", "candidates", "unmatched", "inference_seconds"), 0)
        if not cleanup:
            progress["task_results"] = copy.deepcopy(record["task_results"])
        errors = []
        for item_id, pending in selected.items():
            if event.is_set():
                break
            try:
                current = self.store.detail(project_id, item_id)
                if cleanup:
                    if current["status"] != "predicted":
                        progress["skipped"] += 1
                        continue
                    shapes = current["document"]["shapes"]
                    predicted = [shape for shape in shapes if shape.get("prediction_origin") == "model_prediction"]
                    protected = [shape for shape in shapes if shape.get("prediction_origin") != "model_prediction"]
                    filtered, removed = filter_duplicates(predicted, duplicate_threshold(options), protected=protected)
                    if removed and not event.is_set():
                        keep_ids = {id(shape) for shape in [*protected, *filtered]}
                        document = copy.deepcopy(current["document"])
                        document["shapes"] = [copy.deepcopy(shape) for shape in shapes if id(shape) in keep_ids]
                        document.setdefault("labelpilot", {})["duplicate_cleanup"] = {"removed": len(removed), "iou": duplicate_threshold(options), "created_at": now()}
                        self.store.save(project_id, item_id, {**current, "document": document, "expected_version": current["version"], "status": "draft"})
                        progress["removed"] += len(removed)
                else:
                    root = self.store.project(project_id)
                    results = []
                    snapshot = signature(current["document"])
                    for task in pending:
                        if event.is_set():
                            break
                        settings = task_options[task]
                        view, layer, targets = item_box_targets(root, current, settings)
                        requested = settings.get("status", "")
                        if (layer["status"] not in PREANNOTATABLE or not targets
                                or requested in STATUSES and layer["status"] != requested):
                            continue
                        self.jobs.update(job_id, current_photo=current["item"]["photo_id"], current_boxes=len(targets),
                                         current_task=task)
                        started = time.perf_counter()
                        result = predict_layer_contours(self.store, self.sam3, view, item_id, layer, targets,
                                                        settings, snapshot, job_id=job_id)
                        progress["inference_seconds"] += time.perf_counter() - started
                        if root.task_type == "multitask":
                            result["layer_snapshot"] = contour_layer_snapshot(current, task)
                        results.append((task, result))
                    if event.is_set():
                        break
                    if not results:
                        progress["skipped"] += 1
                        continue
                    save_contour_results(self.store, project_id, item_id, [result for _, result in results])
                    for task, result in results:
                        count = len(result["candidates"])
                        summary = progress["task_results"][task]
                        summary["images"] += 1
                        summary["candidates"] += count
                        summary["unmatched"] += result["unmatched"]
                        progress["candidates"] += count
                        progress["unmatched"] += result["unmatched"]
                progress["done"] += 1
            except Problem as error:
                progress["skipped" if error.status == 409 else "failed"] += 1
                errors.append({"item": item_id, "error": error.message})
            except Exception as error:
                progress["failed"] += 1
                errors.append({"item": item_id, "error": str(error)[:300]})
            finally:
                self.jobs.update(job_id, **copy.deepcopy(progress), errors=errors[-50:], current_photo=None,
                                 current_boxes=0, current_task=None)
            if progress["failed"] >= 3 and not progress["done"]:
                self.jobs.update(job_id, status="failed", finished_at=now())
                return
        self.jobs.update(job_id, status="cancelled" if event.is_set() else "completed_with_errors" if progress["failed"] else "completed", finished_at=now())
