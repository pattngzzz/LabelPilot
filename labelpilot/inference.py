import copy
import math
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from .curation import save_findings
from .duplicates import bounds, box_iou, duplicate_threshold, filter_duplicates
from .hand_landmarker import HandLandmarker, default_hand_model
from .intake import rare_labels, route_review
from .ocr_runtime import PaddleOCRRuntime, build_ocr_shapes
from .store import AUDITABLE, PENDING_REVIEW, PREANNOTATABLE, Problem, atomic_json, digest, now, read_json
from .tasks import HAND_COUNT, MAX_MASK_PIXELS, MODEL_TASK, mapped_model_names, mask_shape, model_labels, polygon_area


DISABLED_INTEGRATIONS = ("sync", "hub", "wandb", "mlflow", "comet", "clearml", "dvc", "neptune", "raytune", "tensorboard")


def model_class_names(names, project_names, label_aliases=None, model_label_aliases=None, *, allow_subset=False):
    ordered = mapped_model_names(names, project_names, label_aliases, model_label_aliases)
    if allow_subset and ordered and len(set(ordered)) == len(ordered) and all(name in project_names for name in ordered):
        return ordered
    if not ordered or ordered != project_names[:len(ordered)]:
        raise Problem("模型类别 ID / 名称与项目既有标签不一致；仅允许末尾追加标签或显式配置的同 ID 更名", 422)
    return ordered


def validate_model_task(model, task, *, allow_detection=False):
    if model.task != MODEL_TASK[task] and not (allow_detection and task == "segment" and model.task == "detect"):
        raise Problem(f"项目需要 {MODEL_TASK[task]} 权重，当前模型为 {model.task}", 422)
    if task == "hand_pose" and tuple(getattr(model.model, "kpt_shape", ())) not in ((HAND_COUNT, 2), (HAND_COUNT, 3)):
        raise Problem("手部姿态需要 21 个手部关键点的权重", 422)


def prediction_shapes(result, task, names, width, height):
    if task == "semantic":
        import numpy as np

        mask = result.semantic_mask
        if mask is None or tuple(mask.data.shape) != (height, width):
            raise Problem("模型未返回原图大小的语义掩膜", 422)
        pixels = mask.data.detach().cpu().numpy()
        for index in np.unique(pixels):
            if index in (0, 255):
                continue
            if not 0 < index < len(names):
                raise Problem("掩膜中存在未知的类别 ID", 422)
            shape = mask_shape(Image.fromarray((pixels == index).astype("uint8") * 255))
            yield {**shape, "label": names[int(index)]}
        return

    if result.boxes is None:
        raise Problem("模型未返回有效的目标结果", 422)
    boxes = result.boxes.data.detach().cpu().tolist()
    polygons = None
    keypoints = None
    if task == "segment" and boxes:
        if result.masks is None or len(result.masks) != len(boxes):
            raise Problem("模型返回的实例掩膜与目标不匹配", 422)
        polygons = result.masks.xy
    if task == "hand_pose" and boxes:
        if result.keypoints is None or tuple(result.keypoints.data.shape[:2]) != (len(boxes), HAND_COUNT):
            raise Problem("模型未为每只手返回 21 个关键点", 422)
        keypoints = result.keypoints.data.detach().cpu().tolist()
    for index, values in enumerate(boxes):
        left, top, right, bottom, score, class_id = values
        if (not all(math.isfinite(value) for value in values)
                or not 0 <= class_id < len(names) or int(class_id) != class_id):
            raise Problem("模型返回无效的检测框或类别", 422)
        left, right = max(0, left), min(width, right)
        top, bottom = max(0, top), min(height, bottom)
        if right <= left or bottom <= top:
            continue
        shape = {"label": names[int(class_id)], "score": score, "shape_type": "rectangle",
                 "points": [[left, top], [right, top], [right, bottom], [left, bottom]]}
        if polygons is not None:
            if not all(math.isfinite(coord) for point in polygons[index] for coord in point):
                raise Problem("实例掩膜包含无效坐标", 422)
            points = [[min(width, max(0, float(x))), min(height, max(0, float(y)))] for x, y in polygons[index]]
            if len(points) < 3 or polygon_area(points) < 5e-9:
                continue
            shape.update(shape_type="polygon", points=points)
        if keypoints is not None:
            hand = []
            for x, y, *confidence in keypoints[index]:
                if not all(math.isfinite(value) for value in (x, y, *confidence)):
                    raise Problem("模型返回无效的手部关键点", 422)
                if confidence and confidence[0] < .25:
                    hand.append([0, 0, 0])
                    continue
                x, y = min(width, max(0, x)), min(height, max(0, y))
                hand.append([x, y, 1 if confidence and confidence[0] < .50 else 2])
                left, top, right, bottom = min(left, x), min(top, y), max(right, x), max(bottom, y)
            if not any(point[2] for point in hand):
                continue
            shape.update(shape_type="hand", points=[[left, top], [right, bottom]], keypoints=hand)
        yield shape


class Inference:
    def __init__(self, store):
        self.store = store
        runtime = store.data / "ultralytics"
        runtime.mkdir(parents=True, exist_ok=True)
        matplotlib = store.data / "matplotlib"
        matplotlib.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(runtime)
        os.environ["MPLCONFIGDIR"] = str(matplotlib)
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        self.lock = threading.Lock()
        self.exclusive = threading.Event()
        self.model = None
        self.signature = None
        self.model_digest = None
        self.device = None
        self.ocr_runtime = PaddleOCRRuntime(store.home)
        self.hand_runtime = HandLandmarker()

    @contextmanager
    def prediction_slot(self):
        while not self.lock.acquire(timeout=0.1):
            if self.exclusive.is_set():
                raise Problem("本地训练或模型对比正在占用运行环境", 409)
        try:
            yield
        finally:
            self.lock.release()

    def release_cached_model(self):
        self.ocr_runtime.close()
        self.hand_runtime.close()
        if self.model is not None:
            import torch
            self.model = self.signature = self.model_digest = self.device = None
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def predict(self, project_id, item_id, options, *, model_path=None, model_sha256=None):
        project = self.store.project(project_id)
        multitask = project.task_type == "multitask"
        if multitask:
            from .multitask import task_project
            project = task_project(project, options.get("active_task"))
        task = project.task_type
        if task == "ocr":
            threshold = options.get("text_det_thresh", 0.3)
            if type(threshold) not in (int, float) or not 0.05 <= threshold <= 0.9:
                raise Problem("文字检测阈值必须在 0.05 到 0.90 之间", 422)
            current = self.store.detail(project_id, item_id)
            item = project.item(item_id)
            image_path = Path(item["path"]).resolve(strict=True)
            if not image_path.is_relative_to(project.root):
                raise Problem("图片路径不在项目目录中", 403)
            with self.prediction_slot():
                detections, runtime = self.ocr_runtime.predict(image_path, threshold=threshold)
                latest = self.store.detail(project_id, item_id)
                if (latest["version"], latest["image_sha256"]) != (current["version"], current["image_sha256"]):
                    raise Problem("OCR 推理期间标注或原图发生变化，请重新推理", 409)
                shapes = build_ocr_shapes(detections, "text" if multitask else project.names[0], current["width"], current["height"], item_id)
            provenance = {"engine": "PaddleOCR 3.2.0", "detection_model": runtime.get("detection_model", "PP-OCRv5_server_det"),
                          "recognition_model": runtime.get("recognition_model", "PP-OCRv5_server_rec"),
                          "models": runtime.get("models", {}), "device": runtime.get("device", "unknown"),
                          "text_det_thresh": threshold, "image_sha256": current["image_sha256"],
                          "created_at": now(), "human_reviewed": False,
                          "candidate_count": len(shapes)}
            return {"shapes": shapes, "provenance": provenance, "base_version": current["version"],
                    "image_sha256": current["image_sha256"], "active_task": task if multitask else None}
        configured = model_path or project.config.get("model_path")
        path = Path(configured or (default_hand_model(self.store.home) if task == "hand_pose" else ""))
        confidence = options.get("confidence", 0.25)
        if type(confidence) not in (int, float) or not 0.01 <= confidence <= 1:
            raise Problem("置信度必须在 0.01 到 1 之间", 422)
        if task == "hand_pose" and path.suffix.lower() == ".task":
            return self.predict_hand(project, project_id, item_id, path, confidence, multitask)
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise Problem("未配置可信的本地 .pt 模型；不会联网下载权重", 422)
        iou = options.get("iou", 0.7)
        image_size = options.get("image_size", 960)
        dedup_iou = duplicate_threshold(options)
        if not isinstance(iou, (int, float)) or not 0.01 <= iou <= 1:
            raise Problem("IoU 必须在 0.01 到 1 之间", 422)
        if not isinstance(image_size, int) or image_size not in (320, 640, 960, 1280):
            raise Problem("输入尺寸必须为 320、640、960 或 1280", 422)
        with self.prediction_slot():
            project_names = model_labels(task, project.names)
            import torch
            from ultralytics import YOLO
            from ultralytics.utils import SETTINGS

            SETTINGS.update({name: False for name in DISABLED_INTEGRATIONS if name in SETTINGS})

            signature = (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
            if self.signature != signature:
                fingerprint = digest(path)
                if model_sha256 and model_sha256 != fingerprint:
                    raise Problem("工作流所选权重已变化，请恢复该版本或新建任务", 422)
                candidate = YOLO(str(path))
                validate_model_task(candidate, task, allow_detection=True)
                model_class_names(candidate.names, project_names, project.label_aliases, project.model_label_aliases, allow_subset=multitask)
                self.model = candidate
                self.model_digest = fingerprint
                self.signature = signature
                self.device = 0 if torch.cuda.is_available() else "cpu"
            if model_sha256 and self.model_digest != model_sha256:
                raise Problem("工作流所选权重已变化，请恢复该版本或新建任务", 422)
            validate_model_task(self.model, task, allow_detection=True)
            names = model_class_names(self.model.names, project_names, project.label_aliases, project.model_label_aliases, allow_subset=multitask)
            if task == "semantic" and multitask and names != project_names[:len(names)]:
                raise Problem("语义模型必须保持背景及前景类别 ID 顺序", 422)
            current = self.store.detail(project_id, item_id)
            width, height = current["width"], current["height"]
            if task == "semantic" and width * height > MAX_MASK_PIXELS:
                raise Problem("语义掩膜最多支持 3200 万像素", 422)
            item = project.item(item_id)
            with Image.open(item["path"]) as image:
                result = self.model.predict(source=image.convert("RGB"), conf=confidence, iou=iou,
                                            imgsz=image_size, device=self.device, max_det=300,
                                            verbose=False, save=False, half=False)[0]
            if tuple(result.orig_shape) != (height, width):
                raise Problem("模型返回尺寸与原图不一致", 422)
            prediction_task = "detect" if task == "segment" and self.model.task == "detect" else task
            shapes = [{**shape, "group_id": None, "description": "", "flags": {}, "attributes": {},
                       "difficult": False, "prediction_origin": "model_prediction",
                       "prediction_id": f"{item_id}:{index}:{self.model_digest[:12]}"}
                      for index, shape in enumerate(prediction_shapes(result, prediction_task, names, width, height))]
            shapes, removed = filter_duplicates(shapes, dedup_iou)
            output = result.semantic_mask if task == "semantic" else result.boxes
            provenance = {"model_path": str(path), "model_sha256": self.model_digest,
                          "class_names": names, "project_class_names": list(project.names),
                          "task_type": task, "model_task": self.model.task, "requires_contours": prediction_task != task,
                          "confidence": confidence, "iou": iou,
                          "image_size": image_size, "device": str(output.data.device),
                          "image_sha256": current["image_sha256"], "created_at": now(),
                          "human_reviewed": False, "speed_ms": result.speed}
            provenance["duplicate_filter"] = {"iou": dedup_iou, "removed": len(removed), "same_class_only": True}
            latest = self.store.detail(project_id, item_id)
            if (latest["version"], latest["image_sha256"], latest["source_fingerprint"]) != (
                    current["version"], current["image_sha256"], current["source_fingerprint"]):
                raise Problem("推理期间标注或原图发生变化，请重新推理", 409)
            return {"shapes": shapes, "provenance": provenance, "base_version": current["version"],
                    "image_sha256": current["image_sha256"], "active_task": task if multitask else None}

    def predict_hand(self, project, project_id, item_id, path, confidence, multitask):
        if not path.is_file():
            raise Problem("未找到本地 MediaPipe Hand Landmarker .task 模型，请在模型设置中选择", 422)
        if "hand" not in project.names and len(project.names) != 1:
            raise Problem("MediaPipe 输出通用手部，项目需要 hand 标签或唯一的手部类别", 422)
        label = "hand" if "hand" in project.names else project.names[0]
        with self.prediction_slot():
            current = self.store.detail(project_id, item_id)
            image_path = Path(project.item(item_id)["path"]).resolve(strict=True)
            if not image_path.is_relative_to(project.root):
                raise Problem("图片路径不在项目目录中", 403)
            try:
                with Image.open(image_path) as image:
                    if image.size != (current["width"], current["height"]) or image.getexif().get(274, 1) != 1:
                        raise Problem("原图尺寸或 EXIF 方向与标注坐标不兼容", 422)
                    candidates = self.hand_runtime.predict(path, image, confidence)
            except ImportError as error:
                raise Problem("当前 Python 环境未安装 MediaPipe Tasks", 503) from error
            except (OSError, RuntimeError, ValueError) as error:
                raise Problem(f"MediaPipe 手部推理失败：{error}", 422) from error
            fingerprint = self.hand_runtime.sha256
            latest = self.store.detail(project_id, item_id)
            identity = ("version", "image_sha256", "source_fingerprint")
            if any(latest[key] != current[key] for key in identity):
                raise Problem("推理期间标注或原图发生变化，请重新推理", 409)
            shapes = [{**shape, "label": label, "group_id": None, "description": "", "flags": {}, "attributes": {},
                       "difficult": False, "prediction_origin": "model_prediction",
                       "prediction_id": f"{item_id}:{index}:{fingerprint[:12]}"}
                      for index, shape in enumerate(candidates)]
        provenance = {"engine": "MediaPipe Hand Landmarker", "model_path": str(path), "model_sha256": fingerprint,
                      "device": "cpu", "task_type": "hand_pose", "confidence": confidence,
                      "keypoint_visibility": "model_proposal_requires_review",
                      "image_sha256": current["image_sha256"], "human_reviewed": False,
                      "created_at": now(), "candidate_count": len(shapes)}
        return {"shapes": shapes, "provenance": provenance, "base_version": current["version"],
                "image_sha256": current["image_sha256"], "active_task": "hand_pose" if multitask else None}


def new_prediction_shapes(shapes, existing, task_type, options):
    if not existing:
        return shapes

    def geometry(shape):
        return (shape["label"], shape["shape_type"], tuple(tuple(point) for point in shape["points"]),
                shape.get("mask"), shape.get("radius"), bool(shape.get("erase")))

    known = {geometry(shape) for shape in existing}
    incoming = []
    overlap_bounds = {}
    threshold = duplicate_threshold(options)
    if task_type in ("ocr", "hand_pose"):
        for shape in existing:
            overlap_bounds.setdefault(shape["label"], []).append(bounds(shape))
    else:
        shapes, _ = filter_duplicates(shapes, threshold, protected=existing)
    for shape in shapes:
        signature = geometry(shape)
        if signature in known or any(box_iou(bounds(shape), other) >= threshold
                                     for other in overlap_bounds.get(shape["label"], ())):
            continue
        known.add(signature)
        incoming.append(shape)
    return incoming


class Jobs:
    def __init__(self, store, inference):
        self.store = store
        self.inference = inference
        self.lock = threading.Lock()
        self.records = {}
        self.cancel_events = {}
        self.directory = store.data / "jobs"
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.directory.glob("*.json"):
            try:
                record = read_json(path)
                if record["status"] in ("queued", "running"):
                    record.update(status="interrupted", finished_at=now())
                    atomic_json(path, record)
                self.records[record["id"]] = record
            except (OSError, ValueError, KeyError):
                continue

    def update(self, job_id, **values):
        with self.lock:
            self.records[job_id].update(values)
            atomic_json(self.directory / f"{job_id}.json", self.records[job_id])

    def list(self, project_id):
        with self.lock:
            return sorted([copy.deepcopy(record) for record in self.records.values() if record["project"] == project_id],
                          key=lambda record: record["created_at"], reverse=True)[:20]

    def lookup(self, project_id, job_id):
        with self.lock:
            record = self.records.get(job_id)
            return copy.deepcopy(record) if record and record["project"] == project_id else None

    def reserve_model_slot(self, *, owner_job_id=None):
        with self.lock:
            if any(job["status"] in ("queued", "running") and job["id"] != owner_job_id for job in self.records.values()):
                raise Problem("请等待批量预标注或疑点扫描完成，或先取消任务", 409)
            if not self.inference.lock.acquire(blocking=False):
                raise Problem("模型运行环境正在使用，请等待当前任务结束", 409)
            self.inference.exclusive.set()

    def release_model_slot(self):
        self.inference.exclusive.clear()
        self.inference.lock.release()

    def start(self, project_id, options, *, audit=False, routing=False, task_id=None, pinned_model=None):
        project = self.store.project(project_id)
        multitask = project.task_type == "multitask"
        if multitask:
            from .multitask import task_project
            if audit or routing:
                raise Problem("多任务项目的疑点扫描与智能分流尚未支持", 422)
            view = task_project(project, options.get("active_task"))
        else:
            view = project
        limit = options.get("limit", 100)
        query, batch = options.get("query", ""), options.get("batch", "")
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise Problem("每批数量必须为 1 到 10000", 422)
        if not isinstance(query, str) or not isinstance(batch, str):
            raise Problem("批次和关键词必须为文本", 422)
        if type(options.get("replace_existing", False)) is not bool:
            raise Problem("替换已有未审核标注必须为布尔值", 422)
        if view.task_type == "ocr":
            threshold = options.get("text_det_thresh", 0.3)
            if type(threshold) not in (int, float) or not 0.05 <= threshold <= 0.9:
                raise Problem("文字检测阈值必须在 0.05 到 0.90 之间", 422)
        if view.task_type == "hand_pose":
            path = Path(view.config.get("model_path") or default_hand_model(self.store.home))
            if path.suffix.lower() not in (".task", ".pt") or not path.is_file():
                raise Problem("请选择本地 MediaPipe .task 或 21 点 YOLO .pt 模型", 422)
        if audit:
            if project.task_type != "detect":
                raise Problem("按框查找标注疑点适用于目标检测项目", 422)
            model = Path(project.config.get("model_path") or "")
            if model.suffix.lower() != ".pt" or not model.is_file():
                raise Problem("请在模型设置中保存一个本地检测模型，再扫描标注疑点", 422)
            options = {**options, "confidence": options.get("confidence", .60)}
            if type(options["confidence"]) not in (int, float) or not .05 <= options["confidence"] <= 1:
                raise Problem("疑点置信度需在 0.05 到 1 之间", 422)
        curated = options.get("curated") is True
        status = "review" if routing else "auditable" if audit else "curated" if curated else ""
        listing = self.store.listing(project_id, query=query, batch=batch, status=status, limit=len(project.items))
        routes = self.store.review_routes(project_id) if routing else {}
        ids = []
        existing = []
        for item in listing["items"]:
            if not (audit or routing):
                item_status = item.get("task_statuses", {}).get(view.task_type, item["status"])
                if item.get("error") or item["status"] == "error" or item_status not in PREANNOTATABLE:
                    continue
                if item_status != "unstarted":
                    if not curated and len(existing) < limit:
                        existing.append(item["id"])
                    continue
            route = routes.get(item["id"], {})
            if routing and route.get("version") == item.get("version", 0) and route.get("key") == options["route_key"]:
                continue
            ids.append(item["id"])
            if len(ids) == limit:
                break
        ids.extend(existing[:limit - len(ids)])
        if not ids:
            if routing:
                raise Problem("当前没有需要重新分流的候选图", 422)
            raise Problem("当前范围没有可复核的人工标注" if audit else
                          "当前范围没有可预标注的未审核图片", 422)
        job_id = task_id or uuid.uuid4().hex
        with self.lock:
            if self.inference.exclusive.is_set():
                raise Problem("本地训练或模型对比正在占用运行环境", 409)
            if any(record["status"] in ("running", "queued") for record in self.records.values()):
                raise Problem("已有批量模型任务运行中，请先完成或取消", 409)
            record = {"id": job_id, "project": project_id, "status": "queued", "total": len(ids),
                      "done": 0, "skipped": 0, "failed": 0, "errors": [], "created_at": now(), "options": options}
            if audit:
                record.update(kind="audit", flagged=0)
            if routing:
                record.update(kind="routing", flagged=0)
            if pinned_model:
                record["pinned_model"] = pinned_model
            self.records[job_id] = record
            self.cancel_events[job_id] = threading.Event()
            atomic_json(self.directory / f"{job_id}.json", record)
        threading.Thread(target=self.run, args=(job_id, ids), daemon=True).start()
        return copy.deepcopy(record)

    def cancel(self, job_id):
        with self.lock:
            if job_id not in self.records:
                raise Problem("任务不存在", 404)
            event = self.cancel_events.get(job_id)
            if event:
                event.set()
            return copy.deepcopy(self.records[job_id])

    def run(self, job_id, ids):
        record = copy.deepcopy(self.records[job_id])
        project_id = record["project"]
        self.update(job_id, status="running")
        audit = record.get("kind") == "audit"
        routing = record.get("kind") == "routing"
        options = record["options"]
        available = (PENDING_REVIEW if routing else AUDITABLE if audit else
                     ("unstarted",) if options.get("curated") is True else PREANNOTATABLE)
        model = record.get("pinned_model", {})
        rare = rare_labels(self.store, project_id, options["rare"]) if routing else set()
        done = skipped = failed = flagged = 0
        errors = []
        for item_id in ids:
            if self.cancel_events[job_id].is_set():
                self.update(job_id, status="cancelled", finished_at=now())
                return
            try:
                current = self.store.detail(project_id, item_id)
                from .multitask import task_context
                view, task_current = task_context(self.store.project(project_id), current, options)
                if task_current["status"] not in available:
                    skipped += 1
                else:
                    if audit:
                        self.store.validate(self.store.project(project_id), current["document"], current["width"],
                                            current["height"], "draft", False)
                    prediction = None
                    if model:
                        prediction = self.inference.predict(project_id, item_id, options,
                                                            model_path=model["path"], model_sha256=model["sha256"])
                    elif not routing:
                        prediction = self.inference.predict(project_id, item_id, options)
                    if self.cancel_events[job_id].is_set():
                        self.update(job_id, status="cancelled", finished_at=now())
                        return
                    if routing:
                        flagged += route_review(self.store, project_id, item_id, current, prediction, rare,
                                                options["low"], options["route_key"])
                    elif audit:
                        flagged += save_findings(self.store, project_id, item_id, current, prediction)
                    else:
                        document = task_current["document"]
                        existing_shapes = document["shapes"]
                        replace = options.get("replace_existing", False)
                        if replace:
                            existing_shapes = []
                        additions = new_prediction_shapes(prediction["shapes"], existing_shapes, view.task_type, options)
                        if additions or task_current["status"] == "unstarted":
                            # Semantic layers draw in order, so existing pixels keep precedence.
                            shapes = additions + existing_shapes if view.task_type == "semantic" else existing_shapes + additions
                            document = {**document, "shapes": shapes, "labelpilot": {
                                **document.get("labelpilot", {}), "prediction": prediction["provenance"]}}
                            self.store.save(project_id, item_id, {**current, "document": document,
                                            "active_task": options.get("active_task"),
                                            "expected_version": current["version"], "status": "predicted"},
                                            predicted=True, replace_prediction=replace)
                    done += 1
            except Problem as exc:
                if exc.status == 409:
                    skipped += 1
                else:
                    failed += 1
                    errors.append({"item": item_id, "error": exc.message})
            except Exception as exc:
                failed += 1
                errors.append({"item": item_id, "error": str(exc)[:300]})
            progress = {"done": done, "skipped": skipped, "failed": failed, "errors": errors[-50:]}
            if audit or routing:
                progress["flagged"] = flagged
            self.update(job_id, **progress)
            if failed >= 3 and done == 0:
                self.update(job_id, status="failed", finished_at=now())
                return
        self.update(job_id, status="completed_with_errors" if failed else "completed", finished_at=now())
