import copy
import uuid


TASK_TYPES = ("detect", "ocr", "hand_pose", "segment", "semantic")
SCHEMA = "labelpilot-multitask/1"


def enabled_tasks(config):
    tasks = config.get("task_types", list(TASK_TYPES))
    if (not isinstance(tasks, list) or not tasks or any(not isinstance(task, str) or task not in TASK_TYPES for task in tasks)
            or len(tasks) != len(set(tasks))):
        from .store import Problem
        raise Problem("多任务列表必须包含不重复的受支持任务", 422)
    return list(tasks)


def task_project(project, task):
    from .store import Problem
    if task not in enabled_tasks(project.config):
        raise Problem("项目未启用此标注任务", 422)
    view = copy.copy(project)
    view.task_type = task
    view.config = copy.deepcopy(project.config)
    view.config["task_type"] = task
    view.config["model_path"] = project.config.get("task_models", {}).get(task, "")
    return view


def task_context(project, current, options):
    if project.task_type != "multitask":
        return project, current
    view = task_project(project, options.get("active_task"))
    layer = current["document"]["tasks"][view.task_type]
    return view, {**current, "document": layer["document"], "status": layer["status"]}


class TaskExportView:
    def __init__(self, store, project_id, task):
        self.store = store
        self.view = task_project(store.project(project_id), task)
        self.view.export_task = task

    def __getattr__(self, name):
        return getattr(self.store, name)

    def project(self, project_id):
        return self.view if project_id == self.view.id else self.store.project(project_id)

    def detail(self, project_id, item_id, *, verify_image=False):
        current = self.store.detail(project_id, item_id, verify_image=verify_image)
        if project_id != self.view.id:
            return current
        layer = current["document"]["tasks"][self.view.export_task]
        return {**current, "document": layer["document"], "status": layer["status"]}

    def listing(self, project_id, query="", batch="", status="", offset=0, limit=80, *, include_documents=False):
        from .store import STATUSES

        listing = self.store.listing(project_id, query=query, batch=batch, limit=len(self.view.items),
                                     include_documents=True)
        rows = []
        counts = dict.fromkeys(STATUSES, 0)
        for original in listing["items"]:
            if original["status"] == "error":
                counts["error"] += 1
                if not status or status == "error":
                    rows.append(original)
                continue
            current = self.store.detail(project_id, original["id"])
            layer = current["document"]["tasks"][self.view.export_task]
            row = {**original, "version": current["version"], "status": layer["status"],
                   "count": len(layer["document"]["shapes"]), "image_sha256": current["image_sha256"],
                   "source_fingerprint": current["source_fingerprint"], "document": layer["document"]}
            counts[row["status"]] += 1
            if status and row["status"] != status:
                continue
            if not include_documents:
                row.pop("document", None)
            rows.append(row)
        return {**listing, "items": rows[offset:offset + limit], "filtered": len(rows), "counts": counts,
                "offset": offset, "limit": limit}


def export_view(store, project):
    task = getattr(project, "export_task", None)
    if task and not isinstance(store, TaskExportView):
        return TaskExportView(store, project.id, task)
    return store


def empty_document(document):
    return {"version": "LabelPilot-1", "flags": {}, "shapes": [], "imageData": None,
            "imagePath": document["imagePath"], "imageWidth": document["imageWidth"],
            "imageHeight": document["imageHeight"], "checked": False, "description": ""}


def initialize_document(project, document, *, imported=False):
    from .store import Problem
    result = copy.deepcopy(document)
    if imported and result.get("schema") != SCHEMA:
        raise Problem("源标注不是 LabelPilot 多任务格式；请先转换，不能忽略原有任务字段", 422)
    if any(key not in result for key in ("imagePath", "imageWidth", "imageHeight")):
        raise Problem("多任务文档缺少原图路径或尺寸", 422)
    if result.get("shapes"):
        raise Problem("多任务项目不能把未指定任务的 shapes 自动分配；请导入多任务原生标注或使用单任务项目", 422)
    tasks = result.setdefault("tasks", {})
    if not isinstance(tasks, dict) or set(tasks) - set(enabled_tasks(project.config)):
        raise Problem("多任务标注含未启用的任务", 422)
    for task in enabled_tasks(project.config):
        layer = tasks.setdefault(task, {"status": "unstarted", "document": empty_document(result)})
        if not isinstance(layer, dict) or not isinstance(layer.get("document"), dict):
            raise Problem("多任务标注层格式无效", 422)
        if not isinstance(layer["document"].get("labelpilot", {}), dict):
            raise Problem("多任务层元数据必须是对象", 422)
        if imported:
            layer["status"] = "imported"
            layer["document"]["checked"] = False
            layer["document"]["labelpilot"] = {**layer["document"].get("labelpilot", {}),
                "status": "imported", "human_reviewed": False, "negative_sample_confirmed": False}
            if isinstance(layer["document"].get("preannotation"), dict):
                layer["document"]["preannotation"].update(human_reviewed=False,
                    negative_sample_confirmed=False, status="model_prediction_unreviewed")
    if imported:
        if not isinstance(result.get("labelpilot", {}), dict):
            raise Problem("多任务元数据必须是对象", 422)
        result["checked"] = False
        result["labelpilot"] = {**result.get("labelpilot", {}), "status": "imported",
            "human_reviewed": False, "negative_sample_confirmed": False}
    result["schema"] = SCHEMA
    result["task_types"] = enabled_tasks(project.config)
    result["shapes"] = []
    result.pop("active_task", None)
    return result


def validate_document(store, project, document, width, height, status):
    from .store import Problem
    tasks = enabled_tasks(project.config)
    if (document.get("schema") != SCHEMA or document.get("shapes") != []
            or not isinstance(document.get("tasks"), dict) or set(document["tasks"]) != set(tasks)):
        raise Problem("多任务文档必须保留全部任务层，顶层 shapes 必须为空", 422)
    if (document.get("imageWidth"), document.get("imageHeight")) != (width, height):
        raise Problem("不能修改图片尺寸", 422)
    all_empty = True
    for task in tasks:
        layer = document["tasks"][task]
        if not isinstance(layer, dict) or layer.get("status") not in (
                "unstarted", "imported", "predicted", "draft", "reviewed", "skipped"):
            raise Problem("多任务层状态无效", 422)
        task_document = layer.get("document")
        metadata = task_document.get("labelpilot", {}) if isinstance(task_document, dict) else {}
        if not isinstance(metadata, dict):
            raise Problem("多任务层元数据必须是对象", 422)
        empty = store.validate(task_project(project, task), task_document, width, height,
                               layer["status"], metadata.get("negative_sample_confirmed", False))
        all_empty = all_empty and empty
        if status == "reviewed" and layer["status"] != "reviewed":
            raise Problem("所有启用任务分别审核后，整张图片才能标为已审核", 422)
    return all_empty


def prepare_task_save(store, project, current, payload, predicted=False, *, replace_prediction=False):
    from .store import Problem, now, validate_prediction_update
    task = payload.get("active_task")
    view = task_project(project, task)
    incoming = payload.get("document")
    if not isinstance(incoming, dict):
        raise Problem("标注文档必须是对象", 422)
    document = copy.deepcopy(current["document"])
    layer_document = copy.deepcopy(document["tasks"][task]["document"])
    for key, value in incoming.items():
        if key not in ("schema", "tasks", "task_types", "active_task", "imagePath", "imageData"):
            layer_document[key] = copy.deepcopy(value)
    if not isinstance(layer_document.get("labelpilot", {}), dict):
        raise Problem("多任务层元数据必须是对象", 422)
    if (incoming.get("imageWidth"), incoming.get("imageHeight")) != (current["width"], current["height"]):
        raise Problem("不能修改图片尺寸", 422)
    layer_document = view.normalize_labels(layer_document)
    if predicted:
        previous = current["document"]["tasks"][task]
        validate_prediction_update(previous["status"], previous["document"], layer_document, task,
                                   replace=replace_prediction)
    status = payload["status"]
    if status == "reviewed" and layer_document.get("labprism", {}).get("review_requires_completion"):
        if not (payload.get("confirmed_source_coverage") is True or
                layer_document.get("labelpilot", {}).get("source_coverage_confirmed") is True):
            raise Problem("原标注存在忽略区域或仅覆盖部分对象，请确认已补齐当前任务后再审核", 422)
        layer_document.setdefault("labelpilot", {})["source_coverage_confirmed"] = True
    empty = store.validate(view, layer_document, current["width"], current["height"], status,
                           payload.get("confirmed_empty", False))
    version, timestamp = current["version"] + 1, now()
    for shape in layer_document["shapes"]:
        if not shape.get("id"):
            shape["id"] = uuid.uuid4().hex
    ids = [shape["id"] for shape in layer_document["shapes"]]
    if any(not isinstance(identity, str) or not identity for identity in ids) or len(set(ids)) != len(ids):
        raise Problem("同一任务内对象 ID 必须是唯一非空字符串", 422)
    metadata = layer_document.get("labelpilot", {})
    layer_document["labelpilot"] = {**metadata, "status": status, "revision": version,
        "updated_at": timestamp, "image_sha256": current["image_sha256"],
        "negative_sample_confirmed": status == "reviewed" and empty, "human_reviewed": status == "reviewed"}
    layer_document["checked"] = status == "reviewed"
    layer_document["imageData"] = None
    if task == "semantic":
        layer_document["labelpilot"]["semantic_empty"] = empty
    if isinstance(layer_document.get("preannotation"), dict):
        layer_document["preannotation"].update(human_reviewed=status == "reviewed",
            negative_sample_confirmed=status == "reviewed" and empty,
            status="human_reviewed" if status == "reviewed" else "model_prediction_unreviewed")
    document["tasks"][task] = {**document["tasks"][task], "status": status, "document": layer_document}
    states = [layer["status"] for layer in document["tasks"].values()]
    aggregate = "reviewed" if all(state == "reviewed" for state in states) else "predicted" if predicted and all(
        state in ("predicted", "unstarted") for state in states) else "draft"
    all_empty = validate_document(store, project, document, current["width"], current["height"], aggregate)
    document["labelpilot"] = {**current["document"].get("labelpilot", {}), "status": aggregate,
        "revision": version, "updated_at": timestamp, "image_sha256": current["image_sha256"],
        "source_annotation": current["item"].get("source"), "source_fingerprint": current["source_fingerprint"],
        "human_reviewed": aggregate == "reviewed", "negative_sample_confirmed": aggregate == "reviewed" and all_empty}
    document["checked"] = aggregate == "reviewed"
    return current, {"version": version, "status": aggregate, "document": document, "updated": timestamp}


def document_shapes(document):
    if document.get("schema") == SCHEMA:
        return [shape for layer in document.get("tasks", {}).values()
                for shape in layer.get("document", {}).get("shapes", [])]
    return document.get("shapes", [])
