import copy
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .multitask import SCHEMA, TASK_TYPES, empty_document
from .store import Problem, atomic_json, digest, load_classes, read_json
from .tasks import BACKGROUND, MAX_MASK_PIXELS, mask_shape


TASK_FIELDS = {"detect": "object_detection", "segment": "instance_segmentation",
               "semantic": "semantic_segmentation", "hand_pose": "hand_pose", "ocr": "ocr"}


def asset(root, relative):
    if not isinstance(relative, str) or not relative:
        raise Problem("原标注资源路径无效", 422)
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise Problem(f"原标注资源不存在或越界：{relative}", 422)
    return path


def decode_rle(value, size):
    counts = value.get("counts")
    if (value.get("size") != [size[1], size[0]] or not isinstance(counts, list)
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) != size[0] * size[1]):
        raise Problem("原标注 RLE 尺寸或像素计数无效", 422)
    pixels = np.repeat(np.arange(len(counts), dtype=np.uint32) % 2, counts).astype("uint8") * 255
    return Image.fromarray(pixels.reshape((size[1], size[0]), order="F"))


def source_layer(source, task):
    field = TASK_FIELDS[task]
    value = source.get("task_layers", {}).get(field, source.get(field, {}))
    if isinstance(value, dict) and "annotation" in value:
        value = value["annotation"]
    return value if isinstance(value, dict) else {}


def convert_annotation(root, path, image_path, names):
    source = read_json(path)
    if source.get("schema") not in ("unified-lab-det-annotation/1", "lab-multitask-model-proposals/1"):
        raise Problem(f"尚未支持此原标注格式：{path.name}", 422)
    with Image.open(image_path) as image:
        size = image.size
    if size[0] * size[1] > MAX_MASK_PIXELS:
        raise Problem("原图超过掩膜像素上限", 422)
    image_hash = digest(image_path)
    if source.get("source_sha256") != image_hash:
        raise Problem(f"原标注与原图 SHA-256 不匹配：{path.name}", 409)
    if any(source.get(key, expected) != expected for key, expected in zip(("width", "height"), size)):
        raise Problem(f"原标注与原图尺寸不匹配：{path.name}", 422)
    document = {"schema": SCHEMA, "imagePath": image_path.name, "imageWidth": size[0], "imageHeight": size[1],
                "imageData": None, "shapes": [], "tasks": {}, "task_types": list(TASK_TYPES), "checked": False}
    receipts = [{"path": str(path), "sha256": digest(path)}]
    document["labprism"] = {"source": copy.deepcopy(source), "files": receipts,
        "review_notice": "原审核记录仅作来源证据；所有任务导入后待复核。局部覆盖/忽略区域不等于完整负样本。"}

    def label(record):
        class_id = record.get("class_id")
        if type(class_id) is not int or not 0 <= class_id < len(names):
            raise Problem(f"原标注类别 ID 无效：{path.name}", 422)
        name = names[class_id]
        if record.get("class_name", name) != name:
            raise Problem(f"原标注类别 ID / 名称冲突：{path.name}", 422)
        return name

    def region(record, index, task):
        return {"id": str(record.get("id") or f"{task}-{index}"), "label": label(record),
                "group_id": None, "flags": {}, "description": "", "attributes": {"source": copy.deepcopy(record)}}

    def add_mask(layer, record, index, task):
        if record.get("rle"):
            mask = decode_rle(record["rle"], size)
        elif record.get("mask"):
            mask_path = asset(root, record["mask"])
            receipts.append({"path": str(mask_path), "sha256": digest(mask_path)})
            with Image.open(mask_path) as original:
                if original.size != size or original.mode != "L" or sum(original.histogram()[1:255]):
                    raise Problem("原实例掩膜必须为原图尺寸二值 PNG", 422)
                mask = original.copy()
        else:
            raise Problem(f"原实例缺少像素掩膜：{path.name}", 422)
        shape = mask_shape(mask)
        if shape is None:
            raise Problem(f"原实例掩膜为空，未静默丢弃：{path.name}", 422)
        layer["shapes"].append({**region(record, index, task), **shape})

    for task in TASK_TYPES:
        layer = empty_document(document)
        value = source_layer(source, task)
        sidecar_folder = {"segment": "instances", "hand_pose": "pose", "ocr": "ocr", "semantic": "semantic"}.get(task)
        if not value and sidecar_folder:
            sidecar = path.parent.parent / sidecar_folder / path.name
            if sidecar.is_file():
                sidecar = asset(root, sidecar.relative_to(root).as_posix())
                sidecar_value = read_json(sidecar)
                if sidecar_value.get("source_sha256", image_hash) != image_hash:
                    raise Problem("分任务标注与原图指纹不一致", 409)
                value = sidecar_value.get("annotation", sidecar_value)
                receipts.append({"path": str(sidecar), "sha256": digest(sidecar)})
        if task == "detect":
            records = source.get("boxes", value.get("objects", []))
            for index, record in enumerate(records):
                left, top, right, bottom = record["xyxy_px"]
                layer["shapes"].append({**region(record, index, task), "shape_type": "rectangle",
                                       "points": [[left, top], [right, bottom]]})
        elif task == "segment":
            for index, record in enumerate(value.get("instances", [])):
                add_mask(layer, record, index, task)
        elif task == "hand_pose":
            for index, record in enumerate(value.get("hands", [])):
                if "class_id" not in record:
                    record = copy.deepcopy(record)
                    matched = next((box for box in source.get("boxes", []) if box.get("id") == record.get("id")), None)
                    if matched:
                        record.update(class_id=matched["class_id"], class_name=matched.get("class_name", names[matched["class_id"]]))
                    elif type(record.get("gloved")) is bool:
                        name = "gloved_hand" if record["gloved"] else "hand"
                        if name in names:
                            record.update(class_id=names.index(name), class_name=name)
                points = record.get("points", record.get("keypoints", []))
                keypoints = [[0, 0, 0] if point[2] == 0 else list(point) for point in points]
                box = record.get("xyxy_px", record.get("bbox_xyxy_px"))
                if box is None:
                    visible = [point for point in keypoints if point[2]]
                    if not visible:
                        raise Problem("原手部缺少定位框及有效关键点", 422)
                    box = [min(point[0] for point in visible), min(point[1] for point in visible),
                           max(point[0] for point in visible), max(point[1] for point in visible)]
                layer["shapes"].append({**region(record, index, task), "shape_type": "hand",
                    "points": [[box[0], box[1]], [box[2], box[3]]], "keypoints": keypoints})
        elif task == "semantic":
            canonical_mask = path.parent.parent / "semantic" / (path.stem + ".png")
            if not value.get("mask") and canonical_mask.is_file():
                value = {**value, "mask": canonical_mask.relative_to(root).as_posix()}
            if value.get("regions") and not value.get("mask"):
                for index, record in enumerate(value["regions"]):
                    add_mask(layer, record, index, task)
            elif value.get("mask"):
                relative = value["mask"]
                if "/" not in relative:
                    relative = f"{path.parent.parent.name}/semantic/{relative}"
                mask_path = asset(root, relative)
                receipts.append({"path": str(mask_path), "sha256": digest(mask_path)})
                with Image.open(mask_path) as mask:
                    if mask.size != size or mask.mode not in ("L", "P"):
                        raise Problem("原语义掩膜尺寸或模式无效", 422)
                    pixels = np.asarray(mask)
                    for class_id in np.unique(pixels):
                        if class_id == 255:
                            continue
                        record = {"class_id": int(class_id)}
                        shape = mask_shape(Image.fromarray((pixels == class_id).astype("uint8") * 255))
                        layer["shapes"].append({**region(record, int(class_id), task), **shape})
                layer["labelpilot"] = {"unlabelled_pixels": "ignore"}
        elif task == "ocr":
            records = copy.deepcopy(value.get("regions", []))
            for observation in value.get("observations", []):
                for line in observation.get("raw_lines", []):
                    if line.get("quad"):
                        records.append({**line, "points": line["quad"], "text_raw": line.get("raw_text", ""),
                            "parent_id": observation.get("instrument_proposal_id"),
                            "reading_candidates": copy.deepcopy(observation.get("candidates", []))})
            for index, record in enumerate(records):
                points = record.get("points", record.get("polygon"))
                if points is None:
                    left, top, right, bottom = record["xyxy_px"]
                    points = [[left, top], [right, top], [right, bottom], [left, bottom]]
                raw = record.get("text_raw", record.get("text", record.get("transcription", "")))
                layer["shapes"].append({"id": f"ocr-{index}", "label": "text", "shape_type": "polygon",
                    "points": points, "text_raw": raw,
                    "readability": "readable" if raw and record.get("transcription_complete", True) else "partial" if raw else "unreadable",
                    "attributes": {"source": copy.deepcopy(record)}, "flags": {}, "description": "", "group_id": None})
        layer["labprism"] = {"source_task": copy.deepcopy(value), "source_review": source.get("task_user_review", {}).get(TASK_FIELDS[task]),
                             "requires_ignore_aware_training": source.get("requires_ignore_aware_training", False) if task == "detect" else False,
                             "review_requires_completion": task in ("detect", "segment") and (
                                 bool(source.get("ignore_regions")) and task == "detect"
                                 or value.get("coverage") in ("selected_instances", "detector_selected_objects_only"))
                                 or task == "ocr" and bool(value.get("observations"))}
        layer["labelpilot"] = {**layer.get("labelpilot", {}), "status": "imported", "human_reviewed": False,
                                "negative_sample_confirmed": False}
        document["tasks"][task] = {"status": "imported", "document": layer}
    return document, image_hash, size


def import_project(store, payload):
    import yaml

    root = Path(payload.get("image_root", "")).resolve()
    if root == store.home or root.is_relative_to(store.home) or store.home.is_relative_to(root):
        raise Problem("原数据集目录必须与工具工作区独立", 422)
    if not root.is_dir() or not (root / "data.yaml").is_file():
        raise Problem("请选择包含 data.yaml 及 train/val/test 的 LabPrism 数据集根目录", 422)
    try:
        settings = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise Problem("原数据集 data.yaml 无法读取", 422) from error
    values = settings.get("names") if isinstance(settings, dict) else None
    if isinstance(values, dict):
        if set(values) != set(range(len(values))):
            raise Problem("原数据类别 ID 必须从 0 连续排列", 422)
        values = [values[index] for index in range(len(values))]
    if not isinstance(values, list) or not values:
        raise Problem("原数据缺少有序类别列表", 422)
    load_classes({"classes": values})
    names = [*values, *(["text"] if "text" not in values else [])]
    if BACKGROUND in names or len(names) > 254:
        raise Problem("多任务仅支持最多254个前景类别，background为保留类别", 422)
    destination = store.data / "imports" / ("labprism-" + uuid.uuid4().hex)
    annotations, tasks = [], []
    for split in ("train", "val", "test"):
        for path in sorted((root / split / "annotations").glob("*.json")):
            matches = [image for image in (root / split / "images").glob(path.stem + ".*")
                       if image.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
            if len(matches) != 1:
                raise Problem(f"原标注无法唯一配对原图：{split}/{path.name}", 422)
            image = asset(root, matches[0].relative_to(root).as_posix())
            document, checksum, size = convert_annotation(root, path, image, values)
            annotations.append((path.stem, document))
            source = document["labprism"]["source"]
            tasks.append({"package_image": image.relative_to(root).as_posix(), "photo_id": path.stem,
                "batch": split, "split": split, "source_group": source.get("source_group", source.get("source", {}).get("source_group")),
                "sha256": checksum, "width": size[0], "height": size[1]})
    if not tasks or len({stem for stem, _ in annotations}) != len(tasks):
        raise Problem("未找到可配对的原标注，或不同分区存在同名标注", 422)
    config = {"name": payload.get("name") or "LabPrism 原标注复核", "image_root": str(root),
        "task_type": "multitask", "task_types": list(TASK_TYPES), "classes": names,
        "annotation_root": str(destination / "annotations"), "manifest_path": str(destination / "manifest.json"),
        "labprism_root": str(root), "reuse_annotations": False}
    validation_project = _validation_project(config)
    for stem, document in annotations:
        store.validate(validation_project, document,
                       document["imageWidth"], document["imageHeight"], "imported", False)
    for stem, document in annotations:
        atomic_json(destination / "annotations" / f"{stem}.json", document)
    atomic_json(destination / "manifest.json", {"tasks": tasks, "source": str(root), "source_read_only": True})
    result = store.register(config)
    result["imported_images"] = len(tasks)
    return result


def _validation_project(config):
    return SimpleNamespace(config=config, names=config["classes"], task_type="multitask")
