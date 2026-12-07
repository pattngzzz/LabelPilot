import hashlib
import io
import json
import math
import re
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageChops

from .augmentation_geometry import shape_pixels
from .tasks import MAX_MASK_PIXELS, mask_shape, paint_semantic_region, polygon_area

from .evaluation import iou
from .multitask import task_context, task_project
from .store import Problem, source_group


FRAME_NAME = re.compile(r"^(.*?)([0-9]+)$")
PROPAGATION_TARGETS = ("unstarted", "draft", "imported", "predicted")
CONTAINMENT_MIN_FRACTION = 0.90
CONTAINMENT_MIN_AREA_RATIO = 2


def box_bounds(shape):
    xs, ys = zip(*shape["points"])
    return min(xs), min(ys), max(xs), max(ys)


def paint_bounds(shape):
    left, top, right, bottom = box_bounds(shape)
    radius = shape.get("radius", 0) if shape["shape_type"] == "brush" else 0
    return math.floor(left - radius), math.floor(top - radius), math.floor(right + radius) + 1, math.floor(bottom + radius) + 1


def can_touch(first, second):
    return first[0] < second[2] and second[0] < first[2] and first[1] < second[3] and second[1] < first[3]


def visible_instance_pixels(shapes, width, height):
    instances = []
    for shape in shapes:
        image, bounds = shape_pixels(shape, width, height)
        if image is not None:
            with image:
                pixels = np.asarray(image, dtype=bool)
            area = int(np.count_nonzero(pixels))
            if area:
                instances.append((area, shape["label"], bounds, pixels))
    instances.sort(key=lambda instance: instance[0])

    for area, label, bounds, pixels in instances:
        left, top, right, bottom = bounds
        visible = pixels.copy()
        for smaller_area, smaller_label, smaller_bounds, smaller in instances:
            if smaller_area * CONTAINMENT_MIN_AREA_RATIO > area:
                break
            if smaller_label == label or not can_touch(bounds, smaller_bounds):
                continue
            smaller_left, smaller_top, smaller_right, smaller_bottom = smaller_bounds
            overlap_left, overlap_top = max(left, smaller_left), max(top, smaller_top)
            overlap_right, overlap_bottom = min(right, smaller_right), min(bottom, smaller_bottom)
            region = np.s_[overlap_top - top:overlap_bottom - top, overlap_left - left:overlap_right - left]
            foreground = smaller[overlap_top - smaller_top:overlap_bottom - smaller_top,
                                 overlap_left - smaller_left:overlap_right - smaller_left]
            covered = np.count_nonzero(pixels[region] & foreground)
            if covered >= CONTAINMENT_MIN_FRACTION * smaller_area:
                visible[region] &= ~foreground
        yield label, bounds, visible


def semantic_from_instances(store, project_id, item_id, payload):
    project = store.project(project_id)
    if project.task_type != "multitask":
        raise Problem("从实例生成需要同图的实例分割和语义分割任务", 422)
    semantic_project = task_project(project, "semantic")
    current = store.detail(project_id, item_id)
    if any(payload.get(key) != current[key] for key in ("version", "image_sha256", "source_fingerprint")):
        raise Problem("原图或标注版本已变化，请重新打开图片", 409)
    tasks = current["document"]["tasks"]
    instance = tasks.get("segment")
    if not instance or instance["status"] != "reviewed":
        raise Problem("请先审核同图的实例分割", 422)
    semantic = tasks["semantic"]
    if semantic["status"] == "reviewed":
        raise Problem("当前语义分割已审核", 409)

    width, height = current["width"], current["height"]
    replace = payload.get("replace_existing", False)
    if type(replace) is not bool:
        raise Problem("替换语义层必须为布尔值", 422)
    existing = [] if replace else payload.get("shapes")
    document = {**semantic["document"], "shapes": existing}
    store.validate(semantic_project, document, width, height, "draft", False)
    instance_shapes = instance["document"]["shapes"]
    source_revision = instance["document"].get("labelpilot", {}).get("revision", current["version"])
    if not instance_shapes:
        return {"shapes": [], "conflicts": None, "conflict_pixels": 0}

    occupied = Image.new("L", (width, height))
    for shape in existing:
        if shape["shape_type"] != "rectangle":
            paint_semantic_region(occupied, shape, 255)
    available = np.asarray(occupied) == 0
    labels = np.zeros((height, width), dtype=np.uint8)
    class_ids = {label: class_id for class_id, label in enumerate(project.names, 1)}
    for label, (left, top, right, bottom), pixels in visible_instance_pixels(instance_shapes, width, height):
        area = np.s_[top:bottom, left:right]
        region = labels[area]
        class_id = class_ids[label]
        foreground = pixels & available[area]
        conflicts = foreground & (region != 0) & (region != class_id)
        region[foreground] = class_id
        region[conflicts] = 255

    generated = []
    source_labels = {shape["label"] for shape in instance_shapes}
    for class_id, label in enumerate(project.names, 1):
        if label in source_labels:
            geometry = mask_shape(Image.fromarray((labels == class_id).astype(np.uint8) * 255))
            if geometry:
                generated.append({**geometry, "label": label, "instance_source": {"revision": source_revision}})
    store.validate(semantic_project, {**document, "shapes": existing + generated}, width, height, "draft", False)
    conflicts = labels == 255
    return {"shapes": generated, "conflicts": mask_shape(Image.fromarray(conflicts.astype(np.uint8) * 255)),
            "conflict_pixels": int(np.count_nonzero(conflicts))}


def edit_semantic_mask(store, project_id, item_id, payload):
    project = store.project(project_id)
    current = store.detail(project_id, item_id)
    project, current = task_context(project, current, payload)
    if project.task_type != "semantic":
        raise Problem("画笔修补掩膜仅用于语义分割", 422)
    if any(payload.get(key) != current[key] for key in ("version", "image_sha256", "source_fingerprint")):
        raise Problem("原图或标注版本已变化，请重新打开图片", 409)
    width, height = current["width"], current["height"]
    shapes = payload.get("shapes")
    stroke = payload.get("stroke")
    if not isinstance(stroke, dict) or stroke.get("shape_type") != "brush":
        raise Problem("笔刷轨迹无效", 422)
    document = {**current["document"], "shapes": shapes}
    store.validate(project, document, width, height, "draft", False)
    store.validate(project, {**document, "shapes": [stroke]}, width, height, "draft", False)
    selected = payload.get("selected")
    if selected is not None and (type(selected) is not int or not 0 <= selected < len(shapes)
                                 or shapes[selected].get("erase") or shapes[selected]["shape_type"] == "rectangle"):
        raise Problem("请重新选择要修补的掩膜", 422)

    erasing = stroke.get("erase", False)
    stroke_box = paint_bounds(stroke)
    legacy = [(index, shape, paint_bounds(shape)) for index, shape in enumerate(shapes) if shape.get("erase")]
    updated = []
    selected_after = None
    for index, shape in enumerate(shapes):
        if shape.get("erase"):
            continue
        if shape["shape_type"] != "rectangle":
            box = paint_bounds(shape)
            old_erasers = [eraser for position, eraser, area in legacy if position > index and can_touch(area, box)]
            use_stroke = (index == selected and (not erasing or can_touch(stroke_box, box))
                          or erasing and selected is None and can_touch(stroke_box, box))
            if old_erasers or use_stroke:
                pixels = Image.new("L", (width, height))
                paint_semantic_region(pixels, shape, 255)
                original = pixels.copy()
                for eraser in old_erasers:
                    paint_semantic_region(pixels, eraser, 0)
                if use_stroke:
                    paint_semantic_region(pixels, stroke, 0 if erasing else 255)
                if ImageChops.difference(original, pixels).getbbox():
                    geometry = mask_shape(pixels)
                    if geometry is None:
                        continue
                    shape = {key: value for key, value in shape.items()
                             if key not in ("radius", "erase", "rotation", "rotation_shape_type")}
                    shape.update(geometry)
        if index == selected:
            selected_after = len(updated)
        updated.append(shape)

    if selected is None and not erasing:
        pixels = Image.new("L", (width, height))
        paint_semantic_region(pixels, stroke, 255)
        geometry = mask_shape(pixels)
        if geometry:
            selected_after = len(updated)
            updated.append({"label": stroke["label"], **geometry})
    return {"shapes": updated, "selected": selected_after, "changed": updated != shapes}


def filename_frame(item):
    path = PurePosixPath(item["relative"])
    match = FRAME_NAME.fullmatch(path.stem)
    return (path.parent, match[1].casefold(), int(match[2])) if match else None


def sequence_frames(project, start, *, require_index=False):
    group = source_group(start["source_group"])
    folder = PurePosixPath(start["relative"]).parent
    named = filename_frame(start)
    if group:
        items = [item for item in project.items if item["source_group"] == group]
    else:
        items = [item for item in project.items if not source_group(item["source_group"])
                 and PurePosixPath(item["relative"]).parent == folder]
        if named:
            items = [item for item in items if (frame := filename_frame(item)) and frame[:2] == named[:2]]
    indices = [item["frame_index"] for item in items]
    if all(index is not None for index in indices) and len(set(indices)) == len(indices):
        return sorted(zip(indices, items), key=lambda row: row[0])
    indexed_names = [filename_frame(item) for item in items]
    if (all(indexed_names) and len({frame[:2] for frame in indexed_names}) == 1
            and len({frame[2] for frame in indexed_names}) == len(items)):
        return sorted(zip((frame[2] for frame in indexed_names), items), key=lambda row: row[0])
    if require_index:
        raise Problem("关键帧需要明确的帧序，请在任务清单提供 frame_index，或使用同前缀的编号文件名", 422)
    return list(enumerate(items))


def read_keyframe(store, project, specification):
    if (not isinstance(specification, dict) or not isinstance(specification.get("id"), str)
            or type(specification.get("version")) is not int):
        raise Problem("请先选择一个矩形框作为关键帧", 422)
    current = store.detail(project.id, specification["id"])
    if (specification.get("version"), specification.get("image_sha256"), specification.get("source_fingerprint")) != (
        current["version"], current["image_sha256"], current["source_fingerprint"]
    ):
        raise Problem("关键帧标注已更新，请重新选框", 409)
    index = specification.get("shape")
    shapes = current["document"]["shapes"]
    if type(index) is not int or not 0 <= index < len(shapes) or shapes[index].get("shape_type") != "rectangle":
        raise Problem("请先选中一个矩形框", 422)
    shape = shapes[index]
    store.validate(project, {**current["document"], "shapes": [shape]}, current["width"], current["height"], "draft", False)
    return current, shape


def normalized_box(current, shape):
    return tuple(value / size for value, size in zip(box_bounds(shape), (current["width"], current["height"]) * 2))


def propagated_draft(current, anchor_shape, relative_box, origin, anchor, end_id=None):
    label = anchor_shape["label"]
    box = [value * size for value, size in zip(relative_box, (current["width"], current["height"]) * 2)]
    for existing in current["document"]["shapes"]:
        if existing.get("label") == label and existing.get("shape_type") == "rectangle":
            same_anchor = (existing.get("source_item_id"), existing.get("source_shape"), existing.get("source_revision")) == (
                anchor["id"], anchor["shape"], anchor["version"]
            )
            if same_anchor or iou(box, box_bounds(existing)) >= .9:
                return None
    shape = {key: value for key, value in anchor_shape.items() if key not in ("score", "prediction_id", "prediction_origin")}
    shape.update(points=[box[:2], box[2:]], annotation_origin=origin, source_item_id=anchor["id"],
                 source_shape=anchor["shape"], source_revision=anchor["version"])
    if end_id is not None:
        shape["end_item_id"] = end_id
    else:
        shape.pop("end_item_id", None)
    document = {**current["document"], "shapes": [*current["document"]["shapes"], shape]}
    payload = {**current, "document": document, "expected_version": current["version"], "status": "draft"}
    return payload, box


def inherit_next(store, project_id, specification):
    project = store.project(project_id)
    with store.lock:
        current, shape = read_keyframe(store, project, specification)
        frames = sequence_frames(project, current["item"])
        index = next(index for index, (_, item) in enumerate(frames) if item["id"] == current["item"]["id"])
        if index == len(frames) - 1:
            raise Problem("已到同一来源的最后一张图片", 422)
        destination = frames[index + 1][1]["id"]
        target = store.detail(project_id, destination)
        if target["status"] not in PROPAGATION_TARGETS:
            raise Problem("下一张已审核或跳过，请使用其他未审核帧", 409)
        store.validate(project, target["document"], target["width"], target["height"], "draft", False)
        draft = propagated_draft(target, shape, normalized_box(current, shape), "inherit_previous", specification)
        if draft:
            store.save(project_id, destination, draft[0])
        return {"id": destination, "appended": bool(draft)}


def interpolate_frames(store, project_id, payload, *, apply=False):
    project = store.project(project_id)
    with store.lock:
        start, first = read_keyframe(store, project, payload.get("start"))
        end, last = read_keyframe(store, project, payload.get("end"))
        start_id, end_id = start["item"]["id"], end["item"]["id"]
        if first["label"] != last["label"]:
            raise Problem("起止关键帧需要选择同一个目标的同类框", 422)
        frames = sequence_frames(project, start["item"], require_index=True)
        positions = {item["id"]: position for position, item in frames}
        if end_id not in positions or positions[end_id] <= positions[start_id]:
            raise Problem("终点需位于同一来源且晚于起点，请选择最后一帧可见目标", 422)
        start_index, end_index = positions[start_id], positions[end_id]
        first_box, last_box = normalized_box(start, first), normalized_box(end, last)
        entries, targets, dependencies = [], [], []
        skipped = {"status": 0, "matched": 0, "unreadable": 0}
        for position, item in frames:
            if not start_index < position < end_index:
                continue
            try:
                current = store.detail(project_id, item["id"])
                if current["status"] in PROPAGATION_TARGETS:
                    store.validate(project, current["document"], current["width"], current["height"], "draft", False)
            except (Problem, OSError, ValueError):
                skipped["unreadable"] += 1
                dependencies.append((item["id"], "unreadable"))
                continue
            dependencies.append((item["id"], current["status"], current["version"], current["image_sha256"], current["source_fingerprint"]))
            if current["status"] not in PROPAGATION_TARGETS:
                skipped["status"] += 1
                continue
            fraction = (position - start_index) / (end_index - start_index)
            relative = [start_value + fraction * (end_value - start_value) for start_value, end_value in zip(first_box, last_box)]
            draft = propagated_draft(current, first, relative, "keyframe_interpolation", payload["start"], end_id)
            if draft is None:
                skipped["matched"] += 1
                continue
            document, box = draft
            entries.append((item["id"], document))
            targets.append({"id": item["id"], "photo_id": item["photo_id"], "width": current["width"],
                            "height": current["height"], "box": box})
        token_data = [payload["start"], payload["end"], first_box, last_box, dependencies, targets]
        token = hashlib.sha256(json.dumps(token_data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if apply:
            if payload.get("token") != token:
                raise Problem("区间里的图片或标注已变化，请重新预览", 409)
            if entries:
                store.save_many(project_id, entries)
        return {"token": token, "targets": targets, "skipped": skipped, "label": first["label"]}


def prompt_points(value, width, height):
    if not isinstance(value, list) or len(value) > 24:
        raise Problem("前景和背景分别最多 24 个提示点", 422)
    for point in value:
        if (not isinstance(point, list) or len(point) != 2
                or any(type(coord) not in (int, float) or not math.isfinite(coord) for coord in point)
                or not (0 <= point[0] < width and 0 <= point[1] < height)):
            raise Problem("提示点需位于原图内", 422)
    return value


def prompt_box(store, project_id, item_id, payload):
    project = store.project(project_id)
    if project.task_type == "hand_pose":
        raise Problem("手部项目使用关键点工具或 21 点模型预标注", 422)
    current = store.detail(project_id, item_id)
    if payload.get("image_sha256") != current["image_sha256"]:
        raise Problem("原图已变化，请重新载入", 409)
    width, height = current["width"], current["height"]
    if project.task_type == "semantic" and width * height > MAX_MASK_PIXELS:
        raise Problem("语义掩膜最多支持 3200 万像素", 422)
    positive = prompt_points(payload.get("positive", []), width, height)
    negative = prompt_points(payload.get("negative", []), width, height)
    if not positive:
        raise Problem("请先点击目标内的前景点", 422)
    path = Path(project.item(item_id)["path"])
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != current["image_sha256"]:
        raise Problem("原图已变化，请重新载入", 409)
    with Image.open(io.BytesIO(contents)) as original:
        image = original.convert("RGB")
        image.thumbnail((640, 640), Image.Resampling.BILINEAR)
    result = segment_prompt(image, positive, negative, (width, height), project.task_type)
    if project.task_type == "detect":
        result = {"box": result}
    return {**result, "image_sha256": current["image_sha256"]}


def segment_prompt(image, positive, negative, original_size, task="detect"):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise Problem("点选辅助需要安装 LabelPilot 的 OpenCV 依赖", 422) from exc
    width, height = image.size
    if min(width, height) < 4:
        raise Problem("图片尺寸过小，无法生成点选候选", 422)

    def scaled(points):
        return [(min(width - 1, int(x * width / original_size[0])),
                 min(height - 1, int(y * height / original_size[1]))) for x, y in points]

    inside, outside = scaled(positive), scaled(negative)
    if set(inside) & set(outside):
        raise Problem("前景点与背景点太近，请移动其中一个提示点", 422)
    rgb = np.asarray(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.full((height, width), np.inf, dtype=np.float32)
    for x, y in inside:
        np.minimum(distance, np.sum((lab - lab[y, x]) ** 2, axis=2), out=distance)
    _, regions = cv2.connectedComponents((distance <= 28**2).astype(np.uint8), connectivity=8)
    probable = np.isin(regions, [regions[y, x] for x, y in inside])
    mask = np.where(probable, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[[0, -1], :] = cv2.GC_BGD
    mask[:, [0, -1]] = cv2.GC_BGD
    for (x, y), marker in [(point, cv2.GC_BGD) for point in outside] + [(point, cv2.GC_FGD) for point in inside]:
        mask[y, x] = marker
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, None,
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        raise Problem("当前提示点无法分离前景，请补充目标内外的点", 422) from exc
    _, segments = cv2.connectedComponents((mask % 2).astype(np.uint8), connectivity=8)
    selected = np.isin(segments, [segments[y, x] for x, y in inside])
    ys, xs = np.nonzero(selected)
    if len(xs) < 4 or xs.min() == xs.max() or ys.min() == ys.max() or len(xs) > width * height * .98:
        raise Problem("尚未得到清晰的前景轮廓，请补充目标内或背景提示点", 422)
    x_scale, y_scale = original_size[0] / width, original_size[1] / height
    box = [float(xs.min()) * x_scale, float(ys.min()) * y_scale,
           float(xs.max() + 1) * x_scale, float(ys.max() + 1) * y_scale]
    if task == "detect":
        return box
    response = {"box": box}
    if task == "segment":
        contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            raise Problem("每次点选一个独立实例，请将前景点放到同一个对象上", 422)
        contour = cv2.approxPolyDP(contours[0], 0.75, True).reshape(-1, 2)
        points = [[float(x) * x_scale, float(y) * y_scale] for x, y in contour]
        if len(points) < 3 or not polygon_area(points):
            raise Problem("前景轮廓太小，请补充提示点", 422)
        response["shape"] = {"shape_type": "polygon", "points": points}
    elif task == "semantic":
        foreground = Image.fromarray(selected.astype(np.uint8) * 255).resize(original_size, Image.Resampling.NEAREST)
        response["shape"] = mask_shape(foreground)
    return response
