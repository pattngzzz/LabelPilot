import copy
import hashlib
import io
import json
import posixpath
from pathlib import Path

from PIL import Image, ImageDraw

from .augmentation import augmentation_image, augmented_variants, plan_augmentation, variant_settings
from .augmentation_geometry import GEOMETRIC_PRESETS, augmented_semantic_mask
from .incremental_export import file_stamp, load_incremental, record_entry
from .multitask import document_shapes, enabled_tasks
from .ocr import detection_entries, recognition_samples
from .store import Problem, now
from .tasks import HAND_KEYPOINTS, HAND_SKELETON, polygon_area, read_mask


def document_digest(document):
    return hashlib.sha256(json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def prepare_bundle(store, project, options, *, checkpoint=None, progress=None, folder_export=False):
    from .exporting import ExportPlan, plan_splits, prepare_augmentation_sources
    if options.get("format", "multitask") != "multitask":
        raise Problem("多任务项目请选择多任务完整包", 422)
    if any(options.get(key) for key in ("merge_projects", "clean", "output_task")):
        raise Problem("多任务完整包不支持跨项目合并、清洗或单任务转换", 422)
    incremental = load_incremental(project, "multitask", options, checkpoint=checkpoint,
                                   file_cache=getattr(store, "export_file_cache", None))
    if type(options.get("update_augmentation", False)) is not bool:
        raise Problem("更新增强配置开关必须为布尔值", 422)
    augmentation_options = options
    if incremental and not options.get("update_augmentation", False):
        previous = incremental.manifest.get("augmentation")
        augmentation_options = {**options, "split": incremental.manifest.get("split_config"),
                   "augmentation": {key: previous[key] for key in ("preset", "presets", "copies", "seed")} if previous else None}
        incremental.augmentation_preserved = True
    augmentation = plan_augmentation(augmentation_options, "multitask")
    if incremental and incremental.augmentation_preserved and augmentation != incremental.manifest.get("augmentation"):
        raise Problem("旧增强算法或图像引擎不同，请明确更新增强配置或完整导出", 422)
    reviewed = options.get("reviewed_only", True)
    if type(reviewed) is not bool or options.get("include_images", True) is not True:
        raise Problem("多任务包必须包含原图，审核范围必须为布尔值", 422)
    batch = options.get("batch", "")
    if not isinstance(batch, str):
        raise Problem("批次必须为文本", 422)
    if checkpoint:
        checkpoint()
    listing = store.listing(project.id, batch=batch, limit=len(project.items), include_documents=True)
    rows = [row for row in listing["items"] if row["status"] == "reviewed" or
            (not reviewed and row["status"] in ("draft", "imported", "predicted"))]
    if not rows:
        raise Problem("所选范围没有符合条件的标注；默认要求所有启用任务分别审核完成", 422)
    if len(rows) > 10000 and not folder_export:
        raise Problem("请按批次导出，每次不超过 10000 张", 422)
    for row in rows:
        if checkpoint:
            checkpoint()
        current = store.detail(project.id, row["id"])
        row["document"] = current["document"]
        row["version"] = current["version"]
        row["image_sha256"] = current["image_sha256"]
        row["multitask_digest"] = document_digest(current["document"])
        row["source_fingerprint"] = current["source_fingerprint"]
        store.validate(project, current["document"], current["width"], current["height"], row["status"], False)
    assignments, split_config, split_counts = plan_splits(rows, options, incremental,
        preserve_source=bool(project.config.get("labprism_root")))
    plan = ExportPlan(project, "multitask", batch, reviewed, True, rows,
                      listing["filtered"] - len(rows), assignments, split_config, split_counts, None, augmentation,
                      incremental=incremental)
    plan = prepare_augmentation_sources(store, plan, checkpoint, progress, options.get("workers", 0))
    if incremental:
        incremental.progress = progress
        plan = incremental.select(store, plan, checkpoint)
    if not folder_export and len(plan.rows) + plan.augmented_images > 20000:
        raise Problem("增强后单次压缩包最多 20000 张，请使用文件夹导出或按批次导出", 422)
    return plan


def describe_bundle(store, plan, *, checkpoint=None, progress=None):
    from .exporting import export_fingerprint
    counts = {task: {"reviewed": 0, "pending": 0, "annotations": 0} for task in enabled_tasks(plan.project.config)}
    subsets = list(plan.split_counts) if plan.split_counts else ["unassigned"]
    classes = {name: dict.fromkeys(subsets, 0) for name in plan.project.names}
    source_splits = {}
    for row in plan.rows:
        if checkpoint:
            checkpoint()
        for task, layer in row["document"]["tasks"].items():
            counts[task]["reviewed" if layer["status"] == "reviewed" else "pending"] += 1
            counts[task]["annotations"] += len(layer["document"]["shapes"])
        for shape in document_shapes(row["document"]):
            if not shape.get("erase"):
                classes[shape["label"]][plan.assignments[row["id"]]] += 1
        if row.get("source_group") not in (None, "", "unassigned"):
            source_splits.setdefault(row["source_group"], set()).add(plan.assignments[row["id"]])
    return {"images": len(plan.rows), "excluded": plan.excluded,
            "annotations": sum(value["annotations"] for value in counts.values()), "task_counts": counts,
            "confirmed_empty": sum(row["document"].get("labelpilot", {}).get("negative_sample_confirmed") is True
                                   for row in plan.rows),
            "unreviewed": sum(row["status"] != "reviewed" for row in plan.rows), "unreviewed_empty": 0,
            "split_counts": plan.split_counts, "augmented_images": plan.augmented_images, "cleaning": None,
            "augmentation": plan.augmentation, "incremental": plan.incremental.summary() if plan.incremental else None,
            "source_split_preserved": bool(plan.split_config and plan.split_config.get("method") == "preserved_source_split"),
            "class_counts": [{"name": name, "total": sum(values.values()), "splits": values}
                             for name, values in classes.items()],
            "missing_sources": sum(row.get("source_group") in (None, "", "unassigned") for row in plan.rows),
            "cross_split_sources": sum(len(splits) > 1 for splits in source_splits.values()),
            "group_count": len(source_splits), "blocking_issue": None,
            "preview_token": export_fingerprint(plan, {})}


def write_json(archive, name, value):
    archive.writestr(name, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    if json.loads(archive.read(name)) != value:
        raise Problem("多任务 JSON 回读与标注不一致，已中止导出", 422)


def write_png(archive, name, image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        archive.writestr(name, buffer.getvalue())
    with Image.open(io.BytesIO(archive.read(name))) as decoded:
        decoded.load()
        if decoded.size != image.size or decoded.mode != image.mode or decoded.tobytes() != image.tobytes():
            raise Problem("多任务掩膜/裁剪像素回读不一致，已中止导出", 422)


def instance_mask(shape, width, height):
    mask = Image.new("L", (width, height))
    if shape["shape_type"] == "mask":
        mask.paste(read_mask(shape), tuple(shape["points"][0]))
    else:
        ImageDraw.Draw(mask).polygon([tuple(point) for point in shape["points"]], fill=255)
    return mask


def coco_record(shape, category, image_index, identity, width, height):
    xs, ys = zip(*shape["points"])
    box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    polygon = shape["shape_type"] == "polygon"
    record = {"id": identity, "image_id": image_index, "category_id": category, "bbox": box,
        "area": polygon_area(shape["points"]) if polygon else box[2] * box[3], "iscrowd": 0,
        "segmentation": [[coordinate for point in shape["points"] for coordinate in point]] if polygon else [],
        "source_object_id": shape.get("id")}
    if shape["shape_type"] == "hand":
        record.update(keypoints=[coordinate for point in shape["keypoints"] for coordinate in point],
                      num_keypoints=sum(point[2] > 0 for point in shape["keypoints"]))
    if shape["shape_type"] == "mask":
        import numpy as np

        mask = instance_mask(shape, width, height)
        pixels = np.asarray(mask).ravel(order="F") != 0
        changes = np.flatnonzero(np.diff(np.concatenate(([False], pixels, [False]))))
        counts = np.diff(np.concatenate(([0], changes, [len(pixels)]))).tolist()
        record.update(segmentation={"size": [height, width], "counts": counts}, area=int(pixels.sum()))
    return record


def bundle_samples(store, plan, checkpoint, acceleration):
    from .exporting import checked_variants

    for row in plan.rows:
        if checkpoint:
            checkpoint()
        current = store.detail(plan.project.id, row["id"], verify_image=True)
        if (current["version"] != row["version"] or document_digest(current["document"]) != row["multitask_digest"]
                or current["source_fingerprint"] != row["source_fingerprint"]):
            raise Problem("多任务标注版本在导出期间变化，请重新预检", 409)
        store.validate(plan.project, current["document"], current["width"], current["height"], current["status"], False)
        item = plan.project.item(row["id"])
        yield row, item, current, None, None
        if not plan.augmentation or plan.assignments[row["id"]] != "train":
            continue
        contents = Path(item["path"]).read_bytes()
        if hashlib.sha256(contents).hexdigest() != current["image_sha256"]:
            raise Problem("多任务增强来源图片已改变，请重新审核和预检", 409)
        with augmentation_image(io.BytesIO(contents)) as original:
            for preset in plan.augmentation["presets"]:
                settings = variant_settings(plan.augmentation, preset, "multitask", "multitask")
                sources = plan.augmentation_sources if GEOMETRIC_PRESETS.get(preset, {}).get("source_count", 1) > 1 else None
                generated = augmented_variants(original, current["document"], row["id"], current["image_sha256"],
                    settings, sources, acceleration.sources.image if acceleration and sources else None)
                for _, index, contents, document, provenance, _ in checked_variants(
                        current["document"], row["id"], current["image_sha256"], settings, generated, checkpoint, sources):
                    for layer in document["tasks"].values():
                        layer["status"] = "draft"
                        layer["document"]["checked"] = False
                        layer["document"]["labelpilot"] = {**layer["document"].get("labelpilot", {}),
                            "status": "draft", "human_reviewed": False, "negative_sample_confirmed": False,
                            "augmentation": provenance, "derived_from_reviewed": True}
                    variant = {**current, "document": document, "status": "augmented",
                               "width": document["imageWidth"], "height": document["imageHeight"],
                               "image_sha256": document["labelpilot"]["image_sha256"]}
                    variant_row = {**row, "id": f"{row['id']}_aug_{preset}_{index}"}
                    yield variant_row, item, variant, contents, provenance


def write_bundle(store, plan, archive, fingerprints, *, checkpoint=None, progress=None, acceleration=None):
    from .exporting import split_group, write_verified_image
    tasks = enabled_tasks(plan.project.config)
    subsets = list(plan.split_counts) if plan.split_counts else ["unassigned"]
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(plan.project.names)]
    coco = {task: {subset: {"images": [], "annotations": [], "categories": copy.deepcopy(categories)}
                   for subset in subsets} for task in tasks if task in ("detect", "segment", "hand_pose")}
    if "hand_pose" in coco:
        for records in coco["hand_pose"].values():
            for category in records["categories"]:
                category.update(keypoints=[name for name, _ in HAND_KEYPOINTS],
                                skeleton=[[first + 1, second + 1] for first, second in HAND_SKELETON])
    ocr_records = {subset: {"det": [], "rec": []} for subset in subsets}
    counts = copy.deepcopy(plan.split_counts)
    if counts:
        counts["train"] += plan.augmented_images
    manifest = {"schema": "labelpilot-multitask-export/2", "project": plan.project.id, "created_at": now(),
                "format": "multitask", "task_type": "multitask", "task_types": tasks,
                "include_images": True, "reviewed_only": plan.reviewed_only,
                "classes": plan.project.names, "split_config": plan.split_config,
                "split_counts": counts, "source_split_counts": plan.split_counts, "augmentation": plan.augmentation,
                "original_images": len(plan.rows), "augmented_images": plan.augmented_images, "items": []}
    checked_annotations = 0
    for image_index, (row, item, current, contents, augmentation) in enumerate(
            bundle_samples(store, plan, checkpoint, acceleration), 1):
        if checkpoint:
            checkpoint()
        offset = len(archive.namelist())
        subset = "train" if augmentation else plan.assignments[row["id"]]
        suffix = f"/{subset}" if plan.split_config else ""
        stem = row["id"]
        extension = ".png" if augmentation else Path(item["path"]).suffix.lower()
        image_name = f"images{suffix}/{stem}{extension}"
        if augmentation:
            archive.writestr(image_name, contents)
            if hashlib.sha256(archive.read(image_name)).hexdigest() != current["image_sha256"]:
                raise Problem("多任务增强图片回读指纹不一致", 422)
        else:
            write_verified_image(archive, item["path"], image_name, current["image_sha256"])
        document = copy.deepcopy(current["document"])
        native_name = f"annotations{suffix}/{stem}.json"
        document["imagePath"] = posixpath.relpath(image_name, posixpath.dirname(native_name))
        for layer in document["tasks"].values():
            layer["document"]["imagePath"] = document["imagePath"]
        write_json(archive, native_name, document)
        task_outputs = {}
        for task in tasks:
            if checkpoint:
                checkpoint()
            layer = current["document"]["tasks"][task]
            task_document = copy.deepcopy(layer["document"])
            shapes = task_document["shapes"]
            checked_annotations += len(shapes)
            eligible = layer["status"] == "reviewed" or augmentation is not None
            outputs = {"status": layer["status"], "training_eligible": eligible,
                       "annotation_count": len(shapes), "files": []}
            task_outputs[task] = outputs
            if not eligible:
                outputs["note"] = "未审核任务仅保存在原生 JSON 中，不生成训练格式"
                continue
            if task in coco:
                records = coco[task][subset]
                records["images"].append({"id": image_index, "file_name": image_name,
                                          "width": current["width"], "height": current["height"]})
                for shape in shapes:
                    records["annotations"].append(coco_record(shape, plan.project.names.index(shape["label"]) + 1,
                        image_index, len(records["annotations"]) + 1, current["width"], current["height"]))
            if task == "segment":
                for object_index, shape in enumerate(shapes, 1):
                    mask = instance_mask(shape, current["width"], current["height"])
                    mask_name = f"tasks/segment/masks{suffix}/{stem}/{object_index:04d}.png"
                    write_png(archive, mask_name, mask)
                    outputs["files"].append({"path": mask_name, "object_id": shape.get("id"), "label": shape["label"]})
            elif task == "semantic":
                mask = augmented_semantic_mask(task_document, plan.project.names, ignore_unlabelled=True)
                mask_name = f"tasks/semantic/masks{suffix}/{stem}.png"
                write_png(archive, mask_name, mask)
                outputs["files"].append({"path": mask_name})
            elif task == "ocr":
                entries = detection_entries(task_document)
                ocr_records[subset]["det"].append(image_name + "\t" + json.dumps(entries, ensure_ascii=False))
                with Image.open(io.BytesIO(archive.read(image_name))) as original, original.convert("RGB") as image:
                    for text_index, transcription, crop in recognition_samples(image, entries, augmentation):
                        crop_name = f"tasks/ocr/recognition{suffix}/{stem}_{text_index:04d}.png"
                        write_png(archive, crop_name, crop)
                        ocr_records[subset]["rec"].append(crop_name + "\t" + transcription)
                        outputs["files"].append({"path": crop_name})
        entry = {"id": row["id"], "photo_id": row["photo_id"], "image": image_name,
            "annotation": native_name, "sha256": current["image_sha256"], "status": current["status"],
            "revision": current["version"], "split": subset, "source_group": row.get("source_group"),
            "source_relative_path": item["relative"], "annotation_count": sum(
                output["annotation_count"] for output in task_outputs.values()), "tasks": task_outputs,
            "split_group": split_group(row, plan.split_config["unit"]) if plan.split_config else None}
        if augmentation:
            entry.update(source_id=augmentation["source_id"], source_revision=current["version"], augmentation=augmentation)
        elif row.get("augmentation_input_sha256"):
            entry["augmentation_input_sha256"] = row["augmentation_input_sha256"]
        record_entry(archive, entry, offset, source=item["path"] if not augmentation else None, document=current["document"])
        manifest["items"].append(entry)
        if progress:
            progress(image_index, len(plan.rows) + plan.augmented_images, row["photo_id"])
    for source in plan.augmentation_sources or ():
        if checkpoint:
            checkpoint()
        if not source["path"].is_file() or file_stamp(source["path"]) != source["stat"]:
            raise Problem("多图增强来源图片在导出期间发生变化，已中止导出", 409)
    for task, splits in coco.items():
        for subset, records in splits.items():
            write_json(archive, f"tasks/{task}/coco/{subset}.json", records)
    if "ocr" in tasks:
        for subset, records in ocr_records.items():
            for kind, lines in records.items():
                name = f"tasks/ocr/{kind}/{subset}.txt"
                content = "".join(line + "\n" for line in lines)
                archive.writestr(name, content)
                if archive.read(name).decode("utf-8") != content:
                    raise Problem("OCR 清单回读不一致", 422)
    write_json(archive, "classes.json", {"names": plan.project.names, "coco_id_offset": 1,
        "semantic": {"0": "background", **{str(index + 1): name for index, name in enumerate(plan.project.names)},
                     "255": "unknown_ignore"}})
    archive.writestr("classes.txt", "".join(name + "\n" for name in plan.project.names))
    archive.writestr("README.txt", "LabelPilot 同图多任务导出包\n"
        "原图仅存于 images；annotations 中的一图一 JSON 保留全部任务、原文、属性和独立审核状态。\n"
        "tasks 中仅生成已审核任务的 COCO、实例 PNG、语义 PNG 和 PaddleOCR 检测/识别清单。\n"
        "COCO file_name 与 OCR 清单路径均相对包根目录，OCR data_dir 设为包根目录。\n"
        "语义 0=背景、255=未知/忽略，前景按 classes.json；未画区域不自动当背景。\n"
        "未审核任务仍完整保存在原生 JSON，不视为负样本，也不进入训练格式。\n"
        "增强仅源自已审核训练原图，几何变换同步各层标注，OCR 识别裁剪恢复原图阅读方向。\n")
    if len(archive.namelist()) != len(set(archive.namelist())):
        raise Problem("多任务包文件路径冲突，已中止导出", 422)
    manifest["integrity_check"] = {"passed": True, "images_checked": len(manifest["items"]),
        "augmented_images_checked": plan.augmented_images, "annotations_checked": checked_annotations,
        "checks": ["image_sha256", "task_review_states", "native_json_readback", "coco_readback",
                   "mask_and_crop_pixel_readback", "ocr_text_readback", "unique_archive_paths"]}
    write_json(archive, "export_manifest.json", manifest)
    return manifest
