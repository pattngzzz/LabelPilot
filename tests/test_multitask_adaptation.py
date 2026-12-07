import io
import json
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from PIL import Image, ImageDraw

from labelpilot.export_jobs import ExportJobs
from labelpilot.exporting import export_project, preview_export
from labelpilot.inference import Inference, Jobs, model_class_names
from labelpilot.labprism import convert_annotation, decode_rle, import_project
from labelpilot.multitask_export import coco_record, instance_mask
from labelpilot.store import Problem, Store, digest
from labelpilot.sam3_worker import box_mask_candidates
from labelpilot.suggestions import AssistanceJobs, detection_prompts, generate_both_contours, load_contours, predict_contours, save_contours
from labelpilot.tasks import mask_shape, read_mask, semantic_mask
from test_multitask import complete, save_layer, shapes, workspace


def finish_export(store, project, destination, **options):
    jobs = ExportJobs(store)
    try:
        record = jobs.start(project.id, {"format": "multitask", "destination": str(destination), **options})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            record = jobs.get(project.id, record["id"])
            if record["status"] not in ("preparing", "writing", "finalizing"):
                break
            time.sleep(.01)
        assert record["status"] == "completed", record
        root = Path(record["result"]["directory"])
        return root, json.loads((root / "export_manifest.json").read_text(encoding="utf8")), record
    finally:
        jobs.shutdown()


def native_fixture(tmp_path, proposal=False):
    root = tmp_path / "dataset"
    images = root / "train" / "images"
    images.mkdir(parents=True)
    image = images / "frame.png"
    Image.new("RGB", (80, 60), "#718295").save(image)
    (root / "data.yaml").write_text("names:\n  0: part\n  1: gloved_hand\n  2: hand\n", encoding="utf8")
    binary = Image.new("L", (80, 60))
    binary.paste(255, (5, 8, 40, 38))
    binary.paste(0, (10, 15, 20, 25))
    instance = {"id": "object-1", "class_id": 0, "rle": coco_record(mask_shape(binary), 1, 1, 1, 80, 60)["segmentation"]}
    detection = {"id": "object-1", "class_id": 0, "class_name": "part", "xyxy_px": [5, 8, 40, 38]}
    pose = {"id": "hand-1", "gloved": True, "xyxy_px": [5, 5, 60, 55],
            "points": [[20, 20, 2]] + [[None, None, 0]] * 20}
    source = {"schema": "unified-lab-det-annotation/1", "source_sha256": digest(image), "width": 80, "height": 60,
        "source_group": "camera-one", "review_status": "user_approved", "training_eligible": False,
        "boxes": [detection], "ignore_regions": [{"xyxy_px": [50, 5, 60, 10]}],
        "task_layers": {"instance_segmentation": {"instances": [instance]},
                        "hand_pose": {"hands": [pose]},
                        "semantic_segmentation": {"regions": [instance], "unlabelled_pixels": "ignore"}},
        "ocr": {"regions": [{"xyxy_px": [5, 40, 50, 55], "text": "00061", "normalized_reading": "0.0061 g",
                             "transcription_complete": False}]}}
    if proposal:
        source.update(schema="lab-multitask-model-proposals/1", object_detection={"objects": [source.pop("boxes")[0]]},
                      **source.pop("task_layers"))
    path = root / "train" / "annotations" / "frame.json"
    path.parent.mkdir()
    path.write_text(json.dumps(source), encoding="utf8")
    return root, path, image, binary


@pytest.mark.parametrize("proposal", [False, True])
def test_labprism_import_preserves_pixels_provenance_and_demotes_review(tmp_path, proposal):
    root, source, image, binary = native_fixture(tmp_path, proposal)
    before = {path: path.read_bytes() for path in (source, image, root / "data.yaml")}
    store = Store(tmp_path / "tool")
    summary = import_project(store, {"name": "Imported", "image_root": str(root)})
    project = store.project(summary["id"])
    current = store.detail(project.id, project.items[0]["id"])
    assert len(project.items) == 1 and project.items[0]["source_group"] == "camera-one"
    tasks = current["document"]["tasks"]
    assert all(layer["status"] == "imported" for layer in tasks.values())
    assert all(layer["document"]["labelpilot"]["human_reviewed"] is False for layer in tasks.values())
    assert tasks["ocr"]["document"]["shapes"][0]["text_raw"] == "00061"
    assert tasks["ocr"]["document"]["shapes"][0]["readability"] == "partial"
    hand = tasks["hand_pose"]["document"]["shapes"][0]
    assert hand["label"] == "gloved_hand" and hand["keypoints"][1] == [0, 0, 0]
    restored = instance_mask(tasks["segment"]["document"]["shapes"][0], 80, 60)
    assert restored.tobytes() == binary.tobytes()
    assert current["document"]["labprism"]["source"]["ignore_regions"]
    assert all(path.read_bytes() == data for path, data in before.items())
    with pytest.raises(Problem, match="所有启用任务"):
        preview_export(store, project.id, {})
    assert preview_export(store, project.id, {"reviewed_only": False})["unreviewed"] == 1


def test_import_hash_mismatch_does_not_register_project(tmp_path):
    root, source, image, binary = native_fixture(tmp_path)
    image.write_bytes(image.read_bytes() + b"modified")
    store = Store(tmp_path / "tool")
    with pytest.raises(Problem, match="SHA-256"):
        import_project(store, {"image_root": str(root)})
    assert store.configs == []
    assert not (store.data / "imports").exists()


def test_mask_coco_preserves_holes_and_augmentations_share_five_layers(workspace):
    store, project, item = workspace
    complete(workspace)
    binary = Image.new("L", (80, 60))
    binary.paste(255, (5, 8, 40, 38))
    binary.paste(0, (10, 15, 20, 25))
    save_layer(store, project, item, "segment", objects=[{"label": "part", **mask_shape(binary)}])
    save_layer(store, project, item, "semantic", objects=[{"label": "part", "shape_type": "brush",
        "radius": 3, "points": [[12, 12], [25, 16]]}])
    before = store.detail(project.id, item)
    result = export_project(store, project.id, {"split": {"train": 100, "val": 0, "test": 0},
        "augmentation": {"preset": "all", "copies": 1, "seed": 42}})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["original_images"] == 1 and manifest["augmented_images"] == 8
        assert manifest["split_counts"] == {"train": 9, "val": 0, "test": 0}
        assert set(manifest["augmentation"]["presets"]) == {
            "ocr_gentle", "ocr_lighting", "ocr_quality", "horizontal", "rotation", "mosaic", "stitch", "fold"}
        coco = json.loads(archive.read("tasks/segment/coco/train.json"))
        semantic_source = semantic_mask(before["document"]["tasks"]["semantic"]["document"]["shapes"], project.names, 80, 60)
        for image_index, entry in enumerate(manifest["items"], 1):
            native = json.loads(archive.read(entry["annotation"]))
            size = (native["imageWidth"], native["imageHeight"])
            with Image.open(io.BytesIO(archive.read(entry["image"]))) as image:
                assert image.size == size
            assert all((layer["document"]["imageWidth"], layer["document"]["imageHeight"]) == size
                       for layer in native["tasks"].values())
            provenance = entry.get("augmentation", {})
            preset, ops = provenance.get("preset"), provenance.get("operations", {})
            expected_masks = [binary]
            expected_semantic = semantic_source.point(lambda value: value or 255)
            expected_point = [20, 20, 2]
            if preset == "horizontal":
                expected_masks = [binary.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
                expected_semantic = expected_semantic.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                expected_point = [60, 20, 2]
            elif preset == "rotation":
                angle = ops["rotation_degrees"]
                transpose = getattr(Image.Transpose, f"ROTATE_{angle}")
                expected_masks = [binary.transpose(transpose)]
                expected_semantic = expected_semantic.transpose(transpose)
                expected_point = {90: [20, 60, 2], 180: [60, 40, 2], 270: [40, 20, 2]}[angle]
            elif preset in ("mosaic", "stitch"):
                expected_masks = []
                expected_semantic = Image.new("L", size, 255)
                for placement in ops["placements"]:
                    x, y, width, height = placement["box"]
                    expected = Image.new("L", size)
                    expected.paste(binary.resize((width, height), Image.Resampling.NEAREST), (x, y))
                    expected_masks.append(expected)
                    expected_semantic.paste(semantic_source.resize((width, height), Image.Resampling.NEAREST)
                                            .point(lambda value: value or 255), (x, y))
                sx, _, x, _, sy, y = ops["placements"][0]["matrix"]
                expected_point = [20 * sx + x, 20 * sy + y, 2]
            elif preset == "fold":
                fold = Image.new("L", size)
                outline = [tuple(point) for point in ops["occlusion"]["triangle"]]
                draw = ImageDraw.Draw(fold)
                draw.polygon(outline, fill=255)
                draw.line(outline[1:], fill=255, width=ops["occlusion"]["crease"])
                expected = binary.copy()
                expected.paste(0, mask=fold)
                expected_masks = [expected]
                expected_semantic.paste(255, mask=fold)
                if fold.getpixel((20, 20)):
                    expected_point[2] = 1
            if entry["status"] == "augmented":
                assert native["checked"] is False
                assert all(layer["status"] == "draft" for layer in native["tasks"].values())
            assert all(output["training_eligible"] for output in entry["tasks"].values())
            poses = native["tasks"]["hand_pose"]["document"]["shapes"]
            assert poses[0]["keypoints"][0] == expected_point and poses[0]["keypoints"][2] == [0, 0, 0]
            annotations = [value for value in coco["annotations"] if value["image_id"] == image_index]
            assert len(annotations) == len(expected_masks)
            for annotation, file, expected in zip(annotations, entry["tasks"]["segment"]["files"], expected_masks):
                assert decode_rle(annotation["segmentation"], size).tobytes() == expected.tobytes()
                with Image.open(io.BytesIO(archive.read(file["path"]))) as decoded:
                    assert decoded.tobytes() == expected.tobytes()
            with Image.open(io.BytesIO(archive.read(entry["tasks"]["semantic"]["files"][0]["path"]))) as decoded:
                assert decoded.tobytes() == expected_semantic.tobytes(), (preset, ops)
    assert store.detail(project.id, item) == before


def test_multitask_incremental_skips_updates_and_rebuilds_aggregates(workspace, tmp_path):
    store, project, item = workspace
    complete(workspace)
    split = {"train": 100, "val": 0, "test": 0}
    options = {"split": split, "augmentation": {"preset": "ocr_gentle", "copies": 1}}
    root, manifest, _ = finish_export(store, project, tmp_path, **options)
    before = {name: digest(root / name) for entry in manifest["items"] for name in entry["files"]}
    root, merged, record = finish_export(store, project, root, incremental=True, **options)
    assert record["result"]["incremental"]["skipped"] == 1
    assert all(digest(root / name) == checksum for name, checksum in before.items())
    revised = shapes("ocr")
    revised[0].update(text_raw="", readability="unreadable")
    save_layer(store, project, item, "ocr", objects=revised)
    root, merged, record = finish_export(store, project, root, incremental=True, **options)
    assert record["result"]["incremental"]["updated"] == 1
    assert merged["original_images"] == 1 and merged["augmented_images"] == 1
    assert len(json.loads((root / "tasks/detect/coco/train.json").read_bytes())["images"]) == 2
    assert (root / "tasks/ocr/rec/train.txt").read_bytes() == b""
    assert not list((root / "tasks/ocr/recognition/train").glob("*.png"))
    root, merged, record = finish_export(store, project, root, incremental=True,
        split=split, update_augmentation=True, augmentation={"preset": "ocr_lighting", "copies": 2})
    assert merged["original_images"] == 1 and merged["augmented_images"] == 2
    assert not list((root / "images/train").glob("*ocr_gentle*"))


def test_multitask_incremental_upgrades_old_three_schemes_and_rebuilds_composite_sources(workspace, tmp_path):
    store, project, item = workspace
    complete(workspace)
    Image.new("RGB", (80, 60), "white").save(project.root / "other.png")
    store.rescan(project.id)
    project = store.project(project.id)
    other = next(row["id"] for row in project.items if row["id"] != item)
    complete((store, project, other))
    split = {"train": 100, "val": 0, "test": 0}
    old = {"preset": "all", "presets": ["ocr_gentle", "ocr_lighting", "ocr_quality"]}
    root, initial, _ = finish_export(store, project, tmp_path, split=split, augmentation=old)
    _, preserved, record = finish_export(store, project, root, incremental=True, split=split,
                                          augmentation={"preset": "all"})
    assert record["result"]["incremental"]["skipped"] == 2
    assert preserved["augmentation"] == initial["augmentation"]
    _, upgraded, _ = finish_export(store, project, root, incremental=True, update_augmentation=True,
                                    split=split, augmentation={"preset": "all"})
    assert upgraded["augmented_images"] == 16
    source_ids = {row["id"] for row in project.items}
    for entry in upgraded["items"]:
        provenance = entry.get("augmentation", {})
        if provenance.get("preset") in ("mosaic", "stitch"):
            assert {source["id"] for source in provenance["sources"]} == source_ids
    _, _, record = finish_export(store, project, root, incremental=True, split=split)
    assert record["result"]["incremental"]["skipped"] == 2
    revised = shapes("ocr")
    revised[0]["text_raw"] = "updated text"
    save_layer(store, project, other, "ocr", objects=revised)
    _, rebuilt, record = finish_export(store, project, root, incremental=True, split=split)
    assert record["result"]["incremental"]["updated"] == 2
    assert rebuilt["augmented_images"] == 16
    assert "updated text" in (root / "tasks/ocr/rec/train.txt").read_text(encoding="utf8")


@pytest.mark.parametrize("task, format_name", [("hand_pose", "yolo"), ("semantic", "mask")])
def test_single_layer_accepts_all_eight_augmentations(workspace, task, format_name):
    store, project, item = workspace
    save_layer(store, project, item, task)
    output = export_project(store, project.id, {"export_task": task, "format": format_name,
        "split": {"train": 100, "val": 0, "test": 0}, "augmentation": {"preset": "all"}})
    assert output["integrity_check"]["passed"] and output["augmented_images"] == 8
    with zipfile.ZipFile(store.home / "exports" / output["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["task_type"] == task and manifest["split_counts"]["train"] == 9


def test_multitask_incremental_refuses_corrupt_aggregate(workspace, tmp_path):
    store, project, item = workspace
    complete(workspace)
    root, manifest, record = finish_export(store, project, tmp_path)
    (root / "tasks/detect/coco/unassigned.json").write_text("{}", encoding="utf8")
    with pytest.raises(Problem, match="汇总被修改"):
        preview_export(store, project.id, {"destination": str(root), "incremental": True})


def test_incremental_addition_retains_prior_batch_and_all_task_aggregates(workspace, tmp_path):
    store, project, item = workspace
    complete(workspace)
    project.item(item)["batch"] = "first"
    root, baseline, record = finish_export(store, project, tmp_path, split={"train": 100, "val": 0, "test": 0})
    old_image = root / baseline["items"][0]["image"]
    old_stamp = old_image.stat().st_mtime_ns
    Image.new("RGB", (80, 60), "#aabbcc").save(project.root / "second.png")
    store.rescan(project.id)
    project = store.project(project.id)
    second = next(candidate for candidate in project.items if candidate["photo_id"] == "second")
    second["batch"] = "second"
    complete((store, project, second["id"]))
    root, merged, record = finish_export(store, project, root, incremental=True, batch="second",
                                         split={"train": 20, "val": 80, "test": 0})
    assert record["result"]["incremental"]["added"] == 1
    assert old_image.stat().st_mtime_ns == old_stamp
    assert merged["original_images"] == 2 and merged["source_split_counts"] == {"train": 1, "val": 1, "test": 0}
    for task in ("detect", "segment", "hand_pose"):
        for subset in ("train", "val"):
            records = json.loads((root / f"tasks/{task}/coco/{subset}.json").read_bytes())
            assert len(records["images"]) == 1 and len(records["annotations"]) == 1
    assert len((root / "tasks/ocr/rec/train.txt").read_text(encoding="utf8").splitlines()) == 1
    assert len((root / "tasks/ocr/rec/val.txt").read_text(encoding="utf8").splitlines()) == 1


def test_incremental_publish_rolls_back_on_cancellation(workspace, tmp_path, monkeypatch):
    from labelpilot.multitask_incremental import MultitaskIncremental

    store, project, item = workspace
    complete(workspace)
    root, baseline, record = finish_export(store, project, tmp_path)
    files_before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    save_layer(store, project, item, "ocr", objects=[{**shapes("ocr")[0], "text_raw": "changed"}])
    original = MultitaskIncremental.publish

    def publish(state, dataset, checkpoint):
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise Problem("injected cancellation", 409)
        return original(state, dataset, cancel)

    monkeypatch.setattr(MultitaskIncremental, "publish", publish)
    jobs = ExportJobs(store)
    try:
        job = jobs.start(project.id, {"destination": str(root), "incremental": True})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = jobs.get(project.id, job["id"])
            if job["status"] not in ("preparing", "writing", "finalizing"):
                break
            time.sleep(.01)
        assert job["status"] == "failed" and "injected cancellation" in job["error"]
    finally:
        jobs.shutdown()
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == files_before


def test_ocr_inference_is_task_scoped_and_uses_text_label(workspace):
    store, project, item = workspace
    inference = Inference(store)
    inference.ocr_runtime.predict = lambda *args, **kwargs: ([{"points": [[5, 5], [40, 5], [40, 20], [5, 20]],
        "text": "001.20", "score": .9}], {"device": "cpu"})
    result = inference.predict(project.id, item, {"active_task": "ocr"})
    assert result["active_task"] == "ocr" and result["shapes"][0]["label"] == "text"
    assert result["shapes"][0]["text_raw"] == "001.20"
    assert result["base_version"] == 0
    assert model_class_names({0: "hand"}, project.names, allow_subset=True) == ["hand"]
    with pytest.raises(Problem):
        model_class_names({0: "unknown"}, project.names, allow_subset=True)


def test_batch_prediction_appends_to_ocr_draft_and_protects_reviewed_layers(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect")
    save_layer(store, project, item, "ocr", status="draft")
    before = store.detail(project.id, item)["document"]["tasks"]
    duplicate = {**shapes("ocr")[0], "text_raw": "model misread"}
    addition = {**duplicate, "text_raw": "new text", "points": [[10, 38], [60, 56]]}
    inference = SimpleNamespace(exclusive=threading.Event(), predict=lambda *args, **kwargs: {
        "shapes": [duplicate, addition], "provenance": {"engine": "test"}})
    jobs = Jobs(store, inference)
    record = jobs.start(project.id, {"active_task": "ocr"})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and jobs.lookup(project.id, record["id"])["status"] in ("queued", "running"):
        time.sleep(.01)
    record = jobs.lookup(project.id, record["id"])
    assert record["status"] == "completed" and record["done"] == 1, record
    layers = store.detail(project.id, item)["document"]["tasks"]
    assert {task: layer for task, layer in layers.items() if task != "ocr"} == {
        task: layer for task, layer in before.items() if task != "ocr"}
    assert layers["ocr"]["status"] == "predicted"
    objects = layers["ocr"]["document"]["shapes"]
    assert objects[0] == before["ocr"]["document"]["shapes"][0]
    assert [shape["text_raw"] for shape in objects] == [objects[0]["text_raw"], "new text"]
    save_layer(store, project, item, "ocr", objects=objects)
    with pytest.raises(Problem, match="没有可预标注"):
        jobs.start(project.id, {"active_task": "ocr"})
    with pytest.raises(Problem, match="没有可预标注"):
        jobs.start(project.id, {"active_task": "detect"})
    current = store.detail(project.id, item)
    assert current["status"] != "reviewed"
    with pytest.raises(Problem, match="已审核"):
        store.save(project.id, item, {**current, "active_task": "detect", "status": "predicted",
                   "expected_version": current["version"],
                   "document": current["document"]["tasks"]["detect"]["document"]}, predicted=True)


def test_batch_semantic_prediction_respects_existing_pixels(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "semantic", status="draft")
    mask = Image.new("L", (80, 60))
    mask.paste(255, (10, 12, 65, 48))
    prediction = {"shapes": [{"label": "hand", **mask_shape(mask)}], "provenance": {"engine": "test"}}
    jobs = Jobs(store, SimpleNamespace(exclusive=threading.Event(), predict=lambda *args: prediction))
    record = jobs.start(project.id, {"active_task": "semantic"})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and jobs.lookup(project.id, record["id"])["status"] in ("queued", "running"):
        time.sleep(.01)
    assert jobs.lookup(project.id, record["id"])["status"] == "completed"
    layer = store.detail(project.id, item)["document"]["tasks"]["semantic"]
    rendered = semantic_mask(layer["document"]["shapes"], project.names, 80, 60)
    assert rendered.getpixel((20, 20)) == project.names.index("part") + 1
    assert rendered.getpixel((55, 42)) == project.names.index("hand") + 1


def test_mediapipe_hand_batch_uses_task_model_and_preserves_reviewed_layers(workspace, tmp_path, monkeypatch):
    from labelpilot.hand_landmarker import hand_candidates

    store, project, item = workspace
    save_layer(store, project, item, "detect")
    before = store.detail(project.id, item)["document"]["tasks"]["detect"]
    path = tmp_path / "hand_landmarker.task"
    path.write_bytes(b"test checkpoint")
    store.update_model(project.id, str(path), active_task="hand_pose")
    inference = Inference(store)
    landmarks = [SimpleNamespace(x=.2 + index * .01, y=.5) for index in range(20)]
    landmarks.append(SimpleNamespace(x=1.05, y=.5))

    def detect(selected, image, confidence):
        assert selected == path and confidence == .25
        inference.hand_runtime.sha256 = "a" * 64
        return hand_candidates([landmarks], image.width, image.height)

    monkeypatch.setattr(inference.hand_runtime, "predict", detect)
    result = inference.predict(project.id, item, {"active_task": "hand_pose"})
    assert result["shapes"][0]["keypoints"][-1] == [0, 0, 0]
    assert result["provenance"]["engine"] == "MediaPipe Hand Landmarker"
    assert result["provenance"]["human_reviewed"] is False
    jobs = Jobs(store, inference)
    record = jobs.start(project.id, {"active_task": "hand_pose"})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and jobs.lookup(project.id, record["id"])["status"] in ("queued", "running"):
        time.sleep(.01)
    record = jobs.lookup(project.id, record["id"])
    assert record["status"] == "completed" and record["done"] == 1, record
    layers = store.detail(project.id, item)["document"]["tasks"]
    assert layers["detect"] == before
    assert layers["hand_pose"]["status"] == "predicted"
    assert len(layers["hand_pose"]["document"]["shapes"][0]["keypoints"]) == 21


def test_sam3_contours_are_scoped_to_task_and_candidate_cache(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "segment", objects=shapes("detect"), status="draft")
    sam3 = SimpleNamespace(config=lambda: {"backend": "onnx"}, predict=lambda path, options, **kwargs: {
        "width": 80, "height": 60, "candidates": [{"source_index": 0, "score": .95,
            "points": [[5, 8], [40, 8], [40, 38], [5, 38]]}]})
    before = store.detail(project.id, item)
    result = predict_contours(store, sam3, project.id, item, {"active_task": "segment"})
    save_contours(store, project.id, item, result)
    assert load_contours(store, project.id, item, active_task="segment")["candidates"]
    assert load_contours(store, project.id, item, active_task="detect") == {"candidates": [], "stale": False}
    assert store.detail(project.id, item) == before


def test_derive_semantic_prioritizes_contained_parts_and_ignores_other_overlaps(workspace):
    from fastapi.testclient import TestClient

    from labelpilot.server import create_app

    store, project, item = workspace
    pixels = Image.new("L", (80, 60), 0)
    pixels.paste(255, (5, 5, 40, 35))
    pixels.paste(0, (10, 10, 15, 15))

    def rectangle(label, left, top, right, bottom):
        return {"label": label, "shape_type": "polygon",
                "points": [[left, top], [right, top], [right, bottom], [left, bottom]]}

    small_part = Image.new("L", (80, 60), 0)
    small_part.paste(255, (20, 12, 27, 16))
    small_part.putpixel((20, 11), 255)
    small_part.putpixel((23, 13), 0)
    pixels.putpixel((20, 11), 0)
    save_layer(store, project, item, "segment", status="draft", objects=[
        {**mask_shape(pixels), "label": "part"}, rectangle("part", 25, 20, 52, 45),
        {**mask_shape(small_part), "label": "hand"},
        rectangle("hand", 35, 18, 60, 33), rectangle("text", 38, 21, 64, 30),
    ])
    url = f"/api/projects/{project.id}/items/{item}"
    with TestClient(create_app(store.home)) as client:
        client.headers.update({"X-LabelPilot-Token": client.app.state.token, "Origin": "http://testserver"})
        current = client.get(url).json()
        payload = {key: current[key] for key in ("version", "image_sha256", "source_fingerprint")}
        assert client.post(url + "/semantic-from-instances", json={**payload, "shapes": []}).status_code == 422
        document = current["document"]["tasks"]["segment"]["document"]
        response = client.put(url, json={**current, "document": document, "active_task": "segment", "status": "reviewed",
                                       "expected_version": current["version"]})
        assert response.status_code == 200
        current = client.get(url).json()
        payload = {key: current[key] for key in ("version", "image_sha256", "source_fingerprint")}
        existing = [rectangle("text", 6, 6, 8, 8)]
        response = client.post(url + "/semantic-from-instances", json={**payload, "shapes": existing})
        assert response.status_code == 200
        preview = response.json()
        generated = preview["shapes"]
        conflict = instance_mask(preview["conflicts"], 80, 60)
        assert preview["conflict_pixels"] == conflict.histogram()[255]
        assert conflict.getpixel((37, 22)) == conflict.getpixel((43, 22)) == 255
        assert {shape["instance_source"]["revision"] for shape in generated} == {current["version"]}
        part = instance_mask(next(shape for shape in generated if shape["label"] == "part"), 80, 60)
        assert part.getpixel((12, 12)) == 0
        assert part.getpixel((7, 7)) == 0
        assert part.getpixel((22, 13)) == 0 and part.getpixel((23, 13)) == 255
        hand = instance_mask(next(shape for shape in generated if shape["label"] == "hand"), 80, 60)
        assert hand.crop((20, 11, 27, 16)).tobytes() == small_part.crop((20, 11, 27, 16)).tobytes()
        assert part.getpixel((30, 25)) == part.getpixel((45, 37)) == 255
        assert client.get(url).json()["document"] == current["document"]

        semantic = {**current["document"]["tasks"]["semantic"]["document"], "shapes": existing + generated}
        response = client.put(url, json={**current, "expected_version": current["version"], "active_task": "semantic",
                                       "status": "reviewed", "document": semantic})
        assert response.status_code == 200
        assert response.json()["document"]["tasks"]["segment"] == current["document"]["tasks"]["segment"]
        stale = client.post(url + "/semantic-from-instances", json={**payload, "shapes": []})
        assert stale.status_code == 409
        assert client.post(url + "/semantic-from-instances", json={
            **payload, "version": response.json()["version"], "shapes": [],
        }).status_code == 409

    exported = export_project(store, project.id, {"export_task": "semantic", "format": "mask"})
    with zipfile.ZipFile(store.home / "exports" / exported["filename"]) as archive:
        path = next(name for name in archive.namelist() if name.startswith("masks/") and name.endswith(".png"))
        with Image.open(io.BytesIO(archive.read(path))) as result:
            assert result.getpixel((7, 7)) == project.names.index("text") + 1
            assert result.getpixel((30, 25)) == project.names.index("part") + 1
            assert result.getpixel((22, 13)) == project.names.index("hand") + 1
            assert result.getpixel((12, 12)) == result.getpixel((43, 22)) == 255


@pytest.mark.parametrize("status", ["", "draft"])
def test_sam3_batch_limit_counts_only_unreviewed_current_layer(workspace, status):
    from test_assistance import wait_job

    store, project, item = workspace
    Image.new("RGB", (80, 60), "white").save(project.root / "00-reviewed.png")
    store.rescan(project.id)
    project = store.project(project.id)
    reviewed = project.items[0]["id"]
    assert reviewed != item
    save_layer(store, project, reviewed, "detect")
    save_layer(store, project, reviewed, "segment")
    save_layer(store, project, item, "detect")
    save_layer(store, project, item, "segment", status="draft")
    before = {identity: store.detail(project.id, identity) for identity in (reviewed, item)}
    assert before[reviewed]["status"] == "draft"
    jobs = Jobs(store, Inference(store))
    calls = []

    def predict(path, options, **kwargs):
        calls.append(Path(path).stem)
        return {"width": 80, "height": 60, "candidates": [{"source_index": 0, "score": .95,
                "points": [[5, 8], [40, 8], [40, 38], [5, 38]]}]}

    sam3 = SimpleNamespace(config=lambda: {"backend": "onnx"}, predict=predict, slot_reserved=False)
    service = AssistanceJobs(store, jobs, sam3)
    job = wait_job(jobs, service.start(project.id, {"active_task": "segment", "limit": 1, "status": status}))
    assert job["done"] == 1 and job["candidates"] == 1 and job["inference_seconds"] > 0
    assert calls == ["frame"]
    assert load_contours(store, project.id, item, active_task="segment")["candidates"]
    assert not load_contours(store, project.id, reviewed, active_task="segment")["candidates"]
    assert {identity: store.detail(project.id, identity) for identity in (reviewed, item)} == before


def test_joint_batch_reuses_existing_instance_candidate_and_saves_semantic(workspace):
    from test_assistance import wait_job

    store, project, item = workspace
    save_layer(store, project, item, "detect")
    options = {"active_task": "segment", "limit": 1}
    jobs = Jobs(store, Inference(store))
    calls = []
    mask = Image.new("L", (80, 60))
    mask.paste(255, (5, 8, 40, 38))

    def predict(path, settings, **kwargs):
        semantic = settings["targets"][0].get("semantic", False)
        calls.append(semantic)
        shape = mask_shape(mask) if semantic else shapes("segment")[0]
        return {"width": 80, "height": 60, "candidates": [{**shape, "source_index": 0, "score": .95}]}

    sam3 = SimpleNamespace(config=lambda: {"backend": "onnx"}, predict=predict, slot_reserved=False)
    service = AssistanceJobs(store, jobs, sam3)
    assert wait_job(jobs, service.start(project.id, options))["task_results"]["segment"]["candidates"] == 1
    save_layer(store, project, item, "ocr", status="draft")
    before = store.detail(project.id, item)
    combined = wait_job(jobs, service.start(project.id, {**options, "both": True}))
    assert combined["done"] == 1 and combined["failed"] == 0 and calls == [False, True]
    assert combined["task_results"]["segment"]["images"] == 0
    assert combined["task_results"]["semantic"]["candidates"] == 1
    assert store.detail(project.id, item) == before
    assert len(load_contours(store, project.id, item, active_task="segment")["candidates"]) == 1
    assert load_contours(store, project.id, item, active_task="semantic")["candidates"][0]["shape_type"] == "mask"
    save_layer(store, project, item, "segment")
    assert load_contours(store, project.id, item, active_task="semantic")["candidates"][0]["shape_type"] == "mask"
    combined = wait_job(jobs, service.start(project.id, {**options, "both": True, "regenerate": True}))
    assert combined["task_results"]["segment"]["images"] == 0 and calls == [False, True, True]


def test_segmentation_reuses_detection_and_merges_only_in_box_class_pixels(workspace):
    store, project, item = workspace
    first = {"label": "part", "shape_type": "rectangle", "points": [[5, 8], [20, 25]]}
    second = {"label": "part", "shape_type": "rectangle", "points": [[45, 20], [66, 45]]}
    other = {"label": "hand", "shape_type": "rectangle", "points": [[22, 40], [33, 55]]}
    save_layer(store, project, item, "detect", objects=[first, second, other])
    before = store.detail(project.id, item)
    assert detection_prompts(store, project.id, item, "segment") == {"version": before["version"], "targets": [
        {"label": "part", "box": [5, 8, 20, 25], "count": 1},
        {"label": "part", "box": [45, 20, 66, 45], "count": 1},
        {"label": "hand", "box": [22, 40, 33, 55], "count": 1},
    ]}
    assert detection_prompts(store, project.id, item, "semantic")["targets"] == [
        {"label": "part", "box": [5, 8, 66, 45], "count": 2},
        {"label": "hand", "box": [22, 40, 33, 55], "count": 1},
    ]
    calls = []

    def predict(path, options, **kwargs):
        calls.append(options["targets"])
        candidates = []
        for target in options["targets"]:
            left, top, right, bottom = target["box"]
            if target.get("semantic"):
                masks = np.zeros((3, 60, 80), dtype=bool)
                masks[0, :14, :13] = True
                masks[1, 24:55, 50:75] = True
                masks[2, 15:23, 25:44] = True
                result = box_mask_candidates(masks, [.9, .8, .1], 80, 60, .35, target)
            else:
                result = {"candidates": [{"points": [[left, top], [right, top], [right, bottom], [left, bottom]], "score": .9}]}
            candidates.extend({**candidate, "source_index": target["source_index"]} for candidate in result["candidates"])
        return {"width": 80, "height": 60, "candidates": candidates}

    sam3 = SimpleNamespace(config=lambda: {"backend": "onnx"}, predict=predict, slot_reserved=False)
    instances = predict_contours(store, sam3, project.id, item, {"active_task": "segment", "label": "part", "all_labels": False})
    save_contours(store, project.id, item, instances)
    assert len(calls[-1]) == 2
    assert [candidate["source_task"] for candidate in instances["candidates"]] == ["detect", "detect"]

    jobs = Jobs(store, Inference(store))
    record = AssistanceJobs(store, jobs, sam3).start(project.id, {"active_task": "semantic", "label": "part", "all_labels": False})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and jobs.lookup(project.id, record["id"])["status"] in ("queued", "running"):
        time.sleep(.01)
    record = jobs.lookup(project.id, record["id"])
    assert record["status"] == "completed" and record["done"] == 1, record
    assert len(calls[-1]) == 1 and calls[-1][0]["box"] == [5, 8, 66, 45]
    semantic = load_contours(store, project.id, item, active_task="semantic")
    candidate, = semantic["candidates"]
    assert candidate["points"] == [[5, 8], [66, 45]]
    assert len(candidate["sources"]) == 2
    pixels = read_mask(candidate)
    assert pixels.getpixel((1, 1)) == pixels.getpixel((45, 19)) == 255
    assert pixels.getpixel((25, 17)) == 0
    assert load_contours(store, project.id, item, active_task="segment") == instances
    assert store.detail(project.id, item) == before


def test_semantic_rectangles_are_prompt_drafts_and_can_override_detection(workspace):
    store, project, item = workspace
    prompt = {"label": "part", "shape_type": "rectangle", "points": [[10, 12], [45, 38]]}
    save_layer(store, project, item, "detect")
    save_layer(store, project, item, "semantic", objects=[prompt], status="draft")
    with pytest.raises(Problem, match="提示框"):
        save_layer(store, project, item, "semantic", objects=[prompt])
    assert semantic_mask([prompt], project.names, 80, 60).getbbox() is None

    def predict(path, options):
        assert options["targets"] == [{"source_index": 0, "box": [10, 12, 45, 38], "prompt": "part", "semantic": True}]
        return {"width": 80, "height": 60, "candidates": []}

    sam3 = SimpleNamespace(config=lambda: {}, predict=predict)
    result = predict_contours(store, sam3, project.id, item, {"active_task": "semantic", "box_source": "current"})
    assert result["unmatched"] == 1


def test_detection_prompt_preview_leaves_manual_only_rectangles_in_their_task(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "segment", objects=shapes("detect"), status="draft")
    assert detection_prompts(store, project.id, item, "segment")["targets"] == []


def test_generate_both_segmentation_layers_in_one_request_and_scope_cached_candidates(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect", objects=shapes("detect"))
    calls = []

    def predict(path, options, **kwargs):
        targets = options["targets"]
        calls.append(targets)
        candidates = []
        for target in targets:
            left, top, right, bottom = map(round, target["box"])
            if target.get("semantic"):
                pixels = np.zeros((60, 80), dtype=np.uint8)
                pixels[top + 1:bottom - 1, left + 1:right - 1] = 255
                generated = mask_shape(Image.fromarray(pixels))
                candidates.append({**generated, "source_index": target["source_index"], "score": .9})
            else:
                candidates.append({"points": [[left, top], [right, top], [right, bottom], [left, bottom]],
                                   "source_index": target["source_index"], "score": .9})
        return {"width":80, "height":60, "candidates":candidates}

    sam3 = SimpleNamespace(config=lambda: {"backend":"onnx"}, predict=predict)
    version = store.detail(project.id, item)["version"]
    result = generate_both_contours(store, sam3, project.id, item, {"expected_version":version})
    assert set(result["tasks"]) == {"segment", "semantic"}
    assert result["tasks"]["segment"]["candidate_count"] == 1
    assert result["tasks"]["semantic"]["candidate_count"] == 1
    assert calls[0][0].get("semantic") is None
    assert calls[1][0]["semantic"] is True
    assert load_contours(store, project.id, item, active_task="segment", joint_only=True)["candidates"]
    assert load_contours(store, project.id, item, active_task="semantic", joint_only=True)["candidates"]

    save_layer(store, project, item, "segment", objects=shapes("segment"), status="draft")
    current = store.detail(project.id, item)
    assert current["version"] > version
    assert load_contours(store, project.id, item, active_task="segment", joint_only=True)["stale"] is True
    semantic = load_contours(store, project.id, item, active_task="semantic", joint_only=True)
    assert semantic["candidates"] and semantic["base_version"] == current["version"]
    assert semantic["candidates"][0]["sources"][0]["shape"]["label"] == "part"
    assert load_contours(store, project.id, item, active_task="segment")["stale"] is True
    save_layer(store, project, item, "semantic", objects=shapes("segment"), status="draft")
    assert load_contours(store, project.id, item, active_task="semantic", joint_only=True)["stale"] is True


def test_bundle_rejects_unknown_augmentation(workspace):
    store, project, item = workspace
    complete(workspace)
    with pytest.raises(Problem, match="增强方案"):
        preview_export(store, project.id, {"split": {"train": 100, "val": 0, "test": 0},
                                           "augmentation": {"preset": "stitching"}})


def test_original_partial_coverage_requires_explicit_review_and_keeps_split(tmp_path):
    root, source, image, binary = native_fixture(tmp_path)
    store = Store(tmp_path / "tool")
    project = store.project(import_project(store, {"image_root": str(root)})["id"])
    item = project.items[0]["id"]
    with pytest.raises(Problem, match="补齐当前任务"):
        save_layer(store, project, item, "detect")
    current = store.detail(project.id, item)
    document = current["document"]["tasks"]["detect"]["document"]
    store.save(project.id, item, {**current, "document": document, "active_task": "detect", "status": "reviewed",
        "expected_version": 0, "confirmed_source_coverage": True})
    preview = preview_export(store, project.id, {"reviewed_only": False,
        "split": {"train": 80, "val": 10, "test": 10, "unit": "source_group"}})
    assert preview["source_split_preserved"]
    assert preview["split_counts"] == {"train": 1, "val": 0, "test": 0}


def test_proposal_ocr_variants_preserve_raw_not_normalized_text(tmp_path):
    root, source, image, binary = native_fixture(tmp_path, True)
    data = json.loads(source.read_bytes())
    data["ocr"] = {"observations": [{"instrument_proposal_id": "object-1", "candidates": [{"normalized_text": "0.0061 g"}],
        "raw_lines": [{"quad": [[5, 40], [50, 40], [50, 55], [5, 55]], "raw_text": "00061", "variant": 1}]}]}
    source.write_text(json.dumps(data), encoding="utf8")
    document, checksum, size = convert_annotation(root, source, image, ["part", "gloved_hand", "hand"])
    layer = document["tasks"]["ocr"]["document"]
    assert layer["shapes"][0]["text_raw"] == "00061"
    assert layer["shapes"][0]["attributes"]["source"]["variant"] == 1
    assert layer["labprism"]["review_requires_completion"]


@pytest.mark.parametrize("format_name", ["coco", "labelme"])
def test_imported_instance_layer_exports_original_formats_without_losing_holes(tmp_path, format_name):
    root, source, image, binary = native_fixture(tmp_path)
    store = Store(tmp_path / "tool")
    project = store.project(import_project(store, {"image_root": str(root)})["id"])
    item = project.items[0]["id"]
    before = store.detail(project.id, item)
    options = {"export_task": "segment", "format": format_name, "output_task": "segment",
               "reviewed_only": False, "split": {"train": 100, "val": 0, "test": 0}}
    preview = preview_export(store, project.id, options)
    assert preview["blocking_issue"] is None and preview["split_counts"] == {"train": 1, "val": 0, "test": 0}
    result = export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["split_config"]["method"] == "preserved_source_split"
        if format_name == "coco":
            document = json.loads(archive.read("annotations/train.json"))
            assert decode_rle(document["annotations"][0]["segmentation"], binary.size).tobytes() == binary.tobytes()
        else:
            from labelpilot.tasks import read_mask
            name = next(name for name in archive.namelist() if name.startswith("annotations/") and name.endswith(".json"))
            shape = json.loads(archive.read(name))["shapes"][0]
            assert read_mask(shape).tobytes() == read_mask(before["document"]["tasks"]["segment"]["document"]["shapes"][0]).tobytes()
    assert store.detail(project.id, item) == before
    blocked = preview_export(store, project.id, {**options, "format": "yolo"})
    assert "不能无损" in blocked["blocking_issue"]
