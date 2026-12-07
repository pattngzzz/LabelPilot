import copy
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from labelpilot.exporting import export_project, preview_export, validated_export_plan, write_archive
from labelpilot.export_jobs import ExportJobs
from labelpilot.multitask import TASK_TYPES
from labelpilot.store import Problem, Store


@pytest.fixture
def workspace(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (80, 60), "#213646").save(images / "frame.png")
    store = Store(tmp_path / "tool")
    summary = store.register({"name": "Multi", "task_type": "multitask", "image_root": str(images), "classes": ["part"]})
    project = store.project(summary["id"])
    return store, project, project.items[0]["id"]


def shapes(task):
    polygon = {"label": "part", "shape_type": "polygon", "points": [[5, 8], [40, 8], [40, 38], [5, 38]]}
    if task == "detect":
        return [{"label": "part", "shape_type": "rectangle", "points": [[5, 8], [40, 38]], "custom": {"retain": True}}]
    if task == "ocr":
        return [{"label": "text", "shape_type": "rectangle", "points": [[5, 8], [65, 28]],
                 "text_raw": "型号 A-01  25.6 g", "readability": "readable", "value_role": "process_value"}]
    if task == "hand_pose":
        return [{"label": "hand", "shape_type": "hand", "points": [[5, 5], [60, 55]],
                 "keypoints": [[20, 20, 2], [30, 30, 1]] + [[0, 0, 0] for _ in range(19)]}]
    return [polygon]


def save_layer(store, project, item, task, *, status="reviewed", objects=None, confirmed_empty=False, current=None):
    current = current or store.detail(project.id, item)
    document = copy.deepcopy(current["document"]["tasks"][task]["document"])
    document["shapes"] = shapes(task) if objects is None else objects
    document["custom_provenance"] = {"source": "manual fixture"}
    return store.save(project.id, item, {**current, "active_task": task, "document": document,
        "status": status, "expected_version": current["version"], "confirmed_empty": confirmed_empty})


def complete(workspace):
    store, project, item = workspace
    for task in TASK_TYPES:
        result = save_layer(store, project, item, task)
    return result


def test_independent_tasks_versions_history_and_unknown_fields(workspace):
    store, project, item = workspace
    source = Path(project.item(item)["path"]).read_bytes()
    assert project.names == ["part", "text", "hand"]
    for index, task in enumerate(TASK_TYPES, 1):
        result = save_layer(store, project, item, task)
        assert result["version"] == index
        assert result["status"] == ("reviewed" if index == 5 else "draft")
    current = Store(store.home).detail(project.id, item)
    assert current["document"]["shapes"] == []
    for task, layer in current["document"]["tasks"].items():
        assert layer["status"] == "reviewed"
        assert layer["document"]["custom_provenance"] == {"source": "manual fixture"}
        assert layer["document"]["shapes"][0]["id"]
    assert current["document"]["tasks"]["detect"]["document"]["shapes"][0]["custom"]["retain"]
    assert store.listing(project.id)["items"][0]["count"] == 5
    assert len(store.history(project.id, item)) == 6
    assert Path(project.item(item)["path"]).read_bytes() == source
    with pytest.raises(Problem, match="引用"):
        store.delete_label(project.id, "part", project.names)


def test_only_active_task_is_mutable_and_stale_version_rejected(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "ocr")
    current = store.detail(project.id, item)
    stale = copy.deepcopy(current)
    projected = copy.deepcopy(current["document"])
    projected["tasks"]["ocr"]["document"]["shapes"] = []
    projected["shapes"] = shapes("detect")
    result = store.save(project.id, item, {**current, "expected_version": current["version"],
        "active_task": "detect", "document": projected, "status": "draft"})
    assert result["document"]["tasks"]["ocr"] == current["document"]["tasks"]["ocr"]
    with pytest.raises(Problem, match="其他窗口"):
        save_layer(store, project, item, "segment", current=stale)


def test_delete_history_only_multitask_label_preserves_layers_and_history(workspace):
    store, project, item = workspace
    store.add_label(project.id, "test tube box")
    old = save_layer(store, project, item, "detect", status="draft",
                     objects=[{**shapes("detect")[0], "label": "test tube box"}])
    save_layer(store, project, item, "segment", status="draft",
               objects=[{**shapes("segment")[0], "label": "test tube box"}])
    with pytest.raises(Problem, match="已保存标注"):
        store.delete_label(project.id, "test tube box", list(project.names))
    save_layer(store, project, item, "detect")
    with pytest.raises(Problem, match="已保存标注"):
        store.delete_label(project.id, "test tube box", list(project.names))
    save_layer(store, project, item, "segment")
    before = store.detail(project.id, item)
    with store.connect() as connection:
        history = [tuple(row) for row in connection.execute("SELECT * FROM revisions WHERE project=? ORDER BY version", (project.id,))]
    store.delete_label(project.id, "test tube box", list(project.names))
    reloaded = Store(store.home)
    assert "test tube box" not in reloaded.project(project.id).names
    assert reloaded.detail(project.id, item) == before
    with pytest.raises(Problem, match="已删除标签"):
        reloaded.restore(project.id, item, old["version"], before["version"], "detect")
    with reloaded.connect() as connection:
        assert [tuple(row) for row in connection.execute("SELECT * FROM revisions WHERE project=? ORDER BY version", (project.id,))] == history
    reloaded.add_label(project.id, "test tube box")
    restored = reloaded.restore(project.id, item, old["version"], before["version"], "detect")
    assert restored["document"]["tasks"]["detect"]["document"]["shapes"][0]["label"] == "test tube box"
    for task in TASK_TYPES[1:]:
        assert restored["document"]["tasks"][task] == before["document"]["tasks"][task]


def test_empty_confirmation_is_per_task_and_history_restore_preserves_other_layers(workspace):
    store, project, item = workspace
    for task in TASK_TYPES:
        with pytest.raises(Problem, match="空标注"):
            save_layer(store, project, item, task, objects=[])
        save_layer(store, project, item, task, objects=[], confirmed_empty=True)
    current = store.detail(project.id, item)
    assert current["status"] == "reviewed" and current["document"]["labelpilot"]["negative_sample_confirmed"]
    restored = store.restore(project.id, item, 0, current["version"], "detect")
    assert restored["status"] == "draft" and restored["document"]["tasks"]["detect"]["status"] == "draft"
    for task in TASK_TYPES[1:]:
        assert restored["document"]["tasks"][task] == current["document"]["tasks"][task]


def test_bundle_contains_all_tasks_and_lossless_native_data(workspace):
    store, project, item = workspace
    complete(workspace)
    preview = preview_export(store, project.id, {"format": "multitask"})
    assert preview["annotations"] == 5 and len(preview["task_counts"]) == 5
    result = export_project(store, project.id, {"format": "multitask", "preview_token": preview["preview_token"]})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        record = manifest["items"][0]
        assert manifest["integrity_check"]["passed"]
        assert len([name for name in archive.namelist() if name.startswith("images/")]) == 1
        native = json.loads(archive.read(record["annotation"]))
        assert set(native["tasks"]) == set(TASK_TYPES)
        assert native["tasks"]["ocr"]["document"]["shapes"][0]["text_raw"] == "型号 A-01  25.6 g"
        assert record["sha256"] == hashlib.sha256(archive.read(record["image"])).hexdigest()
        for task in ("detect", "segment", "hand_pose"):
            coco = json.loads(archive.read(f"tasks/{task}/coco/unassigned.json"))
            assert coco["images"][0]["file_name"] == record["image"]
            assert len(coco["annotations"]) == 1
            assert coco["annotations"][0]["source_object_id"] == native["tasks"][task]["document"]["shapes"][0]["id"]
        for task, expected in (("segment", 255), ("semantic", 1)):
            mask_path = record["tasks"][task]["files"][0]["path"]
            with Image.open(io.BytesIO(archive.read(mask_path))) as mask:
                assert mask.size == (80, 60) and mask.getpixel((10, 15)) == expected
                assert mask.getpixel((0, 0)) == (255 if task == "semantic" else 0)
        detection = archive.read("tasks/ocr/det/unassigned.txt").decode("utf-8")
        assert record["image"] in detection and "25.6 g" in detection
        recognition = archive.read("tasks/ocr/rec/unassigned.txt").decode("utf-8")
        assert "型号 A-01  25.6 g" in recognition


def test_draft_layers_never_become_training_negatives_and_preview_is_versioned(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect")
    with pytest.raises(Problem, match="所选范围"):
        preview_export(store, project.id, {})
    options = {"format": "multitask", "reviewed_only": False}
    preview = preview_export(store, project.id, options)
    result = export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["items"][0]["tasks"]["semantic"]["training_eligible"] is False
        assert not any(name.startswith("tasks/semantic/masks") for name in archive.namelist())
        assert not json.loads(archive.read("tasks/hand_pose/coco/unassigned.json"))["images"]
    save_layer(store, project, item, "ocr")
    with pytest.raises(Problem, match="数据已变化"):
        export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})


def test_folder_export_uses_existing_job_pipeline_and_readback_checks(workspace, tmp_path):
    store, project, _ = workspace
    complete(workspace)
    jobs = ExportJobs(store)
    try:
        record = jobs.start(project.id, {"format": "multitask", "destination": str(tmp_path)})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            record = jobs.get(project.id, record["id"])
            if record["status"] in ("completed", "failed"):
                break
            time.sleep(.02)
        assert record["status"] == "completed", record
        root = Path(record["result"]["directory"])
        manifest = json.loads((root / "export_manifest.json").read_text(encoding="utf-8"))
        assert manifest["integrity_check"]["passed"] and (root / manifest["items"][0]["image"]).is_file()
    finally:
        jobs.shutdown()


def test_native_import_requires_explicit_schema_and_demotes_review(workspace, tmp_path):
    store, project, item = workspace
    current = complete(workspace)
    current["document"]["tasks"]["ocr"]["provenance"] = {"source": "native wrapper"}
    sources = tmp_path / "native"
    sources.mkdir()
    path = sources / "frame.json"
    path.write_text(json.dumps(current["document"]), encoding="utf-8")
    summary = store.register({"name": "Imported", "image_root": str(project.root), "annotation_root": str(sources),
                              "task_type": "multitask", "classes": project.names})
    imported = store.detail(summary["id"], item)
    assert imported["document"]["checked"] is False
    assert imported["document"]["labelpilot"]["human_reviewed"] is False
    assert all(layer["status"] == "imported" for layer in imported["document"]["tasks"].values())
    assert all(not layer["document"]["labelpilot"]["human_reviewed"] for layer in imported["document"]["tasks"].values())
    imported_project = store.project(summary["id"])
    saved = save_layer(store, imported_project, item, "ocr")
    assert saved["document"]["tasks"]["ocr"]["provenance"] == {"source": "native wrapper"}
    preview = preview_export(store, summary["id"], {"reviewed_only": False})
    plan, fingerprints = validated_export_plan(store, summary["id"], {"reviewed_only": False})
    document = copy.deepcopy(current["document"])
    document["tasks"]["ocr"]["document"]["shapes"][0]["text_raw"] = "changed"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(Problem, match="数据已变化"):
        export_project(store, summary["id"], {"reviewed_only": False, "preview_token": preview["preview_token"]})
    with pytest.raises(Problem, match="版本在导出期间变化"):
        write_archive(store, plan, fingerprints)
    path.write_text(json.dumps({"schema": "lab-multitask-model-proposals/1", "object_detection": []}), encoding="utf-8")
    summary = store.register({"name": "Unsupported", "image_root": str(project.root), "annotation_root": str(sources),
                              "task_type": "multitask", "classes": project.names})
    with pytest.raises(Problem, match="先转换"):
        store.detail(summary["id"], item)


@pytest.mark.parametrize("options", [{"include_images": False}, {"format": "yolo"}, {"incremental": True},
                                    {"augmentation": {"preset": "light"}}, {"output_task": "detect"}])
def test_bundle_rejects_unsupported_single_task_options(workspace, options):
    store, project, _ = workspace
    complete(workspace)
    with pytest.raises(Problem):
        preview_export(store, project.id, options)


LAYER_FORMATS = [("detect", "yolo"), ("detect", "labelme"), ("detect", "coco"),
                 ("segment", "yolo"), ("segment", "labelme"), ("segment", "coco"),
                 ("ocr", "paddleocr"), ("ocr", "labelme"), ("hand_pose", "yolo"),
                 ("hand_pose", "coco"), ("semantic", "mask")]


@pytest.mark.parametrize("task,format_name", LAYER_FORMATS)
def test_multitask_layer_exports_all_existing_formats_independently(workspace, task, format_name):
    store, project, item = workspace
    save_layer(store, project, item, task)
    before = store.detail(project.id, item)
    assert before["status"] == "draft"
    options = {"export_task": task, "format": format_name}
    preview = preview_export(store, project.id, options)
    assert preview["images"] == 1 and preview["annotations"] == 1 and preview["unreviewed"] == 0
    result = export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["task_type"] == manifest["export_task"] == task
        assert manifest["source_project_task_type"] == "multitask"
        assert len(manifest["items"]) == 1 and manifest["items"][0]["status"] == "reviewed"
        if format_name == "yolo":
            labels = [name for name in archive.namelist() if name.startswith("labels/")]
            assert len(labels) == 1 and archive.read(labels[0]).strip()
        elif format_name == "labelme":
            annotations = [name for name in archive.namelist() if name.startswith("annotations/")]
            native = json.loads(archive.read(annotations[0]))
            assert "tasks" not in native and native["shapes"][0]["label"] == shapes(task)[0]["label"]
            if task == "ocr":
                assert native["shapes"][0]["text_raw"] == shapes(task)[0]["text_raw"]
        elif format_name == "mask":
            assert manifest["ignore_index"] == 255 and b"ignore_index: 255" in archive.read("dataset.yaml")
            masks = [name for name in archive.namelist() if name.startswith("masks/")]
            with Image.open(io.BytesIO(archive.read(masks[0]))) as mask:
                assert mask.getpixel((10, 15)) == 1 and mask.getpixel((0, 0)) == 255
        elif format_name == "paddleocr":
            assert any("recognition" in name for name in archive.namelist())
        elif format_name == "coco":
            annotations = [name for name in archive.namelist() if name.endswith(".json") and name != "export_manifest.json"]
            assert any("annotations" in json.loads(archive.read(name)) for name in annotations)
    assert store.detail(project.id, item) == before
    assert store.project(project.id).task_type == "multitask"


@pytest.mark.parametrize("task,format_name", LAYER_FORMATS)
def test_original_single_task_exports_still_work(workspace, task, format_name):
    store, source_project, _ = workspace
    summary = store.register({"name": "Single", "image_root": str(source_project.root),
                              "task_type": task, "classes": source_project.names})
    project = store.project(summary["id"])
    item = project.items[0]["id"]
    current = store.detail(project.id, item)
    document = {**current["document"], "shapes": shapes(task)}
    store.save(project.id, item, {**current, "document": document, "expected_version": 0, "status": "reviewed"})
    preview = preview_export(store, project.id, {"format": format_name})
    result = export_project(store, project.id, {"format": format_name, "preview_token": preview["preview_token"]})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["format"] == format_name and manifest["task_type"] == task
        assert "export_task" not in manifest


def test_layer_review_filter_and_invalid_export_combinations(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect", status="draft")
    options = {"export_task": "detect", "format": "yolo"}
    with pytest.raises(Problem, match="所选范围"):
        preview_export(store, project.id, options)
    assert preview_export(store, project.id, {**options, "reviewed_only": False})["unreviewed"] == 1
    save_layer(store, project, item, "detect")
    for changes in [{"export_task": "unknown"}, {"format": "paddleocr"}, {"format": "multitask"},
                    {"merge_projects": True}]:
        with pytest.raises(Problem):
            preview_export(store, project.id, {**options, **changes})
    with pytest.raises(Problem, match="所选范围"):
        preview_export(store, project.id, {"export_task": "ocr", "format": "paddleocr"})


def test_layer_export_excludes_unreadable_queue_items(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect")
    broken = {**project.item(item), "id": "broken", "photo_id": "broken", "status": "error", "error": "unreadable"}
    project.items.append(broken)
    project.by_id["broken"] = broken
    preview = preview_export(store, project.id, {"export_task": "detect", "format": "yolo"})
    assert preview["images"] == 1 and preview["excluded"] == 1


def test_layer_cleaning_and_preview_tokens_preserve_other_tasks(workspace):
    store, project, item = workspace
    save_layer(store, project, item, "detect")
    before = store.detail(project.id, item)
    options = {"export_task": "detect", "format": "labelme", "clean": True}
    preview = preview_export(store, project.id, options)
    assert preview["images"] == 1 and preview["cleaning"]["counts"]["annotation"] == 0
    export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})
    assert store.detail(project.id, item) == before
    save_layer(store, project, item, "detect", objects=[{**shapes("detect")[0], "points": [[8, 8], [50, 40]]}])
    with pytest.raises(Problem, match="数据已变化"):
        export_project(store, project.id, {**options, "preview_token": preview["preview_token"]})


def test_layer_incremental_augmentation_and_wrong_layer_protection(workspace, tmp_path):
    store, project, item = workspace
    save_layer(store, project, item, "detect")
    save_layer(store, project, item, "segment")
    jobs = ExportJobs(store)

    def run(options):
        record = jobs.start(project.id, options)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            record = jobs.get(project.id, record["id"])
            if record["status"] in ("completed", "failed"):
                break
            time.sleep(.02)
        assert record["status"] == "completed", record
        return record["result"]

    try:
        options = {"export_task": "detect", "format": "yolo", "destination": str(tmp_path),
                   "output_task": "detect", "split": {"train": 100, "val": 0, "test": 0},
                   "augmentation": {"preset": "horizontal", "copies": 1, "seed": 42}}
        first = run(options)
        root = Path(first["directory"])
        assert first["original_images"] == 1 and first["augmented_images"] == 1
        incremental = {**options, "destination": str(root), "incremental": True}
        second = run(incremental)
        assert second["incremental"]["skipped"] == 1
        save_layer(store, project, item, "detect", objects=[{**shapes("detect")[0], "points": [[8, 8], [45, 38]]}])
        third = run(incremental)
        assert third["incremental"]["updated"] == 1
        manifest = json.loads((root / "export_manifest.json").read_text(encoding="utf-8"))
        assert manifest["integrity_check"]["passed"] and manifest["export_task"] == "detect"
        with pytest.raises(Problem, match="来源任务层"):
            preview_export(store, project.id, {**incremental, "export_task": "segment"})
        assert store.project(project.id).task_type == "multitask"
    finally:
        jobs.shutdown()


@pytest.mark.parametrize("field,value", [("task_types", []), ("task_types", ["detect", "detect"]),
    ("task_types", [{}]), ("task_types", ["unsupported"]), ("classes", "part"),
    ("classes", ["part", "part"]), ("classes", [{}])])
def test_invalid_configuration_does_not_change_registry(workspace, field, value):
    store, project, _ = workspace
    registry = store.registry_path.read_bytes()
    with pytest.raises(Problem):
        store.register({"name": "Invalid", "task_type": "multitask", "image_root": str(project.root),
                        "classes": ["part"], field: value})
    assert store.registry_path.read_bytes() == registry


def test_confirmed_empty_semantic_mask_and_shared_split(workspace):
    store, project, item = workspace
    for task in TASK_TYPES:
        save_layer(store, project, item, task, objects=[], confirmed_empty=True)
    result = export_project(store, project.id, {"split": {"train": 100, "val": 0, "test": 0}})
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        record = manifest["items"][0]
        assert record["split"] == "train" and record["image"].startswith("images/train/")
        native = json.loads(archive.read(record["annotation"]))
        assert native["imagePath"].startswith("../../images/train/")
        with Image.open(io.BytesIO(archive.read(record["tasks"]["semantic"]["files"][0]["path"]))) as mask:
            assert mask.getextrema() == (0, 0)
        assert not json.loads(archive.read("tasks/detect/coco/train.json"))["annotations"]
        assert archive.read("tasks/ocr/rec/train.txt") == b""


def test_active_task_validates_shape_type_and_independent_review_metadata(workspace):
    store, project, item = workspace
    with pytest.raises(Problem):
        save_layer(store, project, item, "hand_pose", objects=shapes("detect"))
    with pytest.raises(Problem):
        save_layer(store, project, item, "segment", objects=shapes("detect"))
    current = store.detail(project.id, item)
    with pytest.raises(Problem, match="项目未启用"):
        store.save(project.id, item, {**current, "expected_version": 0, "status": "draft"})
    document = copy.deepcopy(current["document"])
    document["labelpilot"] = []
    with pytest.raises(Problem, match="元数据"):
        store.save(project.id, item, {**current, "document": document, "active_task": "detect",
            "expected_version": 0, "status": "draft"})


def test_api_save_restore_and_unsupported_model_actions(workspace):
    from fastapi.testclient import TestClient
    from labelpilot.server import create_app

    store, project, item = workspace
    with TestClient(create_app(store.home)) as client:
        client.headers.update({"X-LabelPilot-Token": client.app.state.token, "Origin": "http://testserver"})
        url = f"/api/projects/{project.id}/items/{item}"
        current = client.get(url).json()
        document = copy.deepcopy(current["document"]["tasks"]["detect"]["document"])
        document["shapes"] = shapes("detect")
        response = client.put(url, json={**current, "document": document, "status": "reviewed",
            "active_task": "detect", "expected_version": 0})
        assert response.status_code == 200 and response.json()["status"] == "draft"
        for suffix in ("/predict", "/sam3"):
            assert client.post(url + suffix, json={}).status_code == 422
        restored = client.post(url + "/restore", json={"revision": 0, "expected_version": 1, "active_task": "detect"})
        assert restored.status_code == 200
        assert restored.json()["document"]["tasks"]["detect"]["status"] == "draft"
        assert restored.json()["document"]["tasks"]["ocr"]["status"] == "unstarted"
