import copy
import json
import time
from pathlib import Path

import pytest
from PIL import Image

from labelpilot.export_jobs import ExportJobs
from labelpilot.exporting import preview_export
from labelpilot.store import Problem, Store, digest


def save_ocr(store, project_id, name, *, text="25 C", label="text", status="reviewed"):
    item = next(row for row in store.project(project_id).items if row["photo_id"] == name)
    current = store.detail(project_id, item["id"])
    document = copy.deepcopy(current["document"])
    document["shapes"] = [{"label": label, "shape_type": "polygon", "points": [[10, 10], [80, 10], [80, 35], [10, 35]],
                           "text_raw": text, "readability": "readable", "value_role": "unknown"}]
    store.save(project_id, item["id"], {**current, "document": document,
               "expected_version": current["version"], "status": status})
    return store.detail(project_id, item["id"])


def run_export(store, jobs, project_id, options):
    preview = preview_export(store, project_id, options)
    record = jobs.start(project_id, {**options, "preview_token": preview["preview_token"]})
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        record = jobs.get(project_id, record["id"])
        if record["status"] in ("completed", "failed", "cancelled"):
            jobs.worker.join(timeout=2)
            assert record["status"] == "completed", record
            return record["result"], preview
        time.sleep(0.01)
    pytest.fail("Cross-project export did not finish")


def dataset_hashes(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def cross_projects(tmp_path):
    store = Store(tmp_path / "tool")
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
    for index, color in enumerate(("white", "red", "blue")):
        Image.new("RGB", (120, 60), color).save(roots[0] / f"panel-{index}.png")
    (roots[1] / "panel-0.png").write_bytes((roots[0] / "panel-0.png").read_bytes())
    Image.new("RGB", (120, 60), "green").save(roots[1] / "panel-1.png")
    (roots[1] / "zz-copy.png").write_bytes((roots[1] / "panel-1.png").read_bytes())
    Image.new("RGB", (120, 60), "black").save(roots[1] / "draft.png")
    first = store.register({"name": "Source A", "task_type": "ocr", "image_root": str(roots[0]), "classes": ["text"]})["id"]
    second = store.register({"name": "Source B", "task_type": "ocr", "image_root": str(roots[1]), "classes": ["reading", "text"]})["id"]
    for name in ("panel-0", "panel-1", "panel-2"):
        save_ocr(store, first, name)
    save_ocr(store, second, "panel-0")
    for name in ("panel-1", "zz-copy"):
        save_ocr(store, second, name, label="reading")
    save_ocr(store, second, "draft", status="draft")
    jobs = ExportJobs(store)
    try:
        yield store, jobs, first, second
    finally:
        jobs.shutdown()


def initial_export(store, jobs, project_id, augmentation=None):
    options = {"format": "paddleocr", "destination": str(store.home),
               "split": {"train": 34, "val": 33, "test": 33, "unit": "image", "seed": 42}}
    if augmentation:
        options["augmentation"] = {"preset": augmentation, "copies": 1, "seed": 42}
    result, _ = run_export(store, jobs, project_id, options)
    root = Path(result["directory"])
    manifest = json.loads((root / "export_manifest.json").read_bytes())
    return root, manifest


@pytest.mark.parametrize("augmentation", [None, "ocr_gentle", "all"])
def test_cross_project_append_deduplicates_and_preserves_sources_and_settings(cross_projects, augmentation):
    store, jobs, first, second = cross_projects
    root, original = initial_export(store, jobs, first, augmentation)
    before = dataset_hashes(root)
    revisions = {project_id: store.overlay(project_id) for project_id in (first, second)}
    options = {"format": "paddleocr", "destination": str(root), "incremental": True, "merge_projects": True}
    result, preview = run_export(store, jobs, second, options)
    change = preview["incremental"]
    assert (change["added"], change["updated"], change["skipped"], change["deduplicated"]) == (1, 0, 2, 2)
    assert change["cross_project"] and change["settings_preserved"]
    manifest = json.loads((root / "export_manifest.json").read_bytes())
    assert manifest["project"] == first
    assert {source["id"] for source in manifest["source_projects"]} == {first, second}
    assert manifest["classes"] == ["text", "reading"]
    assert manifest["augmentation"] == original["augmentation"]
    assert manifest["split_config"] == original["split_config"]
    originals = [entry for entry in manifest["items"] if "source_id" not in entry]
    assert manifest["original_images"] == len(originals) == len({entry["sha256"] for entry in originals}) == 4
    assert len({entry["id"] for entry in manifest["items"]}) == len(manifest["items"])
    for entry in original["items"]:
        retained = next(row for row in manifest["items"] if row["id"] == entry["id"])
        assert retained["image"] == entry["image"] and retained["split"] == entry["split"]
    shared = next(entry for entry in originals if entry["photo_id"] == "panel-0")
    assert {source["project"] for source in shared["sources"]} == {first, second}
    added = next(entry for entry in originals if entry["source_project"] == second)
    assert len(added["sources"]) == 2 and added["split"] == "train"
    assert result["integrity_check"]["passed"]
    for name, fingerprint in before.items():
        if name.startswith(("images/", "annotations/", "recognition/")):
            assert digest(root / name) == fingerprint
    for project_id in (first, second):
        assert store.overlay(project_id) == revisions[project_id]
    repeated, preview = run_export(store, jobs, second, options)
    assert preview["images"] == repeated["incremental"]["added"] == repeated["incremental"]["updated"] == 0
    assert repeated["incremental"]["skipped"] == 3
    assert json.loads((root / "export_manifest.json").read_bytes())["original_images"] == 4
    run_export(store, jobs, first, options)
    manifest = json.loads((root / "export_manifest.json").read_bytes())
    for subset, counts in manifest["ocr"]["splits"].items():
        assert len((root / f"det/{subset}.txt").read_text(encoding="utf-8").splitlines()) == counts["images"]
        assert len((root / f"rec/{subset}.txt").read_text(encoding="utf-8").splitlines()) == counts["recognition_crops"]


@pytest.mark.parametrize("conflict", ["text", "geometry", "attributes", "pending"])
def test_cross_project_conflicting_annotations_do_not_modify_target(cross_projects, conflict):
    store, jobs, first, second = cross_projects
    root, _ = initial_export(store, jobs, first)
    name = "zz-copy" if conflict == "pending" else "panel-0"
    current = save_ocr(store, second, name, text="different" if conflict in ("text", "pending") else "25 C",
                       label="reading" if conflict == "pending" else "text")
    if conflict in ("geometry", "attributes"):
        document = copy.deepcopy(current["document"])
        if conflict == "geometry":
            document["shapes"][0]["points"][0][0] += 1
        else:
            document["shapes"][0]["attributes"] = {"unit_verified": False}
        store.save(second, current["item"]["id"], {**current, "document": document,
                   "expected_version": current["version"], "status": "reviewed"})
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="同图标注冲突"):
        preview_export(store, second, {"format": "paddleocr", "destination": str(root),
                       "incremental": True, "merge_projects": True})
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("extra", [{"merge_projects": False}, {"merge_projects": "yes"}, {"reviewed_only": False}])
def test_cross_project_requires_explicit_opt_in_and_reviewed_data(cross_projects, extra):
    store, jobs, first, second = cross_projects
    root, _ = initial_export(store, jobs, first)
    before = dataset_hashes(root)
    with pytest.raises(Problem):
        preview_export(store, second, {"format": "paddleocr", "destination": str(root),
                       "incremental": True, "merge_projects": True, **extra})
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("unit", [None, "image", "directory"])
def test_cross_project_inherits_target_split_mode_and_legacy_sources(cross_projects, unit):
    store, jobs, first, second = cross_projects
    options = {"format": "paddleocr", "destination": str(store.home)}
    if unit:
        options["split"] = {"train": 100, "val": 0, "test": 0, "seed": 7, "unit": unit}
    result, _ = run_export(store, jobs, first, options)
    root = Path(result["directory"])
    manifest_path = root / "export_manifest.json"
    original = json.loads(manifest_path.read_bytes())
    for entry in original["items"]:
        entry.pop("source_project", None)
        entry.pop("source_item", None)
    manifest_path.write_text(json.dumps(original), encoding="utf-8")
    result, _ = run_export(store, jobs, second, {"format": "paddleocr", "destination": str(root),
                          "incremental": True, "merge_projects": True})
    merged = json.loads(manifest_path.read_bytes())
    assert merged["split_config"] == original["split_config"]
    assert merged["original_images"] == 4
    assert {entry["split"] for entry in merged["items"]} == {"train" if unit else "unassigned"}
    assert all(entry.get("sources") for entry in merged["items"])


def test_cross_project_original_source_can_update_an_unshared_sample(cross_projects):
    store, jobs, first, second = cross_projects
    save_ocr(store, second, "zz-copy", label="reading", status="draft")
    root, _ = initial_export(store, jobs, first, "all")
    options = {"format": "paddleocr", "destination": str(root), "incremental": True, "merge_projects": True}
    run_export(store, jobs, second, options)
    before = json.loads((root / "export_manifest.json").read_bytes())
    previous = next(entry for entry in before["items"] if entry["source_project"] == second and "source_id" not in entry)
    save_ocr(store, second, "panel-1", label="reading", text="26 C")
    result, preview = run_export(store, jobs, second, options)
    assert preview["incremental"]["updated"] == 1 and result["incremental"]["added"] == 0
    merged = json.loads((root / "export_manifest.json").read_bytes())
    updated = next(entry for entry in merged["items"] if entry["id"] == previous["id"])
    assert updated["image"] == previous["image"] and updated["split"] == previous["split"]
    assert updated["revision"] == previous["revision"] + 1 and len(updated["sources"]) == 1
    assert merged["original_images"] == 4
    assert merged["augmented_images"] == before["augmented_images"]


def test_cross_project_shared_sample_cannot_be_silently_overwritten(cross_projects):
    store, jobs, first, second = cross_projects
    root, _ = initial_export(store, jobs, first)
    options = {"format": "paddleocr", "destination": str(root), "incremental": True, "merge_projects": True}
    run_export(store, jobs, second, options)
    save_ocr(store, first, "panel-0", text="changed by A")
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="同图标注冲突"):
        preview_export(store, first, options)
    assert dataset_hashes(root) == before


def test_cross_project_publish_failure_rolls_back_target(cross_projects, monkeypatch):
    store, jobs, first, second = cross_projects
    root, _ = initial_export(store, jobs, first)
    options = {"format": "paddleocr", "destination": str(root), "incremental": True, "merge_projects": True}
    preview = preview_export(store, second, options)
    before = dataset_hashes(root)
    original = Path.replace
    def fail_manifest(path, target):
        if path.name == "export_manifest.json" and path.parent.name.endswith(".part"):
            raise OSError("simulated cross-project publish failure")
        return original(path, target)
    monkeypatch.setattr(Path, "replace", fail_manifest)
    record = jobs.start(second, {**options, "preview_token": preview["preview_token"]})
    jobs.worker.join(timeout=15)
    assert not jobs.worker.is_alive()
    record = jobs.get(second, record["id"])
    assert record["status"] == "failed" and "simulated" in record["error"]
    assert dataset_hashes(root) == before


def test_cross_project_update_cannot_absorb_an_outdated_duplicate(cross_projects):
    store, jobs, first, second = cross_projects
    save_ocr(store, second, "zz-copy", label="reading", status="draft")
    root, _ = initial_export(store, jobs, first)
    options = {"format": "paddleocr", "destination": str(root), "incremental": True, "merge_projects": True}
    run_export(store, jobs, second, options)
    save_ocr(store, second, "panel-1", label="reading", text="26 C")
    save_ocr(store, second, "zz-copy", label="reading", text="25 C")
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="同图标注冲突"):
        preview_export(store, second, options)
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("damage", ["retained_image", "annotation", "source_reference"])
def test_cross_project_rejects_damaged_target_without_writes(cross_projects, damage):
    store, jobs, first, second = cross_projects
    root, manifest = initial_export(store, jobs, first)
    entry = next(row for row in manifest["items"] if row["photo_id"] == ("panel-2" if damage == "retained_image" else "panel-0"))
    if damage == "retained_image":
        (root / entry["image"]).unlink()
    elif damage == "annotation":
        annotation = next(name for name in entry["files"] if name.startswith("annotations/"))
        (root / annotation).write_text("{}", encoding="utf-8")
    else:
        entry["sources"] = [{"project": first, "item": entry["id"], "revision": entry["revision"]}] * 2
        (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = dataset_hashes(root)
    with pytest.raises(Problem):
        preview_export(store, second, {"format": "paddleocr", "destination": str(root),
                       "incremental": True, "merge_projects": True})
    assert dataset_hashes(root) == before


def test_cross_project_does_not_bypass_other_format_restrictions(cross_projects):
    store, jobs, first, second = cross_projects
    result, _ = run_export(store, jobs, first, {"format": "labelme", "destination": str(store.home)})
    root = Path(result["directory"])
    with pytest.raises(Problem, match="PaddleOCR"):
        preview_export(store, second, {"format": "labelme", "destination": str(root),
                       "incremental": True, "merge_projects": True})


def save_detection(store, project_id, name, *, label="person", status="reviewed", shapes=None):
    item = next(row for row in store.project(project_id).items if row["photo_id"] == name)
    current = store.detail(project_id, item["id"])
    document = copy.deepcopy(current["document"])
    document["shapes"] = shapes if shapes is not None else [
        {"label": label, "shape_type": "rectangle", "points": [[10, 10], [80, 35]],
         "attributes": {"occlusion": "partial"}}]
    store.save(project_id, item["id"], {**current, "document": document,
               "expected_version": current["version"], "status": status, "confirmed_empty": not document["shapes"]})
    return store.detail(project_id, item["id"])


@pytest.fixture
def yolo_projects(tmp_path):
    store = Store(tmp_path / "tool")
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    for index, color in enumerate(("white", "red", "blue")):
        Image.new("RGB", (120, 60), color).save(first_root / f"panel-{index}.png")
    (second_root / "panel-0.png").write_bytes((first_root / "panel-0.png").read_bytes())
    Image.new("RGB", (120, 60), "green").save(second_root / "panel-1.png")
    (second_root / "zz-copy.png").write_bytes((second_root / "panel-1.png").read_bytes())
    Image.new("RGB", (120, 60), "black").save(second_root / "draft.png")
    first = store.register({"name": "Detection A", "task_type": "detect", "image_root": str(first_root),
                            "classes": ["person", "vehicle"]})["id"]
    second = store.register({"name": "Detection B", "task_type": "detect", "image_root": str(second_root),
                             "classes": ["cone", "vehicle", "person"]})["id"]
    for name in ("panel-0", "panel-1", "panel-2"):
        save_detection(store, first, name)
    save_detection(store, second, "panel-0")
    for name in ("panel-1", "zz-copy"):
        save_detection(store, second, name, label="cone")
    save_detection(store, second, "draft", status="draft")
    jobs = ExportJobs(store)
    try:
        yield store, jobs, first, second
    finally:
        jobs.shutdown()


def initial_yolo_export(store, jobs, project_id, augmentation=None, **extra):
    options = {"format": "yolo", "output_task": "detect", "destination": str(store.home),
               "split": {"train": 34, "val": 33, "test": 33, "unit": "image", "seed": 42}, **extra}
    if augmentation:
        options["augmentation"] = {"preset": "all" if augmentation == "legacy_five" else augmentation,
                                   "copies": 1, "seed": 42}
        if augmentation == "legacy_five":
            options["augmentation"]["presets"] = ["gentle", "lighting", "quality", "horizontal", "rotation"]
    result, _ = run_export(store, jobs, project_id, options)
    root = Path(result["directory"])
    return root, json.loads((root / "export_manifest.json").read_bytes())


@pytest.mark.parametrize("augmentation", [None, "gentle", "all", "legacy_five"])
def test_yolo_cross_project_merge_preserves_classes_splits_augmentation_and_sources(yolo_projects, augmentation):
    store, jobs, first, second = yolo_projects
    root, original = initial_yolo_export(store, jobs, first, augmentation)
    before = dataset_hashes(root)
    overlays = {project_id: store.overlay(project_id) for project_id in (first, second)}
    sources = {item["path"]: digest(Path(item["path"]))
               for project_id in (first, second) for item in store.project(project_id).items}
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True, "update_augmentation": True,
               "augmentation": {"preset": "lighting", "copies": 3, "seed": 99},
               "split": {"train": 100, "val": 0, "test": 0, "unit": "directory", "seed": 99}}
    result, preview = run_export(store, jobs, second, options)
    change = preview["incremental"]
    assert (change["added"], change["updated"], change["skipped"], change["deduplicated"]) == (1, 0, 2, 2)
    assert change["cross_project"] and change["settings_preserved"] and change["augmentation_preserved"]
    merged = json.loads((root / "export_manifest.json").read_bytes())
    assert merged["project"] == first and merged["classes"] == ["person", "vehicle", "cone"]
    assert {source["id"] for source in merged["source_projects"]} == {first, second}
    assert merged["augmentation"] == original["augmentation"] and merged["split_config"] == original["split_config"]
    assert (root / "classes.txt").read_text(encoding="utf-8").splitlines() == ["person", "vehicle", "cone"]
    assert '  2: "cone"' in (root / "dataset.yaml").read_text(encoding="utf-8")
    originals = [entry for entry in merged["items"] if "source_id" not in entry]
    assert merged["original_images"] == len(originals) == len({entry["sha256"] for entry in originals}) == 4
    assert len({entry["id"] for entry in merged["items"]}) == len(merged["items"])
    for entry in original["items"]:
        retained = next(row for row in merged["items"] if row["id"] == entry["id"])
        assert retained["image"] == entry["image"] and retained["split"] == entry["split"]
    shared = next(entry for entry in originals if entry["photo_id"] == "panel-0")
    assert {source["project"] for source in shared["sources"]} == {first, second}
    added = next(entry for entry in originals if entry["source_project"] == second)
    assert len(added["sources"]) == 2 and added["split"] == "train"
    label = next(name for name in added["files"] if name.startswith("labels/"))
    fields = (root / label).read_text(encoding="utf-8").split()
    assert fields[0] == "2"
    assert list(map(float, fields[1:])) == pytest.approx([.375, .375, 70 / 120, 25 / 60], abs=1e-12)
    assert result["integrity_check"]["passed"] and result["cleanup_warning"] is None
    for name, fingerprint in before.items():
        if name.startswith(("images/", "labels/")):
            assert digest(root / name) == fingerprint
    for project_id in (first, second):
        assert store.overlay(project_id) == overlays[project_id]
    assert all(digest(Path(name)) == fingerprint for name, fingerprint in sources.items())
    repeated, preview = run_export(store, jobs, second, options)
    assert preview["images"] == repeated["incremental"]["added"] == repeated["incremental"]["updated"] == 0
    assert repeated["incremental"]["skipped"] == 3
    run_export(store, jobs, first, options)
    assert json.loads((root / "export_manifest.json").read_bytes())["original_images"] == 4


@pytest.mark.parametrize("conflict", ["class", "geometry", "attributes", "pending", "shape", "shared_update"])
@pytest.mark.parametrize("legacy", [False, True])
def test_yolo_cross_project_conflicts_leave_target_unchanged(yolo_projects, conflict, legacy):
    store, jobs, first, second = yolo_projects
    root, manifest = initial_yolo_export(store, jobs, first)
    if legacy:
        for entry in manifest["items"]:
            entry.pop("source_annotation_sha256", None)
        (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True}
    project_id, name = (first, "panel-0") if conflict == "shared_update" else (second, "zz-copy" if conflict == "pending" else "panel-0")
    if conflict == "shared_update":
        run_export(store, jobs, second, options)
    current = store.detail(project_id, next(item["id"] for item in store.project(project_id).items if item["photo_id"] == name))
    shapes = copy.deepcopy(current["document"]["shapes"])
    if conflict == "class":
        shapes[0]["label"] = "vehicle"
    elif conflict in ("geometry", "pending", "shared_update"):
        shapes[0]["points"][0][0] += 1
    elif conflict == "attributes":
        shapes[0]["attributes"]["occlusion"] = "none"
    else:
        shapes[0].update(shape_type="polygon", points=[[10, 10], [80, 10], [10, 35]])
    save_detection(store, project_id, name, shapes=shapes)
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="同图标注冲突"):
        preview_export(store, project_id, options)
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("legacy", ["revision", "no_output_hash", "missing_revision", "wrong_revision", "wrong_label", "no_source"])
def test_yolo_cross_project_legacy_source_verification(yolo_projects, legacy):
    store, jobs, first, second = yolo_projects
    root, manifest = initial_yolo_export(store, jobs, first)
    shared = next(entry for entry in manifest["items"] if entry["photo_id"] == "panel-0")
    for entry in manifest["items"]:
        entry.pop("source_annotation_sha256", None)
    if legacy == "no_output_hash":
        shared.pop("annotation_sha256", None)
    elif legacy == "missing_revision":
        shared["revision"] += 100
    elif legacy == "wrong_revision":
        changed = save_detection(store, first, "panel-0", label="vehicle")
        shared["revision"] = changed["version"]
    elif legacy == "wrong_label":
        label = next(name for name in shared["files"] if name.startswith("labels/"))
        (root / label).write_text("1 0.375 0.375 0.583333333333 0.416666666667\n", encoding="utf-8")
        shared["files"][label] = {}
    elif legacy == "no_source":
        shared["source_project"] = "unavailable"
    else:
        save_detection(store, first, "panel-0", label="vehicle")
    (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True}
    before = dataset_hashes(root)
    if legacy in ("revision", "no_output_hash"):
        run_export(store, jobs, second, options)
        merged = json.loads((root / "export_manifest.json").read_bytes())
        assert next(entry for entry in merged["items"] if entry["id"] == shared["id"])["source_annotation_sha256"]
        assert merged["original_images"] == 4
    else:
        with pytest.raises(Problem):
            preview_export(store, second, options)
        assert dataset_hashes(root) == before


@pytest.mark.parametrize("extra", [{"merge_projects": False}, {"merge_projects": "yes"},
                                  {"reviewed_only": False}, {"include_images": False}, {"output_task": "segment"}])
def test_yolo_cross_project_requires_compatible_explicit_reviewed_export(yolo_projects, extra):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first)
    before = dataset_hashes(root)
    with pytest.raises(Problem):
        preview_export(store, second, {"format": "yolo", "output_task": "detect", "destination": str(root),
                       "incremental": True, "merge_projects": True, **extra})
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("unit", [None, "image", "directory"])
def test_yolo_cross_project_inherits_target_split_and_legacy_identities(yolo_projects, unit):
    store, jobs, first, second = yolo_projects
    split = {"train": 100, "val": 0, "test": 0, "seed": 7, "unit": unit} if unit else None
    root, manifest = initial_yolo_export(store, jobs, first, split=split)
    for entry in manifest["items"]:
        for key in ("source_project", "source_item", "source_annotation_sha256"):
            entry.pop(key, None)
    (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result, _ = run_export(store, jobs, second, {"format": "yolo", "output_task": "detect", "destination": str(root),
                          "incremental": True, "merge_projects": True})
    merged = json.loads((root / "export_manifest.json").read_bytes())
    assert merged["split_config"] == manifest["split_config"]
    assert result["original_images"] == 4
    assert {entry["split"] for entry in merged["items"]} == {"train" if unit else "unassigned"}
    assert all(entry.get("sources") for entry in merged["items"])


def test_yolo_cross_project_exclusive_source_can_update_without_touching_shared_data(yolo_projects):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first, "gentle")
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True}
    run_export(store, jobs, second, options)
    save_detection(store, second, "zz-copy", status="draft", label="cone")
    save_detection(store, second, "panel-1", label="vehicle")
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="同图标注冲突"):
        preview_export(store, second, options)
    assert dataset_hashes(root) == before
    save_detection(store, first, "panel-1", label="vehicle")
    result, preview = run_export(store, jobs, first, options)
    assert preview["incremental"]["updated"] == 1 and result["original_images"] == 4


def test_yolo_cross_project_all_presets_append_does_not_require_other_project_training_sources(yolo_projects):
    store, jobs, first, second = yolo_projects
    root, original = initial_yolo_export(store, jobs, first, "all",
                                       split={"train": 100, "val": 0, "test": 0, "unit": "image", "seed": 42})
    before = dataset_hashes(root)
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True}
    result, _ = run_export(store, jobs, second, options)
    assert result["original_images"] == 4 and result["augmented_images"] == 32
    manifest = json.loads((root / "export_manifest.json").read_bytes())
    assert manifest["augmentation"] == original["augmentation"]
    for name, fingerprint in before.items():
        if name.startswith(("images/", "labels/")):
            assert digest(root / name) == fingerprint
    repeated, preview = run_export(store, jobs, second, options)
    assert preview["images"] == repeated["incremental"]["updated"] == 0
    save_detection(store, first, "panel-1", label="vehicle")
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="全部历史训练原图"):
        preview_export(store, first, options)
    assert dataset_hashes(root) == before


def test_yolo_cross_project_publish_failure_rolls_back_target(yolo_projects, monkeypatch):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first)
    options = {"format": "yolo", "output_task": "detect", "destination": str(root),
               "incremental": True, "merge_projects": True}
    preview = preview_export(store, second, options)
    before = dataset_hashes(root)
    original = Path.replace

    def fail_manifest(path, target):
        if path.name == "export_manifest.json" and path.parent.name.endswith(".part"):
            raise OSError("simulated YOLO cross-project publish failure")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    record = jobs.start(second, {**options, "preview_token": preview["preview_token"]})
    jobs.worker.join(timeout=15)
    assert not jobs.worker.is_alive()
    record = jobs.get(second, record["id"])
    assert record["status"] == "failed" and "simulated YOLO" in record["error"]
    assert dataset_hashes(root) == before


@pytest.mark.parametrize("task_type", ["segment", "hand_pose"])
def test_yolo_cross_project_rejects_other_source_tasks(yolo_projects, task_type):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first)
    project = store.register({"name": "Other task", "task_type": task_type,
                              "image_root": str(store.project(second).root),
                              "classes": ["hand"] if task_type == "hand_pose" else ["person"]})["id"]
    save_detection(store, project, "panel-0", shapes=[])
    before = dataset_hashes(root)
    with pytest.raises(Problem):
        preview_export(store, project, {"format": "yolo", "destination": str(root),
                       "incremental": True, "merge_projects": True,
                       **({"output_task": "detect"} if task_type == "segment" else {})})
    assert dataset_hashes(root) == before


def test_yolo_cross_project_requires_images_even_when_target_also_excludes_images(yolo_projects):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first, include_images=False)
    before = dataset_hashes(root)
    with pytest.raises(Problem, match="包含原图"):
        preview_export(store, second, {"format": "yolo", "output_task": "detect", "destination": str(root),
                       "incremental": True, "merge_projects": True, "include_images": False})
    assert dataset_hashes(root) == before


def test_yolo_cross_project_new_fingerprints_do_not_require_source_database_history(yolo_projects):
    store, jobs, first, second = yolo_projects
    root, _ = initial_yolo_export(store, jobs, first)
    with store.connect() as connection:
        connection.execute("DELETE FROM annotations WHERE project=?", (first,))
        connection.execute("DELETE FROM revisions WHERE project=?", (first,))
    result, preview = run_export(store, jobs, second, {"format": "yolo", "output_task": "detect",
                                 "destination": str(root), "incremental": True, "merge_projects": True})
    assert result["original_images"] == 4 and preview["incremental"]["deduplicated"] == 2


@pytest.mark.parametrize("damage", ["retained_image", "label", "class_order"])
def test_yolo_cross_project_rejects_damaged_target_without_writes(yolo_projects, damage):
    store, jobs, first, second = yolo_projects
    root, manifest = initial_yolo_export(store, jobs, first)
    entry = next(row for row in manifest["items"] if row["photo_id"] == ("panel-2" if damage == "retained_image" else "panel-0"))
    if damage == "retained_image":
        (root / entry["image"]).unlink()
    elif damage == "label":
        label = next(name for name in entry["files"] if name.startswith("labels/"))
        (root / label).write_text("1 .375 .375 .5 .5\n", encoding="utf-8")
    else:
        (root / "classes.txt").write_text("vehicle\nperson\n", encoding="utf-8")
    before = dataset_hashes(root)
    with pytest.raises(Problem):
        preview_export(store, second, {"format": "yolo", "output_task": "detect", "destination": str(root),
                       "incremental": True, "merge_projects": True})
    assert dataset_hashes(root) == before
