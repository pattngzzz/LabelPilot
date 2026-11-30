import copy
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from labelpilot.augmentation import augmented_variants, plan_augmentation, validate_augmented_sample
from labelpilot.augmentation_geometry import (GEOMETRIC_PRESETS, SHAPE_ADAPTERS, clipped_polygon, geometry_plan,
                                            occlude_polygon, register_shape_adapter, transform_polygon)
from labelpilot.export_jobs import ExportJobs
from labelpilot.exporting import export_project, preview_export
from labelpilot.store import Problem, Store, digest


def settings_for(preset, seed=42, copies=1):
    return plan_augmentation({"split": {}, "augmentation": {"preset": preset, "seed": seed, "copies": copies}})


@pytest.fixture
def geometry_sources(tmp_path):
    sources = []
    for index, size in enumerate(((101, 81), (80, 120), (160, 60), (55, 99))):
        path = tmp_path / f"source-{index}.png"
        with Image.new("RGB", size, "white") as image:
            ImageDraw.Draw(image).rectangle((10, 12, 39, 39), fill=(0, 180, 0))
            image.save(path)
        document = {"imageWidth": size[0], "imageHeight": size[1], "shapes": [
            {"label": f"target-{index}", "shape_type": "rectangle", "points": [[10, 12], [40, 40]],
             "group_id": 9, "attributes": {"original": index}}]}
        sources.append({"id": str(index), "sha256": digest(path), "revision": 1, "path": path, "document": document})
    return sources


@pytest.mark.parametrize("preset", ["mosaic", "stitch"])
@pytest.mark.parametrize("seed", [0, 42, 4294967295])
def test_composite_pixels_and_coordinates_share_actual_integer_resize(geometry_sources, preset, seed):
    sources = geometry_sources
    anchor = sources[0]
    before = copy.deepcopy(sources)
    settings = settings_for(preset, seed, copies=3)
    for _, contents, augmented, provenance in augmented_variants(anchor["path"], anchor["document"], anchor["id"],
                                                                 anchor["sha256"], settings, sources):
        count = validate_augmented_sample(anchor["document"], augmented, contents, settings, provenance, sources)
        assert count == GEOMETRIC_PRESETS[preset]["source_count"]
        assert len({shape["group_id"] for shape in augmented["shapes"]}) == count
        with Image.open(io.BytesIO(contents)).convert("RGB") as image:
            for shape, placement in zip(augmented["shapes"], provenance["operations"]["placements"]):
                source = next(entry for entry in sources if entry["id"] == placement["id"])
                assert shape["label"] == source["document"]["shapes"][0]["label"]
                assert shape["attributes"] == source["document"]["shapes"][0]["attributes"]
                left, top, width, height = placement["box"]
                patch = image.crop((left, top, left + width, top + height))
                mask = Image.new("1", patch.size)
                mask.putdata([green > 90 and green > red * 1.8 and green > blue * 1.8
                              for red, green, blue in np.asarray(patch).reshape(-1, 3).astype(float)])
                bounds = mask.getbbox()
                assert bounds is not None
                actual = [bounds[0] + left, bounds[1] + top, bounds[2] + left, bounds[3] + top]
                expected = [*shape["points"][0], *shape["points"][1]]
                assert max(abs(value - target) for value, target in zip(actual, expected)) <= 1.5
    assert sources == before


def test_fold_has_real_occlusion_and_clips_visible_polygon_without_moving_pixels(tmp_path):
    path = tmp_path / "fold.png"
    with Image.new("RGB", (200, 160), (0, 180, 0)) as image:
        image.save(path)
    document = {"imageWidth": 200, "imageHeight": 160, "shapes": []}
    settings = settings_for("fold")
    source = {"id": "fold", "sha256": digest(path), "revision": 0, "document": document}
    layout = geometry_plan([source], "fold", source["sha256"], settings, 1)
    corner = layout["occlusion"]["corner"]
    horizontal, vertical = (198 if corner in (1, 3) else 2), (158 if corner in (2, 3) else 2)
    document["shapes"] = [
        {"label": "surface", "shape_type": "polygon", "points": [[0, 0], [200, 0], [200, 160], [0, 160]], "attributes": {"unit": "raw"}},
        {"label": "hidden", "shape_type": "rectangle", "points": [[horizontal - 1, vertical - 1], [horizontal + 1, vertical + 1]]},
    ]
    original = copy.deepcopy(document)
    _, contents, augmented, provenance = next(augmented_variants(path, document, "fold", source["sha256"], settings))
    assert validate_augmented_sample(document, augmented, contents, settings, provenance) == 1
    assert provenance["hidden_shapes"] == [{"source_id": "fold", "shape_index": 1, "reason": "fully_occluded"}]
    assert len(augmented["shapes"][0]["points"]) == 5
    assert augmented["shapes"][0]["attributes"] == {"unit": "raw"}
    expected = Image.new("1", (200, 160), 1)
    ImageDraw.Draw(expected).polygon([tuple(point) for point in provenance["operations"]["occlusion"]["triangle"]], fill=0)
    with Image.open(io.BytesIO(contents)).convert("RGB") as actual:
        assert actual.getpixel((horizontal, vertical)) != (0, 180, 0)
        assert actual.getpixel((100, 80))[1] > actual.getpixel((100, 80))[0] * 2
        observed = Image.new("1", actual.size)
        observed.putdata([green > 90 and green > red * 1.8 and green > blue * 1.8
                          for red, green, blue in np.asarray(actual).reshape(-1, 3).astype(float)])
        assert np.count_nonzero(np.asarray(ImageChops.logical_xor(expected, observed))) < 250
    assert document == original


def test_fold_refuses_disconnected_instance_instead_of_joining_fragments():
    polygon = [[0, 0], [8, 0], [8, 8], [6, 8], [6, 2], [2, 2], [2, 8], [0, 8]]
    with pytest.raises(ValueError, match="多部分"):
        clipped_polygon(polygon, [0, 1, -4])


def test_fold_visible_boundary_is_exact_and_fully_hidden_polygon_is_accounted_for():
    actual = clipped_polygon([[0, 0], [8, 0], [8, 8], [0, 8]], [1, 1, -10])
    assert sorted(actual) == [[2.0, 8.0], [8, 2.0], [8, 8]]
    assert clipped_polygon([[0, 0], [2, 0], [2, 2], [0, 2]], [1, 1, -10]) == []


def test_geometry_explicitly_rejects_unadapted_shapes_and_supports_registered_extensions(geometry_sources):
    anchor = geometry_sources[0]
    document = copy.deepcopy(anchor["document"])
    document["shapes"][0].update(shape_type="future_polygon", points=[[10, 12], [40, 12], [40, 40]])
    settings = settings_for("mosaic")
    with pytest.raises(Problem, match="尚未注册"):
        next(augmented_variants(anchor["path"], document, anchor["id"], anchor["sha256"], settings))
    try:
        register_shape_adapter("future_polygon", transform_polygon, occlude_polygon)
        _, contents, augmented, provenance = next(augmented_variants(anchor["path"], document, anchor["id"], anchor["sha256"], settings))
        assert validate_augmented_sample(document, augmented, contents, settings, provenance) == 4
        assert all(shape["shape_type"] == "future_polygon" for shape in augmented["shapes"])
    finally:
        SHAPE_ADAPTERS.pop("future_polygon", None)


def test_composition_rejects_changed_partner_pixels(geometry_sources):
    anchor = geometry_sources[0]
    geometry_sources[1]["path"].write_bytes(b"changed after review")
    with pytest.raises(Problem, match="来源图片已改变"):
        next(augmented_variants(anchor["path"], anchor["document"], anchor["id"], anchor["sha256"],
                                settings_for("mosaic"), geometry_sources))


@pytest.mark.parametrize("preset", GEOMETRIC_PRESETS)
@pytest.mark.parametrize("corruption", ["coordinate", "label", "shape", "operation", "fingerprint"])
def test_geometry_validation_rejects_coordinate_label_and_provenance_corruption(geometry_sources, preset, corruption):
    anchor = geometry_sources[0]
    settings = settings_for(preset)
    sources = geometry_sources if preset != "fold" else None
    _, contents, augmented, provenance = next(augmented_variants(anchor["path"], anchor["document"], anchor["id"],
                                                                anchor["sha256"], settings, sources))
    if corruption == "coordinate":
        augmented["shapes"][0]["points"][0][0] += 1
    elif corruption == "label":
        augmented["shapes"][0]["label"] = "incorrect"
    elif corruption == "shape":
        augmented["shapes"].pop()
    elif corruption == "operation":
        provenance["operations"]["placements"][0]["matrix"][2] += 1
    else:
        augmented["labelpilot"]["image_sha256"] = "incorrect"
    with pytest.raises(Problem, match="一致性校验失败"):
        validate_augmented_sample(anchor["document"], augmented, contents, settings, provenance, sources)


def make_store(tmp_path, task="detect"):
    images = tmp_path / "images"
    images.mkdir()
    for index in range(7):
        with Image.new("RGB", (160, 120), (20 + index * 20, 60, 100)) as image:
            image.save(images / f"image-{index}.png")
    store = Store(tmp_path / "tool")
    project_id = store.register({"name": task, "task_type": task, "image_root": str(images), "classes": ["raw_object"]})["id"]
    for index, row in enumerate(store.project(project_id).items):
        current = store.detail(project_id, row["id"])
        polygon = [[20, 20], [100, 20], [100, 85], [20, 85]]
        current["document"]["shapes"] = [{"label": "raw_object", "shape_type": "polygon" if task == "segment" else "rectangle",
                                          "points": polygon if task == "segment" else [[20, 20], [100, 85]],
                                          "attributes": {"reviewed_by": "human"}}]
        store.save(project_id, row["id"], {**current, "expected_version": current["version"],
                                         "status": "reviewed" if index < 6 else "draft"})
    return store, project_id


@pytest.mark.parametrize("task", ["detect", "segment"])
@pytest.mark.parametrize("format_name", ["yolo", "labelme", "coco"])
@pytest.mark.parametrize("preset", GEOMETRIC_PRESETS)
def test_new_recipes_export_paired_annotations_and_never_sample_validation_or_drafts(tmp_path, task, format_name, preset):
    store, project_id = make_store(tmp_path, task)
    options = {"format": format_name, "split": {"train": 66, "val": 17, "test": 17},
               "augmentation": {"preset": preset, "copies": 2, "seed": 42}}
    before = store.overlay(project_id, include_documents=True)
    result = export_project(store, project_id, options)
    with zipfile.ZipFile(store.home / "exports" / result["filename"]) as archive:
        manifest = json.loads(archive.read("export_manifest.json"))
        assert manifest["integrity_check"]["passed"]
        originals = [entry for entry in manifest["items"] if "source_id" not in entry]
        training = {entry["id"] for entry in originals if entry["split"] == "train"}
        assert len(training) == 4 and len(originals) == 6
        variants = [entry for entry in manifest["items"] if "source_id" in entry]
        assert len(variants) == 8
        for entry in variants:
            assert entry["split"] == "train"
            assert {source["id"] for source in entry["augmentation"]["sources"]} <= training
            with Image.open(io.BytesIO(archive.read(entry["image"]))) as image:
                assert image.size == (160, 120)
            assert entry["sha256"] == hashlib.sha256(archive.read(entry["image"])).hexdigest()
    assert store.overlay(project_id, include_documents=True) == before


def folder_export(jobs, project_id, options):
    record = jobs.start(project_id, options)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        record = jobs.get(project_id, record["id"])
        if record["status"] in ("failed", "completed", "cancelled"):
            jobs.worker.join(timeout=2)
            assert record["status"] == "completed", record
            return record
        time.sleep(.01)
    pytest.fail("geometry export timed out")


@pytest.mark.parametrize("preset", ["mosaic", "stitch", "all"])
def test_composite_cache_and_incremental_dependencies_rebuild_when_partner_labels_change(tmp_path, preset):
    store, project_id = make_store(tmp_path)
    options = {"format": "labelme", "destination": str(store.home), "workers": 2,
               "split": {"train": 66, "val": 17, "test": 17}, "augmentation": {"preset": preset}}
    jobs = ExportJobs(store)
    try:
        initial = folder_export(jobs, project_id, options)
        root = Path(initial["result"]["directory"])
        manifest = json.loads((root / "export_manifest.json").read_bytes())
        training = [entry for entry in manifest["items"] if "source_id" not in entry and entry["split"] == "train"]
        warm = folder_export(jobs, project_id, options)
        assert warm["cache_misses"] == 0 and warm["cache_hits"] > 0
        incremental = {**options, "destination": str(root), "incremental": True}
        assert preview_export(store, project_id, incremental)["images"] == 0
        anchor = training[-1]
        current = store.detail(project_id, anchor["id"])
        current["document"]["shapes"][0]["points"][0][0] += 3
        store.save(project_id, anchor["id"], {**current, "expected_version": current["version"], "status": "reviewed"})
        preview = preview_export(store, project_id, incremental)
        assert preview["incremental"]["updated"] == len(training)
        changed = folder_export(jobs, project_id, {**incremental, "preview_token": preview["preview_token"]})
        independent = manifest["augmentation"]["variants_per_image"] - 2 if preset == "all" else 0
        expected_hits = (len(training) - 1) * independent
        assert changed["cache_hits"] == expected_hits
        assert changed["cache_misses"] == len(training) * manifest["augmentation"]["variants_per_image"] - expected_hits
        assert changed["result"]["integrity_check"]["passed"]
        assert preview_export(store, project_id, incremental)["images"] == 0
    finally:
        jobs.shutdown()


def test_incremental_composition_rejects_scope_missing_historical_training_sources(tmp_path, monkeypatch):
    store, project_id = make_store(tmp_path)
    options = {"format": "labelme", "destination": str(store.home), "split": {"train": 66, "val": 17, "test": 17},
               "augmentation": {"preset": "mosaic"}}
    jobs = ExportJobs(store)
    try:
        initial = folder_export(jobs, project_id, options)
        root = Path(initial["result"]["directory"])
        before = digest(root / "export_manifest.json")
        listing = store.listing

        def limited(*arguments, **keywords):
            result = listing(*arguments, **keywords)
            result["items"] = result["items"][:1]
            return result

        monkeypatch.setattr(store, "listing", limited)
        with pytest.raises(Problem, match="全部历史训练原图"):
            preview_export(store, project_id, {**options, "incremental": True, "destination": str(root)})
        assert digest(root / "export_manifest.json") == before
    finally:
        jobs.shutdown()
