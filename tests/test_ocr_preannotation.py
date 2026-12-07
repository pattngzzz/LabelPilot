import hashlib
import io
import json
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from labelpilot import paddleocr_models
from labelpilot.inference import Inference, Jobs
from labelpilot.ocr_runtime import PaddleOCRRuntime
from labelpilot.paddleocr_models import inspect_model, model_files, model_signature
from labelpilot.server import create_app
from labelpilot.store import Problem, Store


def make_ocr_project(tmp_path, count=1):
    image_root = tmp_path / "images"
    image_root.mkdir()
    for index in range(count):
        Image.new("RGB", (160, 100), "white").save(image_root / f"panel-{index}.png")
    store = Store(tmp_path / "tool")
    project = store.register({"name": "OCR preannotation", "task_type": "ocr",
                              "image_root": str(image_root), "classes": ["text"]})
    return store, project["id"]


def test_ocr_runtime_status_handles_invalid_path_configuration(tmp_path):
    home = tmp_path / "tool"
    data = home / "data"
    data.mkdir(parents=True)
    (data / "ocr_runtime.json").write_text(
        '{"python_executable": null, "model_cache": "D:/cache", '
        '"model_directory": "D:/models", "device": "gpu:0"}',
        encoding="utf-8",
    )

    status = PaddleOCRRuntime(home).status()

    assert status["configured"] is False
    assert status["runtime_available"] is False
    assert "配置路径" in status["message"]


def test_ocr_inference_maps_text_candidates_to_reviewable_shapes(tmp_path, monkeypatch):
    store, project_id = make_ocr_project(tmp_path)
    inference = Inference(store)
    monkeypatch.setattr(inference.ocr_runtime, "predict", lambda *args, **kwargs: (
        [{"points": [[20, 10], [120, 10], [120, 42], [20, 42]], "text": "TEMP 25.0 C", "score": 0.91}],
        {"device": "gpu:0"},
    ))
    item = store.project(project_id).items[0]

    prediction = inference.predict(project_id, item["id"], {"text_det_thresh": 0.35})

    assert prediction["provenance"]["human_reviewed"] is False
    assert prediction["shapes"] == [{
        "label": "text", "shape_type": "polygon",
        "points": [[20.0, 10.0], [120.0, 10.0], [120.0, 42.0], [20.0, 42.0]],
        "text_raw": "TEMP 25.0 C", "readability": "readable", "value_role": "unknown",
        "value_decimal": None, "unit": None, "field_name": None, "channel": None,
        "parent_id": None, "score": 0.91, "text_recognition_confidence": 0.91,
        "prediction_origin": "paddleocr_prediction", "prediction_id": f"{item['id']}:paddleocr:0",
    }]


def test_ocr_batch_saves_predictions_as_pending_review_without_source_edits(tmp_path, monkeypatch):
    store, project_id = make_ocr_project(tmp_path, count=2)
    inference = Inference(store)
    monkeypatch.setattr(inference.ocr_runtime, "predict", lambda *args, **kwargs: (
        [{"points": [[15, 12], [90, 12], [90, 35], [15, 35]], "text": "P 1.25", "score": 0.84}],
        {"device": "gpu:0"},
    ))
    jobs = Jobs(store, inference)
    before = {item["path"]: open(item["path"], "rb").read() for item in store.project(project_id).items}

    job = jobs.start(project_id, {"limit": 2, "text_det_thresh": 0.3})
    deadline = time.monotonic() + 5
    while jobs.lookup(project_id, job["id"])["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.01)

    result = jobs.lookup(project_id, job["id"])
    assert result["status"] == "completed"
    assert result["done"] == 2 and result["failed"] == 0
    for item in store.project(project_id).items:
        current = store.detail(project_id, item["id"])
        assert current["status"] == "predicted"
        assert current["document"]["shapes"][0]["text_raw"] == "P 1.25"
        assert current["document"]["shapes"][0]["prediction_origin"] == "paddleocr_prediction"
        assert open(item["path"], "rb").read() == before[item["path"]]


def make_runtime(tmp_path):
    home = tmp_path / "tool"
    runtime = PaddleOCRRuntime(home)
    runtime.config_path.parent.mkdir(parents=True, exist_ok=True)
    configuration = {"python_executable": sys.executable, "model_cache": str(tmp_path / "cache"),
                     "model_directory": str(tmp_path / "models"), "device": "cpu", "extra": "keep"}
    runtime.config_path.write_text(json.dumps(configuration), encoding="utf-8")
    return runtime


def make_model(tmp_path, name="PP-OCRv5_server_rec", graph="inference.json"):
    directory = tmp_path / name
    directory.mkdir(parents=True)
    (directory / "inference.yml").write_text(f"Global:\n  model_name: {name}\n", encoding="utf-8")
    (directory / graph).write_bytes(b"graph")
    (directory / "inference.pdiparams").write_bytes(b"weights")
    return directory


def test_custom_ocr_models_persist_inspect_roles_and_restore_defaults(tmp_path):
    runtime = make_runtime(tmp_path)
    detection = make_model(tmp_path, "PP-OCRv5_server_det")
    recognition = make_model(tmp_path, graph="inference.pdmodel")

    status = runtime.configure({"text_detection_model_dir": str(detection),
                                "text_recognition_model_dir": str(recognition)})
    assert status["models_downloaded"] and status["configured"]
    assert status["text_detection_model_dir"] == str(detection)
    assert status["text_recognition_model_dir"] == str(recognition)
    assert status["recognition_model"] == recognition.name
    assert json.loads(runtime.config_path.read_text())["extra"] == "keep"
    assert runtime.set_device("gpu:0")["text_recognition_model_dir"] == str(recognition)

    status = runtime.configure({"text_detection_model_dir": None})
    assert status["text_detection_model_dir"] is None
    assert status["text_recognition_model_dir"] == str(recognition)
    status = runtime.configure({"text_recognition_model_dir": ""})
    assert status["text_recognition_model_dir"] is None
    assert "text_recognition_model_name" not in json.loads(runtime.config_path.read_text())


@pytest.mark.parametrize("payload", [
    {}, {"unknown": "model"}, {"device": "cuda"}, {"text_recognition_model_dir": 8},
    {"text_recognition_model_dir": "relative/path"}, {"text_recognition_model_dir": "bad\x00path"},
])
def test_invalid_model_update_keeps_configuration_and_worker(tmp_path, monkeypatch, payload):
    runtime = make_runtime(tmp_path)
    before = runtime.config_path.read_bytes()
    stop = Mock()
    monkeypatch.setattr(runtime, "_stop_worker", stop)
    with pytest.raises(Problem):
        runtime.configure(payload)
    assert runtime.config_path.read_bytes() == before
    stop.assert_not_called()


def test_mismatched_and_incomplete_models_do_not_replace_saved_configuration(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    recognition = make_model(tmp_path)
    before = runtime.config_path.read_bytes()
    stop = Mock()
    monkeypatch.setattr(runtime, "_stop_worker", stop)
    with pytest.raises(Problem, match="不能混用"):
        runtime.configure({"text_detection_model_dir": str(recognition)})
    (recognition / "inference.pdiparams").unlink()
    with pytest.raises(Problem, match="推理目录"):
        runtime.configure({"text_recognition_model_dir": str(recognition)})
    assert runtime.config_path.read_bytes() == before
    stop.assert_not_called()


def test_missing_old_model_can_be_replaced_or_reset(tmp_path):
    runtime = make_runtime(tmp_path)
    value = json.loads(runtime.config_path.read_text())
    value["text_recognition_model_dir"] = str(tmp_path / "deleted-model")
    runtime.config_path.write_text(json.dumps(value))
    assert not runtime.status()["configured"]
    recognition = make_model(tmp_path)
    assert runtime.configure({"text_recognition_model_dir": str(recognition)})["configured"]
    (recognition / "inference.json").unlink()
    assert runtime.configure({"text_recognition_model_dir": None})["configured"]


def test_model_identity_hashes_yaml_and_weight_changes(tmp_path):
    recognition = make_model(tmp_path, "ch_PP-OCRv4_rec_server")
    before = model_signature(str(recognition))
    inspected = inspect_model(str(recognition), "recognition")
    assert inspected["sha256"]["inference.pdiparams"] == hashlib.sha256(b"weights").hexdigest()
    (recognition / "inference.pdiparams").write_bytes(b"updated-weights")
    assert model_signature(str(recognition)) != before
    assert inspect_model(str(recognition), "recognition")["sha256"] != inspected["sha256"]
    (recognition / "inference.yml").write_text("!!python/object/apply:os.system ['echo unsafe']")
    with pytest.raises(ValueError, match="Global.model_name"):
        inspect_model(str(recognition), "recognition")


@pytest.mark.parametrize("renaming", ["none", "weights", "all"])
def test_worker_stages_custom_models_without_changing_sources(tmp_path, monkeypatch, renaming):
    runtime = make_runtime(tmp_path)
    recognition = make_model(tmp_path / "中文路径")
    if renaming == "weights":
        (recognition / "inference.pdiparams").rename(recognition / "华炬识别 V2.pdiparams")
    elif renaming == "all":
        for file in recognition.iterdir():
            file.rename(file.with_name("华炬识别 V2" + file.suffix))
    selection = recognition if renaming == "none" else recognition / "华炬识别 V2.pdiparams"
    originals = {file.name: file.read_bytes() for file in recognition.iterdir()}
    runtime.configure({"text_recognition_model_dir": str(selection)})
    monkeypatch.setattr(runtime, "_inspect_models", lambda python, models:
                        {role: inspect_model(path, role) for role, path in models.items()})
    process = Mock(stdin=io.StringIO(), stdout=io.StringIO())
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr("labelpilot.ocr_runtime.subprocess.Popen", launch)
    runtime._start_worker(*runtime._configuration())
    parameters = json.loads(launch.call_args.kwargs["env"]["LABELPILOT_OCR_MODELS"])
    spec = parameters["recognition"]
    assert spec["source_directory"] == str(recognition)
    assert spec["source_path"] == str(selection)
    assert spec["files"]["inference.pdiparams"] == ("inference.pdiparams" if renaming == "none" else "华炬识别 V2.pdiparams")
    staged = Path(spec["directory"])
    assert staged.parent.name == "custom_models"
    assert inspect_model(str(staged), "recognition")["sha256"] == spec["sha256"]
    assert {file.name: file.read_bytes() for file in recognition.iterdir()} == originals
    assert runtime.signature == runtime._signature(*runtime._configuration())
    runtime.close()


@pytest.mark.parametrize("graph_suffix", [".json", ".pdmodel"])
@pytest.mark.parametrize("renaming", ["weights", "all"])
@pytest.mark.parametrize("selection_kind", ["directory", "weights", "graph", "configuration"])
def test_renamed_model_files_are_paired_by_suffix(tmp_path, graph_suffix, renaming, selection_kind):
    recognition = make_model(tmp_path / "中文目录", graph="inference" + graph_suffix)
    names = {}
    for file in recognition.iterdir():
        rename = renaming == "all" or file.suffix == ".pdiparams"
        suffix = ".yaml" if renaming == "all" and file.suffix == ".yml" else file.suffix
        target = file.with_name("华炬识别 V2" + suffix) if rename else file
        if rename:
            file.rename(target)
        names[file.suffix] = target
    selections = {"directory": recognition, "weights": names[".pdiparams"],
                  "graph": names[graph_suffix], "configuration": names[".yml"]}
    selected = selections[selection_kind]
    spec = inspect_model(f'"{selected}"', "recognition")
    assert spec["path"] == str(selected)
    assert spec["directory"] == str(recognition)
    assert spec["files"]["inference.pdiparams"] == "华炬识别 V2.pdiparams"
    assert spec["sha256"]["inference.pdiparams"] == hashlib.sha256(b"weights").hexdigest()
    assert model_files(str(selected)) == [names[".yml"], names[".pdiparams"], names[graph_suffix]]


def test_multiple_models_require_explicit_selection_and_persist_it(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    directory = tmp_path / "shared_models"
    directory.mkdir()
    payload = {}
    for role, token in (("detection", "det"), ("recognition", "rec")):
        prefix = "huaju_" + token + "_v2"
        (directory / (prefix + ".yaml")).write_text(f"Global:\n  model_name: PP-OCRv5_server_{token}\n")
        (directory / (prefix + ".json")).write_bytes(b"graph")
        selected = directory / (prefix + ".pdiparams")
        selected.write_bytes(role.encode())
        payload[f"text_{role}_model_dir"] = str(selected)
    with pytest.raises(ValueError, match="多个"):
        model_files(str(directory))
    status = runtime.configure(payload)
    for key, selection in payload.items():
        assert status[key] == selection
    assert PaddleOCRRuntime(runtime.home)._configuration()[-1] == {
        "detection": payload["text_detection_model_dir"], "recognition": payload["text_recognition_model_dir"]}
    recognition = directory / "huaju_rec_v2.json"
    assert inspect_model(str(recognition), "recognition")["files"]["inference.pdiparams"] == "huaju_rec_v2.pdiparams"
    with pytest.raises(Problem, match="不能混用"):
        runtime.configure({"text_detection_model_dir": payload["text_recognition_model_dir"]})
    before = runtime.config_path.read_bytes()
    with pytest.raises(Problem, match="多个"):
        runtime.configure({"text_recognition_model_dir": str(directory)})
    assert runtime.config_path.read_bytes() == before
    signature = model_signature(payload["text_recognition_model_dir"])
    Path(payload["text_detection_model_dir"]).write_bytes(b"different detection weights")
    assert model_signature(payload["text_recognition_model_dir"]) == signature
    Path(payload["text_recognition_model_dir"]).write_bytes(b"updated recognition weights")
    assert model_signature(payload["text_recognition_model_dir"]) != signature
    monkeypatch.setattr(runtime, "_inspect_models", lambda python, models:
                        {role: inspect_model(path, role) for role, path in models.items()})
    process = Mock(stdin=io.StringIO(), stdout=io.StringIO())
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr("labelpilot.ocr_runtime.subprocess.Popen", launch)
    runtime._start_worker(*runtime._configuration())
    staged = json.loads(launch.call_args.kwargs["env"]["LABELPILOT_OCR_MODELS"])
    for role, spec in staged.items():
        selected = Path(payload[f"text_{role}_model_dir"])
        assert spec["source_path"] == str(selected)
        assert (Path(spec["directory"]) / "inference.pdiparams").read_bytes() == selected.read_bytes()
    runtime.close()


def test_renamed_models_reject_ambiguous_companions_and_empty_files(tmp_path):
    recognition = make_model(tmp_path)
    weights = recognition / "custom.PDIPARAMS"
    (recognition / "inference.pdiparams").rename(weights)
    assert model_files(str(weights))[1] == weights
    extra_graph = recognition / "other.json"
    extra_graph.write_bytes(b"unrelated graph")
    with pytest.raises(ValueError, match="多个"):
        model_files(str(weights))
    with pytest.raises(ValueError, match="不能混用"):
        inspect_model(str(recognition / "inference.json"), "detection")
    extra_graph.unlink()
    weights.write_bytes(b"")
    with pytest.raises(ValueError, match="空文件"):
        inspect_model(str(weights), "recognition")


def test_model_change_during_preparation_blocks_worker_start(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    recognition = make_model(tmp_path)
    runtime.configure({"text_recognition_model_dir": str(recognition)})

    def inspect_then_change(python, models):
        spec = inspect_model(str(recognition), "recognition")
        (recognition / "inference.yml").write_text("Global:\n  model_name: PP-OCRv5_mobile_rec\n")
        return {"recognition": spec}

    monkeypatch.setattr(runtime, "_inspect_models", inspect_then_change)
    launch = Mock()
    monkeypatch.setattr("labelpilot.ocr_runtime.subprocess.Popen", launch)
    with pytest.raises(Problem, match="权重发生变化"):
        runtime._start_worker(*runtime._configuration())
    launch.assert_not_called()
    assert runtime.process is None


@pytest.mark.parametrize("filename", [None, "inference.yml", "inference.json", "inference.pdiparams", "inference.pdmodel"])
@pytest.mark.parametrize("quotes", ["", '"', "'"])
def test_pasted_ocr_file_or_directory_path_preserves_selection_on_save(tmp_path, filename, quotes):
    runtime = make_runtime(tmp_path)
    recognition = make_model(tmp_path)
    if filename == "inference.pdmodel":
        (recognition / filename).write_bytes(b"legacy graph")
    chosen = recognition / filename if filename else recognition
    selected = f"  {quotes}{chosen}{quotes}  "
    status = runtime.configure({"text_recognition_model_dir": selected})
    assert status["text_recognition_model_dir"] == str(chosen)
    assert status["model_selection_available"] is True


def test_unsupported_checkpoint_path_does_not_change_configuration(tmp_path):
    runtime = make_runtime(tmp_path)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not an OCR inference model")
    before = runtime.config_path.read_bytes()
    with pytest.raises(Problem):
        runtime.configure({"text_recognition_model_dir": str(checkpoint)})
    assert runtime.config_path.read_bytes() == before


def test_ocr_model_routes_require_session_and_idle_runtime(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    app = create_app(runtime.home)
    recognition = make_model(tmp_path)
    with TestClient(app) as client:
        headers = {"X-LabelPilot-Token": app.state.token}
        payload = {"text_recognition_model_dir": str(recognition)}
        assert client.post("/api/ocr/runtime", json=payload).status_code == 403
        assert client.get("/api/ocr/runtime").json()["model_selection_available"] is True
        assert client.post("/api/ocr/runtime", json=payload, headers=headers).status_code == 200
        before = runtime.config_path.read_bytes()
        for busy in ("job", "lock", "exclusive"):
            if busy == "job":
                app.state.jobs.records["test-job"] = {"status": "running"}
            elif busy == "lock":
                app.state.inference.lock.acquire()
            else:
                app.state.inference.exclusive.set()
            try:
                assert client.post("/api/ocr/runtime", json={"text_recognition_model_dir": None},
                                   headers=headers).status_code == 409
                assert runtime.config_path.read_bytes() == before
            finally:
                app.state.jobs.records.clear()
                if busy == "lock":
                    app.state.inference.lock.release()
                app.state.inference.exclusive.clear()


def test_ocr_browsing_uses_shared_model_endpoint_and_never_loads_weights(tmp_path, monkeypatch):
    store, project_id = make_ocr_project(tmp_path)
    app = create_app(store.home)
    recognition = make_model(tmp_path / "中文模型目录")
    (recognition / "best.pt").write_bytes(b"YOLO model")
    (recognition / "inference.pdmodel").write_bytes(b"legacy graph")
    (recognition / "training.pdparams").write_bytes(b"training checkpoint")
    (recognition / "自定义识别.PDIPARAMS").write_bytes(b"custom weights")
    (recognition / "自定义识别.yaml").write_bytes(b"custom configuration")
    (recognition / "自定义识别.json").write_bytes(b"custom graph")
    (recognition / "nested").mkdir()
    inspect = Mock(side_effect=AssertionError("Browsing must not inspect or load a model"))
    monkeypatch.setattr(app.state.inference.ocr_runtime, "_inspect_models", inspect)
    before = store.registry_path.read_bytes()
    address = f"/api/projects/{project_id}/model/browse"
    with TestClient(app) as client:
        headers = {"X-LabelPilot-Token": app.state.token}
        request = {"path": str(recognition), "kind": "ocr"}
        assert client.post(address, json=request).status_code == 403
        assert client.post(address, json=request, headers={**headers, "Origin": "https://evil.example"}).status_code == 403
        result = client.post(address, json=request, headers=headers).json()
        assert result["path"] == str(recognition)
        assert {row["name"] for row in result["files"]} == {
            "inference.json", "inference.yml", "inference.pdiparams", "inference.pdmodel",
            "自定义识别.PDIPARAMS", "自定义识别.yaml", "自定义识别.json"}
        assert [row["name"] for row in result["directories"]] == ["nested"]
        request["path"] = f'"{recognition / "inference.json"}"'
        result = client.post(address, json=request, headers=headers).json()
        assert result["path"] == str(recognition)
        request["path"] = str(recognition / "自定义识别.PDIPARAMS")
        assert client.post(address, json=request, headers=headers).json()["path"] == str(recognition)
        default = client.post(address, json={"kind": "ocr"}, headers=headers)
        assert default.status_code == 200
        for path in (str(tmp_path / "missing"), "bad\x00path", "relative", str(recognition / "best.pt"), []):
            assert client.post(address, json={"path": path, "kind": "ocr"}, headers=headers).status_code == 422
        yolo = client.post(address, json={"path": str(recognition)}, headers=headers).json()
        assert [row["name"] for row in yolo["files"]] == ["best.pt"]
    inspect.assert_not_called()
    assert store.registry_path.read_bytes() == before


def test_custom_model_identity_is_recorded_in_reviewable_prediction(tmp_path, monkeypatch):
    store, project_id = make_ocr_project(tmp_path)
    inference = Inference(store)
    identity = {"name": "PP-OCRv5_mobile_rec", "directory": "D:/custom/rec", "sha256": {"inference.pdiparams": "abc"}}
    monkeypatch.setattr(inference.ocr_runtime, "predict", lambda *args, **kwargs: (
        [], {"device": "cpu", "detection_model": "PP-OCRv5_mobile_det",
             "recognition_model": identity["name"], "models": {"recognition": identity}},
    ))
    item = store.project(project_id).items[0]
    prediction = inference.predict(project_id, item["id"], {})
    assert prediction["provenance"]["recognition_model"] == identity["name"]
    assert prediction["provenance"]["models"]["recognition"] == identity
    assert prediction["provenance"]["human_reviewed"] is False


def test_worker_accepts_legacy_staged_model_identity(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    recognition = make_model(tmp_path)
    spec = inspect_model(str(recognition), "recognition")
    legacy = {key: spec[key] for key in ("name", "directory", "sha256")}
    legacy["source_directory"] = str(recognition)
    image = tmp_path / "panel.png"
    Image.new("RGB", (80, 40), "white").save(image)
    engine = Mock()
    engine.predict.return_value = [{}]
    monkeypatch.setitem(sys.modules, "paddleocr_models", paddleocr_models)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Mock(return_value=engine)))
    monkeypatch.setenv("LABELPILOT_OCR_MODELS", json.dumps({"recognition": legacy}))
    monkeypatch.setenv("LABELPILOT_OCR_DEVICE", "cpu")
    request = {"id": "legacy", "command": "predict", "image_path": str(image)}
    monkeypatch.setattr(sys, "argv", [str(runtime.worker_path)])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request) + '\n{"command":"shutdown"}\n'))
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    runpy.run_path(str(runtime.worker_path), run_name="__main__")
    response = json.loads(output.getvalue())
    assert response["ok"]
    assert response["runtime"]["models"]["recognition"]["directory"] == str(recognition)
    assert response["runtime"]["models"]["recognition"]["sha256"] == legacy["sha256"]
