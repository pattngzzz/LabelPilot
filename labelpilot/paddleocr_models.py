import hashlib
import re
from pathlib import Path


MODEL_ROLES = {"detection": "text_detection_model_dir", "recognition": "text_recognition_model_dir"}
DEFAULT_MODELS = {"detection": "PP-OCRv5_server_det", "recognition": "PP-OCRv5_server_rec"}
INFERENCE_SUFFIXES = (".yml", ".yaml", ".pdiparams", ".json", ".pdmodel")


def model_path(value):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("请选择或粘贴 PaddleOCR 推理模型文件 / 文件夹路径")
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("OCR 模型必须使用完整绝对路径")
    try:
        path = path.resolve(strict=True)
        if not (path.is_dir() or path.is_file() and path.suffix.lower() in INFERENCE_SUFFIXES):
            raise ValueError("请选择 .pdiparams、.json、.pdmodel、.yml / .yaml 推理文件或所在文件夹，不能使用训练 .pdparams 或 YOLO .pt")
        return path
    except (OSError, RuntimeError) as exc:
        raise ValueError("OCR 模型文件不存在或无权读取") from exc


def model_directory(value):
    path = model_path(value)
    return path.parent if path.is_file() else path


def _matching_file(files, suffixes, stem, description):
    candidates = [file for file in files if file.suffix.lower() in suffixes]
    matching = [file for file in candidates if stem is not None and file.stem.casefold() == stem.casefold()]
    candidates = matching or candidates
    if not candidates:
        raise ValueError(f"OCR 推理目录缺少 {description}；需要 .yml / .yaml 配置、.pdiparams 权重和 .json / .pdmodel 计算图，请先导出完整推理模型")
    if len({file.stem.casefold() for file in candidates}) != 1:
        raise ValueError(f"OCR 推理目录有多个{description}，无法确定配套关系；请选择具体模型文件，并为配套文件使用相同前缀或单独存放")
    return min(candidates, key=lambda file: suffixes.index(file.suffix.lower()))


def model_files(value):
    selected = model_path(value)
    directory = selected.parent if selected.is_file() else selected
    files = [file for file in directory.iterdir() if file.is_file() and file.suffix.lower() in INFERENCE_SUFFIXES]
    selected_suffix = selected.suffix.lower() if selected.is_file() else None
    weights = selected if selected_suffix == ".pdiparams" else _matching_file(
        files, (".pdiparams",), selected.stem if selected.is_file() else None, ".pdiparams 权重")
    configuration = selected if selected_suffix in (".yml", ".yaml") else _matching_file(
        files, (".yml", ".yaml"), weights.stem, ".yml / .yaml 配置")
    graph = selected if selected_suffix in (".json", ".pdmodel") else _matching_file(
        files, (".json", ".pdmodel"), weights.stem, ".json / .pdmodel 计算图")
    result = [configuration, weights, graph]
    if any(file.stat().st_size == 0 for file in result):
        raise ValueError("OCR 推理目录包含空文件，请重新导出完整推理模型")
    return result


def model_signature(value):
    files = model_files(value)
    return str(files[0].parent), tuple((file.name, file.stat().st_size, file.stat().st_mtime_ns) for file in files)


def inspect_model(value, role):
    import yaml

    if role not in MODEL_ROLES:
        raise ValueError("未知 OCR 模型类型")
    files = model_files(value)
    try:
        configuration = yaml.safe_load(files[0].read_text(encoding="utf-8"))
        name = configuration["Global"]["model_name"]
    except (KeyError, TypeError, OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError("OCR 推理配置缺少有效的 Global.model_name") from exc
    token = "det" if role == "detection" else "rec"
    if not isinstance(name, str) or not re.search(rf"(?:^|_){token}(?:_|$)", name):
        raise ValueError("检测和识别模型不能混用；请选择对应的 _det / _rec 推理模型")
    fingerprints = {}
    filenames = ("inference.yml", "inference.pdiparams", "inference" + files[2].suffix.lower())
    for filename, file in zip(filenames, files):
        fingerprint = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                fingerprint.update(block)
        fingerprints[filename] = fingerprint.hexdigest()
    return {"name": name, "directory": str(files[0].parent), "path": str(model_path(value)),
            "files": {filename: file.name for filename, file in zip(filenames, files)}, "sha256": fingerprints}
