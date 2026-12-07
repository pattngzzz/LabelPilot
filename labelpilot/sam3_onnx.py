import hashlib
import io
import math
from collections import OrderedDict
from pathlib import Path


IMAGE_ENCODER = "sam3_image_encoder.onnx"
LANGUAGE_ENCODER = "sam3_language_encoder.onnx"
DECODER = "sam3_decoder.onnx"
MODEL_FILES = (IMAGE_ENCODER, LANGUAGE_ENCODER, DECODER)
MAX_DECODE_CACHE_BYTES = 128 * 1024 * 1024


def graph_tensors(graph):
    import onnx

    yield from graph.initializer
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.TENSOR:
                yield attribute.t
            elif attribute.type == onnx.AttributeProto.TENSORS:
                yield from attribute.tensors
            elif attribute.type == onnx.AttributeProto.GRAPH:
                yield from graph_tensors(attribute.g)
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for nested in attribute.graphs:
                    yield from graph_tensors(nested)


def validate_bundle(directory):
    import onnx

    root = Path(directory).resolve(strict=True)
    for name in (*MODEL_FILES, "tokenizer.json"):
        if not (root / name).is_file():
            raise ValueError(f"SAM3 ONNX 文件缺失：{name}")
    for name in MODEL_FILES:
        model = onnx.load_model(str(root / name), load_external_data=False)
        for tensor in graph_tensors(model.graph):
            if tensor.data_location != onnx.TensorProto.EXTERNAL:
                continue
            data = {entry.key: entry.value for entry in tensor.external_data}
            location = data.get("location", "")
            external = (root / location).resolve()
            if not location or not external.is_relative_to(root) or not external.is_file():
                raise ValueError(f"SAM3 ONNX 外部数据缺失或越界：{location}")
            offset = int(data.get("offset", "0"))
            length = int(data.get("length", math.prod(tensor.dims) *
                                  onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type).itemsize))
            if offset < 0 or length < 0 or offset + length > external.stat().st_size:
                raise ValueError(f"SAM3 ONNX 外部数据不完整：{location}，至少需要 {offset + length} 字节")
    return root


def prepare_image(image, shape, tensor_type):
    import cv2
    import numpy as np

    if len(shape) not in (3, 4) or not all(isinstance(size, int) and size > 0 for size in shape[-2:]):
        raise ValueError("SAM3 图像编码器输入尺寸不受支持")
    pixels = np.asarray(image.convert("RGB"))
    pixels = cv2.resize(pixels, (shape[-1], shape[-2]), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
    if tensor_type == "tensor(float)":
        pixels = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.5
    elif tensor_type != "tensor(uint8)":
        raise ValueError("SAM3 图像编码器输入类型不受支持")
    if len(shape) == 4:
        pixels = pixels[None]
    return np.ascontiguousarray(pixels)


def text_tokens(tokenizer, prompt):
    import numpy as np

    identifiers = tokenizer.encode(prompt).ids
    if len(identifiers) > 32:
        raise ValueError("SAM3 对象描述过长，请缩短至 30 个 CLIP 词元以内")
    tokens = np.zeros((1, 32), dtype=np.int64)
    tokens[0, :len(identifiers)] = identifiers
    return tokens


class Sam3OnnxRuntime:
    def __init__(self, directory, device):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.root = validate_bundle(directory)
        self.device = device
        if device == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("所选 SAM3 环境无法使用 CUDA")
                ort.preload_dlls()
            except ImportError as error:
                raise RuntimeError("CUDA ONNX 环境需安装兼容的 PyTorch / CUDA DLL") from error
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("所选环境缺少 ONNX Runtime CUDA 支持，未回退到 CPU")
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if self.tokenizer.token_to_id("<|startoftext|>") != 49406 or self.tokenizer.token_to_id("<|endoftext|>") != 49407:
            raise ValueError("请选择匹配 SAM3 的 CLIP tokenizer.json")
        self.sessions = {}
        for name in MODEL_FILES:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.enable_mem_pattern = False
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
            session = ort.InferenceSession(str(self.root / name), sess_options=options, providers=providers)
            session.disable_fallback()
            if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
                raise RuntimeError(f"{name} 未成功启用 CUDA，已拒绝 CPU 回退")
            self.sessions[name] = session
        encoder = self.sessions[IMAGE_ENCODER]
        decoder = self.sessions[DECODER]
        decoder_inputs = {value.name for value in decoder.get_inputs()}
        self.image_features = [value.name for value in encoder.get_outputs() if value.name in decoder_inputs]
        self.encoded_image = None
        self.language_cache = OrderedDict()
        self.decode_cache = OrderedDict()
        self.decode_cache_bytes = 0

    def encode_image(self, image_path):
        from PIL import Image

        data = Path(image_path).read_bytes()
        key = hashlib.sha256(data).digest()
        if self.encoded_image is not None and self.encoded_image[0] == key:
            return self.encoded_image[1]
        # Keep only the most recent image and its decoded results.
        self.encoded_image = None
        self.decode_cache.clear()
        self.decode_cache_bytes = 0
        with Image.open(io.BytesIO(data)) as source:
            if source.getexif().get(274, 1) != 1:
                raise ValueError("原图包含 EXIF 旋转，已拒绝应用以避免坐标偏移")
            image = source.convert("RGB")
        encoder = self.sessions[IMAGE_ENCODER]
        image_input = encoder.get_inputs()[0]
        pixels = prepare_image(image, image_input.shape, image_input.type)
        if self.device == "cuda":
            binding = encoder.io_binding()
            binding.bind_cpu_input(image_input.name, pixels)
            for name in self.image_features:
                binding.bind_output(name, "cuda")
            encoder.run_with_iobinding(binding)
            values = binding.get_outputs()
        else:
            values = encoder.run(self.image_features, {image_input.name: pixels})
        encoded = dict(zip(self.image_features, values)), image.width, image.height
        self.encoded_image = key, encoded
        return encoded

    def encode_prompt(self, prompt):
        if prompt in self.language_cache:
            self.language_cache.move_to_end(prompt)
            return self.language_cache[prompt]
        language = self.sessions[LANGUAGE_ENCODER]
        names = ("text_attention_mask", "text_memory", "text_embeds")
        values = dict(zip(names, language.run(list(names), {"tokens": text_tokens(self.tokenizer, prompt)})))
        self.language_cache[prompt] = values
        if len(self.language_cache) > 64:
            self.language_cache.popitem(last=False)
        return values

    def predict(self, image_path, prompt, threshold, *, box=None, encoded=None):
        if encoded is None:
            encoded = self.encode_image(image_path)
        _, width, height = encoded
        if self.encoded_image is None or encoded is not self.encoded_image[1]:
            masks, scores = self.decode(encoded, prompt, box)
            return masks, scores, width, height
        # The ONNX graph returns raw results. The worker filters and crops them per task.
        key = prompt, tuple(box) if box is not None else None
        if key in self.decode_cache:
            self.decode_cache.move_to_end(key)
            masks, scores = self.decode_cache[key]
            return masks, scores, width, height
        masks, scores = self.decode(encoded, prompt, box)
        size = masks.nbytes + scores.nbytes
        if 0 < size <= MAX_DECODE_CACHE_BYTES:
            while self.decode_cache_bytes + size > MAX_DECODE_CACHE_BYTES:
                _, (old_masks, old_scores) = self.decode_cache.popitem(last=False)
                self.decode_cache_bytes -= old_masks.nbytes + old_scores.nbytes
            self.decode_cache[key] = masks, scores
            self.decode_cache_bytes += size
        return masks, scores, width, height

    def decode(self, encoded, prompt, box):
        import numpy as np

        image_outputs, width, height = encoded
        language_outputs = self.encode_prompt(prompt)
        coordinates = np.zeros((1, 1, 4), dtype=np.float32)
        if box is not None:
            left, top, right, bottom = box
            coordinates[0, 0] = [(left + right) / (2 * width), (top + bottom) / (2 * height),
                                 (right - left) / width, (bottom - top) / height]
        decoder = self.sessions[DECODER]
        inputs = {**image_outputs, "original_height": np.array(height, dtype=np.int64),
                  "original_width": np.array(width, dtype=np.int64),
                  "language_mask": language_outputs["text_attention_mask"],
                  "language_features": language_outputs["text_memory"],
                  "language_embeds": language_outputs["text_embeds"],
                  "box_coords": coordinates,
                  "box_labels": np.ones((1, 1), dtype=np.int64),
                  "box_masks": np.full((1, 1), box is None, dtype=np.bool_)}
        names = ("masks", "scores")
        inputs = {value.name: inputs[value.name] for value in decoder.get_inputs()}
        if self.device == "cuda":
            binding = decoder.io_binding()
            for name, value in inputs.items():
                if name in image_outputs:
                    binding.bind_ortvalue_input(name, value)
                else:
                    binding.bind_cpu_input(name, value)
            for name in names:
                binding.bind_output(name, "cpu")
            decoder.run_with_iobinding(binding)
            masks, scores = binding.copy_outputs_to_cpu()
        else:
            masks, scores = decoder.run(list(names), inputs)
        return masks, scores
