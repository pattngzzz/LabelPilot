import copy
import hashlib
import json
import math
import random

from PIL import Image, ImageChops, ImageDraw

from .tasks import mask_shape, paint_semantic_region, read_mask, semantic_mask


GEOMETRIC_PRESETS = {
    "mosaic": {"name": "马赛克（四图合成）", "source_count": 4,
               "description": "仅从已审核训练图选取四张，完整缩放后分格合成，不裁切或相互覆盖；同步缩放、平移全部框和轮廓。训练图不足四张时允许重复取图。"},
    "stitch": {"name": "拼接（双图横向 / 纵向）", "source_count": 2,
               "description": "仅从已审核训练图选取两张，完整缩放后横向或纵向拼接，白底补边；不裁切，所有标注使用同一缩放和平移参数。"},
    "fold": {"name": "折角遮挡（含折痕）", "source_count": 1,
             "description": "在随机角落模拟不透明三角折页和折痕；按可见区域重算框、裁剪轮廓，完全遮挡对象记录后移除。不能可靠裁剪的复杂轮廓会中止导出。原图与人工标注不变。"},
}
SHAPE_ADAPTERS = {}
ROTATE_IMAGE = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}


class AugmentationSources:
    def __init__(self, sources):
        self.entries = tuple(sorted(sources, key=lambda entry: entry["id"]))
        self.by_id = {source["id"]: source for source in self.entries}
        if len(self.by_id) != len(self.entries):
            raise ValueError("增强来源身份重复")
        self.indices = {source["id"]: index for index, source in enumerate(self.entries)}
        self.signature = source_signature(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)


def register_shape_adapter(shape_type, transform, occlude):
    if not isinstance(shape_type, str) or not callable(transform) or not callable(occlude):
        raise ValueError("增强形状适配器必须提供类型、坐标变换和遮挡处理")
    SHAPE_ADAPTERS[shape_type] = (transform, occlude)


def source_signature(sources):
    if isinstance(sources, AugmentationSources):
        return sources.signature
    records = [{key: source[key] for key in ("id", "sha256", "revision", "document")}
               for source in sorted(sources, key=lambda entry: entry["id"])]
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def transform_point(point, matrix):
    horizontal, vertical = point
    return [matrix[0] * horizontal + matrix[1] * vertical + matrix[2],
            matrix[3] * horizontal + matrix[4] * vertical + matrix[5]]


def orthogonal_geometry(width, height, horizontal, angle):
    if horizontal:
        return (-1, 0, width, 0, 1, 0), (width, height), Image.Transpose.FLIP_LEFT_RIGHT
    matrix = {0: (1, 0, 0, 0, 1, 0), 90: (0, 1, 0, -1, 0, width),
              180: (-1, 0, width, 0, -1, height), 270: (0, -1, height, 1, 0, 0)}[angle]
    size = (height, width) if angle in (90, 270) else (width, height)
    return matrix, size, ROTATE_IMAGE.get(angle)


def task_documents(document, task_type):
    if "tasks" in document:
        return {task: layer["document"] for task, layer in document["tasks"].items()}
    return {task_type: document}


def transform_hand(shape, matrix):
    result = transform_rectangle(shape, matrix)
    result["keypoints"] = [[*transform_point((x, y), matrix), visibility] if visibility else [0, 0, 0]
                           for x, y, visibility in shape["keypoints"]]
    return result


def occlude_hand(shape, boundary):
    if not clipped_polygon(rectangle_polygon(shape), boundary):
        return None
    result = copy.deepcopy(shape)
    result["keypoints"] = [[x, y, 1 if visibility and boundary[0] * x + boundary[1] * y + boundary[2] <= 0
                            else visibility] for x, y, visibility in shape["keypoints"]]
    return result


def shape_pixels(shape, width, height):
    if shape["shape_type"] == "mask":
        return read_mask(shape), (*shape["points"][0], *shape["points"][1])
    radius = shape.get("radius", 0)
    xs, ys = zip(*shape["points"])
    left, top = max(0, math.floor(min(xs) - radius)), max(0, math.floor(min(ys) - radius))
    right, bottom = min(width, math.ceil(max(xs) + radius) + 1), min(height, math.ceil(max(ys) + radius) + 1)
    if right <= left or bottom <= top:
        return None, None
    pixels = Image.new("L", (right - left, bottom - top))
    paint_semantic_region(pixels, {**shape, "points": [[x - left, y - top] for x, y in shape["points"]]}, 255)
    return pixels, (left, top, right, bottom)


def raster_shape(shape, source_size, matrix, transpose=None, visible=None):
    pixels, bounds = shape_pixels(shape, *source_size)
    if pixels is None:
        return None
    left, top, right, bottom = bounds
    x, y = transform_point((left, top), matrix)
    end_x, end_y = transform_point((right, bottom), matrix)
    if transpose is not None:
        pixels = pixels.transpose(transpose)
        offset_x, offset_y = round(min(x, end_x)), round(min(y, end_y))
    elif matrix[0] != 1 or matrix[4] != 1:
        # Rasterize from the uncropped tile so nearest-neighbour sampling also matches at half-pixel ties.
        size = round(source_size[0] * matrix[0]), round(source_size[1] * matrix[4])
        with Image.new("L", source_size) as tile:
            tile.paste(pixels, (left, top))
            pixels = tile.resize(size, Image.Resampling.NEAREST)
        offset_x, offset_y = matrix[2], matrix[5]
    else:
        offset_x, offset_y = round(x), round(y)
    if visible is not None:
        region = (offset_x, offset_y, offset_x + pixels.width, offset_y + pixels.height)
        pixels.paste(0, mask=visible.crop(region))
    encoded = mask_shape(pixels)
    if encoded is None:
        return None
    encoded["points"] = [[px + offset_x, py + offset_y] for px, py in encoded["points"]]
    return {**{key: value for key, value in shape.items() if key != "radius"}, **encoded}


def orthogonal_document(document, horizontal, angle, task_type):
    result = copy.deepcopy(document)
    width, height = document["imageWidth"], document["imageHeight"]
    matrix, size, transpose = orthogonal_geometry(width, height, horizontal, angle)
    if transpose is None:
        return result
    result["imageWidth"], result["imageHeight"] = size
    for task, layer in task_documents(result, task_type).items():
        layer["imageWidth"], layer["imageHeight"] = size
        transformed = []
        for shape in layer["shapes"]:
            if shape["shape_type"] in ("mask", "brush") or task == "semantic" and shape["shape_type"] == "polygon":
                mapped = raster_shape(shape, (width, height), matrix, transpose)
            elif shape["shape_type"] == "hand":
                mapped = transform_hand(shape, matrix)
            else:
                # Keep vertex order for existing rectangle/polygon exports and cache entries.
                mapped = {**shape, "points": [transform_point(point, matrix) for point in shape["points"]]}
                if task == "ocr" and "rotation" in shape:
                    mapped["rotation"] = (-shape["rotation"] if horizontal else shape["rotation"] - angle) % 360
            if mapped is not None:
                transformed.append(mapped)
        layer["shapes"] = transformed
    return result


def rectangle_polygon(shape):
    points = shape["points"]
    if len(points) != 2:
        return copy.deepcopy(points)
    horizontal, vertical = zip(*points)
    left, right, top, bottom = min(horizontal), max(horizontal), min(vertical), max(vertical)
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def bounded_rectangle(points):
    horizontal, vertical = zip(*points)
    return [[min(horizontal), min(vertical)], [max(horizontal), max(vertical)]]


def transform_rectangle(shape, matrix):
    result = copy.deepcopy(shape)
    points = [transform_point(point, matrix) for point in rectangle_polygon(shape)]
    result["points"] = bounded_rectangle(points) if len(shape["points"]) == 2 else points
    return result


def transform_polygon(shape, matrix):
    result = copy.deepcopy(shape)
    result["points"] = [transform_point(point, matrix) for point in shape["points"]]
    return result


def clipped_polygon(points, boundary):
    distances = [boundary[0] * point[0] + boundary[1] * point[1] + boundary[2] for point in points]
    crossings = sum((distance < -1e-9) != (distances[index - 1] < -1e-9)
                    for index, distance in enumerate(distances))
    if crossings > 2:
        raise ValueError("折角会把实例轮廓切成多部分；当前格式不能可靠表达，请换种子或单独导出其他增强")
    result = []
    for index, point in enumerate(points):
        previous, distance, previous_distance = points[index - 1], distances[index], distances[index - 1]
        if (distance < 0) != (previous_distance < 0):
            fraction = previous_distance / (previous_distance - distance)
            result.append([previous[0] + fraction * (point[0] - previous[0]),
                           previous[1] + fraction * (point[1] - previous[1])])
        if distance >= 0:
            result.append(list(point))
    unique = []
    for point in result:
        if not unique or any(abs(actual - expected) > 1e-9 for actual, expected in zip(point, unique[-1])):
            unique.append(point)
    if len(unique) > 1 and all(abs(actual - expected) <= 1e-9 for actual, expected in zip(unique[0], unique[-1])):
        unique.pop()
    area = abs(sum(point[0] * unique[index - 1][1] - point[1] * unique[index - 1][0]
                   for index, point in enumerate(unique))) / 2
    return unique if len(unique) >= 3 and area > 1e-8 else []


def occlude_rectangle(shape, boundary):
    points = clipped_polygon(rectangle_polygon(shape), boundary)
    if not points:
        return None
    result = copy.deepcopy(shape)
    result["points"] = bounded_rectangle(points)
    result.pop("rotation", None)
    return result


def occlude_polygon(shape, boundary):
    points = clipped_polygon(shape["points"], boundary)
    if not points:
        return None
    result = copy.deepcopy(shape)
    result["points"] = points
    return result


register_shape_adapter("rectangle", transform_rectangle, occlude_rectangle)
register_shape_adapter("polygon", transform_polygon, occlude_polygon)
register_shape_adapter("hand", transform_hand, occlude_hand)


def geometry_plan(sources, source_id, source_sha256, settings, variant):
    material = f"labelpilot-geometry-v1:{settings['seed']}:{source_id}:{source_sha256}:{settings['preset']}:{variant}"
    generator = random.Random(int.from_bytes(hashlib.sha256(material.encode()).digest(), "big"))
    sources = sources if isinstance(sources, AugmentationSources) else AugmentationSources(sources)
    anchor = sources.by_id[source_id]
    document = anchor["document"]
    width, height = document["imageWidth"], document["imageHeight"]
    count = GEOMETRIC_PRESETS[settings["preset"]]["source_count"]
    if settings["preset"] == "fold":
        corner = generator.randrange(4)
        leg_x, leg_y = generator.uniform(.2, .5) * width, generator.uniform(.2, .5) * height
        origin = [width if corner in (1, 3) else 0, height if corner in (2, 3) else 0]
        sign_x, sign_y = (-1 if origin[0] else 1), (-1 if origin[1] else 1)
        boundary = [sign_x / leg_x, sign_y / leg_y, -sign_x * origin[0] / leg_x - sign_y * origin[1] / leg_y - 1]
        triangle = [origin, [origin[0] + sign_x * leg_x, origin[1]], [origin[0], origin[1] + sign_y * leg_y]]
        return {"size": [width, height], "placements": [{"id": source_id, "matrix": [1, 0, 0, 0, 1, 0],
                  "box": [0, 0, width, height]}], "occlusion": {"corner": corner, "triangle": triangle,
                  "boundary": boundary, "shade": generator.randint(198, 235), "crease": max(1, min(width, height) // 250)}}
    anchor_index = sources.indices[source_id]
    chosen_indices = generator.sample(range(len(sources) - 1), min(count - 1, len(sources) - 1))
    others = [sources.entries[index + (index >= anchor_index)] for index in chosen_indices]
    candidates = [anchor, *others]
    chosen = [candidates[index % len(candidates)] for index in range(count)]
    if count == 4:
        width, height = max(2, width), max(2, height)
        middle_x = max(1, min(width - 1, round(width * generator.uniform(.35, .65))))
        middle_y = max(1, min(height - 1, round(height * generator.uniform(.35, .65))))
        cells = [(0, 0, middle_x, middle_y), (middle_x, 0, width, middle_y),
                 (0, middle_y, middle_x, height), (middle_x, middle_y, width, height)]
    elif generator.randrange(2):
        width = max(2, width)
        middle_x = max(1, min(width - 1, round(width * generator.uniform(.35, .65))))
        cells = [(0, 0, middle_x, height), (middle_x, 0, width, height)]
    else:
        height = max(2, height)
        middle_y = max(1, min(height - 1, round(height * generator.uniform(.35, .65))))
        cells = [(0, 0, width, middle_y), (0, middle_y, width, height)]
    placements = []
    for source, (left, top, right, bottom) in zip(chosen, cells):
        source_width, source_height = source["document"]["imageWidth"], source["document"]["imageHeight"]
        scale = min((right - left) / source_width, (bottom - top) / source_height)
        target_width = max(1, min(right - left, round(source_width * scale)))
        target_height = max(1, min(bottom - top, round(source_height * scale)))
        offset_x, offset_y = left + (right - left - target_width) // 2, top + (bottom - top - target_height) // 2
        placements.append({"id": source["id"], "matrix": [target_width / source_width, 0, offset_x,
                           0, target_height / source_height, offset_y],
                           "box": [offset_x, offset_y, target_width, target_height]})
    return {"size": [width, height], "placements": placements, "occlusion": None}


def fold_area(plan):
    if not plan["occlusion"]:
        return None
    mask = Image.new("L", tuple(plan["size"]))
    draw_fold(mask, plan["occlusion"], 255, 255)
    return mask


def draw_fold(image, occlusion, fill, crease):
    draw = ImageDraw.Draw(image)
    corners = [tuple(point) for point in occlusion["triangle"]]
    draw.polygon(corners, fill=fill)
    draw.line(corners[1:], fill=crease, width=occlusion["crease"])


def map_ocr_shape(shape, matrix, source_size, occluded):
    from .ocr import ignore_transcription, recognition_dimensions, text_points
    from .tasks import simple_polygon

    points = text_points(shape)
    width, height = source_size
    truncated = False
    for edge in ((1, 0, 0), (0, 1, 0), (-1, 0, width), (0, -1, height)):
        if any(edge[0] * x + edge[1] * y + edge[2] < 0 for x, y in points):
            points = clipped_polygon(points, edge)
            truncated = True
        if not points:
            return None
    result = (transform_polygon({**shape, "points": points}, matrix) if truncated else
              SHAPE_ADAPTERS[shape["shape_type"]][0](shape, matrix))
    if truncated:
        result["shape_type"] = "polygon"
        result.pop("rotation", None)
    points = text_points(result)
    if not simple_polygon(points):
        return None
    if occluded:
        # A single ignore region can cover cut text even when its visible pixels are disconnected.
        pixels, bounds = shape_pixels({"shape_type": "polygon", "points": points}, width, height)
        if pixels is None:
            return None
        area = occluded.crop(bounds)
        if ImageChops.subtract(pixels, area).getbbox() is None:
            return None
        truncated |= ImageChops.multiply(pixels, area).getbbox() is not None
    if truncated or (result.get("readability", "readable") == "readable" and min(recognition_dimensions(points)) < 2):
        ignore_transcription(result)
    return result


def geometry_document(sources, plan, task_type=None, mask_instances=False):
    by_id = sources.by_id if isinstance(sources, AugmentationSources) else {source["id"]: source for source in sources}
    result = copy.deepcopy(by_id[plan["placements"][0]["id"]]["document"])
    needs_pixels = any(shape["shape_type"] in ("hand", "mask", "brush") for shape in result["shapes"])
    result["imageWidth"], result["imageHeight"] = plan["size"]
    layers = task_documents(result, task_type)
    for layer in layers.values():
        layer["imageWidth"], layer["imageHeight"] = plan["size"]
        layer["shapes"] = []
    hidden, groups = [], {}
    occlusion = plan["occlusion"]
    boundary = occlusion["boundary"] if occlusion else None
    needs_pixels = needs_pixels or "ocr" in layers or "semantic" in layers or "hand_pose" in layers or mask_instances
    occluded = fold_area(plan) if needs_pixels else None
    composite = len(plan["placements"]) > 1
    if "semantic" in layers:
        plan["semantic_backgrounds"] = []
    for tile, placement in enumerate(plan["placements"]):
        source = by_id[placement["id"]]
        size = source["document"]["imageWidth"], source["document"]["imageHeight"]
        matrix = placement["matrix"]
        for task, layer in task_documents(source["document"], task_type).items():
            if task == "semantic" and layer["shapes"]:
                plan["semantic_backgrounds"].append(tile)
            for index, shape in enumerate(layer["shapes"]):
                kind = shape["shape_type"]
                if task == "ocr":
                    mapped = map_ocr_shape(shape, matrix, size, occluded)
                elif kind in ("mask", "brush") or task == "semantic" and kind == "polygon":
                    mapped = raster_shape(shape, size, matrix, visible=occluded)
                else:
                    adapter = SHAPE_ADAPTERS.get(kind)
                    if adapter is None:
                        raise ValueError(f"增强尚未注册 {kind} 的坐标和遮挡适配器，不能直接套用")
                    if any(not math.isfinite(value) or not 0 <= value <= limit
                           for point in shape["points"] for value, limit in zip(point, size)):
                        raise ValueError("合成 / 折角增强要求标注位于原图内；请调整越界标注")
                    mapped = adapter[0](shape, matrix)
                    if boundary:
                        try:
                            mapped = adapter[1](mapped, boundary)
                        except ValueError:
                            if not (kind == "polygon" and task == "segment" and mask_instances):
                                raise
                            mapped = raster_shape(shape, size, matrix, visible=occluded)
                        if mapped is not None and kind == "hand":
                            width, height = size
                            for point in mapped["keypoints"]:
                                x, y, visibility = point
                                if visibility and occluded.getpixel((min(width - 1, int(x)), min(height - 1, int(y)))):
                                    point[2] = 1
                if mapped is None:
                    missing = {"source_id": source["id"], "shape_index": index,
                               "reason": "fully_occluded" if occlusion else "outside_or_empty_after_resize"}
                    if "tasks" in result:
                        missing["task"] = task
                    hidden.append(missing)
                    continue
                if composite:
                    if mapped.get("group_id") is not None:
                        identity = (tile, json.dumps(mapped["group_id"], ensure_ascii=False, sort_keys=True))
                        groups.setdefault(identity, len(groups) + 1)
                        mapped["group_id"] = groups[identity]
                    if "tasks" in result or task == "ocr":
                        for key in ("id", "parent_id"):
                            if mapped.get(key):
                                mapped[key] = f"{tile + 1}:{mapped[key]}"
                layers[task]["shapes"].append(mapped)
    return result, hidden


def augmented_semantic_mask(document, names, ignore_unlabelled):
    width, height = document["imageWidth"], document["imageHeight"]
    shapes = document["shapes"]
    mask = semantic_mask(shapes, names, width, height)
    operations = document.get("labelpilot", {}).get("augmentation", {}).get("operations", {})
    if "semantic_backgrounds" not in operations:
        return mask.point(lambda value: value or 255) if ignore_unlabelled and shapes else mask
    background = Image.new("L", mask.size, 255)
    unknown_tiles = operations["semantic_backgrounds"] if ignore_unlabelled else ()
    for tile, placement in enumerate(operations["placements"]):
        if tile not in unknown_tiles:
            left, top, tile_width, tile_height = placement["box"]
            background.paste(0, (left, top, left + tile_width, top + tile_height))
    background.paste(mask, mask=mask.point(lambda value: 255 if value else 0))
    if operations["occlusion"]:
        background.paste(255, mask=fold_area(operations))
    return background


def render_geometry(sources, plan, loader):
    by_id = sources.by_id if isinstance(sources, AugmentationSources) else {source["id"]: source for source in sources}
    image = Image.new("RGB", tuple(plan["size"]), "white")
    for placement in plan["placements"]:
        source = by_id[placement["id"]]
        original = loader(source)
        try:
            expected = (source["document"]["imageWidth"], source["document"]["imageHeight"])
            if original.size != expected:
                raise ValueError("增强来源图片尺寸与已审核标注不一致")
            left, top, width, height = placement["box"]
            with original.resize((width, height), Image.Resampling.BICUBIC) as resized:
                image.paste(resized, (left, top))
        finally:
            original.close()
    if plan["occlusion"]:
        occlusion = plan["occlusion"]
        shade = occlusion["shade"]
        draw_fold(image, occlusion, (shade, shade, shade - 8), (105, 105, 100))
    return image
