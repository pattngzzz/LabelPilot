import copy
import hashlib
import json
import math
import random

from PIL import Image, ImageDraw


GEOMETRIC_PRESETS = {
    "mosaic": {"name": "马赛克（四图合成）", "source_count": 4,
               "description": "仅从已审核训练图选取四张，完整缩放后分格合成，不裁切或相互覆盖；同步缩放、平移全部框和轮廓。训练图不足四张时允许重复取图。"},
    "stitch": {"name": "拼接（双图横向 / 纵向）", "source_count": 2,
               "description": "仅从已审核训练图选取两张，完整缩放后横向或纵向拼接，白底补边；不裁切，所有标注使用同一缩放和平移参数。"},
    "fold": {"name": "折角遮挡（含折痕）", "source_count": 1,
             "description": "在随机角落模拟不透明三角折页和折痕；按可见区域重算框、裁剪轮廓，完全遮挡对象记录后移除。不能可靠裁剪的复杂轮廓会中止导出。原图与人工标注不变。"},
}
SHAPE_ADAPTERS = {}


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


def geometry_document(sources, plan):
    by_id = sources.by_id if isinstance(sources, AugmentationSources) else {source["id"]: source for source in sources}
    result = copy.deepcopy(by_id[plan["placements"][0]["id"]]["document"])
    result["imageWidth"], result["imageHeight"] = plan["size"]
    shapes, hidden, groups = [], [], {}
    for tile, placement in enumerate(plan["placements"]):
        source = by_id[placement["id"]]
        width, height = source["document"]["imageWidth"], source["document"]["imageHeight"]
        for index, shape in enumerate(source["document"]["shapes"]):
            adapter = SHAPE_ADAPTERS.get(shape.get("shape_type"))
            if adapter is None:
                raise ValueError(f"增强尚未注册 {shape.get('shape_type')} 的坐标和遮挡适配器，不能直接套用")
            if any(not math.isfinite(value) or not 0 <= value <= limit
                   for point in shape["points"] for value, limit in zip(point, (width, height))):
                raise ValueError("合成 / 折角增强要求标注位于原图内；不会自动裁切越界人工标注")
            mapped = adapter[0](shape, placement["matrix"])
            if plan["occlusion"]:
                mapped = adapter[1](mapped, plan["occlusion"]["boundary"])
            if mapped is None:
                hidden.append({"source_id": source["id"], "shape_index": index, "reason": "fully_occluded"})
                continue
            if len(plan["placements"]) > 1 and mapped.get("group_id") is not None:
                identity = (tile, json.dumps(mapped["group_id"], ensure_ascii=False, sort_keys=True))
                groups.setdefault(identity, len(groups) + 1)
                mapped["group_id"] = groups[identity]
            shapes.append(mapped)
    result["shapes"] = shapes
    return result, hidden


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
        draw = ImageDraw.Draw(image)
        shade = occlusion["shade"]
        draw.polygon([tuple(point) for point in occlusion["triangle"]], fill=(shade, shade, shade - 8))
        draw.line([tuple(point) for point in occlusion["triangle"][1:]], fill=(105, 105, 100), width=occlusion["crease"])
    return image
