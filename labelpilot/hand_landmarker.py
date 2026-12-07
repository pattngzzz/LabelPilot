import math
from pathlib import Path

from .tasks import HAND_COUNT


MODEL_LOCATION = Path("model/hand_pose/mediapipe/hand_landmarker.task")


def default_hand_model(home):
    return home.parent / MODEL_LOCATION


class HandLandmarker:
    def __init__(self):
        self.signature = self.engine = self.sha256 = None

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.signature = self.engine = self.sha256 = None

    def predict(self, path, image, confidence):
        import hashlib

        import mediapipe as mp
        import numpy as np

        info = path.stat()
        signature = (path.resolve(), info.st_size, info.st_mtime_ns, confidence)
        if self.signature != signature:
            vision = mp.tasks.vision
            buffer = path.read_bytes()
            fingerprint = hashlib.sha256(buffer).hexdigest()
            engine = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=buffer),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=8,
                min_hand_detection_confidence=confidence,
                min_hand_presence_confidence=confidence,
            ))
            self.close()
            self.signature, self.engine, self.sha256 = signature, engine, fingerprint
        source = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image.convert("RGB")))
        result = self.engine.detect(source)
        return hand_candidates(result.hand_landmarks, image.width, image.height)


def hand_candidates(hands, width, height):
    candidates = []
    for hand in hands:
        if len(hand) != HAND_COUNT:
            raise ValueError("MediaPipe 未返回 21 个手部关键点")
        keypoints = [[point.x * width, point.y * height, 2]
                     if math.isfinite(point.x) and math.isfinite(point.y) and 0 <= point.x <= 1 and 0 <= point.y <= 1
                     else [0, 0, 0] for point in hand]
        present = [point for point in keypoints if point[2]]
        if not present:
            continue
        left, right = min(point[0] for point in present), max(point[0] for point in present)
        top, bottom = min(point[1] for point in present), max(point[1] for point in present)
        padding = max(3, 0.08 * max(right - left, bottom - top))
        candidates.append({"shape_type": "hand", "keypoints": keypoints,
                           "points": [[max(0, left - padding), max(0, top - padding)],
                                      [min(width, right + padding), min(height, bottom + padding)]]})
    return candidates
