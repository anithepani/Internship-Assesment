import sys
from types import SimpleNamespace

import numpy as np

# These routing tests do not decode or write images. Keep the unit-test and
# hosted-demo environments independent from the optional OpenCV stack.
sys.modules.setdefault("cv2", SimpleNamespace())

from src.detection import detection_engine


def test_coco_numeric_classes_are_not_compliance_classes():
    assert detection_engine._map_dataset_label_to_class("person", 0) is None
    assert detection_engine._map_dataset_label_to_class("bicycle", 1) is None
    assert detection_engine._map_dataset_label_to_class("car", 2) is None
    assert detection_engine._map_dataset_label_to_class("motorcycle", 3) is None


def test_verified_custom_model_can_use_numeric_classes():
    assert (
        detection_engine._map_dataset_label_to_class(
            "0",
            0,
            allow_numeric_classes=True,
        )
        == 0
    )


def test_safe_and_authorized_labels_are_not_violations():
    assert detection_engine._map_dataset_label_to_class("safe_walkway", 0) is None
    assert detection_engine._map_dataset_label_to_class("authorized_intervention", 1) is None
    assert detection_engine._map_dataset_label_to_class("closed_panel", 2) is None


def test_coco_car_does_not_create_forklift_overload():
    box = SimpleNamespace(
        cls=[2],
        conf=[0.95],
        xyxy=[[10, 10, 100, 100]],
    )
    class CocoModel:
        names = {2: "car"}

        def __call__(self, *_args, **_kwargs):
            return [SimpleNamespace(boxes=[box])]

    model = CocoModel()
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    violations = detection_engine.detect_frame_yolo(model, frame, "clip", 0)

    assert violations == []
