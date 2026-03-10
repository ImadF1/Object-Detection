from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ImageArray = np.ndarray


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


def _label_color(label: str) -> tuple[int, int, int]:
    seed = sum(ord(char) for char in label)
    return (
        64 + ((seed * 37) % 160),
        64 + ((seed * 67) % 160),
        64 + ((seed * 97) % 160),
    )


def summarize_counts(detections: list[Detection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in detections:
        counts[detection.label] = counts.get(detection.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def draw_detections(image: ImageArray, detections: list[Detection]) -> ImageArray:
    annotated = image.copy()

    for detection in detections:
        color = _label_color(detection.label)
        cv2.rectangle(
            annotated,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            2,
        )
        caption = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(
            annotated,
            caption,
            (detection.x1, max(18, detection.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def _load_yolo_model(model_path: str):
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Ultralytics n'est pas installe. Lance `pip install -r requirements.txt`."
        ) from exc

    try:
        return YOLO(model_path)
    except Exception as exc:
        raise RuntimeError(
            "Impossible de charger le modele YOLO. Place un modele comme `yolov8n.pt` dans le dossier du projet ou laisse Ultralytics le telecharger."
        ) from exc


def detect_objects(
    image: ImageArray,
    model_path: str = "yolov8n.pt",
    confidence: float = 0.25,
    iou_threshold: float = 0.45,
) -> tuple[ImageArray, list[Detection], dict[str, int]]:
    model = _load_yolo_model(model_path)

    try:
        prediction = model.predict(
            source=image,
            conf=float(confidence),
            iou=float(iou_threshold),
            verbose=False,
        )[0]
    except Exception as exc:
        raise RuntimeError(
            "La detection a echoue. Verifie le modele YOLO et la version des dependances."
        ) from exc

    names = prediction.names
    detections: list[Detection] = []

    for box in prediction.boxes:
        class_index = int(box.cls[0].item())
        x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
        detections.append(
            Detection(
                label=names[class_index],
                confidence=float(box.conf[0].item()),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )

    annotated = draw_detections(image, detections)
    counts = summarize_counts(detections)
    return annotated, detections, counts
