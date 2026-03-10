from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection in absolute pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    conf: float

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def as_xywh(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, max(0, self.x2 - self.x1), max(0, self.y2 - self.y1)

    def center(self) -> Tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


class PersonDetector:
    """Interface for person detectors."""

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        raise NotImplementedError


class HogPersonDetector(PersonDetector):
    """CPU-only fallback person detector using OpenCV's default HOG+SVM model."""

    def __init__(
        self,
        win_stride: Tuple[int, int] = (8, 8),
        padding: Tuple[int, int] = (8, 8),
        scale: float = 1.05,
        conf_thres: float = 0.35,
    ) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.win_stride = win_stride
        self.padding = padding
        self.scale = scale
        self.conf_thres = conf_thres

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        rects, weights = self.hog.detectMultiScale(
            frame_bgr, winStride=self.win_stride, padding=self.padding, scale=self.scale
        )
        dets: List[Detection] = []
        for (x, y, w, h), wgt in zip(rects, weights):
            conf = float(wgt)
            if conf < self.conf_thres:
                continue
            dets.append(
                Detection(
                    x1=int(x),
                    y1=int(y),
                    x2=int(x + w),
                    y2=int(y + h),
                    conf=conf,
                )
            )
        return dets


class HeadDetector(PersonDetector):
    """Head detector for top-view / high-angle railway CCTV.

    In many railway platforms, cameras are mounted high and face-down, so
    full bodies and faces are often occluded while the tops of heads remain
    visible. A dedicated head detector is therefore more reliable for crowd
    counting than generic face or full-body detectors in this setting.

    This implementation wraps a YOLOv8 model (via ultralytics) that has been
    trained specifically for head detection. The default weights path assumes
    a single-class model with class-0 = 'head' at `models/yolov8_head.pt`.
    """

    def __init__(
        self,
        weights: str = "models/yolov8_head.pt",
        conf_thres: float = 0.35,
        iou_thres: float = 0.50,
        device: Optional[str] = None,
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Ultralytics is not installed. Install it with `pip install ultralytics` "
                "or use the default HOG backend."
            ) from e

        self.model = YOLO(weights)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        self.imgsz = imgsz

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        # ultralytics accepts BGR numpy arrays.
        results = self.model.predict(
            frame_bgr,
            verbose=False,
            conf=self.conf_thres,
            iou=self.iou_thres,
            device=self.device,
            imgsz=self.imgsz,
        )
        if not results:
            return []
        r0 = results[0]
        if r0.boxes is None:
            return []

        dets: List[Detection] = []
        boxes = r0.boxes
        cls = boxes.cls.detach().cpu().numpy().astype(np.int32)
        conf = boxes.conf.detach().cpu().numpy().astype(np.float32)
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)

        for i in range(xyxy.shape[0]):
            # Class index 0 is 'head' for the configured model.
            if int(cls[i]) != 0:
                continue
            x1, y1, x2, y2 = xyxy[i].tolist()
            dets.append(
                Detection(
                    x1=int(max(0, round(x1))),
                    y1=int(max(0, round(y1))),
                    x2=int(max(0, round(x2))),
                    y2=int(max(0, round(y2))),
                    conf=float(conf[i]),
                )
            )
        return dets


class UltralyticsYoloPersonDetector(PersonDetector):
    """YOLOv8 person detector via ultralytics (if installed).

    Notes:
    - If `weights` is a model name like 'yolov8n.pt', ultralytics may download it.
    - For offline usage, pass a local weights path.
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        device: Optional[str] = None,
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Ultralytics is not installed. Install it with `pip install ultralytics` "
                "or use the default HOG backend."
            ) from e

        self.model = YOLO(weights)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        self.imgsz = imgsz

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        # ultralytics accepts BGR numpy arrays.
        results = self.model.predict(
            frame_bgr,
            verbose=False,
            conf=self.conf_thres,
            iou=self.iou_thres,
            device=self.device,
            imgsz=self.imgsz,
        )
        if not results:
            return []
        r0 = results[0]
        if r0.boxes is None:
            return []

        dets: List[Detection] = []
        boxes = r0.boxes
        # class 0 is person in COCO
        cls = boxes.cls.detach().cpu().numpy().astype(np.int32)
        conf = boxes.conf.detach().cpu().numpy().astype(np.float32)
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)

        for i in range(xyxy.shape[0]):
            if int(cls[i]) != 0:
                continue
            x1, y1, x2, y2 = xyxy[i].tolist()
            dets.append(
                Detection(
                    x1=int(max(0, round(x1))),
                    y1=int(max(0, round(y1))),
                    x2=int(max(0, round(x2))),
                    y2=int(max(0, round(y2))),
                    conf=float(conf[i]),
                )
            )
        return dets


def _to_poly_contour(points_xy: Sequence[Sequence[int]]) -> np.ndarray:
    pts = np.array(points_xy, dtype=np.int32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("ROI points must be a sequence of [x, y] pairs.")
    if len(pts) < 3:
        raise ValueError("ROI polygon must have at least 3 points.")
    return pts.reshape((-1, 1, 2))


def nms_detections(dets: Sequence[Detection], iou_thres: float = 0.5) -> List[Detection]:
    """Apply non-max suppression to reduce overlapping detections."""
    if not dets:
        return []
    boxes_xywh = [list(d.as_xywh()) for d in dets]
    scores = [float(d.conf) for d in dets]
    # score_threshold=0.0 keeps all, we only want IOU pruning here.
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=0.0, nms_threshold=float(iou_thres))
    if idxs is None or len(idxs) == 0:
        return []
    idxs = np.array(idxs).reshape(-1).tolist()
    return [dets[i] for i in idxs]


def filter_detections_in_roi(
    dets: Sequence[Detection],
    roi_contour: np.ndarray,
    *,
    mode: str = "center",
) -> List[Detection]:
    """Keep detections that fall within ROI.

    mode:
      - "center": bbox center must be inside polygon (fast, robust).
    """
    if not dets:
        return []
    if mode != "center":
        raise ValueError("Only mode='center' is supported currently.")

    kept: List[Detection] = []
    for d in dets:
        cx, cy = d.center()
        inside = cv2.pointPolygonTest(roi_contour, (float(cx), float(cy)), measureDist=False) >= 0
        if inside:
            kept.append(d)
    return kept


class CrowdCounter:
    """Counts people inside a platform ROI from a video frame."""

    def __init__(
        self,
        roi_points_xy: Sequence[Sequence[int]],
        *,
        detector: Optional[PersonDetector] = None,
        nms_iou_thres: float = 0.5,
    ) -> None:
        self.roi_contour = _to_poly_contour(roi_points_xy)
        self.detector: PersonDetector = detector if detector is not None else HogPersonDetector()
        self.nms_iou_thres = float(nms_iou_thres)

    def count(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Return current_people_count and debug info for a frame."""
        dets = self.detector.detect(frame_bgr)
        dets = filter_detections_in_roi(dets, self.roi_contour, mode="center")
        dets = nms_detections(dets, iou_thres=self.nms_iou_thres)
        return {
            "current_people_count": len(dets),
            "detections": dets,  # List[Detection]
        }

    def draw_debug(self, frame_bgr: np.ndarray, dets: Sequence[Detection]) -> np.ndarray:
        """Overlay ROI + boxes + count for visualization."""
        out = frame_bgr.copy()
        cv2.polylines(out, [self.roi_contour], isClosed=True, color=(0, 255, 255), thickness=2)
        for d in dets:
            cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), (0, 255, 0), 2)
            cv2.putText(
                out,
                f"{d.conf:.2f}",
                (d.x1, max(0, d.y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            out,
            f"people: {len(list(dets))}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return out


def load_roi_json(path: str) -> List[List[int]]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pts = data.get("roi_points_xy")
    if not isinstance(pts, list):
        raise ValueError("ROI json must contain key 'roi_points_xy' as a list of [x,y].")
    return pts


def save_roi_json(path: str, roi_points_xy: Sequence[Sequence[int]]) -> None:
    import json

    payload = {"roi_points_xy": [list(map(int, p)) for p in roi_points_xy]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
