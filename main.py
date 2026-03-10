from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional, Sequence, Tuple

import cv2

from ml.risk_predictor import RiskPredictor
from risk_engine.density_engine import DensityEngine
from vision.crowd_counter import (
    CrowdCounter,
    HeadDetector,
    HogPersonDetector,
    UltralyticsYoloPersonDetector,
    load_roi_json,
    save_roi_json,
)


def _parse_source(source: str):
    # Allow webcam index like "0"
    if source.isdigit():
        return int(source)
    return source


def _interactive_polygon_roi(frame_bgr, window_name: str = "Select ROI (platform)"):
    """Click points to form polygon; press Enter to accept, 'c' to clear, Esc to cancel."""
    pts: List[Tuple[int, int]] = []
    done = {"ok": False, "cancel": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((int(x), int(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        vis = frame_bgr.copy()
        if len(pts) >= 1:
            for p in pts:
                cv2.circle(vis, p, 4, (0, 255, 255), -1)
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                cv2.line(vis, pts[i - 1], pts[i], (0, 255, 255), 2)
        cv2.putText(
            vis,
            "LMB: add point | Enter: accept | c: clear | Esc: cancel",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (27,):  # ESC
            done["cancel"] = True
            break
        if key in (13, 10):  # Enter
            done["ok"] = True
            break
        if key in (ord("c"), ord("C")):
            pts.clear()

    cv2.destroyWindow(window_name)
    if done["cancel"]:
        return None
    if not done["ok"] or len(pts) < 3:
        return None
    return [[int(x), int(y)] for (x, y) in pts]


def _risk_bgr(level: str) -> Tuple[int, int, int]:
    lv = (level or "").strip().upper()
    if lv == "LOW":
        return (0, 200, 0)
    if lv == "MEDIUM":
        return (0, 215, 255)
    if lv == "HIGH":
        return (0, 0, 255)
    return (255, 255, 255)


def _draw_risk_dashboard(
    frame_bgr,
    *,
    people: int,
    crowd_density: float,
    density_growth_rate: float,
    risk_level: str,
) -> None:
    x0, y0 = 10, 10
    pad = 10
    line_h = 26
    box_w = 420
    box_h = pad * 2 + line_h * 4

    # Background panel
    cv2.rectangle(
        frame_bgr,
        (x0, y0),
        (x0 + box_w, y0 + box_h),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.rectangle(
        frame_bgr,
        (x0, y0),
        (x0 + box_w, y0 + box_h),
        (255, 255, 255),
        thickness=1,
    )

    white = (255, 255, 255)
    risk_color = _risk_bgr(risk_level)

    lines = [
        ("People", f"{people:d}", white),
        ("Density", f"{crowd_density:.3f} ppl/m^2", white),
        ("Growth", f"{density_growth_rate:+.4f} /s", white),
        ("Risk", f"{risk_level.upper()}", risk_color),
    ]

    for i, (label, value, color) in enumerate(lines):
        y = y0 + pad + (i + 1) * line_h - 6
        cv2.putText(
            frame_bgr,
            f"{label}: {value}",
            (x0 + pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    if (risk_level or "").strip().upper() == "HIGH":
        h, w = frame_bgr.shape[:2]
        banner_h = 70
        cv2.rectangle(frame_bgr, (0, 0), (w, banner_h), (0, 0, 255), thickness=-1)
        cv2.rectangle(frame_bgr, (0, 0), (w - 1, banner_h - 1), (255, 255, 255), thickness=2)
        cv2.putText(
            frame_bgr,
            "STAMPede Risk Detected",
            (20, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )


def build_argparser():
    p = argparse.ArgumentParser(description="Count people on a railway platform from CCTV feed.")
    p.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (e.g. 0), file path, or RTSP/HTTP URL.",
    )
    p.add_argument(
        "--backend",
        choices=["hog", "yolo", "head"],
        default="hog",
        help=(
            "Detection backend: 'hog' (CPU HOG person), 'yolo' (YOLO full-body), "
            "or 'head' (YOLO head detector for top-view CCTV, recommended for railway platforms)."
        ),
    )
    p.add_argument(
        "--weights",
        default="models/yolov8_head.pt",
        help=(
            "YOLO weights (ultralytics). For '--backend head', defaults to 'models/yolov8_head.pt'. "
            "Override with a custom path if needed."
        ),
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold (YOLO/head) / approx for HOG. Defaults to 0.35.",
    )
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    p.add_argument(
        "--roi-json",
        default="roi.json",
        help="Path to ROI json file with key 'roi_points_xy'. Defaults to 'roi.json'.",
    )
    p.add_argument("--save-roi-json", default=None, help="Where to save ROI after selection.")
    p.add_argument(
        "--select-roi",
        action="store_true",
        help="Interactively select ROI polygon from first frame.",
    )
    p.add_argument("--show", action="store_true", help="Show debug window with ROI and detections.")
    p.add_argument(
        "--print-every",
        type=float,
        default=0.5,
        help="How often (seconds) to print current_people_count to stdout.",
    )
    p.add_argument(
        "--roi-m2-per-pixel",
        type=float,
        default=0.01,
        help=(
            "Approximate square meters represented by a single ROI pixel. "
            "Because railway CCTV cameras see only part of the platform, local "
            "density inside the ROI is a better stampede risk indicator than "
            "global platform-average density."
        ),
    )
    p.add_argument(
        "--model-path",
        default="risk_classifier.joblib",
        help="Path to trained risk classifier joblib artifact.",
    )
    p.add_argument(
        "--inflow-velocity",
        type=float,
        default=0.0,
        help="Approximate inflow velocity (people per second).",
    )
    p.add_argument(
        "--outflow-velocity",
        type=float,
        default=0.0,
        help="Approximate outflow velocity (people per second).",
    )
    p.add_argument(
        "--train-delay-factor",
        type=float,
        default=0.0,
        help="Train delay factor in [0, 1] (0 = on time, 1 = severe delay).",
    )
    p.add_argument(
        "--congestion-ratio",
        type=float,
        default=0.0,
        help="Congestion ratio in [0, 1] representing overall station congestion.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    cap = cv2.VideoCapture(_parse_source(args.source))
    if not cap.isOpened():
        print(f"ERROR: Could not open source: {args.source}", file=sys.stderr)
        return 2

    ok, first = cap.read()
    if not ok or first is None:
        print("ERROR: Could not read first frame.", file=sys.stderr)
        return 2

    roi_points_xy = None
    if args.roi_json:
        try:
            roi_points_xy = load_roi_json(args.roi_json)
        except FileNotFoundError:
            print(
                f"WARNING: ROI file not found: {args.roi_json}. "
                "Falling back to full-frame ROI.",
                file=sys.stderr,
            )
    if roi_points_xy is None and args.select_roi:
        roi_points_xy = _interactive_polygon_roi(first)
        if roi_points_xy is None:
            print("ERROR: ROI selection cancelled or invalid (need >= 3 points).", file=sys.stderr)
            return 2
        if args.save_roi_json:
            save_roi_json(args.save_roi_json, roi_points_xy)
            print(f"Saved ROI to: {args.save_roi_json}")
    else:
        # Default ROI: entire frame (you should override for platform-only counting)
        h, w = first.shape[:2]
        roi_points_xy = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]

    # Compute ROI area in pixels and convert to square meters using a configurable
    # scale factor. Railway CCTV cameras typically cover only part of the platform,
    # so this local ROI area provides a more realistic basis for crowd density.
    import numpy as np

    roi_contour = np.asarray(roi_points_xy, dtype=np.float32).reshape(-1, 1, 2)
    roi_area_px = float(cv2.contourArea(roi_contour))
    roi_m2_per_pixel = float(args.roi_m2_per_pixel)
    roi_area_m2 = max(roi_area_px * roi_m2_per_pixel, 1e-6)

    if args.backend == "yolo":
        detector = UltralyticsYoloPersonDetector(
            weights=args.weights,
            conf_thres=float(args.conf),
            iou_thres=float(args.iou),  # YOLO already does NMS; we'll still apply a light second pass below.
        )
    elif args.backend == "head":
        # Head detection is generally more stable than face or full-body detection
        # for high-mounted, top-view railway CCTV cameras where only head tops
        # are visible. The weights argument should point to a YOLO head model.
        detector = HeadDetector(
            weights=args.weights,
            conf_thres=float(args.conf),
            iou_thres=float(args.iou),
        )
    else:
        detector = HogPersonDetector(conf_thres=float(args.conf))

    counter = CrowdCounter(roi_points_xy, detector=detector, nms_iou_thres=float(args.iou))

    # Real-time density and risk engines
    density_engine = DensityEngine(roi_area_m2=roi_area_m2)
    risk_predictor = RiskPredictor(model_path=args.model_path)

    last_print = 0.0
    last_time: Optional[float] = None
    # Process first frame and then continue loop (so ROI selection doesn't skip frame)
    frame = first

    while True:
        now = time.time()
        if last_time is None:
            time_delta = 0.0
        else:
            time_delta = max(0.0, now - last_time)
        last_time = now

        res = counter.count(frame)
        people = int(res["current_people_count"])

        density_metrics = density_engine.compute(people_count=people, time_delta_sec=time_delta)

        features = {
            "crowd_density": float(density_metrics["crowd_density"]),
            "density_growth_rate": float(density_metrics["density_growth_rate"]),
            "inflow_velocity": float(args.inflow_velocity),
            "outflow_velocity": float(args.outflow_velocity),
            "train_delay_factor": float(args.train_delay_factor),
            "congestion_ratio": float(args.congestion_ratio),
        }

        risk = risk_predictor.predict(features)
        risk_level = str(risk["risk_level"])
        risk_probability = float(risk["risk_probability"])

        if now - last_print >= float(args.print_every):
            print(
                {
                    "current_people_count": people,
                    "crowd_density": density_metrics["crowd_density"],
                    "density_growth_rate": density_metrics["density_growth_rate"],
                    "risk_level": risk_level,
                    "risk_probability": round(risk_probability, 4),
                }
            )
            if risk_level.upper() == "HIGH":
                print("🚨 STAMPEDE RISK ALERT")
            last_print = now

        if args.show:
            vis = counter.draw_debug(frame, res["detections"])
            _draw_risk_dashboard(
                vis,
                people=people,
                crowd_density=float(density_metrics["crowd_density"]),
                density_growth_rate=float(density_metrics["density_growth_rate"]),
                risk_level=risk_level,
            )
            cv2.imshow("Railway Platform Crowd Counter", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

        ok, frame = cap.read()
        if not ok or frame is None:
            break

    cap.release()
    if args.show:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
