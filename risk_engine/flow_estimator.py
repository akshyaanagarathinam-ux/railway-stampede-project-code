from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        raise ValueError("Frame is None.")
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] in (3, 4):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported frame shape for grayscale conversion: {frame.shape}")
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def _poly_mask(shape_hw: Tuple[int, int], roi_points_xy: Sequence[Sequence[int]]) -> np.ndarray:
    h, w = shape_hw
    pts = np.asarray(roi_points_xy, dtype=np.int32)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("roi_points_xy must be a sequence of at least 3 [x, y] points.")
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.reshape((-1, 1, 2))], 255)
    return mask


@dataclass(frozen=True)
class FarnebackParams:
    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 15
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.2
    flags: int = 0


class FlowEstimator:
    """
    Estimate inflow and outflow velocities using dense optical flow (Farneback).

    ROI support:
    - If ROI is provided, computation is restricted to a thin band near the ROI border.
      Motion *toward* the ROI centroid is treated as inflow; motion *away* from it as outflow.
    - If ROI is not provided, the entire frame is treated as ROI.

    Notes:
    - Returned velocities are in "pixels per frame" units (mean magnitude after filtering).
      If you need pixels/second, multiply by FPS externally.
    """

    def __init__(
        self,
        roi_points_xy: Optional[Sequence[Sequence[int]]] = None,
        *,
        noise_mag_threshold: float = 0.5,
        band_px: int = 12,
        sample_step: int = 2,
        params: Optional[FarnebackParams] = None,
    ) -> None:
        self._roi_points_xy = roi_points_xy
        self._noise_mag_threshold = float(noise_mag_threshold)
        self._band_px = int(band_px)
        self._sample_step = int(sample_step)
        if self._band_px < 1:
            raise ValueError("band_px must be >= 1.")
        if self._sample_step < 1:
            raise ValueError("sample_step must be >= 1.")
        if self._noise_mag_threshold < 0:
            raise ValueError("noise_mag_threshold must be >= 0.")
        self._params = params or FarnebackParams()

    def estimate(self, prev_frame: np.ndarray, current_frame: np.ndarray) -> Dict[str, float]:
        """
        Estimate inflow/outflow velocities between two frames.

        Parameters
        ----------
        prev_frame, current_frame:
            Consecutive frames (BGR or grayscale) with the same shape.

        Returns
        -------
        Dict[str, float]
            {
              "inflow_velocity": float,
              "outflow_velocity": float,
            }
        """
        if prev_frame is None or current_frame is None:
            raise ValueError("Both prev_frame and current_frame are required.")
        if prev_frame.shape[:2] != current_frame.shape[:2]:
            raise ValueError(
                f"Frame size mismatch: prev={prev_frame.shape[:2]} current={current_frame.shape[:2]}"
            )

        prev_gray = _to_gray(prev_frame)
        curr_gray = _to_gray(current_frame)
        h, w = curr_gray.shape[:2]

        # ROI mask (255 inside ROI). Default ROI = full frame.
        if self._roi_points_xy is None:
            roi_mask = np.full((h, w), 255, dtype=np.uint8)
        else:
            roi_mask = _poly_mask((h, w), self._roi_points_xy)

        # Focus on a thin border band inside ROI to better capture entering/leaving motion.
        # We use distance transform inside ROI and keep pixels with small distance to ROI boundary.
        band_mask = roi_mask
        if self._band_px > 0:
            roi_inside = (roi_mask > 0).astype(np.uint8)
            if int(roi_inside.sum()) > 0:
                dist = cv2.distanceTransform(roi_inside, cv2.DIST_L2, 3)
                band_mask = np.where((dist > 0) & (dist <= float(self._band_px)), 255, 0).astype(
                    np.uint8
                )
            else:
                band_mask = roi_mask

        # Dense optical flow (Farneback)
        p = self._params
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            p.pyr_scale,
            p.levels,
            p.winsize,
            p.iterations,
            p.poly_n,
            p.poly_sigma,
            p.flags,
        )  # (H, W, 2) float32

        # Subsample for speed/stability
        step = self._sample_step
        flow_s = flow[::step, ::step, :]
        band_s = band_mask[::step, ::step] > 0

        if not np.any(band_s):
            return {"inflow_velocity": 0.0, "outflow_velocity": 0.0}

        fx = flow_s[..., 0]
        fy = flow_s[..., 1]
        mag = np.sqrt(fx * fx + fy * fy)

        # Noise filtering: ignore small motion magnitudes
        valid = band_s & (mag >= self._noise_mag_threshold)
        if not np.any(valid):
            return {"inflow_velocity": 0.0, "outflow_velocity": 0.0}

        # Compute ROI centroid and "toward-centroid" unit vectors per sampled pixel.
        ys, xs = np.where(roi_mask[::step, ::step] > 0)
        if len(xs) == 0:
            return {"inflow_velocity": 0.0, "outflow_velocity": 0.0}
        cx = float(xs.mean())
        cy = float(ys.mean())

        grid_y, grid_x = np.mgrid[0 : flow_s.shape[0], 0 : flow_s.shape[1]]
        # Vector from pixel to centroid (toward centroid)
        vx = cx - grid_x.astype(np.float32)
        vy = cy - grid_y.astype(np.float32)
        vnorm = np.sqrt(vx * vx + vy * vy)
        vnorm = np.maximum(vnorm, 1e-6)
        ux = vx / vnorm
        uy = vy / vnorm

        # Signed radial component: positive = toward centroid (inflow), negative = away (outflow)
        radial = fx * ux + fy * uy

        inflow_vals = radial[valid & (radial > 0)]
        outflow_vals = (-radial)[valid & (radial < 0)]

        inflow_velocity = float(inflow_vals.mean()) if inflow_vals.size else 0.0
        outflow_velocity = float(outflow_vals.mean()) if outflow_vals.size else 0.0

        return {
            "inflow_velocity": inflow_velocity,
            "outflow_velocity": outflow_velocity,
        }

