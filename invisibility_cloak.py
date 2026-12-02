#!/usr/bin/env python3
"""Real-time invisibility cloak using OpenCV and NumPy (Python 3.10+).

4-stage Computer Vision pipeline:
  1. BackgroundCapture : countdown + pixel-by-pixel median over 30 frames
  2. HSVColorDetector  : Soft HSV key (Red/Green/Blue presets + mouse pipette)
  3. MaskRefiner       : morphological cleanup + Gaussian alpha feathering
  4. CloakCompositor   : alpha blending with a decontaminated foreground

Quick start:
  python3 invisibility_cloak.py
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
import threading
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

PresetName = Literal["Rouge", "Vert", "Bleu"]
DisplayMode = Literal["Cloak", "Mask", "HSV", "Split"]

PRESET_ORDER: tuple[PresetName, ...] = ("Rouge", "Vert", "Bleu")
MODE_ORDER: tuple[DisplayMode, ...] = ("Cloak", "Mask", "HSV", "Split")

MAIN_WINDOW = "Cape d'invisibilite"
CONTROLS_WINDOW = "Reglages"

# OpenCV HSV defaults: H in [0, 179], S in [0, 255], V in [0, 255]
PRESET_DEFAULTS: dict[PresetName, dict[str, int]] = {
    "Rouge": {"hue": 0, "hue_tolerance": 10, "sat_min": 120, "val_min": 50},
    "Vert": {"hue": 60, "hue_tolerance": 18, "sat_min": 95, "val_min": 50},
    "Bleu": {"hue": 112, "hue_tolerance": 16, "sat_min": 110, "val_min": 50},
}


class LatestFrameCapture:
    """Keep one fresh camera frame instead of queuing frames behind processing."""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._frame: np.ndarray | None = None
        self._sequence = 0
        self._consumed = 0
        self._closed = False
        self._received_at = 0.0
        self.frame_received_at = 0.0
        self._thread = threading.Thread(target=self._receive, name="camera-reader", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            capture.release()
            raise

    def _receive(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    break
                with self._condition:
                    self._frame = frame
                    self._received_at = time.perf_counter()
                    self._sequence += 1
                    self._condition.notify_all()
        except cv2.error:
            pass
        finally:
            try:
                self._capture.release()
            except cv2.error:
                pass
            with self._condition:
                self._closed = True
                self._condition.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence > self._consumed or self._closed or self._stop.is_set(),
                timeout=2.0,
            )
            if self._sequence <= self._consumed or self._stop.is_set():
                return False, None
            self._consumed = self._sequence
            self.frame_received_at = self._received_at
            return True, self._frame

    def release(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=2.0)


@dataclass
class CloakConfig:
    """Real-time HSV and mask refinement settings."""

    preset: PresetName = "Rouge"
    use_pipette: bool = False
    pipette_hue: int = 0
    pipette_ratios: tuple[float, float, float] | None = None
    pipette_axis: int = 2
    pipette_chroma_floor: float = 0.0
    hue_tolerance: int = 10
    sat_min: int = 120
    val_min: int = 50
    cleanup: int = 1
    expansion: int = 1
    feather: int = 2


class BackgroundCapture:
    """Stage 1: Countdown and pixel-by-pixel median capture of the empty scene."""

    def __init__(self, num_frames: int = 30, countdown_sec: float = 3.0) -> None:
        self.num_frames = max(1, num_frames)
        self.countdown_sec = max(0.0, countdown_sec)
        self.state: Literal["idle", "countdown", "capturing", "ready"] = "idle"
        self._countdown_start: float = 0.0
        self._frames: list[np.ndarray] = []
        self.background: np.ndarray | None = None

    def start(self) -> None:
        """Start a new background capture sequence."""
        self.state = "countdown" if self.countdown_sec > 0 else "capturing"
        self._countdown_start = time.perf_counter()
        self._frames.clear()

    def update(self, frame: np.ndarray) -> tuple[bool, str, float]:
        """Advance capture state with the latest frame.

        Returns (is_active, prompt_text, progress_0_to_1).
        """
        if self.state == "countdown":
            elapsed = time.perf_counter() - self._countdown_start
            remaining = self.countdown_sec - elapsed
            if remaining <= 0.0:
                self.state = "capturing"
                self._frames.clear()
                return True, f"Capture du fond : 0/{self.num_frames}", 0.0
            secs = int(np.ceil(remaining))
            progress = min(1.0, elapsed / max(self.countdown_sec, 1e-6))
            return True, f"Sors du champ avec le tissu... {secs}", progress

        if self.state == "capturing":
            self._frames.append(frame.copy())
            count = len(self._frames)
            if count >= self.num_frames:
                self.background = np.median(
                    np.stack(self._frames, axis=0), axis=0
                ).astype(np.uint8)
                self._frames.clear()
                self.state = "ready"
                return False, "", 1.0
            return True, f"Capture du fond : {count}/{self.num_frames}", count / self.num_frames

        return False, "", 1.0


class HSVColorDetector:
    """Stage 2: Soft HSV confidence with circular hue wrap-around and mouse pipette."""

    def __init__(self) -> None:
        self._selected_point: tuple[int, int] | None = None
        self._previous_region: np.ndarray | None = None
        self._settings: tuple | None = None
        self.region_mask: np.ndarray | None = None

    def detect(self, hsv_frame: np.ndarray, config: CloakConfig) -> np.ndarray:
        """Return continuous key confidence, including partially mixed edge pixels."""
        self.region_mask = None
        center = (
            config.pipette_hue if config.use_pipette
            else PRESET_DEFAULTS[config.preset]["hue"]
        )
        hue = np.arange(256, dtype=np.float32) % 180
        distance = np.abs(hue - center % 180)
        distance = np.minimum(distance, 180.0 - distance)
        tolerance = float(np.clip(config.hue_tolerance, 1, 89))

        def ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
            t = np.clip((values - low) / (high - low), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        hue_score = 1.0 - ramp(distance, max(0.0, tolerance - 2.0), tolerance + 2.0)
        levels = np.arange(256, dtype=np.float32)
        sat_min = float(np.clip(config.sat_min, 0, 255))
        val_min = float(np.clip(config.val_min, 0, 255))
        # Only confident fabric colors may seed a region. Desaturated mixed
        # pixels are handled locally by the matte, never across the whole face.
        sat_score = ramp(levels, max(-1.0, sat_min - 15.0), min(256.0, sat_min + 5.0))
        val_score = ramp(levels, max(-1.0, val_min - 10.0), min(256.0, val_min + 5.0))
        h, s, v = cv2.split(hsv_frame)
        confidence = cv2.LUT(h, hue_score) * cv2.LUT(s, sat_score) * cv2.LUT(v, val_score)

        # Ratios to the key channel are independent of exposure. In particular,
        # red skin contains much more green than saturated red fabric does.
        channels = cv2.split(cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR))
        axis = config.pipette_axis if config.use_pipette else {"Rouge": 2, "Vert": 1, "Bleu": 0}[config.preset]
        denominator = cv2.max(channels[axis], 1)
        levels_ratio = levels / 255.0
        limits = config.pipette_ratios if config.use_pipette else None
        for channel in range(3):
            if channel == axis:
                continue
            limit = limits[channel] if limits is not None else (0.50 if axis == 2 else 0.60)
            ratio = cv2.divide(channels[channel], denominator, scale=255)
            confidence *= cv2.LUT(ratio, 1.0 - ramp(levels_ratio, limit, limit + 0.06))

        if config.use_pipette and config.pipette_chroma_floor > 0:
            other_channels = [channel for channel in range(3) if channel != axis]
            excess = cv2.subtract(channels[axis], cv2.max(channels[other_channels[0]], channels[other_channels[1]]))
            confidence *= cv2.LUT(excess, ramp(levels, config.pipette_chroma_floor, config.pipette_chroma_floor + 10.0))
        if not config.use_pipette or self._selected_point is None:
            return confidence
        return self._select_region(confidence, config)

    def _select_region(self, confidence: np.ndarray, config: CloakConfig) -> np.ndarray:
        """Follow the clicked color region using current-frame connectivity.

        Previous pixels only select regions: they are never copied into the
        current mask, so moving fingers cannot leave a temporal alpha trail.
        """
        settings = (config.pipette_hue, config.hue_tolerance, config.sat_min,
                    config.val_min, config.pipette_ratios, config.pipette_chroma_floor, confidence.shape)
        if settings != self._settings:
            if self._previous_region is not None and self._previous_region.shape != confidence.shape:
                self._previous_region = None
            self._settings = settings
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (confidence > 0.05).astype(np.uint8), connectivity=8
        )
        float_labels = labels.astype(np.float32)
        seeds = cv2.calcHist([float_labels], [0], cv2.compare(confidence, 0.95, cv2.CMP_GE),
                             [count], [0, count]).ravel()
        valid = (seeds >= 3) & (stats[:, cv2.CC_STAT_AREA] >= 9)
        valid[0] = False
        keep = np.zeros(count, dtype=bool)
        if self._previous_region is None:
            x, y = self._selected_point
            label = labels[min(y, labels.shape[0] - 1), min(x, labels.shape[1] - 1)]
            if valid[label]:
                keep[label] = True
        else:
            previous_area = int(np.count_nonzero(self._previous_region))
            motion_radius = max(8, round(min(confidence.shape) * 0.04))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                             (2 * motion_radius + 1, 2 * motion_radius + 1))
            neighborhood = cv2.dilate(self._previous_region, kernel)
            overlap = cv2.calcHist([float_labels], [0], neighborhood, [count], [0, count]).ravel()
            keep = valid & (overlap >= max(3, previous_area * 0.001))
            if not np.any(keep):
                # Reacquire a displaced fabric, not a tiny red lip or speck.
                possible = np.flatnonzero(valid & (stats[:, cv2.CC_STAT_AREA] >= previous_area * 0.25))
                if possible.size:
                    keep[possible[np.argmax(stats[possible, cv2.CC_STAT_AREA])]] = True
        selected = keep[labels]
        selected_mask = selected.astype(np.uint8)
        self.region_mask = selected_mask
        if cv2.countNonZero(selected_mask):
            self._previous_region = selected_mask
        result = np.zeros_like(confidence)
        cv2.copyTo(confidence, selected_mask, result)
        return result

    @staticmethod
    def sample_pipette(
        hsv_frame: np.ndarray, x: int, y: int, radius: int = 4
    ) -> tuple[int, int, int]:
        """Sample a small patch around (x, y) and return (circular_hue, sat_min, val_min)."""
        h_img, w_img = hsv_frame.shape[:2]
        x0, x1 = max(0, x - radius), min(w_img, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h_img, y + radius + 1)
        patch = hsv_frame[y0:y1, x0:x1]

        angles = patch[:, :, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
        mean_angle = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
        if mean_angle < 0:
            mean_angle += 2.0 * np.pi
        center_hue = int(round(mean_angle * 180.0 / (2.0 * np.pi))) % 180

        med_s = int(np.median(patch[:, :, 1]))
        med_v = int(np.median(patch[:, :, 2]))
        suggested_s = int(np.clip(med_s * 0.55, 60, 140))
        suggested_v = int(np.clip(med_v * 0.10, 10, 25))
        return center_hue, suggested_s, suggested_v

    def calibrate(
        self, hsv_frame: np.ndarray, x: int, y: int, config: CloakConfig
    ) -> None:
        """Learn chromatic ratios and select the connected fabric at the click."""
        hue, saturation, value = self.sample_pipette(hsv_frame, x, y)
        patch = hsv_frame[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        distance = np.abs(patch[:, :, 0].astype(np.float32) - hue)
        distance = np.minimum(distance, 180.0 - distance)
        config.use_pipette = True
        config.pipette_hue = hue
        # A uniform 9x9 sample cannot describe all folds or HSV rounding noise.
        config.hue_tolerance = int(np.clip(np.percentile(distance, 90) + 4, 6, 20))
        config.sat_min = saturation
        config.val_min = value
        colors = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR).astype(np.float32)
        median = np.median(colors.reshape(-1, 3), axis=0)
        axis = int(np.argmax(median))
        ratios = median / max(float(median[axis]), 1.0)
        config.pipette_axis = axis
        config.pipette_ratios = tuple(
            1.0 if channel == axis else float(np.clip(r + 0.10, 0.35, 0.70))
            for channel, r in enumerate(ratios)
        )
        # Learn exposure and chroma from the connected fabric, not just the
        # clicked highlight. A robust median ignores the dark red hair/wood
        # that can initially touch the fabric's loose color candidate region.
        self._selected_point = None
        self._previous_region = None
        config.pipette_chroma_floor = 0.0
        initial = self.detect(hsv_frame, config)
        _, labels = cv2.connectedComponents((initial > 0.05).astype(np.uint8), connectivity=8)
        label = labels[y, x]
        if label:
            region = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)[labels == label].astype(np.float32)
            if len(region) >= 9:
                others = [channel for channel in range(3) if channel != axis]
                excess = region[:, axis] - np.maximum(region[:, others[0]], region[:, others[1]])
                config.pipette_chroma_floor = max(5.0, float(np.median(excess)) * 0.55)
                bright = region[excess > config.pipette_chroma_floor + 10.0]
                if len(bright) >= 9:
                    ratios = bright / np.maximum(bright[:, axis, None], 1.0)
                    upper = np.percentile(ratios, 90, axis=0) + 0.04
                    config.pipette_ratios = tuple(
                        1.0 if channel == axis else float(np.clip(r, 0.34, 0.70))
                        for channel, r in enumerate(upper)
                    )
        self._selected_point = (x, y)
        self._previous_region = None
        self._settings = None


def _mask_indices(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find row/column coordinates with OpenCV's native image scan."""
    points = cv2.findNonZero(mask.astype(np.uint8, copy=False))
    if points is None:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    points = points.reshape(-1, 2)
    return points[:, 1], points[:, 0]


def _alpha_transition(alpha: np.ndarray) -> np.ndarray:
    """Select strictly fractional float32 alpha values in one native pass."""
    low = float(np.nextafter(np.float32(0), np.float32(1)))
    high = float(np.nextafter(np.float32(1), np.float32(0)))
    return cv2.inRange(alpha, low, high)


class MaskRefiner:
    """Clean the fabric mask, remove edge spill and feather the alpha."""

    @staticmethod
    def refine(
        confidence: np.ndarray,
        cleanup: int,
        feather: int,
        expansion: int = 1,
        *,
        frame: np.ndarray,
        region_mask: np.ndarray | None = None,
        hsv_frame: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return soft fabric coverage and its clean foreground for compositing.

        Edge pixels are mixtures C = (1 - alpha) * foreground + alpha * fabric.
        Local color samples remove fabric contamination before the final
        Gaussian feather. Returns (soft_alpha, clean_foreground).
        """
        if region_mask is None:
            confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
            # Hysteresis: recover the entire compatible fabric region, including
            # folds and highlights, provided it connects to confident color samples.
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                (confidence > 0.05).astype(np.uint8), connectivity=8
            )
            seeds = np.bincount(labels[confidence >= 0.95], minlength=count)
            keep = (seeds >= 3) & (stats[:, cv2.CC_STAT_AREA] >= max(1, (2 * cleanup + 1) ** 2))
            keep[0] = False
            core = keep[labels].astype(np.uint8)
        else:
            # The detector already validated connectivity and strong seeds.
            core = region_mask
        if cleanup > 0:
            size = 2 * cleanup + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            core = cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel)
            core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, kernel)

        colors = frame.copy()
        alpha = core.astype(np.float32)
        if feather <= 0 or not np.any(core):
            return alpha, colors

        # Freeze the fabric interior. Color unmixing is only valid at its
        # physical boundary, not in every textured fold near a color outlier.
        border_radius = min(4, max(1, feather // 2 + expansion))
        border_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * border_radius + 1, 2 * border_radius + 1)
        )
        outer_radius = min(12, max(3, feather + expansion))
        outer_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * outer_radius + 1, 2 * outer_radius + 1)
        )
        support = cv2.dilate(core, outer_kernel)
        interior = cv2.erode(core, border_kernel)
        unknown = (support > 0) & (interior == 0)
        kernel = np.ones((3, 3), dtype=np.uint8)
        key_seeds = cv2.erode(core, kernel)
        # Exclude red-contaminated pixels from foreground color samples even
        # when they are too diluted to belong to the fabric mask themselves.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv_frame is None else hsv_frame
        histogram = cv2.calcHist([hsv], [0], core, [180], [0, 180]).ravel()
        center = int(np.argmax(histogram))
        hue = np.arange(256, dtype=np.float32) % 180
        distance = np.abs(hue - center)
        distance = np.minimum(distance, 180.0 - distance)
        contaminated = (cv2.LUT(hsv[:, :, 0], distance) <= 6) & (hsv[:, :, 1] >= 25)
        # A brown wall or skin can share the fabric's hue while having very
        # different channel ratios. Keep those local foreground references.
        key_axis = int(np.argmax(cv2.cvtColor(
            np.array([[[center, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
        )[0, 0]))
        key_samples = frame[::8, ::8][core[::8, ::8] > 0]
        if not key_samples.size:
            key_samples = frame[core > 0][::64]
        key_reference = np.median(key_samples, axis=0)
        channels = cv2.split(frame)
        denominator = cv2.max(channels[key_axis], 1)
        different_chroma = np.zeros(core.shape, dtype=bool)
        for channel in range(3):
            if channel == key_axis:
                continue
            limit = key_reference[channel] / max(float(key_reference[key_axis]), 1.0) + 0.12
            ratio = cv2.divide(channels[channel], denominator, scale=255)
            different_chroma |= ratio > min(255.0, limit * 255.0)
        # A desaturated pixel right on the boundary may still contain fabric.
        # Admit same-hue foreground by its ratios only beyond that mixed band.
        margin = max(3, feather + expansion + 2)
        sampling_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        different_chroma &= cv2.dilate(core, sampling_kernel) == 0
        foreground_candidates = ((~contaminated) | different_chroma) & (core == 0)
        foreground_seeds = cv2.erode(foreground_candidates.astype(np.uint8), kernel)
        radius = max(3, 2 * (feather + expansion))
        # Nearest verified colors follow illumination along the contour. A box
        # average can mix skin, dark wood and hair into a fictitious foreground.
        key_distance, key_labels = cv2.distanceTransformWithLabels(
            (1 - key_seeds), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        foreground_distance, foreground_labels = cv2.distanceTransformWithLabels(
            (1 - foreground_seeds), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        edge = _mask_indices(unknown & (key_distance <= radius) & (foreground_distance <= radius))
        samples = colors[edge].astype(np.float32)
        key_rows, key_columns = _mask_indices(key_seeds)
        foreground_rows, foreground_columns = _mask_indices(foreground_seeds)
        key_indices = key_labels[edge] - 1
        foreground_indices = foreground_labels[edge] - 1
        local_key = colors[key_rows[key_indices], key_columns[key_indices]].astype(np.float32)
        local_foreground = colors[foreground_rows[foreground_indices], foreground_columns[foreground_indices]].astype(np.float32)
        direction = local_key - local_foreground
        separation = np.sum(direction * direction, axis=1)
        projected = np.sum((samples - local_foreground) * direction, axis=1)
        coverage = np.clip(projected / np.maximum(separation, 1.0), 0.0, 1.0)

        # Reject ambiguous color pairs and colors that don't fit a two-color edge.
        reconstructed = local_foreground + coverage[:, None] * direction
        residual = np.sum((samples - reconstructed) ** 2, axis=1)
        reliable = (separation >= 30.0 ** 2) & (residual <= 25.0 ** 2)
        # A saturated edge can change brightness/hue under different lighting
        # while still being entirely fabric. Don't leave it partially visible.
        sample_max = np.maximum(np.max(samples, axis=1), 1.0)
        key_max = np.maximum(np.max(local_key, axis=1), 1.0)
        sample_sat = 1.0 - np.min(samples, axis=1) / sample_max
        key_sat = 1.0 - np.min(local_key, axis=1) / key_max
        sample_chroma = samples / np.maximum(np.sum(samples, axis=1)[:, None], 1.0)
        key_chroma = local_key / np.maximum(np.sum(local_key, axis=1)[:, None], 1.0)
        fabric_edge = (
            (cv2.dilate(core, kernel)[edge] > 0)
            & (distance[hsv[:, :, 0][edge]] <= 4)
            & (np.abs(sample_sat - key_sat) < 0.06)
            & (np.linalg.norm(sample_chroma - key_chroma, axis=1) < 0.12)
            & (residual > 3.0 ** 2)
        )
        coverage = np.where(fabric_edge, 1.0, coverage)
        reliable |= fabric_edge
        coverage[coverage < 0.01] = 0.0
        coverage[coverage > 0.99] = 1.0
        alpha[edge] = np.where(reliable, coverage, alpha[edge])
        size = 2 * feather + 1
        soft_alpha = cv2.GaussianBlur(alpha, (size, size), 0)
        # Gaussian weights are nonnegative; only roundoff above 1 needs clipping.
        cv2.threshold(soft_alpha, 1.0, 1.0, cv2.THRESH_TRUNC, dst=soft_alpha)
        soft_edge = _mask_indices(_alpha_transition(soft_alpha))
        # Extend verified foreground colors into the transition instead of
        # subtracting the key and dividing by a nearly zero foreground alpha.
        # Every reconstructed edge color is an observed camera color, so the
        # operation cannot manufacture negative RGB values that clip to black.
        foreground = frame.astype(np.float32)
        if foreground_rows.size:
            nearest_indices = foreground_labels[soft_edge] - 1
            nearest = frame[foreground_rows[nearest_indices], foreground_columns[nearest_indices]]
            has_key = alpha[soft_edge] > 0.01
            foreground[soft_edge] = np.where(has_key[:, None], nearest, foreground[soft_edge])

        # A camera can bleed the key channel into pixels that the alpha model
        # rejected entirely. Blurring alpha doesn't remove that residual color.
        # Match only excess key-channel chroma to verified foreground neighbors,
        # including a two-pixel strip just outside the alpha transition.
        if foreground_rows.size:
            fringe_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fringe = (
                (cv2.dilate(core, fringe_kernel) > 0)
                & (cv2.erode(core, fringe_kernel) == 0)
                & (cv2.LUT(hsv[:, :, 0], distance) <= 10)
                & (foreground_distance <= max(8, 3 * radius))
            )
            pixels = _mask_indices(fringe)
            reference_indices = foreground_labels[pixels] - 1
            reference = frame[foreground_rows[reference_indices], foreground_columns[reference_indices]].astype(np.float32)
            corrected = foreground[pixels].copy()
            other_axes = [channel for channel in range(3) if channel != key_axis]
            neutral = corrected[:, other_axes].sum(axis=1)
            reference_neutral = reference[:, other_axes].sum(axis=1)
            expected_key = reference[:, key_axis] * neutral / np.maximum(reference_neutral, 1.0)
            # Restore the whole observed foreground color rather than removing
            # one channel's energy, which can turn a colored fringe into black.
            excess = np.maximum(corrected[:, key_axis] - expected_key, 0.0)
            strength = np.clip(excess / 30.0, 0.0, 1.0)[:, None]
            foreground[pixels] = corrected * (1.0 - strength) + reference * strength
        return soft_alpha, foreground


class CloakCompositor:
    """Composite the clean foreground and saved background with a soft alpha."""

    @staticmethod
    def blend(
        frame: np.ndarray,
        background: np.ndarray,
        mask_float: np.ndarray,
        foreground: np.ndarray | None = None,
    ) -> np.ndarray:
        output = (
            frame.copy() if foreground is None
            else cv2.add(foreground, 0, dtype=cv2.CV_8U)
        )
        cv2.copyTo(background, (mask_float >= 1.0).astype(np.uint8), output)
        edge = _mask_indices(_alpha_transition(mask_float))
        alpha = mask_float[edge][:, None]
        live = frame[edge].astype(np.float32)
        backdrop = background[edge].astype(np.float32)
        if foreground is not None:
            live = foreground[edge].astype(np.float32)
        blended = live * (1.0 - alpha) + backdrop * alpha
        output[edge] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return output


def render_hsv_columns(hsv_frame: np.ndarray) -> np.ndarray:
    """Render side-by-side H | S | V channels for calibration."""
    h_img, w_img = hsv_frame.shape[:2]
    col_w = w_img // 3
    rem_w = w_img - 2 * col_w

    h_ch, s_ch, v_ch = cv2.split(hsv_frame)
    h_vis = cv2.applyColorMap(
        np.clip(h_ch.astype(np.float32) * (255.0 / 179.0), 0, 255).astype(np.uint8),
        cv2.COLORMAP_HSV,
    )
    s_vis = cv2.cvtColor(s_ch, cv2.COLOR_GRAY2BGR)
    v_vis = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2BGR)

    c1 = cv2.resize(h_vis, (col_w, h_img), interpolation=cv2.INTER_AREA)
    c2 = cv2.resize(s_vis, (col_w, h_img), interpolation=cv2.INTER_AREA)
    c3 = cv2.resize(v_vis, (rem_w, h_img), interpolation=cv2.INTER_AREA)

    view = np.hstack([c1, c2, c3])
    cv2.line(view, (col_w, 0), (col_w, h_img), (255, 255, 255), 1)
    cv2.line(view, (2 * col_w, 0), (2 * col_w, h_img), (255, 255, 255), 1)
    return view


def render_split_view(original: np.ndarray, cloaked: np.ndarray) -> np.ndarray:
    """Render side-by-side Before / After view."""
    h_img, w_img = original.shape[:2]
    half_w = w_img // 2
    left = cv2.resize(original, (half_w, h_img), interpolation=cv2.INTER_AREA)
    right = cv2.resize(cloaked, (w_img - half_w, h_img), interpolation=cv2.INTER_AREA)
    combined = np.hstack([left, right])
    cv2.line(combined, (half_w, 0), (half_w, h_img), (255, 255, 255), 1)
    return combined


def draw_capture_prompt(
    frame: np.ndarray, message: str, progress: float
) -> np.ndarray:
    """Draw a minimal temporary countdown/progress prompt during background capture."""
    h_img, w_img = frame.shape[:2]
    box_w = min(500, w_img - 40)
    box_h = 78
    x0 = (w_img - box_w) // 2
    y0 = (h_img - box_h) // 2

    roi = frame[y0 : y0 + box_h, x0 : x0 + box_w]
    overlay = np.full_like(roi, (16, 18, 22))
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, roi)

    cv2.putText(
        frame,
        message,
        (x0 + 20, y0 + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

    bar_x0, bar_y0 = x0 + 20, y0 + 52
    bar_w = box_w - 40
    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + 8), (60, 66, 76), -1)
    fill_w = int(bar_w * np.clip(progress, 0.0, 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + 8), (245, 245, 245), -1)
    return frame


def draw_transient_notice(frame: np.ndarray, text: str) -> None:
    """Draw brief, unboxed corner feedback that disappears automatically."""
    cv2.putText(
        frame, text, (19, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA
    )


class TrackbarPanel:
    """Optional OpenCV trackbar window toggled with the T key."""

    def __init__(self) -> None:
        self.visible = False

    @staticmethod
    def _noop(_: int) -> None:
        return None

    def open(self, config: CloakConfig) -> None:
        if self.visible:
            return
        cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CONTROLS_WINDOW, 400, 260)
        cv2.createTrackbar("Tolerance H", CONTROLS_WINDOW, config.hue_tolerance, 45, self._noop)
        cv2.createTrackbar("Saturation min", CONTROLS_WINDOW, config.sat_min, 255, self._noop)
        cv2.createTrackbar("Luminosite min", CONTROLS_WINDOW, config.val_min, 255, self._noop)
        cv2.createTrackbar("Cleanup", CONTROLS_WINDOW, config.cleanup, 10, self._noop)
        cv2.createTrackbar("Expansion", CONTROLS_WINDOW, config.expansion, 15, self._noop)
        cv2.createTrackbar("Feather", CONTROLS_WINDOW, config.feather, 25, self._noop)
        self.visible = True

    def close(self) -> None:
        if not self.visible:
            return
        try:
            cv2.destroyWindow(CONTROLS_WINDOW)
        except cv2.error:
            pass
        self.visible = False

    def toggle(self, config: CloakConfig) -> None:
        if self.visible:
            self.close()
        else:
            self.open(config)

    def sync_from_config(self, config: CloakConfig) -> None:
        if not self.visible:
            return
        cv2.setTrackbarPos("Tolerance H", CONTROLS_WINDOW, config.hue_tolerance)
        cv2.setTrackbarPos("Saturation min", CONTROLS_WINDOW, config.sat_min)
        cv2.setTrackbarPos("Luminosite min", CONTROLS_WINDOW, config.val_min)
        cv2.setTrackbarPos("Cleanup", CONTROLS_WINDOW, config.cleanup)
        cv2.setTrackbarPos("Expansion", CONTROLS_WINDOW, config.expansion)
        cv2.setTrackbarPos("Feather", CONTROLS_WINDOW, config.feather)

    def read_into_config(self, config: CloakConfig) -> None:
        if not self.visible:
            return
        try:
            config.hue_tolerance = max(1, cv2.getTrackbarPos("Tolerance H", CONTROLS_WINDOW))
            config.sat_min = cv2.getTrackbarPos("Saturation min", CONTROLS_WINDOW)
            config.val_min = cv2.getTrackbarPos("Luminosite min", CONTROLS_WINDOW)
            config.cleanup = cv2.getTrackbarPos("Cleanup", CONTROLS_WINDOW)
            config.expansion = cv2.getTrackbarPos("Expansion", CONTROLS_WINDOW)
            config.feather = cv2.getTrackbarPos("Feather", CONTROLS_WINDOW)
        except cv2.error:
            self.visible = False


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open the webcam cleanly (prefers AVFoundation on macOS)."""
    is_macos = platform.system() == "Darwin"
    cap = (
        cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if is_macos
        else cv2.VideoCapture(camera_index)
    )
    if not cap.isOpened() and is_macos:
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Impossible d'ouvrir la camera index {camera_index}. "
            "Sur macOS, verifie les permissions dans Reglages Systeme > Confidentialite et securite > Appareil photo, "
            "ou essaie un autre index (--camera 1)."
        )

    sizes = [(width, height)]
    sizes.extend(size for size in ((1280, 720), (640, 480))
                 if size != (width, height) and size[0] <= width and size[1] <= height)
    try:
        for requested_width, requested_height in sizes:
            for requested_fps in (60, 30):
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)
                    cap.set(cv2.CAP_PROP_FPS, requested_fps)
                    frame = None
                    # Let the driver negotiate its real mode and flush stale frames.
                    for _ in range(5):
                        ok, frame = cap.read()
                    if (not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3
                            or frame.shape[1] < 3 or frame.shape[0] < 1):
                        continue
                    actual_height, actual_width = frame.shape[:2]
                    rate = cap.get(cv2.CAP_PROP_FPS)
                    rate_text = f"{rate:g} fps declares" if math.isfinite(rate) and rate > 0 else "cadence non declaree"
                    print(f"Camera : {actual_width} x {actual_height} | {rate_text}")
                    return cap
                except cv2.error:
                    continue
        raise RuntimeError("La camera ne fournit pas d'images exploitables, meme en mode de repli.")
    except BaseException:
        cap.release()
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cape d'invisibilite temps reel (Python / OpenCV)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Index de la camera (0 par defaut, 1+ si Continuity Camera / webcam USB)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Largeur cible (defaut: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Hauteur cible (defaut: 720)")
    parser.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Nombre de frames pour la mediane du fond (defaut: 30)",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="Duree du compte a rebours en secondes (defaut: 3.0)",
    )
    parser.add_argument(
        "--preset",
        choices=["rouge", "vert", "bleu"],
        default="rouge",
        help="Couleur cible initiale (defaut: rouge)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Desactive l'effet miroir horizontal",
    )
    parser.add_argument("--stats", action="store_true", help="Afficher les FPS traites et l'age des images dans le terminal")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera doit etre positif ou nul")
    if args.width < 3 or args.height < 1:
        parser.error("--width doit etre au moins 3 et --height au moins 1")
    if args.frames < 1:
        parser.error("--frames doit etre au moins 1")
    if not math.isfinite(args.countdown) or args.countdown < 0:
        parser.error("--countdown doit etre un nombre fini positif ou nul")
    return args


def apply_preset(config: CloakConfig, preset: PresetName, panel: TrackbarPanel) -> None:
    defaults = PRESET_DEFAULTS[preset]
    config.preset = preset
    config.use_pipette = False
    config.hue_tolerance = defaults["hue_tolerance"]
    config.sat_min = defaults["sat_min"]
    config.val_min = defaults["val_min"]
    panel.sync_from_config(config)


def print_controls() -> None:
    print(
        "\nCommandes :\n"
        "  B            Recapturer le fond (compte a rebours + mediane)\n"
        "  P            Changer de couleur (Rouge / Vert / Bleu)\n"
        "  Clic gauche  Pipette : calibrer sur le tissu clique\n"
        "  M            Changer de mode (Cloak / Mask / HSV / Split)\n"
        "  T            Afficher / masquer les curseurs de reglage\n"
        "  Q / Echap    Quitter\n"
    )


def main() -> int:
    args = parse_args()

    try:
        cap = LatestFrameCapture(open_camera(args.camera, args.width, args.height))
    except RuntimeError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print_controls()

    preset_map: dict[str, PresetName] = {"rouge": "Rouge", "vert": "Vert", "bleu": "Bleu"}
    config = CloakConfig()
    panel = TrackbarPanel()
    apply_preset(config, preset_map[args.preset], panel)

    bg_capture = BackgroundCapture(num_frames=args.frames, countdown_sec=args.countdown)
    detector = HSVColorDetector()
    refiner = MaskRefiner()
    compositor = CloakCompositor()

    mode_idx = 0
    preset_idx = PRESET_ORDER.index(config.preset)
    last_hsv_frame: np.ndarray | None = None
    notice: tuple[str, float] | None = None

    def show_notice(text: str) -> None:
        nonlocal notice
        notice = (text, time.perf_counter() + 1.2)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or last_hsv_frame is None:
            return
        h_img, w_img = last_hsv_frame.shape[:2]
        current_mode = MODE_ORDER[mode_idx]

        sample_x = x
        if current_mode == "Split":
            half_w = max(1, w_img // 2)
            sample_x = int(((x % half_w) / half_w) * (w_img - 1))
        elif current_mode == "HSV":
            col_w = max(1, w_img // 3)
            sample_x = int(((x % col_w) / col_w) * (w_img - 1))

        sample_x = int(np.clip(sample_x, 0, w_img - 1))
        sample_y = int(np.clip(y, 0, h_img - 1))

        detector.calibrate(last_hsv_frame, sample_x, sample_y, config)
        panel.sync_from_config(config)
        show_notice(f"Pipette H={config.pipette_hue}")

    try:
        cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(MAIN_WINDOW, on_mouse)
        bg_capture.start()
        stats_start = time.perf_counter()
        stats_frames = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Erreur : lecture de la camera impossible.", file=sys.stderr)
                return 1

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            panel.read_into_config(config)

            # Stage 1: Clean background capture
            capturing, capture_msg, capture_progress = bg_capture.update(frame)

            # Stage 2: HSV conversion and color mask
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            last_hsv_frame = hsv_frame
            mode = MODE_ORDER[mode_idx]
            if mode == "HSV":
                display = render_hsv_columns(hsv_frame)
            elif (capturing or bg_capture.background is None) and mode in ("Cloak", "Split"):
                # During the countdown there is no effect to compute yet.
                display = frame.copy()
            else:
                raw_mask = detector.detect(hsv_frame, config)
                mask_float, foreground = refiner.refine(
                    raw_mask, config.cleanup, config.feather, config.expansion, frame=frame,
                    region_mask=detector.region_mask if config.cleanup <= 1 else None,
                    hsv_frame=hsv_frame,
                )
                if mode == "Mask":
                    mask_u8 = np.clip(mask_float * 255.0, 0, 255).astype(np.uint8)
                    display = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
                else:
                    cloaked = compositor.blend(frame, bg_capture.background, mask_float, foreground)
                    display = cloaked if mode == "Cloak" else render_split_view(frame, cloaked)

            if capture_msg:
                draw_capture_prompt(display, capture_msg, capture_progress)
            elif notice is not None and time.perf_counter() < notice[1]:
                draw_transient_notice(display, notice[0])

            cv2.imshow(MAIN_WINDOW, display)
            if args.stats:
                now = time.perf_counter()
                if capturing:
                    stats_start, stats_frames = now, 0
                else:
                    stats_frames += 1
                    if now - stats_start >= 2.0:
                        fps = stats_frames / (now - stats_start)
                        age = (now - cap.frame_received_at) * 1000.0
                        print(f"Video : {fps:.1f} fps | age depuis reception : {age:.0f} ms")
                        stats_start, stats_frames = now, 0

            # Exit cleanly if the window was closed via the OS titlebar button
            if cv2.getWindowProperty(MAIN_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("b"), ord("B")):
                bg_capture.start()
            elif key in (ord("p"), ord("P")):
                preset_idx = (preset_idx + 1) % len(PRESET_ORDER)
                apply_preset(config, PRESET_ORDER[preset_idx], panel)
                show_notice(f"Couleur : {config.preset}")
            elif key in (ord("m"), ord("M")):
                mode_idx = (mode_idx + 1) % len(MODE_ORDER)
                show_notice(f"Mode : {MODE_ORDER[mode_idx]}")
            elif key in (ord("t"), ord("T")):
                panel.toggle(config)
    except cv2.error as exc:
        print(f"Erreur OpenCV : {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        panel.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
