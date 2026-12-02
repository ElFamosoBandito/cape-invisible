#!/usr/bin/env python3
"""Real-time invisibility cloak using OpenCV and NumPy (Python 3.10+).

4-stage Computer Vision pipeline:
  1. BackgroundCapture : countdown + pixel-by-pixel median over 30 frames
  2. HSVColorDetector  : Soft HSV key (Red/Green/Blue presets + mouse pipette)
  3. MaskRefiner       : local color matting with subpixel edges
  4. CloakCompositor   : alpha compositing with edge color decontamination

Quick start:
  python3 invisibility_cloak.py
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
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


@dataclass
class CloakConfig:
    """Real-time HSV and mask refinement settings."""

    preset: PresetName = "Rouge"
    use_pipette: bool = False
    pipette_hue: int = 0
    hue_tolerance: int = 10
    sat_min: int = 120
    val_min: int = 50
    cleanup: int = 1
    expansion: int = 1
    feather: int = 5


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

    def detect(self, hsv_frame: np.ndarray, config: CloakConfig) -> np.ndarray:
        """Return continuous key confidence, including partially mixed edge pixels."""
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
        return cv2.LUT(h, hue_score) * cv2.LUT(s, sat_score) * cv2.LUT(v, val_score)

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
        suggested_s = int(np.clip(med_s - 30, 60, 225))
        suggested_v = int(np.clip(med_v - 75, 25, 200))
        return center_hue, suggested_s, suggested_v

    def calibrate(
        self, hsv_frame: np.ndarray, x: int, y: int, config: CloakConfig
    ) -> None:
        """Use the sampled fabric's hue spread instead of a broad red preset."""
        hue, saturation, value = self.sample_pipette(hsv_frame, x, y)
        patch = hsv_frame[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        distance = np.abs(patch[:, :, 0].astype(np.float32) - hue)
        distance = np.minimum(distance, 180.0 - distance)
        config.use_pipette = True
        config.pipette_hue = hue
        config.hue_tolerance = int(np.clip(np.percentile(distance, 90) + 2, 3, 8))
        config.sat_min = saturation
        config.val_min = value


class MaskRefiner:
    """Estimate fabric coverage from local fabric and foreground colors."""

    @staticmethod
    def refine(
        confidence: np.ndarray,
        cleanup: int,
        feather: int,
        expansion: int = 1,
        *,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return fabric coverage and its local BGR color for spill-free compositing.

        Edge pixels are mixtures C = (1 - alpha) * foreground + alpha * fabric.
        Local samples on either side let us estimate alpha without dilating over
        fingers. Feather controls the sampling radius, not a blur across skin.
        """
        confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
        core = (confidence >= 0.95).astype(np.uint8)
        if cleanup > 0:
            # Keep regions with a genuine fabric interior, not large clouds of
            # weak red matches on skin. Never use partial confidence as a seed.
            count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
            keep = np.zeros(count, dtype=np.uint8)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= (2 * cleanup + 1) ** 2
            core = keep[labels]

        colors = frame.astype(np.float32)
        alpha = core.astype(np.float32)
        if feather <= 0 or not np.any(core):
            return alpha, colors

        # A weak match can only be removed right next to verified fabric.
        # In particular, distant face/hand pixels must remain bit-for-bit intact.
        border_radius = min(12, max(1, feather + expansion))
        border_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * border_radius + 1, 2 * border_radius + 1)
        )
        support = cv2.dilate(core, border_kernel)
        kernel = np.ones((3, 3), dtype=np.uint8)
        key_seeds = cv2.erode(core, kernel).astype(np.float32)
        # Build a wider color-only trimap for edge sampling. These weak
        # candidates may exclude contaminated foreground samples, but can never
        # create a disappearing region on their own.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0], core, [180], [0, 180]).ravel()
        center = int(np.argmax(histogram))
        hues = np.arange(256, dtype=np.float32) % 180
        hue_distance = np.abs(hues - center)
        hue_distance = np.minimum(hue_distance, 180 - hue_distance)
        order = np.argsort(hue_distance[:180])
        quantile = np.searchsorted(np.cumsum(histogram[order]), histogram.sum() * 0.95)
        spread = hue_distance[order[min(int(quantile), 179)]]
        hue_range = min(16, max(6, int(spread) + 4))
        candidate = (
            (cv2.LUT(hsv[:, :, 0], hue_distance) <= hue_range)
            & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 10)
        )
        foreground_seeds = cv2.erode((~candidate).astype(np.uint8), kernel).astype(np.float32)
        radius = max(3, 2 * (feather + expansion))
        size = (2 * radius + 1, 2 * radius + 1)

        def local_color(seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            weight = cv2.boxFilter(seeds, -1, size, normalize=False)
            selected = np.zeros_like(colors)
            cv2.copyTo(colors, seeds.astype(np.uint8), selected)
            total = cv2.boxFilter(selected, -1, size, normalize=False)
            return total, weight

        key_color, key_weight = local_color(key_seeds)
        foreground, foreground_weight = local_color(foreground_seeds)
        # Solve only in the narrow band that has samples on both sides.
        # Keeping full-frame color algebra out of the hot path matters at 720p.
        edge = np.nonzero((support > 0) & (key_weight >= 2.0) & (foreground_weight >= 2.0))
        samples = colors[edge]
        local_key = key_color[edge] / key_weight[edge][:, None]
        local_foreground = foreground[edge] / foreground_weight[edge][:, None]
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
            candidate[edge] & (np.abs(sample_sat - key_sat) < 0.06)
            & (np.linalg.norm(sample_chroma - key_chroma, axis=1) < 0.12)
            & (residual > 3.0 ** 2)
        )
        coverage = np.where(fabric_edge, 1.0, coverage)
        reliable |= fabric_edge
        alpha[edge] = np.where(reliable, coverage, alpha[edge])
        alpha[alpha < 0.01] = 0.0
        alpha[alpha > 0.99] = 1.0
        # Only use a local fabric estimate where the color model is trustworthy.
        colors[edge] = np.where(reliable[:, None], local_key, samples)
        return alpha, colors


class CloakCompositor:
    """Replace fabric and subtract its color from partially covered edge pixels."""

    @staticmethod
    def blend(
        frame: np.ndarray,
        background: np.ndarray,
        mask_float: np.ndarray,
        key_color: np.ndarray | None = None,
    ) -> np.ndarray:
        output = frame.copy()
        cv2.copyTo(background, (mask_float >= 1.0).astype(np.uint8), output)
        edge = np.nonzero((mask_float > 0.0) & (mask_float < 1.0))
        alpha = mask_float[edge][:, None]
        live = frame[edge].astype(np.float32)
        backdrop = background[edge].astype(np.float32)
        if key_color is None:
            blended = live * (1.0 - alpha) + backdrop * alpha
        else:
            # Subtract the fabric already mixed into the camera pixel before
            # adding the new background. Ordinary blending leaves a red halo.
            blended = live + alpha * (backdrop - key_color[edge])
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

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 60)

    # Warm up auto-exposure for a few frames
    for _ in range(5):
        cap.read()
    return cap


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
        cap = open_camera(args.camera, args.width, args.height)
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
            raw_mask = detector.detect(hsv_frame, config)

            # Stage 3: Local color matting preserves fine foreground contours
            mask_float, key_color = refiner.refine(
                raw_mask, config.cleanup, config.feather, config.expansion, frame=frame
            )

            # Stage 4: Alpha blending compositing
            if bg_capture.background is not None and not capturing:
                cloaked = compositor.blend(frame, bg_capture.background, mask_float, key_color)
            else:
                cloaked = frame.copy()

            mode = MODE_ORDER[mode_idx]
            if mode == "Cloak":
                display = cloaked
            elif mode == "Mask":
                mask_u8 = np.clip(mask_float * 255.0, 0, 255).astype(np.uint8)
                display = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
            elif mode == "HSV":
                display = render_hsv_columns(hsv_frame)
            else:
                display = render_split_view(frame, cloaked)

            if capture_msg:
                draw_capture_prompt(display, capture_msg, capture_progress)
            elif notice is not None and time.perf_counter() < notice[1]:
                draw_transient_notice(display, notice[0])

            cv2.imshow(MAIN_WINDOW, display)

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
