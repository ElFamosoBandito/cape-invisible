import contextlib
import io
import threading
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

import invisibility_cloak as cloak


class ImageProcessingTests(unittest.TestCase):
    def test_red_mask_wraps_around_hue_boundary(self):
        hsv = np.array([[[0, 255, 255], [179, 255, 255], [60, 255, 255],
                         [0, 20, 255], [0, 255, 10]]], dtype=np.uint8)
        mask = cloak.HSVColorDetector().detect(hsv, cloak.CloakConfig())
        np.testing.assert_array_equal(mask, [[1, 1, 0, 0, 0]])

    def test_pipette_averages_red_across_hue_boundary(self):
        hsv = np.array([[[179, 200, 200], [1, 200, 200]]], dtype=np.uint8)
        hue, saturation, value = cloak.HSVColorDetector.sample_pipette(hsv, 0, 0)
        self.assertIn(hue, (0, 179))
        self.assertEqual((saturation, value), (110, 20))

    def test_background_median_rejects_outlier_and_can_restart(self):
        capture = cloak.BackgroundCapture(num_frames=3, countdown_sec=0)
        capture.start()
        for value in (10, 250, 12):
            capture.update(np.full((4, 4, 3), value, dtype=np.uint8))
        self.assertEqual(capture.state, "ready")
        np.testing.assert_array_equal(capture.background, np.full((4, 4, 3), 12))
        capture.start()
        self.assertEqual(capture.state, "capturing")
        self.assertTrue(capture.update(np.zeros((4, 4, 3), dtype=np.uint8))[0])

    def test_cleanup_removes_isolated_noise(self):
        mask = np.zeros((31, 31), dtype=np.float32)
        mask[15, 15] = 1.0
        refined, _ = cloak.MaskRefiner.refine(
            mask, cleanup=1, feather=2, frame=np.zeros((31, 31, 3), dtype=np.uint8)
        )
        self.assertEqual(refined.dtype, np.float32)
        self.assertFalse(refined.any())

    def test_morphology_removes_thin_specks_and_fills_small_holes(self):
        confidence = np.zeros((90, 100), dtype=np.float32)
        confidence[20:80, 20:80] = 1
        confidence[45, 50] = 0
        confidence[8, 20:60] = 1
        frame = np.zeros((90, 100, 3), dtype=np.uint8)
        alpha, _ = cloak.MaskRefiner.refine(confidence, cleanup=1, feather=0, frame=frame)
        self.assertEqual(alpha[45, 50], 1)
        np.testing.assert_array_equal(alpha[8], 0)
        np.testing.assert_array_equal(alpha[30:70, 30:70], 1)

    def test_gaussian_feather_makes_a_gradual_bounded_edge(self):
        confidence = np.zeros((50, 100), dtype=np.float32)
        confidence[:, :50] = 1
        frame = np.full((50, 100, 3), (110, 140, 180), dtype=np.uint8)
        frame[:, :50] = (30, 30, 200)
        widths = []
        for feather in (1, 4):
            alpha, foreground = cloak.MaskRefiner.refine(confidence, 0, feather, frame=frame)
            edge = alpha[25]
            self.assertTrue(np.all(np.diff(edge) <= 0))
            self.assertTrue(np.all((edge >= 0) & (edge <= 1)))
            np.testing.assert_array_equal(edge[:40], 1)
            np.testing.assert_array_equal(edge[60:], 0)
            widths.append(np.count_nonzero((edge > 0) & (edge < 1)))
            output = cloak.CloakCompositor.blend(frame, np.full_like(frame, 90), alpha, foreground)
            # Feathering must not expose the red fabric on the inside edge.
            self.assertLess(float(np.max(output[25, 45:50, 2])), 150)
        self.assertGreater(widths[1], widths[0])

    def test_red_spill_outside_detected_mask_does_not_leave_an_outline(self):
        frame = np.full((40, 100, 3), (60, 75, 90), dtype=np.uint8)
        frame[:, :40] = (20, 20, 200)
        # Camera color bleed adds red without mixing all three channels along
        # a perfect foreground/fabric line. It lies outside the detected mask.
        frame[:, 40:42] = (60, 75, 145)
        confidence = np.zeros((40, 100), dtype=np.float32)
        confidence[:, :40] = 1
        alpha, foreground = cloak.MaskRefiner.refine(confidence, 1, 2, frame=frame)
        background = np.full_like(frame, (100, 110, 100))
        output = cloak.CloakCompositor.blend(frame, background, alpha, foreground)
        self.assertLessEqual(int(np.max(output[:, 40:42, 2])), 105)
        np.testing.assert_array_equal(output[:, 48:], frame[:, 48:])

    def test_dark_fabric_fringe_cannot_create_a_black_outline(self):
        foreground_color = np.array([110, 130, 160], dtype=np.uint8)
        background_color = np.array([120, 140, 150], dtype=np.uint8)
        frame = np.full((40, 100, 3), foreground_color, dtype=np.uint8)
        frame[:, :40] = (20, 20, 210)
        frame[:, 40] = (5, 15, 145)
        frame[:, 41] = (5, 10, 90)
        confidence = np.zeros((40, 100), dtype=np.float32)
        confidence[:, :40] = 1
        alpha, foreground = cloak.MaskRefiner.refine(confidence, 1, 2, frame=frame)
        output = cloak.CloakCompositor.blend(
            frame, np.full_like(frame, background_color), alpha, foreground
        )
        # A soft edge between these two bright surfaces must stay within their
        # color range, rather than clipping a recovered color toward black.
        lower = np.minimum(foreground_color, background_color).astype(int) - 1
        upper = np.maximum(foreground_color, background_color).astype(int) + 1
        self.assertTrue(np.all(output[:, 35:46].astype(int) >= lower))
        self.assertTrue(np.all(output[:, 35:46].astype(int) <= upper))
        np.testing.assert_array_equal(output[:, 48:], frame[:, 48:])

    def test_reddish_foreground_does_not_sample_distant_dark_background(self):
        foreground_color = np.array([60, 75, 160], dtype=np.uint8)
        background_color = np.array([100, 110, 120], dtype=np.uint8)
        frame = np.full((40, 100, 3), (20, 20, 20), dtype=np.uint8)
        frame[:, :40] = (20, 20, 210)
        frame[:, 40:60] = foreground_color
        confidence = np.zeros((40, 100), dtype=np.float32)
        confidence[:, :40] = 1
        alpha, foreground = cloak.MaskRefiner.refine(confidence, 1, 2, frame=frame)
        output = cloak.CloakCompositor.blend(
            frame, np.full_like(frame, background_color), alpha, foreground
        )
        # This warm foreground shares the red hue, but its RGB ratios clearly
        # differ from the fabric. It is the local reference, not the black area.
        lower = np.minimum(foreground_color, background_color).astype(int) - 1
        upper = np.maximum(foreground_color, background_color).astype(int) + 1
        self.assertTrue(np.all(output[:, 36:45].astype(int) >= lower))
        self.assertTrue(np.all(output[:, 36:45].astype(int) <= upper))
        np.testing.assert_array_equal(output[:, 45:58], frame[:, 45:58])

    def test_alpha_blending_preserves_endpoints_and_midpoint(self):
        frame = np.full((1, 3, 3), 100, dtype=np.uint8)
        background = np.full_like(frame, 200)
        alpha = np.array([[0, 0.5, 1]], dtype=np.float32)
        result = cloak.CloakCompositor.blend(frame, background, alpha)
        np.testing.assert_array_equal(result[0, :, 0], [100, 150, 200])
        self.assertEqual(result.dtype, np.uint8)

    @staticmethod
    def render_fingers():
        # Supersampling and optical blur provide known subpixel edge coverage.
        scale = 4
        skin_mask = np.zeros((100 * scale, 160 * scale), dtype=np.uint8)
        cv2.rectangle(skin_mask, (35 * scale, 0), (125 * scale, 22 * scale), 255, -1)
        for start, end, width in (
            ((43, 16), (18, 83), 7), ((66, 16), (63, 94), 10),
            ((91, 16), (107, 89), 8), ((115, 16), (145, 66), 6),
        ):
            cv2.line(skin_mask, tuple(v * scale for v in start),
                     tuple(v * scale for v in end), 255, width * scale)
        skin = cv2.resize(skin_mask, (160, 100), interpolation=cv2.INTER_AREA) / 255.0
        skin = cv2.GaussianBlur(skin.astype(np.float32), (5, 5), 0.65)
        coverage = 1.0 - skin
        foreground = np.array([95, 155, 215], dtype=np.float32)
        key = np.array([22, 25, 190], dtype=np.float32)
        background = np.array([115, 130, 135], dtype=np.float32)
        live = np.rint(skin[..., None] * foreground + coverage[..., None] * key).astype(np.uint8)
        expected = np.rint(skin[..., None] * foreground + coverage[..., None] * background).astype(np.uint8)
        backdrop = np.broadcast_to(background, live.shape).astype(np.uint8).copy()
        return live, backdrop, expected, coverage

    def test_mixed_finger_edges_are_smooth_and_free_of_red_spill(self):
        live, background, expected, coverage = self.render_fingers()
        config = cloak.CloakConfig()
        confidence = cloak.HSVColorDetector().detect(cv2.cvtColor(live, cv2.COLOR_BGR2HSV), config)
        alpha, cleaned_foreground = cloak.MaskRefiner.refine(
            confidence, config.cleanup, config.feather, config.expansion, frame=live
        )
        output = cloak.CloakCompositor.blend(live, background, alpha, cleaned_foreground)
        # Compare with a softly feathered reference, rather than expecting the
        # old unblurred silhouette after explicitly requesting Gaussian blur.
        expected_alpha = cv2.GaussianBlur(coverage, (5, 5), 0)
        expected = ((1 - expected_alpha[..., None]) * [95, 155, 215]
                    + expected_alpha[..., None] * [115, 130, 135])
        edge = (expected_alpha > 0.02) & (expected_alpha < 0.98)
        error = np.abs(output.astype(np.float32) - expected)
        self.assertLess(float(np.mean(error[edge])), 3.0)
        self.assertLess(float(np.mean(np.abs(alpha[edge] - expected_alpha[edge]))), 0.04)
        # Feathering changes edge pixels; the opaque interiors stay untouched.
        skin_interior = cv2.erode((coverage == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        key_interior = cv2.erode((coverage == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        np.testing.assert_array_equal(output[skin_interior], live[skin_interior])
        np.testing.assert_array_equal(output[key_interior], background[key_interior])
        self.assertTrue(np.all(np.isfinite(alpha)))
        self.assertEqual(alpha.dtype, np.float32)

    def test_decontamination_removes_key_from_half_covered_pixel(self):
        key = np.array([[[20, 20, 200]]], dtype=np.float32)
        foreground = np.array([[[100, 160, 220]]], dtype=np.float32)
        live = ((key + foreground) / 2).astype(np.uint8)
        background = np.array([[[120, 130, 140]]], dtype=np.uint8)
        result = cloak.CloakCompositor.blend(live, background, np.array([[0.5]], dtype=np.float32), foreground)
        np.testing.assert_array_equal(result, (foreground + background) / 2)

    def test_pipette_keeps_desaturated_mixed_edges_in_the_matte(self):
        coverage = np.concatenate((np.zeros(25), np.linspace(0, 1, 10), np.ones(25)))
        coverage = np.tile(coverage.astype(np.float32), (21, 1))
        foreground = np.array([120, 130, 135], dtype=np.float32)
        fabric = np.array([20, 20, 200], dtype=np.float32)
        backdrop = np.array([100, 140, 110], dtype=np.float32)
        live = np.rint(foreground * (1 - coverage[..., None]) + fabric * coverage[..., None]).astype(np.uint8)
        expected = foreground * (1 - coverage[..., None]) + backdrop * coverage[..., None]
        background = np.broadcast_to(backdrop, live.shape).astype(np.uint8).copy()
        config = cloak.CloakConfig(use_pipette=True, pipette_hue=0, sat_min=200)
        confidence = cloak.HSVColorDetector().detect(cv2.cvtColor(live, cv2.COLOR_BGR2HSV), config)
        alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, 1, 5, 1, frame=live)
        output = cloak.CloakCompositor.blend(live, background, alpha, cleaned_foreground)
        softened = cv2.GaussianBlur(coverage, (11, 11), 0)
        expected = foreground * (1 - softened[..., None]) + backdrop * softened[..., None]
        edge = (softened > 0) & (softened < 1)
        self.assertLess(float(np.mean(np.abs(output.astype(np.float32) - expected)[edge])), 2.0)

    def test_finger_edges_tolerate_sensor_noise_and_compression(self):
        live, background, expected, coverage = self.render_fingers()
        noise = np.random.default_rng(42).normal(0, 1.5, live.shape)
        noisy = np.clip(np.rint(live.astype(np.float32) + noise), 0, 255).astype(np.uint8)
        ok, encoded = cv2.imencode('.jpg', noisy, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.assertTrue(ok)
        live = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        config = cloak.CloakConfig()
        confidence = cloak.HSVColorDetector().detect(cv2.cvtColor(live, cv2.COLOR_BGR2HSV), config)
        alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, 1, 2, 1, frame=live)
        output = cloak.CloakCompositor.blend(live, background, alpha, cleaned_foreground)
        softened = cv2.GaussianBlur(coverage, (5, 5), 0)
        expected = (1 - softened[..., None]) * [95, 155, 215] + softened[..., None] * [115, 130, 135]
        edge = (softened > 0.02) & (softened < 0.98)
        self.assertLess(float(np.mean(np.abs(output.astype(np.float32) - expected)[edge])), 8.0)
        skin = cv2.erode((coverage == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.assertLess(float(np.mean(np.abs(output.astype(np.float32) - live)[skin])), 2.0)

    def test_empty_and_full_masks_stay_unchanged(self):
        frame = np.full((21, 21, 3), (30, 50, 180), dtype=np.uint8)
        for value in (0.0, 1.0):
            with self.subTest(value=value):
                confidence = np.full((21, 21), value, dtype=np.float32)
                alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, cleanup=1, feather=5, frame=frame)
                np.testing.assert_array_equal(alpha, value)
                self.assertEqual(alpha.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(cleaned_foreground)))

    def test_edge_controls_can_be_disabled(self):
        confidence = np.zeros((21, 21), dtype=np.float32)
        confidence[5:16, 5:16] = 1.0
        frame = np.zeros((21, 21, 3), dtype=np.uint8)
        alpha, _ = cloak.MaskRefiner.refine(confidence, cleanup=0, feather=0, expansion=0, frame=frame)
        np.testing.assert_array_equal(alpha, confidence)

    def test_hue_threshold_is_progressive_across_red_wraparound(self):
        hsv = np.array([[[hue, 255, 255] for hue in (7, 9, 10, 11, 13, 169, 170, 171)]], dtype=np.uint8)
        confidence = cloak.HSVColorDetector().detect(hsv, cloak.CloakConfig())
        self.assertEqual(confidence[0, 0], 1.0)
        self.assertEqual(confidence[0, 4], 0.0)
        self.assertTrue(np.all(np.diff(confidence[0, :5]) < 0))
        np.testing.assert_allclose(confidence[0, 1:4], confidence[0, 5:8][::-1])

    def test_pipette_calibrates_tolerance_and_preserves_warm_skin(self):
        detector = cloak.HSVColorDetector()
        config = cloak.CloakConfig()
        rng = np.random.default_rng(42)
        for _ in range(5):
            hsv = np.full((90, 180, 3), (25, 30, 110), dtype=np.uint8)
            hsv[5:85, 5:70] = (179, 230, 150)
            # A large noisy face/hand region, including reddish low-saturation
            # patches that used to survive component filtering and be removed.
            hsv[10:80, 95:175, 0] = rng.integers(0, 15, (70, 80))
            hsv[10:80, 95:175, 1] = rng.integers(70, 180, (70, 80))
            hsv[10:80, 95:175, 2] = rng.integers(120, 245, (70, 80))
            detector.calibrate(hsv, 30, 30, config)
            self.assertGreaterEqual(config.hue_tolerance, 6)
            self.assertLessEqual(config.sat_min, 140)
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            confidence = detector.detect(hsv, config)
            # Ensure this is a genuine weak-match regression, not a scene
            # where the detector never sees any red in the skin region.
            broad = cloak.CloakConfig(use_pipette=True, pipette_hue=179, sat_min=100)
            self.assertTrue(np.any(cloak.HSVColorDetector().detect(hsv, broad)[10:80, 95:175] > 0))
            alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, 1, 5, 1, frame=frame)
            output = cloak.CloakCompositor.blend(frame, np.full_like(frame, 100), alpha, cleaned_foreground)
            np.testing.assert_array_equal(alpha[10:80, 95:175], 0)
            np.testing.assert_array_equal(output[10:80, 95:175], frame[10:80, 95:175])
            np.testing.assert_array_equal(alpha[20:70, 20:60], 1)

    def test_large_weak_matches_without_fabric_are_untouched(self):
        confidence = np.full((60, 80), 0.8, dtype=np.float32)
        frame = np.full((60, 80, 3), (95, 140, 200), dtype=np.uint8)
        alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, 1, 5, frame=frame)
        output = cloak.CloakCompositor.blend(frame, np.zeros_like(frame), alpha, cleaned_foreground)
        np.testing.assert_array_equal(alpha, 0)
        np.testing.assert_array_equal(output, frame)

    def test_saturated_red_rim_under_different_lighting_is_fully_removed(self):
        frame = np.full((40, 100, 3), (110, 130, 140), dtype=np.uint8)
        frame[:, :50] = (20, 20, 190)
        frame[:, 50] = (38, 18, 170)
        frame[:, 51] = (10, 10, 70)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detector = cloak.HSVColorDetector()
        config = cloak.CloakConfig()
        detector.calibrate(hsv, 20, 20, config)
        confidence = detector.detect(hsv, config)
        alpha, cleaned_foreground = cloak.MaskRefiner.refine(confidence, 1, 5, 1, frame=frame)
        background = np.full_like(frame, (80, 110, 100))
        output = cloak.CloakCompositor.blend(frame, background, alpha, cleaned_foreground)
        np.testing.assert_array_equal(output[:, :44], background[:, :44])
        np.testing.assert_array_equal(output[:, 60:], frame[:, 60:])
        # The transition may contain foreground, but not a saturated red rim.
        self.assertLess(float(np.max(output[:, 48:54, 2])), 150.0)

    def test_calibration_handles_fold_palette_and_hsv_rounding(self):
        # A fabric is a color distribution, not the exact HSV of one click.
        palette = [(h, s, v) for h in (179, 0, 1, 2)
                   for s in (177, 190, 204) for v in (132, 190, 235)]
        hsv = np.full((130, 180, 3), (25, 30, 110), dtype=np.uint8)
        for index, color in enumerate(palette):
            row, col = divmod(index, 9)
            hsv[15 + row * 22:37 + row * 22, 15 + col * 16:31 + col * 16] = color
        hsv[112:125, 15:160] = (8, 120, 220)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        for x, y in ((22, 22), (54, 22), (118, 66), (38, 88)):
            with self.subTest(click=(x, y)):
                detector = cloak.HSVColorDetector()
                config = cloak.CloakConfig()
                detector.calibrate(hsv, x, y, config)
                confidence = detector.detect(hsv, config)
                alpha, _ = cloak.MaskRefiner.refine(confidence, 1, 5, frame=frame)
                np.testing.assert_array_equal(alpha[20:98, 20:154], 1)
                np.testing.assert_array_equal(alpha[115:122, 20:150], 0)

    def test_fabric_interior_is_not_recomputed_from_neighboring_colors(self):
        confidence = np.zeros((80, 120), dtype=np.float32)
        confidence[10:70, 10:110] = 1
        rng = np.random.default_rng(42)
        frame = rng.integers(30, 230, (80, 120, 3), dtype=np.uint8)
        alpha, _ = cloak.MaskRefiner.refine(confidence, 1, 5, frame=frame)
        np.testing.assert_array_equal(alpha[20:60, 20:100], 1)

    def test_selected_fabric_moves_without_selecting_disconnected_red_regions(self):
        first = np.full((90, 160, 3), (25, 30, 110), dtype=np.uint8)
        first[15:65, 10:65] = (1, 190, 210)
        first[25:55, 120:150] = (1, 190, 210)
        detector = cloak.HSVColorDetector()
        config = cloak.CloakConfig()
        detector.calibrate(first, 30, 30, config)
        detector.detect(first, config)
        moved = first.copy()
        moved[15:65, 10:65] = (25, 30, 110)
        moved[18:68, 25:80] = (2, 185, 190)
        selected = detector.detect(moved, config)
        self.assertTrue(np.all(selected[25:60, 30:70] > 0.95))
        np.testing.assert_array_equal(selected[25:55, 120:150], 0)
        np.testing.assert_array_equal(selected[18:60, 10:22], 0)

    def test_calibration_rejects_dark_red_brown_backgrounds(self):
        frame = np.full((100, 160, 3), (30, 50, 90), dtype=np.uint8)
        frame[10:90, 10:100] = (55, 60, 210)
        frame[70:90, 10:100] = (30, 35, 135)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detector = cloak.HSVColorDetector()
        config = cloak.CloakConfig()
        detector.calibrate(hsv, 40, 40, config)
        selected = detector.detect(hsv, config)
        alpha, _ = cloak.MaskRefiner.refine(selected, 1, 5, frame=frame)
        np.testing.assert_array_equal(alpha[20:80, 20:90], 1)
        np.testing.assert_array_equal(alpha[:, 120:], 0)


class RuntimeTests(unittest.TestCase):
    def test_capture_keeps_latest_frame_and_does_not_replay_stale_frames(self):
        frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (10, 20, 30)]
        camera = Mock()
        camera.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        finished = threading.Event()
        camera.release.side_effect = finished.set
        capture = cloak.LatestFrameCapture(camera)
        try:
            self.assertTrue(finished.wait(timeout=1))
            ok, frame = capture.read()
            self.assertTrue(ok)
            np.testing.assert_array_equal(frame, frames[-1])
            self.assertEqual(capture.read(), (False, None))
        finally:
            capture.release()
        camera.release.assert_called_once()

    def test_capture_failure_wakes_reader_and_releases_camera(self):
        camera = Mock()
        camera.read.side_effect = cv2.error("camera disconnected")
        capture = cloak.LatestFrameCapture(camera)
        try:
            self.assertEqual(capture.read(), (False, None))
        finally:
            capture.release()
        camera.release.assert_called_once()

    def test_countdown_preview_does_not_run_the_effect(self):
        camera = Mock()
        camera.read.side_effect = [(True, np.zeros((96, 128, 3), dtype=np.uint8)), (False, None)]
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("sys.argv", ["cloak"]))
            stack.enter_context(patch.object(cloak, "open_camera", return_value=camera))
            detect = stack.enter_context(patch.object(cloak.HSVColorDetector, "detect"))
            for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
                stack.enter_context(patch.object(cloak.cv2, name))
            stack.enter_context(patch.object(cloak.cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch.object(cloak.cv2, "waitKey", return_value=ord("q")))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(cloak.main(), 0)
            detect.assert_not_called()
        camera.release.assert_called_once()

    def test_cached_region_produces_the_same_matte_and_foreground(self):
        hsv = np.full((90, 160, 3), (25, 30, 110), dtype=np.uint8)
        hsv[10:80, 10:110] = (1, 190, 210)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        config = cloak.CloakConfig()
        detector = cloak.HSVColorDetector()
        detector.calibrate(hsv, 30, 30, config)
        confidence = detector.detect(hsv, config)
        expected = cloak.MaskRefiner.refine(confidence, 1, 2, frame=frame)
        actual = cloak.MaskRefiner.refine(
            confidence, 1, 2, frame=frame, region_mask=detector.region_mask, hsv_frame=hsv
        )
        for expected_array, actual_array in zip(expected, actual):
            np.testing.assert_array_equal(actual_array, expected_array)

    def test_default_request_is_720p(self):
        with patch("sys.argv", ["cloak"]):
            args = cloak.parse_args()
        self.assertEqual((args.width, args.height), (1280, 720))

    def test_720p_30fps_camera_is_accepted_and_reported_honestly(self):
        camera = Mock()
        camera.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        camera.get.return_value = 30.0
        output = io.StringIO()
        with patch.object(cloak.cv2, "VideoCapture", return_value=camera):
            with contextlib.redirect_stdout(output):
                self.assertIs(cloak.open_camera(0, 1920, 1080), camera)
        self.assertIn("1280 x 720", output.getvalue())
        self.assertIn("30 fps", output.getvalue())
        camera.release.assert_not_called()

    def test_unreadable_modes_fall_back_to_720p_30fps(self):
        camera = Mock()
        current = {}
        requests = []

        def set_property(prop, value):
            current[prop] = value
            if prop == cloak.cv2.CAP_PROP_FPS:
                requests.append((current[cloak.cv2.CAP_PROP_FRAME_WIDTH],
                                 current[cloak.cv2.CAP_PROP_FRAME_HEIGHT], value))
            return True

        def read():
            if requests[-1] == (1280, 720, 30):
                return True, np.zeros((720, 1280, 3), dtype=np.uint8)
            return False, None

        camera.set.side_effect = set_property
        camera.read.side_effect = read
        camera.get.return_value = 30.0
        with patch.object(cloak.cv2, "VideoCapture", return_value=camera):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(cloak.open_camera(0, 1920, 1080), camera)
        self.assertEqual(requests, [(1920, 1080, 60), (1920, 1080, 30),
                                    (1280, 720, 60), (1280, 720, 30)])

    def test_camera_is_released_if_all_modes_fail(self):
        camera = Mock()
        camera.read.return_value = (False, None)
        with patch.object(cloak.cv2, "VideoCapture", return_value=camera):
            with self.assertRaises(RuntimeError):
                cloak.open_camera(0, 1920, 1080)
        camera.release.assert_called_once()

    def test_invalid_arguments_are_rejected_before_camera_access(self):
        for args in (["--camera", "-1"], ["--width", "0"], ["--height", "0"],
                     ["--frames", "0"], ["--countdown", "-1"],
                     ["--countdown", "nan"], ["--countdown", "inf"]):
            with self.subTest(args=args), patch("sys.argv", ["cloak", *args]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    cloak.parse_args()
                self.assertEqual(exc.exception.code, 2)

    def test_camera_disconnect_exits_and_releases_resources(self):
        camera = Mock()
        camera.read.return_value = (False, None)
        with patch("sys.argv", ["cloak"]), patch.object(cloak, "open_camera", return_value=camera):
            with patch.object(cloak.cv2, "namedWindow"), patch.object(cloak.cv2, "setMouseCallback"):
                with patch.object(cloak.cv2, "destroyAllWindows") as close_windows:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(cloak.main(), 1)
                    camera.release.assert_called_once()
                    close_windows.assert_called_once()


if __name__ == "__main__":
    unittest.main()
