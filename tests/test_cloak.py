import contextlib
import io
import unittest
from unittest.mock import patch, Mock

import numpy as np

import invisibility_cloak as cloak


class ImageProcessingTests(unittest.TestCase):
    def test_red_mask_wraps_around_hue_boundary(self):
        hsv = np.array([[[0, 255, 255], [179, 255, 255], [60, 255, 255],
                         [0, 20, 255], [0, 255, 10]]], dtype=np.uint8)
        mask = cloak.HSVColorDetector().detect(hsv, cloak.CloakConfig())
        np.testing.assert_array_equal(mask, [[255, 255, 0, 0, 0]])

    def test_pipette_averages_red_across_hue_boundary(self):
        hsv = np.array([[[179, 200, 200], [1, 200, 200]]], dtype=np.uint8)
        hue, saturation, value = cloak.HSVColorDetector.sample_pipette(hsv, 0, 0)
        self.assertIn(hue, (0, 179))
        self.assertEqual((saturation, value), (145, 125))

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
        mask = np.zeros((31, 31), dtype=np.uint8)
        mask[15, 15] = 255
        refined = cloak.MaskRefiner.refine(mask, cleanup=1, feather=2)
        self.assertEqual(refined.dtype, np.float32)
        self.assertFalse(refined.any())

    def test_alpha_blending_preserves_endpoints_and_midpoint(self):
        frame = np.full((1, 3, 3), 100, dtype=np.uint8)
        background = np.full_like(frame, 200)
        alpha = np.array([[0, 0.5, 1]], dtype=np.float32)
        result = cloak.CloakCompositor.blend(frame, background, alpha)
        np.testing.assert_array_equal(result[0, :, 0], [100, 150, 200])
        self.assertEqual(result.dtype, np.uint8)

    def test_feather_covers_color_fringe_without_revealing_cloth(self):
        mask = np.zeros((41, 61), dtype=np.uint8)
        mask[:, :25] = 255
        alpha = cloak.MaskRefiner.refine(mask, cleanup=0, feather=5, expansion=3)
        # Cloth and a three-pixel fringe must be replaced completely.
        np.testing.assert_array_equal(alpha[:, :28], 1.0)
        edge = alpha[20, 28:33]
        self.assertTrue(np.all((edge > 0) & (edge < 1)))
        self.assertTrue(np.all(np.diff(edge) < 0))
        np.testing.assert_array_equal(alpha[:, 33:], 0.0)
        frame = np.zeros((41, 61, 3), dtype=np.uint8)
        frame[:, :28, 2] = 255
        background = np.full_like(frame, 80)
        result = cloak.CloakCompositor.blend(frame, background, alpha)
        np.testing.assert_array_equal(result[:, :28], background[:, :28])

    def test_feather_handles_empty_and_full_masks(self):
        for value in (0, 255):
            with self.subTest(value=value):
                mask = np.full((21, 21), value, dtype=np.uint8)
                alpha = cloak.MaskRefiner.refine(mask, cleanup=3, feather=5)
                np.testing.assert_array_equal(alpha, value / 255.0)
                self.assertEqual(alpha.dtype, np.float32)

    def test_edge_controls_can_be_disabled(self):
        mask = np.zeros((21, 21), dtype=np.uint8)
        mask[5:16, 5:16] = 255
        alpha = cloak.MaskRefiner.refine(mask, cleanup=0, feather=0, expansion=0)
        np.testing.assert_array_equal(alpha, mask.astype(np.float32) / 255.0)


class RuntimeTests(unittest.TestCase):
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
