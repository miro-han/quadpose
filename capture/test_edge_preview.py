import cv2
import numpy as np
import unittest
from unittest.mock import patch

from capture.edge_preview import CANNY, LINES, OBJECT, EdgePreview


class PreviewTests(unittest.TestCase):
    def test_overlay_is_limited_to_mask_and_preserves_recording_pixels(self):
        image = np.zeros((160, 320, 3), np.uint8)
        for x in (15, 185):
            cv2.rectangle(image, (x, 25), (x+110, 135), (80, 190, 110), -1)
        original = image.copy()
        preview = EdgePreview()
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[25:136, 15:126] = 1
        with patch.object(preview, 'segment', return_value=mask):
            output, _ = preview.render(image, OBJECT, (0., 0., .5, 1.))
        self.assertTrue(np.any(output[:, :150] != original[:, :150]))
        np.testing.assert_array_equal(output[:, 160:], original[:, 160:])
        for mode in (LINES, CANNY):
            pixels, _ = preview.render(image, mode)
            self.assertTrue(np.any(pixels[:, 160:] != original[:, 160:]))
        np.testing.assert_array_equal(image, original)
