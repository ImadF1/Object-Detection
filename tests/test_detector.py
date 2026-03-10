import unittest

import numpy as np

from detector import Detection, draw_detections, summarize_counts


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((120, 160, 3), dtype=np.uint8)
        self.detections = [
            Detection("person", 0.91, 10, 15, 70, 100),
            Detection("dog", 0.87, 80, 20, 130, 105),
            Detection("person", 0.83, 20, 18, 75, 110),
        ]

    def test_summarize_counts(self) -> None:
        counts = summarize_counts(self.detections)
        self.assertEqual(counts["person"], 2)
        self.assertEqual(counts["dog"], 1)

    def test_draw_detections_preserves_shape(self) -> None:
        annotated = draw_detections(self.image, self.detections)
        self.assertEqual(annotated.shape, self.image.shape)
        self.assertEqual(annotated.dtype, np.uint8)
        self.assertFalse(np.array_equal(annotated, self.image))


if __name__ == "__main__":
    unittest.main()
