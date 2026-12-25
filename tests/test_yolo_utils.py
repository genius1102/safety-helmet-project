"""YOLO 工具函数的单元测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.yolo.evaluate import f1_score  # noqa: E402
from algorithms.yolo.visualize import (  # noqa: E402
    box_iou_matrix,
    load_gt,
    match_boxes,
)


class TestBoxIoU(unittest.TestCase):
    def test_identical_boxes(self) -> None:
        boxes = np.array([[0, 0, 10, 10]], dtype=float)
        np.testing.assert_allclose(box_iou_matrix(boxes, boxes), [[1.0]])

    def test_disjoint_boxes(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=float)
        b = np.array([[20, 20, 30, 30]], dtype=float)
        np.testing.assert_allclose(box_iou_matrix(a, b), [[0.0]])

    def test_half_overlap(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=float)
        b = np.array([[5, 0, 15, 10]], dtype=float)
        np.testing.assert_allclose(box_iou_matrix(a, b), [[1 / 3]])

    def test_empty_input(self) -> None:
        self.assertEqual(
            box_iou_matrix(np.zeros((0, 4)), np.zeros((1, 4))).shape,
            (0, 1),
        )


class TestBoxMatching(unittest.TestCase):
    def test_identical_same_class(self) -> None:
        gt = np.array([[0, 0, 0, 10, 10]], dtype=float)
        pred = np.array([[0, 0, 0, 10, 10, 0.9]], dtype=float)
        matched_gt, matched_pred = match_boxes(gt, pred, 0.5)
        self.assertEqual(matched_gt, {0})
        self.assertEqual(matched_pred, {0})

    def test_class_aware_matching(self) -> None:
        gt = np.array([[0, 0, 0, 10, 10]], dtype=float)
        pred = np.array([[1, 0, 0, 10, 10, 0.9]], dtype=float)
        matched_gt, matched_pred = match_boxes(gt, pred, 0.5)
        self.assertEqual(matched_gt, set())
        self.assertEqual(matched_pred, set())

    def test_one_prediction_matches_only_one_gt(self) -> None:
        gt = np.array(
            [
                [0, 0, 0, 10, 10],
                [0, 1, 0, 11, 10],
            ],
            dtype=float,
        )
        pred = np.array([[0, 0, 0, 10, 10, 0.9]], dtype=float)
        matched_gt, matched_pred = match_boxes(gt, pred, 0.5)
        self.assertEqual(len(matched_gt), 1)
        self.assertEqual(matched_pred, {0})

    def test_iou_threshold(self) -> None:
        gt = np.array([[0, 0, 0, 10, 10]], dtype=float)
        pred = np.array([[0, 5, 0, 15, 10, 0.9]], dtype=float)
        matched_gt, matched_pred = match_boxes(gt, pred, 0.5)
        self.assertEqual(matched_gt, set())
        self.assertEqual(matched_pred, set())
        matched_gt2, _ = match_boxes(gt, pred, 0.3)
        self.assertEqual(matched_gt2, {0})

    def test_empty_side(self) -> None:
        gt = np.array([[0, 0, 0, 10, 10]], dtype=float)
        pred = np.zeros((0, 6), dtype=float)
        self.assertEqual(match_boxes(gt, pred, 0.5), (set(), set()))
        self.assertEqual(match_boxes(np.zeros((0, 5)), pred, 0.5), (set(), set()))


class TestLoadGT(unittest.TestCase):
    def test_pixel_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            label_file = Path(tmp) / "sample.txt"
            label_file.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
            gt = load_gt(label_file, 100, 50)
            self.assertEqual(gt.shape, (1, 5))
            np.testing.assert_allclose(gt[0], [0, 40, 15, 60, 35])

    def test_empty_label_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            label_file = Path(tmp) / "empty.txt"
            label_file.write_text("", encoding="utf-8")
            gt = load_gt(label_file, 100, 50)
            self.assertEqual(gt.shape, (0, 5))

    def test_missing_label_file(self) -> None:
        gt = load_gt(Path("does_not_exist.txt"), 100, 50)
        self.assertEqual(gt.shape, (0, 5))


class TestF1Score(unittest.TestCase):
    def test_normal(self) -> None:
        self.assertAlmostEqual(f1_score(0.5, 0.5), 0.5)
        self.assertAlmostEqual(f1_score(0.8, 0.4), 2 * 0.8 * 0.4 / 1.2)

    def test_zero_division(self) -> None:
        self.assertEqual(f1_score(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
