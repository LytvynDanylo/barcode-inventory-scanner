import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app import (
    BarcodeScanGate,
    GestureDebouncer,
    InventoryDatabase,
    classify_gesture,
    decode_linear_barcode,
)


class InventoryDatabaseTests(unittest.TestCase):
    def test_scanned_barcode_creates_product_and_duplicate_increments_quantity(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            database.add_or_increment(" 5901234123457 ", "Чай")
            database.add_or_increment("5901234123457")

            products = database.list_products()
            self.assertEqual(len(products), 1)
            self.assertEqual(products[0][0:3], ("5901234123457", "Чай", 2))

    def test_empty_barcode_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            with self.assertRaises(ValueError):
                database.add_or_increment(" ")

    def test_repeat_scan_increments_and_gesture_decrements_then_deletes_at_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            database.add_or_increment("12345", "Part")
            self.assertTrue(database.increment_if_exists("12345"))
            self.assertEqual(database.list_products()[0][2], 2)

            self.assertEqual(database.decrement_or_delete("12345"), "decremented")
            self.assertEqual(database.list_products()[0][2], 1)
            self.assertEqual(database.decrement_or_delete("12345"), "deleted")
            self.assertEqual(database.list_products(), [])
            self.assertEqual(database.decrement_or_delete("12345"), "missing")


class GestureDebouncerTests(unittest.TestCase):
    def test_emits_stable_gesture_once_until_hand_is_released(self):
        debouncer = GestureDebouncer(required_frames=2)
        self.assertIsNone(debouncer.update("OPEN_PALM"))
        self.assertEqual(debouncer.update("OPEN_PALM"), "OPEN_PALM")
        self.assertIsNone(debouncer.update("OPEN_PALM"))
        debouncer.update("UNKNOWN")
        debouncer.update("UNKNOWN")
        self.assertIsNone(debouncer.update("FIST"))
        self.assertEqual(debouncer.update("FIST"), "FIST")

    def test_reset_allows_same_gesture_to_be_emitted_again(self):
        debouncer = GestureDebouncer(required_frames=1)
        self.assertEqual(debouncer.update("OPEN_PALM"), "OPEN_PALM")
        debouncer.reset()
        self.assertEqual(debouncer.update("OPEN_PALM"), "OPEN_PALM")

    def test_thumb_down_is_a_distinct_gesture(self):
        points = [(0.5, 0.5)] * 21
        points[2] = (0.5, 0.4)
        points[3] = (0.5, 0.6)
        points[4] = (0.5, 0.8)
        hand = type("Hand", (), {
            "landmark": [type("Point", (), {"x": x, "y": y})() for x, y in points]
        })()
        self.assertEqual(classify_gesture(hand), "THUMBS_DOWN")


class BarcodeScanGateTests(unittest.TestCase):
    def test_prevents_frame_by_frame_duplicate_and_rearms_after_barcode_leaves(self):
        gate = BarcodeScanGate(rearm_seconds=1.0)
        self.assertTrue(gate.should_count("12345", 10.0))
        self.assertFalse(gate.should_count("12345", 10.5))
        self.assertTrue(gate.should_count("12345", 11.5))

    def test_different_barcode_starts_a_new_scan_event(self):
        gate = BarcodeScanGate()
        self.assertTrue(gate.should_count("12345", 1.0))
        self.assertTrue(gate.should_count("67890", 1.1))


class BarcodeDecoderTests(unittest.TestCase):
    def test_decodes_ean13(self):
        left = [
            "0001101", "0011001", "0010011", "0111101", "0100011",
            "0110001", "0101111", "0111011", "0110111", "0001011",
        ]
        left_g = [
            "0100111", "0110011", "0011011", "0100001", "0011101",
            "0111001", "0000101", "0010001", "0001001", "0010111",
        ]
        right = [
            "1110010", "1100110", "1101100", "1000010", "1011100",
            "1001110", "1010000", "1000100", "1001000", "1110100",
        ]
        parity = [
            "LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
            "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL",
        ]
        digits = "5901234123457"
        pattern = (
            "101"
            + "".join(
                (left_g if kind == "G" else left)[int(digit)]
                for kind, digit in zip(parity[int(digits[0])], digits[1:7])
            )
            + "01010"
            + "".join(right[int(digit)] for digit in digits[7:])
            + "101"
        )
        pattern = "0" * 12 + pattern + "0" * 12
        row = np.repeat(
            np.array([0 if bit == "1" else 255 for bit in pattern], dtype=np.uint8),
            5,
        )
        image = np.tile(row, (180, 1))
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        decoded, _scale = decode_linear_barcode(image)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.text, digits)


if __name__ == "__main__":
    unittest.main()
