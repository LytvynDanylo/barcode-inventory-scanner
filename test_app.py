import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from barcode_scanner import (
    BarcodeScanGate,
    decode_linear_barcode,
)
from gesture_controls import (
    GestureDebouncer,
    classify_gesture,
)
from inventory_database import InventoryDatabase


class InventoryDatabaseTests(unittest.TestCase):
    def test_duplicate_add_does_not_increase_quantity(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            database.add_product(" 5901234123457 ", "Чай")
            database.add_product("5901234123457")

            products = database.list_products()
            self.assertEqual(len(products), 1)
            self.assertEqual(products[0][0:3], ("5901234123457", "Чай", 1))

    def test_empty_barcode_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            with self.assertRaises(ValueError):
                database.add_product(" ")

    def test_explicit_quantity_adjustment_supports_plus_and_minus_five(self):
        with tempfile.TemporaryDirectory() as folder:
            database = InventoryDatabase(Path(folder) / "test.db")
            database.add_product("12345", "Part")
            self.assertEqual(database.adjust_quantity("12345", 5), "adjusted")
            self.assertEqual(database.list_products()[0][2], 6)

            self.assertEqual(database.adjust_quantity("12345", -5), "adjusted")
            self.assertEqual(database.list_products()[0][2], 1)
            self.assertEqual(database.adjust_quantity("12345", -5), "deleted")
            self.assertEqual(database.list_products(), [])
            self.assertEqual(database.adjust_quantity("12345", -5), "missing")


class GestureDebouncerTests(unittest.TestCase):
    def test_emits_stable_gesture_once_until_hand_is_released(self):
        debouncer = GestureDebouncer(required_frames=2)
        self.assertIsNone(debouncer.update("LEFT_INDEX"))
        self.assertEqual(debouncer.update("LEFT_INDEX"), "LEFT_INDEX")
        self.assertIsNone(debouncer.update("LEFT_INDEX"))
        debouncer.update("UNKNOWN")
        debouncer.update("UNKNOWN")
        self.assertIsNone(debouncer.update("RIGHT_THUMB"))
        self.assertEqual(debouncer.update("RIGHT_THUMB"), "RIGHT_THUMB")

    def test_reset_allows_same_gesture_to_be_emitted_again(self):
        debouncer = GestureDebouncer(required_frames=1)
        self.assertEqual(debouncer.update("LEFT_THUMB"), "LEFT_THUMB")
        debouncer.reset()
        self.assertEqual(debouncer.update("LEFT_THUMB"), "LEFT_THUMB")

    def test_thumb_gesture_uses_hand_side(self):
        points = [(0.5, 0.5)] * 21
        points[2] = (0.5, 0.4)
        points[3] = (0.5, 0.3)
        points[4] = (0.5, 0.2)
        points[6] = (0.5, 0.6)
        points[8] = (0.5, 0.8)
        for pip, tip in ((10, 12), (14, 16), (18, 20)):
            points[pip] = (0.5, 0.6)
            points[tip] = (0.5, 0.8)
        self.assertEqual(classify_gesture(self.make_hand(points), "Left"), "LEFT_THUMB")
        self.assertEqual(classify_gesture(self.make_hand(points), "Right"), "RIGHT_THUMB")

    def test_index_gesture_uses_hand_side(self):
        points = [(0.5, 0.5)] * 21
        points[5] = (0.5, 0.5)
        points[6] = (0.5, 0.4)
        points[8] = (0.5, 0.2)
        for pip, tip in ((10, 12), (14, 16), (18, 20)):
            points[pip] = (0.5, 0.4)
            points[tip] = (0.5, 0.6)
        hand = self.make_hand(points)
        self.assertEqual(classify_gesture(hand, "Left"), "LEFT_INDEX")
        self.assertEqual(classify_gesture(hand, "Right"), "RIGHT_INDEX")

    def test_open_palm_does_not_trigger_a_gesture_action(self):
        points = [(0.5, 0.5)] * 21
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            points[tip] = (0.5, 0.2)
            points[pip] = (0.5, 0.4)
        self.assertEqual(classify_gesture(self.make_hand(points), "Left"), "UNKNOWN")

    @staticmethod
    def make_hand(points):
        return type("Hand", (), {
            "landmark": [type("Point", (), {"x": x, "y": y})() for x, y in points]
        })()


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
