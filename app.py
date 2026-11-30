import argparse
from pathlib import Path

import tkinter as tk

from barcode_scanner import (
    BarcodeScanGate,
    DECODE_INTERVAL_SECONDS,
    REPEAT_SCAN_GAP_SECONDS,
    decode_linear_barcode,
)
from gesture_controls import GestureDebouncer, classify_gesture
from inventory_database import InventoryDatabase
from inventory_window import BarcodeInventoryApp


def main():
    parser = argparse.ArgumentParser(
        description="Skener čiarových kódov s databázou SQLite"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Index webovej kamery"
    )
    parser.add_argument(
        "--database",
        default=str(Path(__file__).with_name("inventory.db")),
        help="Cesta k súboru SQLite",
    )
    args = parser.parse_args()

    root = tk.Tk()
    BarcodeInventoryApp(root, args.database, args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
